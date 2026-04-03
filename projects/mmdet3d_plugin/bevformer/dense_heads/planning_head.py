import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np

from mmdet.models.builder import HEADS, build_loss
from projects.mmdet3d_plugin.models.utils.functional import bivariate_gaussian_activation
from .planning_head_plugin import CollisionNonlinearOptimizer
from .planning_head_plugin.collision_loss import CollisionLoss  # noqa: F401 (registry)


# 可选适配器（若缺失则自动禁用）
try:
    from .uniad_adapters import BEVChannelFuse, TokenProj
    _HAS_ADAPTERS = True
except Exception:
    _HAS_ADAPTERS = False


# ------------------------- 简洁稳定的 Cross-Attn（batch-first） -------------------------
class CrossAttnBlock(nn.Module):
    """
    Cross-Attention + FFN
      tgt: [B, 1, C]
      mem: [B, HW, C]
      out: [B, 1, C]
    """
    def __init__(self, dim, num_heads=8, ffn_multiplier=2.0, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * ffn_multiplier)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(int(dim * ffn_multiplier), dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, tgt, memory):
        attn_out, _ = self.attn(tgt, memory, memory)  # [B,1,C]
        x = self.norm1(tgt + attn_out)
        ffn_out = self.ffn(x)
        out = self.norm2(x + ffn_out)
        return out


@HEADS.register_module()
class PlanningHeadSingleMode(nn.Module):
    def __init__(self,
                 bev_h=50,
                 bev_w=50,
                 embed_dims=256,
                 planning_steps=6,
                 loss_planning=None,
                 loss_collision=None,
                 planning_eval=False,
                 use_col_optim=False,
                 col_optim_args=dict(
                     occ_filter_range=5.0,
                     sigma=1.0,
                     alpha_collision=5.0,
                 ),
                 with_adapter=False,
                 fuse_map_robust=False,
                 map_channels=7,
                 robust_channels=1,
                 use_agents_as_memory=False,
                 agent_in_dim=256,
                 agent_saliency_gain=0.1,
                 # 关键：是否回归增量位移；以及 BEV 的物理范围（米）
                 predict_delta=True,
                 x_bound=(-51.2, 51.2),
                 y_bound=(-51.2, 51.2),
                 ):
        super().__init__()

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.embed_dims = embed_dims
        self.planning_steps = planning_steps
        self.planning_eval = planning_eval

        # 坐标与单位映射
        self.predict_delta = predict_delta
        self.x_min, self.x_max = x_bound
        self.y_min, self.y_max = y_bound
        self.m_per_cell_x = (self.x_max - self.x_min) / float(self.bev_w)
        self.m_per_cell_y = (self.y_max - self.y_min) / float(self.bev_h)

        # 指令/融合/位置
        self.navi_embed = nn.Embedding(3, embed_dims)
        self.mlp_fuser = nn.Sequential(
            nn.Linear(embed_dims * 3, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
        )
        self.pos_embed = nn.Embedding(1, embed_dims)

        # Cross-Attn 解码栈
        self.decoder = nn.Sequential(
            CrossAttnBlock(embed_dims, num_heads=8, ffn_multiplier=2.0, dropout=0.1),
            CrossAttnBlock(embed_dims, num_heads=8, ffn_multiplier=2.0, dropout=0.1),
            CrossAttnBlock(embed_dims, num_heads=8, ffn_multiplier=2.0, dropout=0.1),
        )

        # 回归 T*5
        self.reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, planning_steps * 5),
        )
        # 最后一层零初始化（初始稳定）
        nn.init.zeros_(self.reg_branch[-1].weight)
        nn.init.zeros_(self.reg_branch[-1].bias)

        # 损失
        self.loss_planning = build_loss(loss_planning) if loss_planning is not None else None
        self.loss_collision = nn.ModuleList([build_loss(cfg) for cfg in (loss_collision or [])])

        # 碰撞优化
        self.use_col_optim = use_col_optim
        self.occ_filter_range = float(col_optim_args.get('occ_filter_range', 5.0))
        self.sigma = float(col_optim_args.get('sigma', 1.0))
        self.alpha_collision = float(col_optim_args.get('alpha_collision', 5.0))

        # 可选 BEV adapter
        self.with_adapter = with_adapter
        if with_adapter:
            block = nn.Sequential(
                nn.Conv2d(embed_dims, embed_dims // 2, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dims // 2, embed_dims, 1),
            )
            self.bev_adapter = nn.Sequential(copy.deepcopy(block),
                                             copy.deepcopy(block),
                                             copy.deepcopy(block))

        # 其他功能默认不启用（你的训练脚本在外部做融合）
        self.fuse_map_robust = fuse_map_robust and _HAS_ADAPTERS
        if self.fuse_map_robust:
            self.bev_fuse = BEVChannelFuse(d_model=embed_dims,
                                           map_ch=map_channels,
                                           rob_ch=robust_channels)

        self.use_agents_as_memory = use_agents_as_memory and _HAS_ADAPTERS
        if self.use_agents_as_memory:
            self.agent_proj = TokenProj(agent_in_dim, embed_dims)
            self.saliency_embed = nn.Parameter(torch.zeros(1, 1, embed_dims))
            nn.init.normal_(self.saliency_embed, std=0.02)
            self.agent_saliency_gain = agent_saliency_gain

    # ---------- 坐标映射 ----------
    def world_to_grid(self, xy_m: torch.Tensor) -> torch.Tensor:
        """米 -> 像素索引（浮点）"""
        x_idx = (xy_m[..., 0] - self.x_min) / self.m_per_cell_x
        y_idx = (xy_m[..., 1] - self.y_min) / self.m_per_cell_y
        return torch.stack([x_idx, y_idx], dim=-1)

    def grid_to_world(self, ij_pix: torch.Tensor) -> torch.Tensor:
        """像素索引 -> 米（像素中心偏移 0.5 可在外层加）"""
        x_m = ij_pix[..., 0] * self.m_per_cell_x + self.x_min
        y_m = ij_pix[..., 1] * self.m_per_cell_y + self.y_min
        return torch.stack([x_m, y_m], dim=-1)

    # ---------- 统一 BEV tokens ----------
    def _prepare_bev_tokens(self, bev_embed, bev_pos=None):
        """
        输出 [B, HW, C]；支持：
          bev_embed: [B,HW,C] 或 [HW,B,C] 或 [B,C,H,W]
          bev_pos:   [B,C,H,W]（若提供则展平为 [B,HW,C] 后相加）
        """
        if bev_embed.dim() == 3:
            # [B,HW,C] 或 [HW,B,C]
            if bev_embed.shape[0] == self.bev_h * self.bev_w:
                bev_tok = bev_embed.permute(1, 0, 2).contiguous()   # [HW,B,C] -> [B,HW,C]
            else:
                bev_tok = bev_embed.contiguous()                    # [B,HW,C]
        elif bev_embed.dim() == 4:
            B, C, H, W = bev_embed.shape
            if (H != self.bev_h) or (W != self.bev_w):
                raise ValueError(f"BEV feature spatial mismatch: got {H}x{W}, expected {self.bev_h}x{self.bev_w}")
            bev_tok = bev_embed.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        else:
            raise ValueError(f"Unsupported bev_embed dim={bev_embed.dim()}")

        if bev_pos is not None:
            if bev_pos.dim() != 4:
                raise ValueError('bev_pos must be [B,C,H,W]')
            if self.with_adapter:
                bev_pos = bev_pos + self.bev_adapter(bev_pos)
            pos_tok = rearrange(bev_pos, 'b c h w -> b (h w) c')
            if pos_tok.shape[:2] != bev_tok.shape[:2]:
                raise ValueError(f"bev_pos HW != bev_embed HW: {pos_tok.shape} vs {bev_tok.shape}")
            bev_tok = bev_tok + pos_tok

        return bev_tok  # [B,HW,C]

    # ---------- （可选）代理特征 ----------
    def _prepare_agent_memory(self, agent_feats=None, agent_mask=None):
        if (not self.use_agents_as_memory) or (agent_feats is None):
            return None
        tok = self.agent_proj(agent_feats)  # [B,N,C]
        if agent_mask is not None:
            keep = (agent_mask > 0).unsqueeze(-1)
            tok = tok * keep
            sal = (agent_mask == 2).unsqueeze(-1).float()
            tok = tok + self.agent_saliency_gain * sal * self.saliency_embed
        return tok

    # =================== 训练 ===================
    def forward_train(self,
                      bev_embed,
                      outs_motion={},
                      sdc_planning=None,
                      sdc_planning_mask=None,
                      command=None,
                      gt_future_boxes=None):
        sdc_traj_query = outs_motion['sdc_traj_query']  # [P,B,1,C]（你脚本里构造）
        sdc_track_query = outs_motion['sdc_track_query']  # [B,C]
        bev_pos = outs_motion['bev_pos']  # [B,C,H,W]（外部已融合）

        occ_mask = None  # 本版本不使用 occ

        outs_planning = self(bev_embed, occ_mask, bev_pos,
                             sdc_traj_query, sdc_track_query, command)

        losses = self.loss(sdc_planning, sdc_planning_mask,
                           outs_planning, gt_future_boxes)
        return dict(losses=losses, outs_motion=outs_planning)

    # =================== 测试 ===================
    def forward_test(self, bev_embed, outs_motion={}, outs_occflow={}, command=None):
        sdc_traj_query = outs_motion['sdc_traj_query']
        sdc_track_query = outs_motion['sdc_track_query']
        bev_pos = outs_motion['bev_pos']
        occ_mask = outs_occflow.get('seg_out', None)

        outs_planning = self(bev_embed, occ_mask, bev_pos,
                             sdc_traj_query, sdc_track_query, command)
        return outs_planning

    # =================== 主前向 ===================
    def forward(self,
                bev_embed,
                occ_mask,
                bev_pos,
                sdc_traj_query,
                sdc_track_query,
                command):
        """
        Inputs:
          bev_embed: [B,HW,C] 或 [HW,B,C] 或 [B,C,H,W]
          bev_pos:   [B,C,H,W] 或 None
          sdc_traj_query: [P,B,1,C]  (取最后一层)
          sdc_track_query: [B,C]
          command: [B] long
        Returns:
          {'sdc_traj': [B,T,5], 'sdc_traj_all':[B,T,5]} —— 单位：米
        """
        bev_tok = self._prepare_bev_tokens(bev_embed, bev_pos)  # [B,HW,C]
        B, _, C = bev_tok.shape

        # 取最后一层轨迹查询，形状 [B,1,C]
        sdc_traj_q = sdc_traj_query[-1]        # 你脚本构造的就是 [B,1,C]
        if sdc_traj_q.dim() == 4:              # 兼容 [?,B,1,C]
            sdc_traj_q = sdc_traj_q[:, 0, :, :]

        # track query 对齐到 [B,1,C]
        sdc_track_q = sdc_track_query.unsqueeze(1)

        # 指令嵌入 → [B,1,C]
        navi = self.navi_embed(command).unsqueeze(1)

        # 融合为一个 plan query（每样本一个）
        plan_query = torch.cat([sdc_traj_q, sdc_track_q, navi], dim=-1)  # [B,1,3C]
        plan_query = self.mlp_fuser(plan_query) + self.pos_embed.weight.view(1, 1, -1)  # [B,1,C]

        # Cross-Attn 解码（B-first）
        x = plan_query
        for layer in self.decoder:
            x = layer(x, bev_tok)  # [B,1,C]
        fused = x.squeeze(1)  # [B,C]

        # 回归到 T*5
        traj = self.reg_branch(fused).view(B, self.planning_steps, 5)  # [B,T,5]

        # 若回归增量位移，则累积得到绝对坐标（米）
        if self.predict_delta:
            traj[..., :2] = torch.cumsum(traj[..., :2], dim=1)

        # bivariate 激活（作用在后 3 维）
        for b in range(B):
            traj[b] = bivariate_gaussian_activation(traj[b])

        # 测试阶段可选碰撞优化（统一像素→米映射）
        if self.use_col_optim and (not self.training) and (occ_mask is not None):
            traj = self.collision_optimization(traj, occ_mask)

        return dict(sdc_traj=traj, sdc_traj_all=traj)

    # ================ （可选）碰撞优化：测试用（像素→米映射统一） ================
    def collision_optimization(self, sdc_traj_all, occ_mask):
        """
        sdc_traj_all: [B,T,5]（米，绝对）
        occ_mask: [B, T_occ, H, W] 或 [B, T_occ, 1, H, W]
        """
        B, T, _ = sdc_traj_all.shape
        out = sdc_traj_all.clone()

        if occ_mask.dim() == 5 and occ_mask.shape[2] == 1:
            occ_mask = occ_mask.squeeze(2)  # [B,T_occ,H,W]
        assert occ_mask.dim() == 4, "occ_mask 应为 [B,T_occ,H,W]"

        T_occ, H, W = occ_mask.shape[1], occ_mask.shape[2], occ_mask.shape[3]
        assert (H, W) == (self.bev_h, self.bev_w), "occ_mask 尺寸需与 BEV 尺寸一致"

        for b in range(B):
            pos_xy_t = []
            valid_num = 0
            for t in range(T):
                cur_t = min(t + 1, T_occ - 1)
                ij = torch.nonzero(occ_mask[b, cur_t], as_tuple=False).float()  # [N,2] (y,x)
                if ij.numel() == 0:
                    pos_xy_t.append(np.zeros((0, 2), dtype=np.float32))
                    continue
                # 像素中心 -> 米
                y_pix = ij[:, 0] + 0.5
                x_pix = ij[:, 1] + 0.5
                x_m = x_pix * self.m_per_cell_x + self.x_min
                y_m = y_pix * self.m_per_cell_y + self.y_min
                pos_xy = torch.stack([x_m, y_m], dim=-1)  # [N,2] 米

                ref = out[b, t, :2]  # [2] 米
                keep = torch.sum((pos_xy - ref[None, :]) ** 2, dim=-1) < (self.occ_filter_range ** 2)
                pos_xy_t.append(pos_xy[keep].cpu().numpy())
                valid_num += int(keep.sum().item())

            if valid_num == 0:
                continue

            # 0.5s 步长假设与 planning_steps 的时间间隔一致
            col_opt = CollisionNonlinearOptimizer(T, 0.5, self.sigma, self.alpha_collision, pos_xy_t)
            col_opt.set_reference_trajectory(out[b, :, :2].detach().cpu().numpy())
            sol = col_opt.solve()
            traj_2d = np.stack([sol.value(col_opt.position_x), sol.value(col_opt.position_y)], axis=-1)
            out[b, :, :2] = torch.tensor(traj_2d, device=out.device, dtype=out.dtype)

        return out

    # =================== 损失（整批聚合 + 与 predict_delta 对齐） ===================
    def loss(self, sdc_planning, sdc_planning_mask, outs_planning, future_gt_bbox=None):
        """
        sdc_planning:       [B,1,1,T,2]  —— 绝对坐标（米）
        sdc_planning_mask:  [B,1,1,T]   —— 时刻有效标记
        outs_planning['sdc_traj_all']: [B,T,5] —— 若 predict_delta=True 已在前向做过 cumsum 得到绝对坐标
        future_gt_bbox: optional，list(len=B) of [T_max, A, 7] 或 [B,T_max,A,7]
        """
        traj_pred = outs_planning['sdc_traj_all']              # [B,T,5]
        pred_xy_abs = traj_pred[..., :2]                       # [B,T,2]
        target_xy_abs = sdc_planning[:, 0, 0, :, :2]           # [B,T,2]
        mask_t = sdc_planning_mask[:, 0, 0, :].to(torch.bool)  # [B,T]

        B, T, _ = pred_xy_abs.shape

        # 与前向定义对齐：若预测的是增量，则把监督也换成增量
        if self.predict_delta:
            # 目标增量
            target_delta = torch.zeros_like(target_xy_abs)
            target_delta[:, 1:, :] = target_xy_abs[:, 1:, :] - target_xy_abs[:, :-1, :]
            # 预测增量（由绝对还原为增量以计算一致的误差）
            pred_delta = torch.zeros_like(pred_xy_abs)
            pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
            pred_use, target_use = pred_delta, target_delta
        else:
            pred_use, target_use = pred_xy_abs, target_xy_abs

        # ADE（L1 masked mean）
        mask_2d = mask_t.unsqueeze(-1).expand_as(target_use).float()  # [B,T,2]
        l1 = F.l1_loss(pred_use, target_use, reduction='none') * mask_2d  # [B,T,2]
        valid = mask_2d.sum().clamp_min(1.0)
        loss_ade = l1.sum() / valid

        loss_dict = dict(loss_ade=loss_ade)

        # 碰撞损失（若配置）
        if len(self.loss_collision) > 0:
            # 将 future_gt_bbox 统一到 list(len=B)
            if isinstance(future_gt_bbox, (list, tuple)):
                fgts_list = list(future_gt_bbox)
            elif torch.is_tensor(future_gt_bbox):
                fgts_list = [future_gt_bbox[b] for b in range(future_gt_bbox.shape[0])]
            else:
                fgts_list = [None] * B

            # pred_3d: [B,T,3]（z=0）
            zeros_z = torch.zeros(B, T, 1, device=traj_pred.device, dtype=traj_pred.dtype)
            pred_3d = torch.cat([pred_xy_abs, zeros_z], dim=-1)

            for i, col_loss in enumerate(self.loss_collision):
                col_vals = []
                for b in range(B):
                    m = mask_t[b]
                    if not m.any():
                        continue
                    fgts_b = fgts_list[b]
                    fgts_bb = None
                    if fgts_b is not None:
                        # 取 [1: T+1] 对齐
                        tmax = min(fgts_b.shape[0] - 1, T)
                        if tmax > 0:
                            fgts_bb = fgts_b[1:tmax + 1]
                            # pad/trim 到 T
                            if fgts_bb.shape[0] != T:
                                if fgts_bb.shape[0] > T:
                                    fgts_bb = fgts_bb[:T]
                                else:
                                    pad = torch.zeros((T - fgts_bb.shape[0],) + fgts_bb.shape[1:],
                                                      device=fgts_bb.device, dtype=fgts_bb.dtype)
                                    fgts_bb = torch.cat([fgts_bb, pad], dim=0)
                    col_vals.append(col_loss(pred_3d[b], target_use[b], m, fgts_bb))
                if col_vals:
                    loss_dict[f'loss_collision_{i}'] = torch.stack(col_vals).mean()
                else:
                    loss_dict[f'loss_collision_{i}'] = traj_pred.new_tensor(0.0)

        return loss_dict