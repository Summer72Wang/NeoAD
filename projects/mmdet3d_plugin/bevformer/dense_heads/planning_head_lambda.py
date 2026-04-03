
import torch
import torch.nn as nn
from mmdet.models.builder import HEADS, build_loss
from einops import rearrange
from projects.mmdet3d_plugin.models.utils.functional import bivariate_gaussian_activation
from .planning_head_plugin import CollisionNonlinearOptimizer
from .planning_head_plugin.collision_loss import CollisionLoss  # Register CollisionLoss
import numpy as np
import copy


# ==== MOD: tiny adapters to fuse map+robustness and project agents ====
try:
    from .uniad_adapters import BEVChannelFuse, TokenProj
    _HAS_ADAPTERS = True
except Exception:
    _HAS_ADAPTERS = False
# ======================================================================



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
                 # BEAM/map/robustness/agents integration parameters
                 fuse_map_robust=False,
                 map_channels=7,
                 robust_channels=1,
                 use_agents_as_memory=False,
                 agent_in_dim=256,
                 agent_saliency_gain=0.1,
                ):
        """
        Single Mode Planning Head for Autonomous Driving.

        Args:
            embed_dims (int): Embedding dimensions. Default: 256.
            planning_steps (int): Number of steps for motion planning. Default: 6.
            loss_planning (dict): Configuration for planning loss. Default: None.
            loss_collision (dict): Configuration for collision loss. Default: None.
            planning_eval (bool): Whether to use planning for evaluation. Default: False.
            use_col_optim (bool): Whether to use collision optimization. Default: False.
            col_optim_args (dict): Collision optimization arguments. Default: dict(occ_filter_range=5.0, sigma=1.0, alpha_collision=5.0).
        """
        super(PlanningHeadSingleMode, self).__init__()

        # Nuscenes
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.navi_embed = nn.Embedding(3, embed_dims)
        self.reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, planning_steps * 5),  # 5D: x, y, log_std_x, log_std_y, corr
        )
        self.loss_planning = build_loss(loss_planning)
        self.planning_steps = planning_steps
        self.planning_eval = planning_eval
        
        #### planning head
        fuser_dim = 3
        attn_module_layer = nn.TransformerDecoderLayer(embed_dims, 8, dim_feedforward=embed_dims*2, dropout=0.1, batch_first=False)
        self.attn_module = nn.TransformerDecoder(attn_module_layer, 3)
        
        self.mlp_fuser = nn.Sequential(
                nn.Linear(embed_dims*fuser_dim, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
            )
        
        self.pos_embed = nn.Embedding(1, embed_dims)
        self.loss_collision = []
        for cfg in loss_collision:
            self.loss_collision.append(build_loss(cfg))
        self.loss_collision = nn.ModuleList(self.loss_collision)
        
        self.use_col_optim = use_col_optim
        self.occ_filter_range = col_optim_args['occ_filter_range']
        self.sigma = col_optim_args['sigma']
        self.alpha_collision = col_optim_args['alpha_collision']


        # Adapter for BEV feature refinement (original UniAD option)
        self.with_adapter = with_adapter
        if with_adapter:
            bev_adapter_block = nn.Sequential(
                nn.Conv2d(embed_dims, embed_dims // 2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=1),
            )
            N_Blocks = 3
            bev_adapter = [copy.deepcopy(bev_adapter_block) for _ in range(N_Blocks)]
            self.bev_adapter = nn.Sequential(*bev_adapter)

        # ==== MOD: BEAM/map/robustness/agents integration ====
        self.fuse_map_robust = fuse_map_robust and _HAS_ADAPTERS
        if self.fuse_map_robust:
            self.bev_fuse = BEVChannelFuse(d_model=embed_dims,
                                           map_ch=map_channels,
                                           rob_ch=robust_channels)
        self.use_agents_as_memory = use_agents_as_memory and _HAS_ADAPTERS
        if self.use_agents_as_memory:
            self.agent_proj = TokenProj(agent_in_dim, embed_dims)
            # light learnable embedding added to salient agents (mask==2)
            self.saliency_embed = nn.Parameter(torch.zeros(1, 1, embed_dims))
            nn.init.normal_(self.saliency_embed, std=0.02)
            self.agent_saliency_gain = agent_saliency_gain
        # =====================================================

    # ---- Small helpers (new) ----
    def _prepare_bev_memory(self, bev_embed, bev_pos, map_feats=None, robust=None):
        """
        Accepts:
          - bev_embed: [B,C,H,W] or [B,HW,C]
          - bev_pos:   [B,C,H,W] or None
          - map_feats: [B,HW,7]  or None
          - robust:    [B,HW,1]  or None
        Returns:
          - memory_bev: [HW, B, C]
        """
        if bev_embed.dim() == 4:  # [B,C,H,W] legacy path
            B, C, H, W = bev_embed.shape
            if bev_pos is not None:
                bev_feat = bev_embed + bev_pos
            else:
                bev_feat = bev_embed
            if self.with_adapter:
                bev_feat = bev_feat + self.bev_adapter(bev_feat)
            memory_bev = rearrange(bev_feat, 'b c h w -> (h w) b c')
            # no token-level fuse here (map/robust expected as tokens)
            if self.fuse_map_robust and (map_feats is not None) and (robust is not None):
                # convert memory_bev back to tokens to fuse, then re-pack
                bev_tok = rearrange(memory_bev, '(h w) b c -> b (h w) c', h=H, w=W)
                bev_tok = self.bev_fuse(bev_tok, map_feats, robust)  # [B,HW,C]
                memory_bev = rearrange(bev_tok, 'b n c -> n b c')
        else:  # [B,HW,C] tokens path (BEAM)
            bev_tok = bev_embed  # [B,HW,C]
            if self.fuse_map_robust and (map_feats is not None) and (robust is not None):
                robust = torch.nan_to_num(robust, nan=0.0)
                bev_tok = self.bev_fuse(bev_tok, map_feats, robust)
            # pack for TransformerDecoder memory
            memory_bev = rearrange(bev_tok, 'b n c -> n b c')
        return memory_bev

    def _prepare_agent_memory(self, agent_feats=None, agent_mask=None):
        """
        Projects agent features and applies a small saliency boost when mask==2.
        Inputs:
          - agent_feats: [B,N,Fin]
          - agent_mask:  [B,N] with {0,1,2}
        Returns:
          - memory_agents: [N, B, C] or None
        """
        if (not self.use_agents_as_memory) or (agent_feats is None):
            return None
        # project to model dim
        agent_tok = self.agent_proj(agent_feats)  # [B,N,C]
        if agent_mask is not None:
            # mask==0 → drop; mask==1 → keep; mask==2 → add small learned saliency
            keep = (agent_mask > 0).unsqueeze(-1)  # [B,N,1]
            agent_tok = agent_tok * keep  # zero-out pads
            sal = (agent_mask == 2).unsqueeze(-1).float()  # [B,N,1]
            agent_tok = agent_tok + self.agent_saliency_gain * sal * self.saliency_embed
        memory_agents = rearrange(agent_tok, 'b n c -> n b c')
        return memory_agents
    # -----------------------------


           
    def forward_train(self,
                      bev_embed, 
                      outs_motion={}, 
                      sdc_planning=None, 
                      sdc_planning_mask=None,
                      command=None,
                      gt_future_boxes=None,
                      ):
        """
        Perform forward planning training with the given inputs.
        Args:
            bev_embed (torch.Tensor): The input bird's eye view feature map.
            outs_motion (dict): A dictionary containing the motion outputs.
            outs_occflow (dict): A dictionary containing the occupancy flow outputs.
            sdc_planning (torch.Tensor, optional): The self-driving car's planned trajectory.
            sdc_planning_mask (torch.Tensor, optional): The mask for the self-driving car's planning.
            command (torch.Tensor, optional): The driving command issued to the self-driving car.
            gt_future_boxes (torch.Tensor, optional): The ground truth future bounding boxes.
            img_metas (list[dict], optional): A list of metadata information about the input images.

        Returns:
            ret_dict (dict): A dictionary containing the losses and planning outputs.
        """
        sdc_traj_query = outs_motion['sdc_traj_query']
        sdc_track_query = outs_motion['sdc_track_query']
        bev_pos = outs_motion['bev_pos']

        occ_mask = None
        
        outs_planning = self(bev_embed, occ_mask, bev_pos, sdc_traj_query, sdc_track_query, command)
        loss_inputs = [sdc_planning, sdc_planning_mask, outs_planning, gt_future_boxes]
        losses = self.loss(*loss_inputs)
        ret_dict = dict(losses=losses, outs_motion=outs_planning)
        return ret_dict

    def forward_test(self, bev_embed, outs_motion={}, outs_occflow={}, command=None):
        sdc_traj_query = outs_motion['sdc_traj_query']
        sdc_track_query = outs_motion['sdc_track_query']
        bev_pos = outs_motion['bev_pos']
        occ_mask = outs_occflow['seg_out']
        
        outs_planning = self(bev_embed, occ_mask, bev_pos, sdc_traj_query, sdc_track_query, command)
        return outs_planning

    def forward(self, 
                bev_embed, 
                occ_mask, 
                bev_pos, 
                sdc_traj_query, 
                sdc_track_query, 
                command):
        """
        Forward pass for PlanningHeadSingleMode.

        Args:
            bev_embed (torch.Tensor): Bird's eye view feature embedding.
            occ_mask (torch.Tensor): Instance mask for occupancy.
            bev_pos (torch.Tensor): BEV position.
            sdc_traj_query (torch.Tensor): SDC trajectory query.
            sdc_track_query (torch.Tensor): SDC track query.
            command (int): Driving command.

        Returns:
            dict: A dictionary containing SDC trajectory and all SDC trajectories.
        """
        sdc_track_query = sdc_track_query.detach()
        sdc_traj_query = sdc_traj_query[-1]
        P = sdc_traj_query.shape[1]
        sdc_track_query = sdc_track_query[:, None].expand(-1,P,-1)
        
        # NOTE: CHANGED CODE!! 2025-11-11
        navi_embed = self.navi_embed(command)  # Use nn.Embedding forward instead of direct weight indexing
        navi_embed = navi_embed[:, None, :].expand(-1, P, -1)  # [B, 256] -> [B, 1, 256] -> [B, P, 256]
        plan_query = torch.cat([sdc_traj_query, sdc_track_query, navi_embed], dim=-1)

        plan_query = self.mlp_fuser(plan_query).max(1, keepdim=True)[0]   # expand, then fuse  # [1, 6, 768] -> [1, 1, 256]
        plan_query = rearrange(plan_query, 'b p c -> p b c')
        
        bev_pos = rearrange(bev_pos, 'b c h w -> (h w) b c')
        bev_feat = bev_embed +  bev_pos
        
        ##### Plugin adapter #####
        if self.with_adapter:
            bev_feat = rearrange(bev_feat, '(h w) b c -> b c h w', h=self.bev_h, w=self.bev_w)
            bev_feat = bev_feat + self.bev_adapter(bev_feat)  # residual connection
            bev_feat = rearrange(bev_feat, 'b c h w -> (h w) b c')
        ##########################
      
        pos_embed = self.pos_embed.weight
        plan_query = plan_query + pos_embed[None]  # [1, 1, 256]
        
        # plan_query: [1, 1, 256]
        # bev_feat: [40000, 1, 256]
        plan_query = self.attn_module(plan_query, bev_feat)   # [1, 1, 256]
        
        sdc_traj_all = self.reg_branch(plan_query).view((-1, self.planning_steps, 5))
        sdc_traj_all[...,:2] = torch.cumsum(sdc_traj_all[...,:2], dim=1)
        sdc_traj_all[0] = bivariate_gaussian_activation(sdc_traj_all[0])
        if self.use_col_optim and not self.training:
            # post process, only used when testing
            assert occ_mask is not None
            sdc_traj_all = self.collision_optimization(sdc_traj_all, occ_mask)
        
        return dict(
            sdc_traj=sdc_traj_all,
            sdc_traj_all=sdc_traj_all,
        )

    def collision_optimization(self, sdc_traj_all, occ_mask):
        """
        Optimize SDC trajectory with occupancy instance mask.

        Args:
            sdc_traj_all (torch.Tensor): SDC trajectory tensor.
            occ_mask (torch.Tensor): Occupancy flow instance mask. 
        Returns:
            torch.Tensor: Optimized SDC trajectory tensor.
        """
        pos_xy_t = []
        valid_occupancy_num = 0
        
        if occ_mask.shape[2] == 1:
            occ_mask = occ_mask.squeeze(2)
        occ_horizon = occ_mask.shape[1]
        assert occ_horizon == 5

        for t in range(self.planning_steps):
            cur_t = min(t+1, occ_horizon-1)
            pos_xy = torch.nonzero(occ_mask[0][cur_t], as_tuple=False)
            pos_xy = pos_xy[:, [1, 0]]
            pos_xy[:, 0] = (pos_xy[:, 0] - self.bev_h//2) * 0.5 + 0.25
            pos_xy[:, 1] = (pos_xy[:, 1] - self.bev_w//2) * 0.5 + 0.25

            # filter the occupancy in range
            keep_index = torch.sum((sdc_traj_all[0, t, :2][None, :] - pos_xy[:, :2])**2, axis=-1) < self.occ_filter_range**2
            pos_xy_t.append(pos_xy[keep_index].cpu().detach().numpy())
            valid_occupancy_num += torch.sum(keep_index>0)
        if valid_occupancy_num == 0:
            return sdc_traj_all
        
        col_optimizer = CollisionNonlinearOptimizer(self.planning_steps, 0.5, self.sigma, self.alpha_collision, pos_xy_t)
        col_optimizer.set_reference_trajectory(sdc_traj_all[0].cpu().detach().numpy())
        sol = col_optimizer.solve()
        sdc_traj_optim = np.stack([sol.value(col_optimizer.position_x), sol.value(col_optimizer.position_y)], axis=-1)
        return torch.tensor(sdc_traj_optim[None], device=sdc_traj_all.device, dtype=sdc_traj_all.dtype)
    
    def loss(self, sdc_planning, sdc_planning_mask, outs_planning, future_gt_bbox=None):
        sdc_traj_all = outs_planning['sdc_traj_all'] # b, p, t, 5
        
        loss_dict = dict()
        for i in range(len(self.loss_collision)):
            # Only use first 3 dimensions (x, y, z) for collision loss
            pred_3d = sdc_traj_all[0][:, :3]  # [p, t, 5] -> [p, t, 3] or [t, 3] depending on indexing
            # Debug: check shapes
            if not hasattr(self, '_debug_pred_shape_printed'):
                print(f"[DEBUG] Planning head: sdc_traj_all shape={sdc_traj_all.shape}")
                print(f"[DEBUG] Planning head: sdc_traj_all[0] shape={sdc_traj_all[0].shape}")
                print(f"[DEBUG] Planning head: pred_3d shape={pred_3d.shape}")
                self._debug_pred_shape_printed = True
            # Debug: check future_gt_bbox
            if future_gt_bbox is not None and len(future_gt_bbox) > 0:
                bbox_slice = future_gt_bbox[0][1:self.planning_steps+1]  # [T, max_agents, 7]
                if not hasattr(self, '_debug_collision_printed'):
                    print(f"[DEBUG] Planning head loss: future_gt_bbox shape={bbox_slice.shape}")
                    non_zero = (bbox_slice.abs() > 1e-6).sum().item()
                    print(f"[DEBUG] Planning head loss: non-zero elements={non_zero}/{bbox_slice.numel()}")
                    # Check if any agents have valid positions
                    agents_with_pos = ((bbox_slice[:, :, 0:3].abs() > 1e-6).any(dim=-1)).sum().item()
                    print(f"[DEBUG] Planning head loss: agents with positions={agents_with_pos}")
                    self._debug_collision_printed = True
            else:
                if not hasattr(self, '_debug_collision_none_printed'):
                    print(f"[DEBUG] Planning head loss: future_gt_bbox is None or empty!")
                    self._debug_collision_none_printed = True
            loss_collision = self.loss_collision[i](pred_3d, sdc_planning[0, 0, 0, :, :3], torch.any(sdc_planning_mask[0, 0, 0, :], dim=-1), future_gt_bbox[0][1:self.planning_steps+1] if future_gt_bbox is not None and len(future_gt_bbox) > 0 else None)
            loss_dict[f'loss_collision_{i}'] = loss_collision          
        # Only use first 2 dimensions (x, y) for planning loss
        pred_2d = sdc_traj_all[0][:, :2]  # [12, 5] -> [12, 2]
        loss_ade = self.loss_planning(pred_2d, sdc_planning[0, 0, 0, :, :2], torch.any(sdc_planning_mask[0, 0, 0, :], dim=-1))
        loss_dict.update(dict(loss_ade=loss_ade))
        return loss_dict
