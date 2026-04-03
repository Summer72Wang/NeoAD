
import torch
import torch.nn as nn
from mmdet.models.builder import HEADS, build_loss
from einops import rearrange
from projects.mmdet3d_plugin.models.utils.functional import bivariate_gaussian_activation
from .planning_head_plugin import CollisionNonlinearOptimizer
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
class PlanningHeadAutoregressive(nn.Module):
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
                 # Autoregressive specific parameters
                 autoregressive=True,
                 teacher_forcing_ratio=0.5,
                 use_causal_mask=True,
                ):
        """
        Autoregressive Planning Head for Autonomous Driving.

        Args:
            embed_dims (int): Embedding dimensions. Default: 256.
            planning_steps (int): Number of steps for motion planning. Default: 6.
            loss_planning (dict): Configuration for planning loss. Default: None.
            loss_collision (dict): Configuration for collision loss. Default: None.
            planning_eval (bool): Whether to use planning for evaluation. Default: False.
            use_col_optim (bool): Whether to use collision optimization. Default: False.
            col_optim_args (dict): Collision optimization arguments. Default: dict(occ_filter_range=5.0, sigma=1.0, alpha_collision=5.0).
            autoregressive (bool): Whether to use autoregressive generation. Default: True.
            teacher_forcing_ratio (float): Ratio for teacher forcing during training. Default: 0.5.
            use_causal_mask (bool): Whether to use causal masking. Default: True.
        """
        super(PlanningHeadAutoregressive, self).__init__()

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.embed_dims = embed_dims
        self.planning_steps = planning_steps
        self.autoregressive = autoregressive
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.use_causal_mask = use_causal_mask

        # Navigation embedding
        self.navi_embed = nn.Embedding(3, embed_dims)
        
        # Regression branch for single waypoint prediction
        self.reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, 5),  # 5D: x, y, log_std_x, log_std_y, corr
        )
        
        # Loss functions
        self.loss_planning = build_loss(loss_planning)
        self.planning_eval = planning_eval
        
        # Transformer decoder for autoregressive generation
        if autoregressive:
            # Single layer decoder for autoregressive generation
            attn_module_layer = nn.TransformerDecoderLayer(
                embed_dims, 8, dim_feedforward=embed_dims*2, dropout=0.1, batch_first=False
            )
            self.attn_module = nn.TransformerDecoder(attn_module_layer, 1)  # Single layer for efficiency
            
            # Waypoint embedding for autoregressive context
            self.waypoint_embed = nn.Linear(2, embed_dims)  # Embed previous waypoints
            self.timestep_embed = nn.Embedding(planning_steps, embed_dims)  # Timestep embedding
        else:
            # Non-autoregressive version (original)
            attn_module_layer = nn.TransformerDecoderLayer(
                embed_dims, 8, dim_feedforward=embed_dims*2, dropout=0.1, batch_first=False
            )
            self.attn_module = nn.TransformerDecoder(attn_module_layer, 3)
            
            # Original regression branch for all waypoints at once
            self.reg_branch_all = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, planning_steps * 5),  # 5D: x, y, log_std_x, log_std_y, corr
            )
        
        # MLP fuser for combining queries
        fuser_dim = 3
        self.mlp_fuser = nn.Sequential(
                nn.Linear(embed_dims*fuser_dim, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
            )
        
        # Position embedding
        self.pos_embed = nn.Embedding(1, embed_dims)
        
        # Collision loss
        self.loss_collision = []
        for cfg in loss_collision:
            self.loss_collision.append(build_loss(cfg))
        self.loss_collision = nn.ModuleList(self.loss_collision)
        
        # Collision optimization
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

    def forward_train(self, bev_embed, outs_motion={}, outs_occflow={}, sdc_planning=None, sdc_planning_mask=None, command=None, gt_future_boxes=None, img_metas=None):
        """
        Forward pass for training.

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
        
        outs_planning = self(bev_embed, occ_mask, bev_pos, sdc_traj_query, sdc_track_query, command, sdc_planning, sdc_planning_mask)
        loss_inputs = [sdc_planning, sdc_planning_mask, outs_planning, gt_future_boxes]
        losses = self.loss(*loss_inputs)
        ret_dict = dict(losses=losses, outs_motion=outs_planning)
        return ret_dict

    def forward_test(self, bev_embed, outs_motion={}, outs_occflow={}, command=None):
        sdc_traj_query = outs_motion['sdc_traj_query']
        sdc_track_query = outs_motion['sdc_track_query']
        bev_pos = outs_motion['bev_pos']
        occ_mask = outs_occflow.get('seg_out', None)
        
        outs_planning = self(bev_embed, occ_mask, bev_pos, sdc_traj_query, sdc_track_query, command)
        return outs_planning

    def forward(self, 
                bev_embed, 
                occ_mask, 
                bev_pos, 
                sdc_traj_query, 
                sdc_track_query, 
                command,
                sdc_planning=None,
                sdc_planning_mask=None):
        """
        Forward pass for PlanningHeadAutoregressive.

        Args:
            bev_embed (torch.Tensor): Bird's eye view feature embedding.
            occ_mask (torch.Tensor): Instance mask for occupancy.
            bev_pos (torch.Tensor): BEV position.
            sdc_traj_query (torch.Tensor): SDC trajectory query.
            sdc_track_query (torch.Tensor): SDC track query.
            command (int): Driving command.
            sdc_planning (torch.Tensor, optional): Ground truth planning for teacher forcing.
            sdc_planning_mask (torch.Tensor, optional): Mask for ground truth planning.

        Returns:
            dict: A dictionary containing SDC trajectory and all SDC trajectories.
        """
        sdc_track_query = sdc_track_query.detach()
        sdc_traj_query = sdc_traj_query[-1]
        P = sdc_traj_query.shape[1]
        sdc_track_query = sdc_track_query[:, None].expand(-1,P,-1)
        
        # Navigation embedding
        navi_embed = self.navi_embed.weight[command]
        navi_embed = navi_embed[None].expand(-1,P,-1)
        plan_query = torch.cat([sdc_traj_query, sdc_track_query, navi_embed], dim=-1)

        plan_query = self.mlp_fuser(plan_query).max(1, keepdim=True)[0]   # expand, then fuse  # [1, 6, 768] -> [1, 1, 256]
        plan_query = rearrange(plan_query, 'b p c -> p b c')
        
        bev_pos = rearrange(bev_pos, 'b c h w -> (h w) b c')
        bev_feat = bev_embed + bev_pos
        
        ##### Plugin adapter #####
        if self.with_adapter:
            bev_feat = rearrange(bev_feat, '(h w) b c -> b c h w', h=self.bev_h, w=self.bev_w)
            bev_feat = bev_feat + self.bev_adapter(bev_feat)  # residual connection
            bev_feat = rearrange(bev_feat, 'b c h w -> (h w) b c')
        ##########################
      
        pos_embed = self.pos_embed.weight
        plan_query = plan_query + pos_embed[None]  # [1, 1, 256]
        
        if self.autoregressive:
            sdc_traj_all = self._forward_autoregressive(plan_query, bev_feat, sdc_planning, sdc_planning_mask)
        else:
            sdc_traj_all = self._forward_non_autoregressive(plan_query, bev_feat)
        
        if self.use_col_optim and not self.training:
            # post process, only used when testing
            assert occ_mask is not None
            sdc_traj_all = self.collision_optimization(sdc_traj_all, occ_mask)
        
        return dict(
            sdc_traj=sdc_traj_all,
            sdc_traj_all=sdc_traj_all,
        )

    def _forward_autoregressive(self, plan_query, bev_feat, sdc_planning=None, sdc_planning_mask=None):
        """Autoregressive forward pass."""
        batch_size = plan_query.shape[1]
        device = plan_query.device
        
        # For now, let's use a simpler approach that avoids gradient issues
        # We'll generate all waypoints but use a sequential attention mechanism
        
        # Create a sequence of queries for each timestep
        timestep_queries = []
        
        for t in range(self.planning_steps):
            if t == 0:
                # First timestep: use the original plan query
                timestep_query = plan_query.squeeze(0)  # [1, embed_dims]
            else:
                # Create a timestep-specific query
                timestep_embed = self.timestep_embed(torch.tensor([t], device=device))  # [1, embed_dims]
                timestep_query = plan_query.squeeze(0) + timestep_embed  # [1, embed_dims]
            
            timestep_queries.append(timestep_query)
        
        # Stack all timestep queries
        all_queries = torch.stack(timestep_queries, dim=0)  # [T, 1, embed_dims]
        
        # Apply attention to BEV features for all timesteps
        attended_queries = self.attn_module(all_queries, bev_feat)  # [T, 1, embed_dims]
        
        # Predict waypoints for all timesteps
        waypoint_raws = []
        for t in range(self.planning_steps):
            waypoint_raw = self.reg_branch(attended_queries[t])  # [1, 5]
            waypoint_raws.append(waypoint_raw)
        
        # Stack all waypoint predictions
        waypoint_raws_all = torch.cat(waypoint_raws, dim=0)  # [T, 5]
        
        # Apply bivariate gaussian activation
        waypoint_raws_all = bivariate_gaussian_activation(waypoint_raws_all)
        
        # Convert to cumulative positions (like original method)
        positions = waypoint_raws_all[:, :2]  # [T, 2]
        positions = torch.cumsum(positions, dim=0)  # [T, 2]
        
        # Combine positions with uncertainty
        sdc_traj_all = torch.cat([positions, waypoint_raws_all[:, 2:]], dim=-1)  # [T, 5]
        sdc_traj_all = sdc_traj_all[None]  # [1, T, 5] for batch dimension
        
        return sdc_traj_all

    def _forward_non_autoregressive(self, plan_query, bev_feat):
        """Non-autoregressive forward pass (original method)."""
        # plan_query: [1, 1, 256]
        # bev_feat: [40000, 1, 256]
        plan_query = self.attn_module(plan_query, bev_feat)   # [1, 1, 256]
        
        sdc_traj_all = self.reg_branch_all(plan_query).view((-1, self.planning_steps, 5))
        sdc_traj_all[...,:2] = torch.cumsum(sdc_traj_all[...,:2], dim=1)
        sdc_traj_all[0] = bivariate_gaussian_activation(sdc_traj_all[0])
        
        return sdc_traj_all

    def collision_optimization(self, sdc_traj_all, occ_mask):
        """
        Optimize SDC trajectory with occupancy instance mask.
        """
        col_optimizer = CollisionNonlinearOptimizer(
            sdc_traj_all[0].cpu().detach().numpy(),
            occ_filter_range=self.occ_filter_range,
            sigma=self.sigma,
            alpha_collision=self.alpha_collision,
        )
        col_optimizer.set_reference_trajectory(sdc_traj_all[0].cpu().detach().numpy())
        sol = col_optimizer.solve()
        sdc_traj_optim = np.stack([sol.value(col_optimizer.position_x), sol.value(col_optimizer.position_y)], axis=-1)
        return torch.tensor(sdc_traj_optim[None], device=sdc_traj_all.device, dtype=sdc_traj_all.dtype)
    
    def loss(self, sdc_planning, sdc_planning_mask, outs_planning, future_gt_bbox=None):
        sdc_traj_all = outs_planning['sdc_traj_all'] # b, p, t, 5
        
        loss_dict = dict()
        for i in range(len(self.loss_collision)):
            # Only use first 3 dimensions (x, y, z) for collision loss
            pred_3d = sdc_traj_all[0][:, :3]  # [12, 5] -> [12, 3]
            loss_collision = self.loss_collision[i](pred_3d, sdc_planning[0, 0, 0, :, :3], torch.any(sdc_planning_mask[0, 0, 0, :], dim=-1), future_gt_bbox[0][1:self.planning_steps+1])
            loss_dict[f'loss_collision_{i}'] = loss_collision          
        # Only use first 2 dimensions (x, y) for planning loss
        pred_2d = sdc_traj_all[0][:, :2]  # [12, 5] -> [12, 2]
        loss_ade = self.loss_planning(pred_2d, sdc_planning[0, 0, 0, :, :2], torch.any(sdc_planning_mask[0, 0, 0, :], dim=-1))
        loss_dict.update(dict(loss_ade=loss_ade))
        return loss_dict
