import torch
import torch.nn as nn
from .planning_head import PlanningHeadSingleMode
from .uniad_adapters import BEVChannelFuse, TokenProj, SaliencyBias

class SimplePlannerWrapper(nn.Module):
    """
    Glue that:
      - fuses map+robustness into BEV tokens,
      - projects agents 16->256,
      - builds saliency bias from mask,
      - calls UniAD PlanningHead to get traj/conf.
    """
    def __init__(self, planner_cfg: dict, d_model=256):
        super().__init__()
        self.planning_head = PlanningHeadSingleMode(**planner_cfg)
        self.fuse = BEVChannelFuse(d_model=d_model, map_ch=7, rob_ch=1)
        self.agent_proj = TokenProj(16, d_model)
        self.sal_bias = SaliencyBias(alpha=1.0, beta=0.4)
        self.ego_proj = nn.Identity()  # ego is already 256 in your data

    def forward(self, bev_tokens, agent_feats, agent_mask, ego_feat,
                map_feats, robustness, metas=None, gt=None):
        # shapes coming from prepare_beam_inputs():
        # bev_tokens [B,2500,256], map_feats [B,2500,7], robustness [B,2500,1]
        robustness = torch.nan_to_num(robustness, nan=0.0)
        bev_tok = self.fuse(bev_tokens, map_feats, robustness)  # [B,HW,256]

        agent_tok = self.agent_proj(agent_feats)  # [B,N,256]
        ego_tok   = self.ego_proj(ego_feat)       # [B,256]
        attn_bias = self.sal_bias(agent_mask)     # [B,N]

        out = self.planning_head(
            bev_tokens=bev_tok,                # [B,HW,256] or convert to [B,256,50,50] inside head
            agent_tokens=agent_tok,            # [B,N,256]
            agent_attn_bias=attn_bias,         # [B,N] (head should add into logits)
            ego_token=ego_tok,                 # [B,256]
            metas=metas,                       # dataset/time/grid info if used
            gt=gt                              # optional dict for loss
        )
        return out  # expect dict with 'traj': [B,Nq,T,2], 'conf':[B,Nq,1]
