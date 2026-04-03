import torch
import torch.nn as nn

class TokenProj(nn.Module):
    def __init__(self, in_dim, d_model=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model)
        )
    def forward(self, x):  # [..., in_dim]
        return self.net(x)

class BEVChannelFuse(nn.Module):
    def __init__(self, d_model=256, map_ch=7, rob_ch=1):
        super().__init__()
        self.map_proj = TokenProj(map_ch, d_model)
        self.rob_proj = TokenProj(rob_ch, d_model)
        self.gate = nn.Linear(d_model*3, d_model)
    def forward(self, bev_tok, map_tok, rob_tok):  # [B,HW,D],[B,HW,7],[B,HW,1]
        m = self.map_proj(map_tok)
        r = self.rob_proj(rob_tok)
        x = torch.cat([bev_tok, m, r], dim=-1)
        return bev_tok + torch.tanh(self.gate(x))

class SaliencyBias(nn.Module):
    def __init__(self, alpha=1.0, beta=0.4):
        super().__init__()
        self.alpha, self.beta = alpha, beta
    def forward(self, mask):  # [B,N], values {0,1,2}
        m = mask.float()
        bias = torch.where(m>0, torch.full_like(m, self.alpha),
                           torch.full_like(m, -1e9))
        bias = bias + torch.where(m==2, torch.full_like(m, self.beta), 0.0)
        return bias
