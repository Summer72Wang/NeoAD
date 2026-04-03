"""
Trajectory loss for motion head trajectory prediction.
This is a minimal implementation for BEAM export compatibility.
"""
import torch
import torch.nn as nn
from mmdet.models.builder import LOSSES


@LOSSES.register_module()
class TrajectoryLoss(nn.Module):
    """
    Trajectory loss for motion prediction.
    
    This is a minimal implementation that returns zero losses when used
    for BEAM feature export (where motion prediction is not needed).
    
    Args:
        loss_weight (float): Weight for this loss
    """
    
    def __init__(self, loss_weight=1.0):
        super(TrajectoryLoss, self).__init__()
        self.loss_weight = loss_weight
    
    def forward(self, traj_prob, traj_preds, gt_fut_traj, gt_fut_traj_mask):
        """
        Compute trajectory loss.
        
        Args:
            traj_prob (torch.Tensor): Trajectory probability scores [N, n_modes]
            traj_preds (torch.Tensor): Predicted trajectories [N, n_modes, steps, 5]
            gt_fut_traj (torch.Tensor): Ground truth future trajectories [N, steps, 2]
            gt_fut_traj_mask (torch.Tensor): Ground truth trajectory mask [N, steps]
            
        Returns:
            tuple: (traj_loss, l_class, l_reg, l_minade, l_minfde, l_mr)
                - traj_loss: Total trajectory loss
                - l_class: Classification loss
                - l_reg: Regression loss  
                - l_minade: Minimum average displacement error
                - l_minfde: Minimum final displacement error
                - l_mr: Miss rate
        """
        # For BEAM export, we don't need actual loss computation
        # Return minimal losses to allow model initialization
        device = traj_prob.device if isinstance(traj_prob, torch.Tensor) else 'cpu'
        dtype = traj_prob.dtype if isinstance(traj_prob, torch.Tensor) else torch.float32
        
        traj_loss = torch.tensor(0.0, device=device, dtype=dtype) * self.loss_weight
        l_class = torch.tensor(0.0, device=device, dtype=dtype)
        l_reg = torch.tensor(0.0, device=device, dtype=dtype)
        l_minade = torch.tensor(0.0, device=device, dtype=dtype)
        l_minfde = torch.tensor(0.0, device=device, dtype=dtype)
        l_mr = torch.tensor(0.0, device=device, dtype=dtype)
        
        return traj_loss, l_class, l_reg, l_minade, l_minfde, l_mr

