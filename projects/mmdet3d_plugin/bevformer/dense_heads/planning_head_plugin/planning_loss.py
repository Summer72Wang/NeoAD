"""
Planning loss for planning head trajectory prediction.
This is a minimal implementation for BEAM export compatibility.
"""
import torch
import torch.nn as nn
from mmdet.models.builder import LOSSES


@LOSSES.register_module()
class PlanningLoss(nn.Module):
    """
    Planning loss for trajectory prediction.
    
    This computes L1 loss between predicted and ground truth waypoints.
    
    Args:
        loss_weight (float): Weight for this loss
        reduction (str): 'mean' or 'sum' for loss reduction
    """
    
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(PlanningLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
    
    def forward(self, pred_traj, gt_traj, mask):
        """
        Compute planning loss.
        
        Args:
            pred_traj (torch.Tensor): Predicted trajectory [T, 2] (x, y)
            gt_traj (torch.Tensor): Ground truth trajectory [T, 2] (x, y)
            mask (torch.Tensor): Validity mask [T] (bool)
            
        Returns:
            torch.Tensor: Scalar planning loss
        """
        # Compute L1 loss between predicted and ground truth
        loss = torch.abs(pred_traj - gt_traj)  # [T, 2]
        
        # Apply mask
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(loss)  # [T, 2]
            loss = loss * mask_expanded.float()
            valid_count = mask_expanded.sum()
        else:
            valid_count = loss.numel()
        
        # Reduce over trajectory and spatial dimensions
        if self.reduction == 'mean':
            if valid_count > 0:
                loss = loss.sum() / valid_count
            else:
                loss = loss.sum() * 0.0  # Return zero loss if no valid timesteps
        elif self.reduction == 'sum':
            loss = loss.sum()
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")
        
        # Apply loss weight
        loss = loss * self.loss_weight
        
        return loss

