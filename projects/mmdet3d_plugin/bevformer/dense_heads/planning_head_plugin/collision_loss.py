"""
Collision loss for planning head that uses future agent bounding boxes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import LOSSES


@LOSSES.register_module()
class CollisionLoss(nn.Module):
    """
    Collision loss that penalizes predicted trajectory points that are too close to future agent bounding boxes.
    
    Args:
        pred_traj (torch.Tensor): Predicted trajectory [T, 3] (x, y, z)
        gt_traj (torch.Tensor): Ground truth ego trajectory [T, 3] (x, y, z)
        mask (torch.Tensor): Validity mask [T] (bool)
        future_gt_bbox (torch.Tensor): Future agent bounding boxes [T, N_agents, 7] 
                                      where 7 = [x, y, z, w, l, h, yaw] in ego-local frame
        safety_margin (float): Safety margin in meters. Points within this distance of any agent box incur loss.
        reduction (str): 'mean' or 'sum' for loss reduction
        loss_weight (float): Weight for this loss
    """
    
    def __init__(self, 
                 safety_margin=2.0,
                 reduction='mean',
                 loss_weight=1.0):
        super(CollisionLoss, self).__init__()
        self.safety_margin = safety_margin
        self.reduction = reduction
        self.loss_weight = loss_weight
    
    def forward(self, pred_traj, gt_traj, mask, future_gt_bbox=None):
        """
        Compute collision loss.
        
        Args:
            pred_traj: [T, 3] predicted trajectory (x, y, z)
            gt_traj: [T, 3] ground truth trajectory (x, y, z) - not used for collision, kept for API compatibility
            mask: [T] validity mask
            future_gt_bbox: [T, N_agents, 7] future agent boxes, or None
            
        Returns:
            torch.Tensor: Scalar collision loss
        """
        # Debug: print once per training run
        if not hasattr(self, '_collision_loss_debug_printed'):
            print(f"[DEBUG] CollisionLoss.forward called:")
            print(f"  pred_traj shape={pred_traj.shape if pred_traj is not None else None}")
            print(f"  future_gt_bbox shape={future_gt_bbox.shape if future_gt_bbox is not None else None}")
            print(f"  future_gt_bbox is None: {future_gt_bbox is None}")
            self._collision_loss_debug_printed = True
        
        if future_gt_bbox is None:
            if not hasattr(self, '_collision_loss_none_warned'):
                print("[DEBUG] CollisionLoss: future_gt_bbox is None, returning 0 loss")
                self._collision_loss_none_warned = True
            return pred_traj.new_zeros(1)[0]
        
        # future_gt_bbox shape: [T, N_agents, 7]
        T, N_agents, _ = future_gt_bbox.shape
        
        # pred_traj shape could be [T, 3], [P, 3], or [P, T, 3]
        # Handle different input shapes
        if pred_traj.dim() == 3:
            # [P, T, 3] - multiple proposals, use first proposal
            pred_traj = pred_traj[0]  # [T, 3]
        elif pred_traj.dim() == 2:
            # Could be [T, 3] or [P, 3] where P=planning_steps
            if pred_traj.shape[0] != T:
                # Pad or truncate to match T
                if pred_traj.shape[0] > T:
                    pred_traj = pred_traj[:T]
                else:
                    pad = pred_traj.new_zeros(T - pred_traj.shape[0], 3)
                    pred_traj = torch.cat([pred_traj, pad], dim=0)
            # Now pred_traj is [T, 3]
        else:
            # Unexpected shape, return zero loss
            return pred_traj.new_zeros(1)[0]
        
        # Use only x, y for 2D collision check (ignore z for now)
        pred_xy = pred_traj[:, :2]  # [T, 2]
        
        # Filter out invalid timesteps
        if mask is not None:
            valid_mask = mask.bool() if mask.dtype != torch.bool else mask
            # Ensure valid_mask is 1D [T]
            if valid_mask.dim() == 0:
                # Scalar - expand to [T]
                valid_mask = valid_mask.expand(T)
            elif valid_mask.dim() > 1:
                # Flatten to 1D
                valid_mask = valid_mask.flatten()
            # Ensure length matches T
            if valid_mask.shape[0] != T:
                if valid_mask.shape[0] > T:
                    valid_mask = valid_mask[:T]
                else:
                    pad = torch.ones(T - valid_mask.shape[0], dtype=torch.bool, device=valid_mask.device)
                    valid_mask = torch.cat([valid_mask, pad], dim=0)
            if not valid_mask.any():
                return pred_traj.new_zeros(1)[0]
        else:
            valid_mask = torch.ones(T, dtype=torch.bool, device=pred_traj.device)
        
        # Ensure valid_mask is [T] for broadcasting
        valid_mask = valid_mask.view(T, 1)  # [T, 1] for broadcasting with [T, N_agents]
        
        # Extract agent positions (x, y) from boxes: [T, N_agents, 2]
        agent_positions = future_gt_bbox[:, :, :2]  # [T, N_agents, 2]
        
        # Filter out agents with zero positions (empty/padded slots)
        # An agent is valid if its position (x,y) is non-zero
        agent_valid = (agent_positions.abs() > 1e-6).any(dim=-1)  # [T, N_agents]
        
        # Compute distances from each trajectory point to each agent center
        # pred_xy: [T, 2], agent_positions: [T, N_agents, 2]
        # We want: [T, N_agents] distances
        pred_xy_expanded = pred_xy.unsqueeze(1)  # [T, 1, 2]
        agent_pos_expanded = agent_positions  # [T, N_agents, 2]
        
        # Euclidean distance: [T, N_agents]
        distances = torch.norm(pred_xy_expanded - agent_pos_expanded, dim=-1)  # [T, N_agents]
        
        # Also consider agent box size (w, l) for more accurate collision detection
        # Use half-diagonal of box as effective radius
        agent_w = future_gt_bbox[:, :, 3]  # [T, N_agents]
        agent_l = future_gt_bbox[:, :, 4]  # [T, N_agents]
        agent_radius = torch.sqrt(agent_w**2 + agent_l**2) / 2.0  # [T, N_agents]
        
        # Collision occurs if distance < (agent_radius + safety_margin)
        collision_threshold = agent_radius + self.safety_margin
        collision_mask = distances < collision_threshold  # [T, N_agents]
        
        # Only consider valid agents and valid timesteps
        # valid_mask is [T, 1], agent_valid is [T, N_agents], collision_mask is [T, N_agents]
        collision_mask = collision_mask & agent_valid & valid_mask  # [T, N_agents]
        
        if not collision_mask.any():
            # No collisions detected - this is expected when:
            # 1. Predicted trajectory is far from all agents (distance >= agent_radius + safety_margin)
            # 2. No valid agents in the scene
            # 3. Model successfully avoids collisions
            return pred_traj.new_zeros(1)[0]
        
        # Compute penalty: distance to collision threshold (negative if inside, positive if outside)
        # We want to penalize being too close, so use: max(0, safety_margin - (distance - agent_radius))
        safe_distance = distances - agent_radius  # Distance from agent box edge
        penalty = F.relu(self.safety_margin - safe_distance)  # [T, N_agents]
        
        # Apply collision mask and compute loss
        penalty = penalty * collision_mask.float()  # [T, N_agents]
        
        # Aggregate over agents (take max or mean per timestep)
        penalty_per_timestep = penalty.max(dim=1)[0]  # [T] - max penalty across agents
        
        # Aggregate over timesteps
        if self.reduction == 'mean':
            loss = penalty_per_timestep.mean()
        elif self.reduction == 'sum':
            loss = penalty_per_timestep.sum()
        else:
            loss = penalty_per_timestep.mean()  # Default to mean
        
        return loss * self.loss_weight

