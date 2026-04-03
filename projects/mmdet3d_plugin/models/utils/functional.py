
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Union


def bivariate_gaussian_activation(trajectory: torch.Tensor) -> torch.Tensor:
    """
    Apply bivariate gaussian activation to trajectory predictions.
    
    Args:
        trajectory (torch.Tensor): Trajectory tensor of shape [batch, steps, 5]
                                  where last dimension is [x, y, log_std_x, log_std_y, corr]
    
    Returns:
        torch.Tensor: Activated trajectory with same shape
    """
    # Extract components
    x, y, log_std_x, log_std_y, corr = trajectory[..., 0], trajectory[..., 1], trajectory[..., 2], trajectory[..., 3], trajectory[..., 4]
    
    # Apply activations
    x = x  # No activation for position
    y = y  # No activation for position
    std_x = torch.exp(log_std_x)  # Exp for standard deviation
    std_y = torch.exp(log_std_y)  # Exp for standard deviation
    corr = torch.tanh(corr)  # Tanh for correlation coefficient
    
    # Stack back together
    return torch.stack([x, y, std_x, std_y, corr], dim=-1)


def norm_points(points: torch.Tensor, pc_range: List[float]) -> torch.Tensor:
    """
    Normalize points to [-1, 1] range based on point cloud range.
    
    Args:
        points (torch.Tensor): Points tensor of shape [..., 2] (x, y)
        pc_range (List[float]): Point cloud range [x_min, x_max, y_min, y_max, z_min, z_max]
    
    Returns:
        torch.Tensor: Normalized points in [-1, 1] range
    """
    x_min, x_max, y_min, y_max = pc_range[0], pc_range[1], pc_range[2], pc_range[3]
    
    # Normalize x and y coordinates
    x_norm = 2.0 * (points[..., 0] - x_min) / (x_max - x_min) - 1.0
    y_norm = 2.0 * (points[..., 1] - y_min) / (y_max - y_min) - 1.0
    
    # Stack normalized coordinates
    if points.dim() > 2:
        return torch.stack([x_norm, y_norm], dim=-1)
    else:
        return torch.stack([x_norm, y_norm], dim=-1)


def pos2posemb2d(pos: torch.Tensor, num_pos_feats: int = 128, temperature: int = 10000) -> torch.Tensor:
    """
    Convert 2D positions to positional embeddings.
    
    Args:
        pos (torch.Tensor): 2D positions of shape [..., 2]
        num_pos_feats (int): Number of positional feature dimensions
        temperature (int): Temperature parameter for sinusoidal encoding
    
    Returns:
        torch.Tensor: Positional embeddings of shape [..., num_pos_feats]
    """
    scale = 2 * np.pi / temperature
    dim_t = torch.arange(num_pos_feats // 2, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * (dim_t // 2) / (num_pos_feats // 2))
    
    # Get x and y coordinates
    x = pos[..., 0] * scale
    y = pos[..., 1] * scale
    
    # Compute sinusoidal embeddings
    pos_x = x[..., None] / dim_t
    pos_y = y[..., None] / dim_t
    
    # Apply sin and cos
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    
    # Concatenate x and y embeddings
    posemb = torch.cat((pos_x, pos_y), dim=-1)
    
    return posemb


def anchor_coordinate_transform(anchors: torch.Tensor, 
                               track_bbox_results: List, 
                               with_translation_transform: bool = True) -> torch.Tensor:
    """
    Transform anchor coordinates based on track bounding box results.
    
    Args:
        anchors (torch.Tensor): Anchor coordinates of shape [num_groups, num_anchor, steps, 2]
        track_bbox_results (List): Track bounding box results
        with_translation_transform (bool): Whether to apply translation transform
    
    Returns:
        torch.Tensor: Transformed anchor coordinates
    """
    batch_size = len(track_bbox_results)
    num_groups, num_anchor, steps, _ = anchors.shape
    
    # Initialize output tensor
    transformed_anchors = torch.zeros(batch_size, num_anchor, num_groups, steps, 2, 
                                    device=anchors.device, dtype=anchors.dtype)
    
    for i in range(batch_size):
        bboxes, scores, labels, bbox_index, mask = track_bbox_results[i]
        
        for j in range(num_anchor):
            if j < len(bboxes):
                # Get bbox center and rotation
                bbox_center = bboxes[j][:2]  # x, y
                bbox_yaw = bboxes[j][6] if len(bboxes[j]) > 6 else 0.0
                
                # Get anchor coordinates for this agent
                agent_anchors = anchors[:, j, :, :]  # [num_groups, steps, 2]
                
                if with_translation_transform:
                    # Apply translation
                    transformed_anchors[i, j] = agent_anchors + bbox_center.unsqueeze(0).unsqueeze(0)
                else:
                    # Apply rotation only
                    cos_yaw = torch.cos(torch.tensor(bbox_yaw))
                    sin_yaw = torch.sin(torch.tensor(bbox_yaw))
                    
                    rotation_matrix = torch.tensor([[cos_yaw, -sin_yaw],
                                                  [sin_yaw, cos_yaw]], 
                                                 device=anchors.device, dtype=anchors.dtype)
                    
                    transformed_anchors[i, j] = torch.matmul(agent_anchors, rotation_matrix.T)
            else:
                # No bbox for this agent, keep original anchors
                transformed_anchors[i, j] = anchors[:, j, :, :]
    
    return transformed_anchors


def trajectory_coordinate_transform(trajectories: torch.Tensor, 
                                   track_bbox_results: List, 
                                   with_translation_transform: bool = True) -> torch.Tensor:
    """
    Transform trajectory coordinates based on track bounding box results.
    
    Args:
        trajectories (torch.Tensor): Trajectory coordinates of shape [batch, agents, steps, 2]
        track_bbox_results (List): Track bounding box results
        with_translation_transform (bool): Whether to apply translation transform
    
    Returns:
        torch.Tensor: Transformed trajectory coordinates
    """
    batch_size = len(track_bbox_results)
    num_agents, steps, _ = trajectories.shape[1:]
    
    # Initialize output tensor
    transformed_trajectories = torch.zeros_like(trajectories)
    
    for i in range(batch_size):
        bboxes, scores, labels, bbox_index, mask = track_bbox_results[i]
        
        for j in range(num_agents):
            if j < len(bboxes):
                # Get bbox center and rotation
                bbox_center = bboxes[j][:2]  # x, y
                bbox_yaw = bboxes[j][6] if len(bboxes[j]) > 6 else 0.0
                
                # Get trajectory coordinates for this agent
                agent_traj = trajectories[i, j, :, :]  # [steps, 2]
                
                if with_translation_transform:
                    # Apply translation
                    transformed_trajectories[i, j] = agent_traj + bbox_center.unsqueeze(0)
                else:
                    # Apply rotation only
                    cos_yaw = torch.cos(torch.tensor(bbox_yaw))
                    sin_yaw = torch.sin(torch.tensor(bbox_yaw))
                    
                    rotation_matrix = torch.tensor([[cos_yaw, -sin_yaw],
                                                  [sin_yaw, cos_yaw]], 
                                                 device=trajectories.device, dtype=trajectories.dtype)
                    
                    transformed_trajectories[i, j] = torch.matmul(agent_traj, rotation_matrix.T)
            else:
                # No bbox for this agent, keep original trajectories
                transformed_trajectories[i, j] = trajectories[i, j, :, :]
    
    return transformed_trajectories
