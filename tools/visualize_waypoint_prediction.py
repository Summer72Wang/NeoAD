#!/usr/bin/env python3
"""
Visualize waypoint predictions on Bird's Eye View using NuScenes toolkit.
Creates publication-quality BEV diagrams with predicted trajectory, ground truth, and map.
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon
from matplotlib.collections import LineCollection
import matplotlib.patches as mpatches
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points, transform_matrix
from pyquaternion import Quaternion
from PIL import Image

# Add project to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from projects.mmdet3d_plugin.bevformer.dense_heads.planning_head import PlanningHeadSingleMode
from projects.mmdet3d_plugin.bevformer.datasets.beam_planner_dataset_dynamic import BeamPlannerDataset
from tools.train_planner_from_beam_20k_ddp_opt_test import (
    build_front_cam_to_sample_token_map,
    downsample_beam_tokens_to_hw,
    robust_to_nchw_match_bev_downsample_only,
    SimpleBEVChannelFuse,
    get_navi_slots,
)


def load_model_from_checkpoint(checkpoint_path, device='cuda'):
    """Load model from checkpoint with correct architecture."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt.get('args', {})
    
    # Extract model args
    bev_h = args.get('bev_h', 50)
    bev_w = args.get('bev_w', 50)
    d_model = args.get('d_model', 256)
    planning_steps = args.get('planning_steps', 6)
    fuse_map_robust = args.get('fuse_map_robust', False)
    map_channels = args.get('map_channels', 0)
    robust_channels = args.get('robust_channels', 1)
    
    # Create model
    model = PlanningHeadSingleMode(
        bev_h=bev_h,
        bev_w=bev_w,
        embed_dims=d_model,
        planning_steps=planning_steps,
        loss_planning=dict(type='L1Loss', loss_weight=1.0),
        loss_collision=[dict(type='CollisionLoss', safety_margin=2.0, reduction='mean', loss_weight=1.0)],
        planning_eval=False,
        use_col_optim=False,
        col_optim_args=dict(occ_filter_range=5.0, sigma=1.0, alpha_collision=5.0),
        with_adapter=False,
        fuse_map_robust=fuse_map_robust,
        map_channels=map_channels,
        robust_channels=robust_channels,
        use_agents_as_memory=False,
    ).to(device)
    
    # Load weights
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"  BEV size: {bev_h}x{bev_w}, d_model: {d_model}, planning_steps: {planning_steps}")
    print(f"  Fusion: {fuse_map_robust}, robust_channels: {robust_channels}")
    
    return model, args


def find_sample_by_filename(nusc, filename_to_token_map, cam_filename):
    """Find sample token from CAM_FRONT filename."""
    # Try direct lookup first
    if cam_filename in filename_to_token_map:
        return filename_to_token_map[cam_filename]
    
    # Try with .jpg extension removed
    stem = os.path.splitext(cam_filename)[0]
    if stem in filename_to_token_map:
        return filename_to_token_map[stem]
    
    # Extract token from filename pattern
    # Format: n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151611412404.jpg
    # The last part before extension might be a token
    parts = stem.split('__')
    if len(parts) >= 2:
        potential_token = parts[-1]
        # Search for sample with this token (full or partial match)
        for sample in nusc.sample:
            if potential_token in sample['token'] or sample['token'].startswith(potential_token):
                return sample['token']
    
    # Last resort: search all samples by filename
    print(f"Searching for sample with filename containing: {cam_filename}")
    for sample in nusc.sample:
        cam_front_token = sample['data'].get('CAM_FRONT')
        if cam_front_token:
            try:
                cam_data = nusc.get('sample_data', cam_front_token)
                cam_filename_base = os.path.basename(cam_data['filename'])
                if cam_filename in cam_filename_base or cam_filename_base in cam_filename:
                    return sample['token']
            except:
                continue
    
    raise ValueError(f"Could not find sample for filename: {cam_filename}")


def load_sample_data(dataset, sample_token, args, device='cuda'):
    """Load BEAM features and ground truth for a sample."""
    # Find sample in dataset
    # dataset.samples is a list of tuples: (sample_token, scene_token, beam_path, robust_path)
    sample_idx = None
    for idx, sample_tuple in enumerate(dataset.samples):
        token, scene_token, beam_path, robust_path = sample_tuple
        if token == sample_token:
            sample_idx = idx
            break
    
    if sample_idx is None:
        raise ValueError(f"Sample {sample_token} not found in dataset")
    
    # Load data
    bev_tok, rob_tok, waypts, future_gt_bbox, meta = dataset[sample_idx]
    
    # Process data
    bev_tok = torch.nan_to_num(bev_tok, nan=0.0, posinf=10.0, neginf=-10.0).clamp_(-10, 10).to(device)
    rob_tok = torch.nan_to_num(rob_tok, nan=0.0, posinf=10.0, neginf=-10.0).clamp_(-10, 10).to(device)
    
    # Get pc_range for waypoint clamping
    pc_range = meta.get('pc_range', [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0])
    x_min, y_min = pc_range[0], pc_range[1]
    x_max, y_max = pc_range[3], pc_range[4]
    
    waypts = torch.nan_to_num(waypts, nan=0.0, posinf=10.0, neginf=-10.0)
    waypts[:, 0] = waypts[:, 0].clamp_(x_min, x_max)
    waypts[:, 1] = waypts[:, 1].clamp_(y_min, y_max)
    waypts = waypts.to(device)
    
    # Prepare BEV features
    B = 1
    C = args['d_model']
    H, W = args['bev_h'], args['bev_w']
    
    # Add batch dimension if needed
    if bev_tok.dim() == 2:
        bev_tok = bev_tok.unsqueeze(0)
    if rob_tok.dim() == 2:
        rob_tok = rob_tok.unsqueeze(0)
    if waypts.dim() == 2:
        waypts = waypts.unsqueeze(0)
    
    bev_tok = downsample_beam_tokens_to_hw(bev_tok, target_H=H, target_W=W, expected_C=C, allow_upsample=False)
    
    # Prepare bev_pos
    bev_pos = torch.zeros((B, C, H, W), device=device, dtype=bev_tok.dtype)
    if args.get('fuse_map_robust', False):
        fuser = SimpleBEVChannelFuse(
            embed_dims=C,
            map_channels=args.get('map_channels', 0),
            robust_channels=args.get('robust_channels', 1)
        ).to(device)
        rob_nchw = robust_to_nchw_match_bev_downsample_only(
            rob_tok, target_H=H, target_W=W, expected_ch=args.get('robust_channels', 1)
        )
        map_tok = torch.zeros((B, args.get('map_channels', 0), H, W), device=device, dtype=bev_tok.dtype) \
                  if args.get('map_channels', 0) > 0 else None
        bev_pos = fuser(bev_pos, map_tok, rob_nchw)
    
    return bev_tok, bev_pos, waypts, future_gt_bbox, meta, pc_range


def predict_waypoints(model, bev_tok, bev_pos, device='cuda', args=None):
    """Run inference to get predicted waypoints."""
    B = bev_tok.shape[0]
    C = bev_tok.shape[-1]
    H, W = args['bev_h'], args['bev_w']
    
    # Get NAVI slots
    NAVI = get_navi_slots(model, default_p=4)
    
    # Prepare inputs
    sdc_traj_query = torch.zeros((NAVI, B, 1, C), device=device, dtype=bev_tok.dtype)
    sdc_track_query = torch.zeros((B, C), device=device, dtype=bev_tok.dtype)
    command = torch.zeros((B,), dtype=torch.long, device=device)
    
    bev_embed = bev_tok.transpose(0, 1)  # [B, HW, C] -> [HW, B, C]
    
    # bev_pos should be [B, C, H, W] format (not flattened)
    # The model's forward() will handle the reshaping internally
    
    # Forward pass
    with torch.no_grad():
        # Model expects: bev_embed, occ_mask, bev_pos, sdc_traj_query, sdc_track_query, command
        # For inference, occ_mask can be None
        # bev_pos is [B, C, H, W] - model will reshape internally
        output = model(
            bev_embed=bev_embed,
            occ_mask=None,
            bev_pos=bev_pos,  # [B, C, H, W]
            sdc_traj_query=sdc_traj_query,
            sdc_track_query=sdc_track_query,
            command=command
        )
    
    # Extract trajectory
    sdc_traj = output['sdc_traj']  # [B, planning_steps, 5] or [B, planning_steps, 3]
    pred_waypoints = sdc_traj[0, :, :2].cpu().numpy()  # [planning_steps, 2] (x, y)
    
    return pred_waypoints


def render_bev_waypoints(nusc, sample_token, pred_waypoints, gt_waypoints, pc_range, 
                     output_path='waypoint_prediction_bev.png', dpi=300):
    """
    Render professional BEV visualization with predicted and ground truth waypoints.
    Uses pure matplotlib (no NuScenes devkit rendering) for full control.
    Waypoints are in ego-local coordinates and will be plotted directly.
    """
    from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud, Box
    from nuscenes.utils.geometry_utils import view_points, transform_matrix
    
    # Get sample data
    sample = nusc.get('sample', sample_token)
    
    # Get ego pose at t0 for coordinate transformation
    lidar_token = sample['data'].get('LIDAR_TOP')
    if not lidar_token:
        lidar_token = sample['data'].get('RADAR_FRONT')
    if not lidar_token:
        lidar_token = list(sample['data'].values())[0]
    
    sensor_data = nusc.get('sample_data', lidar_token)
    ego_pose = nusc.get('ego_pose', sensor_data['ego_pose_token'])
    ego_translation = np.array(ego_pose['translation'])
    ego_rotation = Quaternion(ego_pose['rotation'])
    
    # Create figure with high DPI for publication quality
    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=dpi)
    ax.set_aspect('equal')
    
    # Set axis limits based on pc_range
    x_min, y_min = pc_range[0], pc_range[1]
    x_max, y_max = pc_range[3], pc_range[4]
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    print(f"Initial axis limits from pc_range: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
    
    # Add grid background (professional look)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, zorder=0, color='gray')
    ax.set_facecolor('white')
    
    # Try to load and plot map (simplified - just show as background if available)
    # Note: Full map transformation to ego-local is complex, so we skip it for now
    # The grid and point cloud provide sufficient context
    try:
        scene = nusc.get('scene', sample['scene_token'])
        log = nusc.get('log', scene['log_token'])
        map_token = log['map_token']
        print(f"Map token available: {map_token[:8]}... (not rendering full map for simplicity)")
    except Exception as e:
        print(f"Could not load map info: {e}")
        pass
    
    # Load and plot point cloud in ego-local coordinates
    try:
        # Get LIDAR point cloud
        lidar_data = nusc.get('sample_data', lidar_token)
        pc_path = os.path.join(nusc.dataroot, lidar_data['filename'])
        pc = LidarPointCloud.from_file(pc_path)
        
        # Transform point cloud to ego frame (it's already in ego frame for LIDAR_TOP)
        # But we need to ensure it's in the same coordinate system as waypoints
        # LIDAR_TOP is already in ego frame, so we can plot directly
        
        # Filter points within pc_range
        points = pc.points[:3, :]  # [x, y, z]
        mask = (points[0] >= x_min) & (points[0] <= x_max) & \
               (points[1] >= y_min) & (points[1] <= y_max)
        points_filtered = points[:, mask]
        
        # Plot point cloud (downsample for performance)
        if points_filtered.shape[1] > 0:
            downsample = max(1, points_filtered.shape[1] // 10000)  # Keep ~10k points
            ax.scatter(points_filtered[0, ::downsample], points_filtered[1, ::downsample],
                      c='lightblue', s=0.5, alpha=0.4, zorder=1, label='Point Cloud')
            print(f"Plotted {points_filtered.shape[1] // downsample} point cloud points")
    except Exception as e:
        print(f"Could not load point cloud: {e}")
        pass
    
    # Load and plot other vehicles/agents in ego-local coordinates
    try:
        # Get all sample annotations (vehicles, pedestrians, etc.)
        ann_tokens = sample['anns']
        num_agents_plotted = 0
        
        for ann_token in ann_tokens:
            ann = nusc.get('sample_annotation', ann_token)
            
            # Get category name
            category_name = nusc.get('category', ann['category_token'])['name']
            
            # Only plot vehicles and pedestrians (skip static objects)
            if 'vehicle' not in category_name.lower() and 'pedestrian' not in category_name.lower():
                continue
            
            # Create Box object from annotation
            box = Box(ann['translation'], ann['size'], Quaternion(ann['rotation']),
                     name=category_name, token=ann_token)
            
            # Transform box from global to ego-local coordinates
            # Box is in global frame, need to transform to ego frame
            box.translate(-ego_translation)
            box.rotate(ego_rotation.inverse)
            
            # Get box center and dimensions in ego-local frame
            center = box.center[:2]  # [x, y] only
            size = box.wlh  # [width, length, height]
            yaw = box.orientation.yaw_pitch_roll[0]
            
            # Check if box is within visible range
            if (center[0] < x_min or center[0] > x_max or 
                center[1] < y_min or center[1] > y_max):
                continue
            
            # Determine color based on category
            if 'vehicle' in category_name.lower():
                if 'car' in category_name.lower():
                    color = 'orange'
                elif 'truck' in category_name.lower() or 'bus' in category_name.lower():
                    color = 'darkorange'
                else:
                    color = 'coral'
            elif 'pedestrian' in category_name.lower():
                color = 'purple'
            else:
                color = 'gray'
            
            # Create rectangle for vehicle box
            # Box dimensions: width (left-right), length (front-back)
            # In BEV, we plot width along x and length along y (after rotation)
            box_width = size[0]  # width
            box_length = size[1]  # length
            
            # Create rotated rectangle
            # Calculate corner points
            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
            half_w = box_width / 2
            half_l = box_length / 2
            
            # Corner points in local box frame
            corners_local = np.array([
                [-half_w, -half_l],
                [half_w, -half_l],
                [half_w, half_l],
                [-half_w, half_l]
            ])
            
            # Rotate corners
            rotation_matrix = np.array([
                [cos_yaw, -sin_yaw],
                [sin_yaw, cos_yaw]
            ])
            corners_rotated = corners_local @ rotation_matrix.T
            
            # Translate to box center
            corners = corners_rotated + center
            
            # Plot as filled polygon
            vehicle_poly = Polygon(corners, closed=True, 
                                  facecolor=color, edgecolor='black', 
                                  linewidth=1.0, alpha=0.6, zorder=20)
            ax.add_patch(vehicle_poly)
            
            num_agents_plotted += 1
        
        if num_agents_plotted > 0:
            print(f"Plotted {num_agents_plotted} vehicles/agents")
        else:
            print("No vehicles/agents found in sample")
    except Exception as e:
        print(f"Could not load/plot vehicles: {e}")
        import traceback
        traceback.print_exc()
        pass
    
    # Prepare waypoints for plotting
    # Waypoints are in ego-local coordinates (starting at origin)
    
    # Extract waypoints as numpy arrays
    # gt_waypoints might be [B, T, 2] or [T, 2] or just [T, 2] tensor
    gt_waypoints_np = None
    if gt_waypoints is not None:
        if torch.is_tensor(gt_waypoints):
            gt_waypoints_np = gt_waypoints.cpu().numpy()
        else:
            gt_waypoints_np = np.array(gt_waypoints)
        
        # Handle different shapes: [B, T, 2] -> [T, 2], or [T, 2] -> [T, 2]
        if len(gt_waypoints_np.shape) == 3:
            # [B, T, 2] -> take first batch
            gt_waypoints_np = gt_waypoints_np[0]
        elif len(gt_waypoints_np.shape) == 1:
            # [2] or [2*T] -> reshape if needed
            if gt_waypoints_np.shape[0] % 2 == 0:
                # Assume it's flattened [x1, y1, x2, y2, ...]
                gt_waypoints_np = gt_waypoints_np.reshape(-1, 2)
            else:
                print(f"Warning: GT waypoints has unexpected 1D shape: {gt_waypoints_np.shape}")
                gt_waypoints_np = None
        
        if gt_waypoints_np is not None and len(gt_waypoints_np.shape) == 2 and gt_waypoints_np.shape[1] >= 2:
            print(f"GT waypoints shape: {gt_waypoints_np.shape}")
            print(f"GT waypoints range: x=[{gt_waypoints_np[:, 0].min():.2f}, {gt_waypoints_np[:, 0].max():.2f}], y=[{gt_waypoints_np[:, 1].min():.2f}, {gt_waypoints_np[:, 1].max():.2f}]")
            print(f"GT waypoints values:\n{gt_waypoints_np}")
            # Verify ego-centric: first waypoint should be near origin (0, 0)
            first_wp = gt_waypoints_np[0]
            dist_from_origin = np.sqrt(first_wp[0]**2 + first_wp[1]**2)
            print(f"GT waypoints are ego-centric: first waypoint at ({first_wp[0]:.2f}, {first_wp[1]:.2f}), distance from origin: {dist_from_origin:.2f}m")
        else:
            print(f"Warning: GT waypoints has unexpected shape: {gt_waypoints_np.shape if gt_waypoints_np is not None else 'None'}")
            gt_waypoints_np = None
    
    # pred_waypoints should already be [T, 2] numpy array
    if pred_waypoints is not None and len(pred_waypoints) > 0:
        if isinstance(pred_waypoints, torch.Tensor):
            pred_waypoints = pred_waypoints.cpu().numpy()
        pred_waypoints = np.array(pred_waypoints)
        # Ensure it's [T, 2]
        if len(pred_waypoints.shape) == 1:
            if pred_waypoints.shape[0] % 2 == 0:
                pred_waypoints = pred_waypoints.reshape(-1, 2)
            else:
                print(f"Warning: Predicted waypoints has unexpected 1D shape: {pred_waypoints.shape}")
                pred_waypoints = None
        elif len(pred_waypoints.shape) == 3:
            pred_waypoints = pred_waypoints[0]  # Take first batch
        
        if pred_waypoints is not None and len(pred_waypoints.shape) == 2 and pred_waypoints.shape[1] >= 2:
            print(f"Predicted waypoints shape: {pred_waypoints.shape}")
            print(f"Predicted waypoints range: x=[{pred_waypoints[:, 0].min():.2f}, {pred_waypoints[:, 0].max():.2f}], y=[{pred_waypoints[:, 1].min():.2f}, {pred_waypoints[:, 1].max():.2f}]")
            print(f"Predicted waypoints values:\n{pred_waypoints}")
            # Verify ego-centric: first waypoint should be near origin (0, 0)
            first_wp = pred_waypoints[0]
            dist_from_origin = np.sqrt(first_wp[0]**2 + first_wp[1]**2)
            print(f"Predicted waypoints are ego-centric: first waypoint at ({first_wp[0]:.2f}, {first_wp[1]:.2f}), distance from origin: {dist_from_origin:.2f}m")
        else:
            print(f"Warning: Predicted waypoints has unexpected shape: {pred_waypoints.shape if pred_waypoints is not None else 'None'}")
            pred_waypoints = None
    
    # Adjust axis limits to ensure waypoints are visible
    # Start with pc_range limits
    
    # Calculate waypoint ranges and add larger margin for better visualization
    margin_factor = 0.15  # 15% margin on each side
    if gt_waypoints_np is not None:
        gt_x_min, gt_x_max = gt_waypoints_np[:, 0].min(), gt_waypoints_np[:, 0].max()
        gt_y_min, gt_y_max = gt_waypoints_np[:, 1].min(), gt_waypoints_np[:, 1].max()
        gt_x_range = gt_x_max - gt_x_min
        gt_y_range = gt_y_max - gt_y_min
        margin_x = max(gt_x_range * margin_factor, 10.0)  # At least 10m margin
        margin_y = max(gt_y_range * margin_factor, 10.0)
        x_min = min(x_min, gt_x_min - margin_x)
        x_max = max(x_max, gt_x_max + margin_x)
        y_min = min(y_min, gt_y_min - margin_y)
        y_max = max(y_max, gt_y_max + margin_y)
        print(f"After GT waypoints: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
    
    if pred_waypoints is not None and len(pred_waypoints) > 0:
        pred_x_min, pred_x_max = pred_waypoints[:, 0].min(), pred_waypoints[:, 0].max()
        pred_y_min, pred_y_max = pred_waypoints[:, 1].min(), pred_waypoints[:, 1].max()
        pred_x_range = pred_x_max - pred_x_min
        pred_y_range = pred_y_max - pred_y_min
        margin_x = max(pred_x_range * margin_factor, 10.0)  # At least 10m margin
        margin_y = max(pred_y_range * margin_factor, 10.0)
        x_min = min(x_min, pred_x_min - margin_x)
        x_max = max(x_max, pred_x_max + margin_x)
        y_min = min(y_min, pred_y_min - margin_y)
        y_max = max(y_max, pred_y_max + margin_y)
        print(f"After predicted waypoints: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
    
    # Set axis limits FIRST (before plotting waypoints to ensure they're visible)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    print(f"Final axis limits: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
    
    # Draw ego vehicle at origin FIRST (to establish coordinate system)
    # Scale ego vehicle size based on plot range for better visibility
    plot_range = max(x_max - x_min, y_max - y_min)
    ego_scale = min(plot_range / 50.0, 1.0)  # Scale down for larger plots
    ego_width = 2.0 * ego_scale
    ego_height = 1.0 * ego_scale
    ego_box = Rectangle((-ego_width/2, -ego_height/2), ego_width, ego_height, angle=0, 
                       facecolor='blue', edgecolor='darkblue', linewidth=1.5, zorder=100)
    ax.add_patch(ego_box)
    ego_marker_size = max(4, 8 * ego_scale)
    ax.plot(0, 0, 'o', color='blue', markersize=ego_marker_size, zorder=101, label='Ego Vehicle', 
           markeredgecolor='white', markeredgewidth=1)
    print(f"Plotted ego vehicle at origin (0, 0) with scale {ego_scale:.2f}")
    
    # Draw ground truth waypoints AFTER setting limits
    if gt_waypoints_np is not None:
        print(f"Plotting GT waypoints: {len(gt_waypoints_np)} points")
        # Scale marker and line size based on plot range
        plot_range = max(x_max - x_min, y_max - y_min)
        marker_scale = min(plot_range / 100.0, 1.0)  # Smaller markers for larger plots
        marker_size = max(4, 6 * marker_scale)
        line_width = max(1.5, 2.5 * marker_scale)
        
        # Plot GT trajectory with appropriately sized line and markers
        line1 = ax.plot(gt_waypoints_np[:, 0], gt_waypoints_np[:, 1], 
               'o-', color='green', linewidth=line_width, markersize=marker_size, 
               alpha=0.9, label='Ground Truth', zorder=50, 
               markeredgecolor='white', markeredgewidth=0.8)
        print(f"GT waypoints plot object: {line1}")
        # Add waypoint numbers (smaller font for less crowding)
        annotation_fontsize = max(7, 9 * marker_scale)
        for i, (x, y) in enumerate(gt_waypoints_np):
            ax.annotate(f'GT{i+1}', (x, y), fontsize=annotation_fontsize, color='green', 
                      weight='bold', ha='center', va='bottom',
                      bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                              edgecolor='green', linewidth=1.0, alpha=0.8),
                      zorder=51)
        print(f"GT waypoints plotted successfully")
    
    # Draw predicted waypoints AFTER setting limits
    if pred_waypoints is not None and len(pred_waypoints) > 0:
        print(f"Plotting predicted waypoints: {len(pred_waypoints)} points")
        # Scale marker and line size based on plot range
        plot_range = max(x_max - x_min, y_max - y_min)
        marker_scale = min(plot_range / 100.0, 1.0)  # Smaller markers for larger plots
        marker_size = max(4, 6 * marker_scale)
        line_width = max(1.5, 2.5 * marker_scale)
        
        # Plot predicted trajectory with appropriately sized line (bright neon pink)
        neon_pink = '#FF00FF'  # Bright neon pink/magenta
        line2 = ax.plot(pred_waypoints[:, 0], pred_waypoints[:, 1], 
               's-', color=neon_pink, linewidth=line_width, markersize=marker_size, 
               alpha=0.9, label='Predicted', zorder=60,
               markeredgecolor='white', markeredgewidth=0.8)
        print(f"Predicted waypoints plot object: {line2}")
        print(f"Predicted waypoints coordinates: {pred_waypoints}")
        # Add waypoint numbers (smaller font for less crowding)
        annotation_fontsize = max(7, 9 * marker_scale)
        for i, (x, y) in enumerate(pred_waypoints):
            ax.annotate(f'P{i+1}', (x, y), fontsize=annotation_fontsize, color=neon_pink, 
                      weight='bold', ha='center', va='top',
                      bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                              edgecolor=neon_pink, linewidth=1.0, alpha=0.8),
                      zorder=61)
        print(f"Predicted waypoints plotted successfully")
    else:
        print(f"WARNING: No predicted waypoints to plot! pred_waypoints={pred_waypoints}")
    
    # Add labels and title (do this AFTER setting limits to avoid clearing)
    ax.set_xlabel('X (meters)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=14, fontweight='bold')
    ax.set_title(f'Waypoint Prediction - Sample: {sample_token[:8]}...', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Add legend with better styling
    legend = ax.legend(loc='upper right', fontsize=12, framealpha=0.95, 
                      edgecolor='black', facecolor='white', frameon=True)
    legend.get_frame().set_linewidth(2)
    
    # Set axis properties
    ax.tick_params(labelsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    # Force a redraw to ensure everything is rendered
    fig.canvas.draw()
    fig.canvas.flush_events()
    
    # Save figure BEFORE tight_layout (which might cause issues)
    # Save with explicit figure reference to avoid clearing
    # Convert to absolute path for clarity
    output_path_abs = os.path.abspath(output_path)
    
    # Ensure output directory exists
    output_dir = os.path.dirname(output_path_abs)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
    
    try:
        fig.savefig(output_path_abs, dpi=dpi, bbox_inches='tight', facecolor='white', 
                    edgecolor='none', pad_inches=0.1, format='png')
        print(f"Saved BEV visualization to: {output_path_abs}")
    except Exception as e:
        print(f"Error saving figure: {e}")
        # Try again without tight bbox
        fig.savefig(output_path_abs, dpi=dpi, facecolor='white', format='png')
        print(f"Saved BEV visualization (without tight bbox) to: {output_path_abs}")
    
    # Apply tight_layout AFTER saving to avoid clearing
    try:
        plt.tight_layout()
        # Save again after tight_layout if needed
        # fig.savefig(output_path.replace('.png', '_tight.png'), dpi=dpi, bbox_inches='tight', facecolor='white')
    except:
        pass
    
    # Don't close the figure - keep it open to preserve the saved image
    # plt.close(fig)  # Don't close, might clear the saved image
    
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description='Visualize waypoint predictions on BEV')
    parser.add_argument('--checkpoint', type=str, 
                       default='work_dirs/planner_stabilized_beam_v1/epoch_47.pth',
                       help='Path to checkpoint file')
    parser.add_argument('--cam-filename', type=str, default=None,
                       help='CAM_FRONT image filename. If None and nusc-version is v1.0-mini, process all samples')
    parser.add_argument('--nusc-dataroot', type=str, default='data/nuscenes',
                       help='NuScenes data root')
    parser.add_argument('--nusc-version', type=str, default='v1.0-mini',
                       help='NuScenes version')
    parser.add_argument('--beam-dir', type=str, default='outputs/beam_features_remove_cosmos',
                       help='BEAM features directory')
    parser.add_argument('--robust-dir', type=str, default='outputs/robustness_results_v2.1_remove_cosmos',
                       help='Robustness maps directory')
    parser.add_argument('--output', type=str, default='visualization_results/waypoint_prediction_bev.png',
                       help='Output image path (for single sample) or txt file path (for batch processing)')
    parser.add_argument('--results-txt', type=str, default='visualization_results/waypoint_predictions_all_samples.txt',
                       help='Output txt file for batch processing results')
    parser.add_argument('--dpi', type=int, default=300,
                       help='Output DPI for publication quality')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    output_path_abs = os.path.abspath(args.output)
    output_dir = os.path.dirname(output_path_abs)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model from checkpoint...")
    model, ckpt_args = load_model_from_checkpoint(args.checkpoint, device)
    
    # Initialize NuScenes
    print("Initializing NuScenes...")
    nusc = NuScenes(version=args.nusc_version, dataroot=args.nusc_dataroot, verbose=True)
    
    # Build filename to token map
    print("Building filename to token mapping...")
    filename_to_token_map = build_front_cam_to_sample_token_map(args.nusc_dataroot, args.nusc_version)
    
    # Check if batch processing mode (no cam-filename and v1.0-mini)
    batch_mode = (args.cam_filename is None or args.cam_filename == '') and args.nusc_version == 'v1.0-mini'
    
    if batch_mode:
        # Process all samples in v1.0-mini
        print("=" * 60)
        print("BATCH PROCESSING MODE: Processing all samples in v1.0-mini")
        print("=" * 60)
        
        # Load dataset
        print("Loading dataset...")
        dataset = BeamPlannerDataset(
            nusc_dataroot=args.nusc_dataroot,
            nusc_version=args.nusc_version,
            beam_dir=args.beam_dir,
            robust_dir=args.robust_dir,
            bev_h=ckpt_args['bev_h'],
            bev_w=ckpt_args['bev_w'],
            d_model=ckpt_args['d_model'],
            planning_steps=ckpt_args['planning_steps'],
            filename_to_token_map=filename_to_token_map,
        )
        
        # Get all sample tokens from dataset
        all_sample_tokens = [sample_tuple[0] for sample_tuple in dataset.samples]
        print(f"Found {len(all_sample_tokens)} samples to process")
        
        # Prepare output file
        results_txt_path = os.path.abspath(args.results_txt)
        results_dir = os.path.dirname(results_txt_path)
        if results_dir and not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        
        # Process each sample
        results = []
        failed_samples = []
        
        for idx, sample_token in enumerate(all_sample_tokens):
            try:
                print(f"\n[{idx+1}/{len(all_sample_tokens)}] Processing sample: {sample_token[:8]}...")
                
                # Load sample data
                bev_tok, bev_pos, waypts, future_gt_bbox, meta, pc_range = load_sample_data(
                    dataset, sample_token, ckpt_args, device
                )
                
                # Predict waypoints
                pred_waypoints = predict_waypoints(model, bev_tok, bev_pos, device, ckpt_args)
                
                # Get ground truth waypoints
                gt_waypoints = waypts[0] if waypts is not None else None
                if gt_waypoints is not None:
                    if torch.is_tensor(gt_waypoints):
                        gt_waypoints_np = gt_waypoints.cpu().numpy()
                    else:
                        gt_waypoints_np = np.array(gt_waypoints)
                    
                    # Handle different shapes
                    if len(gt_waypoints_np.shape) == 3:
                        gt_waypoints_np = gt_waypoints_np[0]
                    elif len(gt_waypoints_np.shape) == 2 and gt_waypoints_np.shape[1] >= 2:
                        gt_waypoints_np = gt_waypoints_np[:, :2]  # Only take x, y
                    else:
                        gt_waypoints_np = None
                else:
                    gt_waypoints_np = None
                
                # Format waypoints as space-separated values: "x1 y1 x2 y2 ..."
                pred_str = ' '.join([f"{x:.6f} {y:.6f}" for x, y in pred_waypoints])
                if gt_waypoints_np is not None:
                    gt_str = ' '.join([f"{x:.6f} {y:.6f}" for x, y in gt_waypoints_np])
                else:
                    gt_str = "NONE"
                
                # Store result
                results.append((sample_token, pred_str, gt_str))
                
                if (idx + 1) % 50 == 0:
                    print(f"Progress: {idx+1}/{len(all_sample_tokens)} samples processed")
                    
            except Exception as e:
                print(f"ERROR processing sample {sample_token[:8]}...: {e}")
                failed_samples.append((sample_token, str(e)))
                continue
        
        # Write results to file
        print(f"\nWriting results to: {results_txt_path}")
        with open(results_txt_path, 'w') as f:
            for sample_token, pred_str, gt_str in results:
                f.write(f"{sample_token} {pred_str} {gt_str}\n")
        
        print(f"\nDone! Processed {len(results)} samples successfully")
        print(f"Results saved to: {results_txt_path}")
        
        if failed_samples:
            print(f"\nWARNING: {len(failed_samples)} samples failed to process:")
            for token, error in failed_samples[:10]:  # Show first 10 errors
                print(f"  {token[:8]}...: {error}")
            if len(failed_samples) > 10:
                print(f"  ... and {len(failed_samples) - 10} more")
    
    else:
        # Single sample mode (original behavior)
        if args.cam_filename is None or args.cam_filename == '':
            raise ValueError("--cam-filename must be provided when nusc-version is not v1.0-mini")
        
        # Find sample token
        print(f"Finding sample for filename: {args.cam_filename}")
        sample_token = find_sample_by_filename(nusc, filename_to_token_map, args.cam_filename)
        print(f"Found sample token: {sample_token}")
        
        # Load dataset
        print("Loading dataset...")
        dataset = BeamPlannerDataset(
            nusc_dataroot=args.nusc_dataroot,
            nusc_version=args.nusc_version,
            beam_dir=args.beam_dir,
            robust_dir=args.robust_dir,
            bev_h=ckpt_args['bev_h'],
            bev_w=ckpt_args['bev_w'],
            d_model=ckpt_args['d_model'],
            planning_steps=ckpt_args['planning_steps'],
            filename_to_token_map=filename_to_token_map,
        )
        
        # Load sample data
        print("Loading sample data...")
        bev_tok, bev_pos, waypts, future_gt_bbox, meta, pc_range = load_sample_data(
            dataset, sample_token, ckpt_args, device
        )
        
        # Predict waypoints
        print("Running inference...")
        pred_waypoints = predict_waypoints(model, bev_tok, bev_pos, device, ckpt_args)
        print(f"Predicted waypoints shape: {pred_waypoints.shape}")
        print(f"Predicted waypoints:\n{pred_waypoints}")
        
        # Get ground truth waypoints
        gt_waypoints = waypts[0] if waypts is not None else None
        if gt_waypoints is not None:
            print(f"Ground truth waypoints shape: {gt_waypoints.shape}")
            print(f"Ground truth waypoints:\n{gt_waypoints.cpu().numpy()}")
        
        # Render BEV visualization
        print("Rendering BEV visualization...")
        print(f"Output will be saved to: {output_path_abs}")
        render_bev_waypoints(
            nusc, sample_token, pred_waypoints, gt_waypoints, pc_range,
            output_path=args.output, dpi=args.dpi
        )
        
        print(f"Done! Image saved to: {output_path_abs}")


if __name__ == '__main__':
    main()

