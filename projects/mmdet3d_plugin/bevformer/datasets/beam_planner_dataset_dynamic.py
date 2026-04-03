import os
import glob
import math
import json
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset

# Try to import scipy for proper interpolation, fallback to simple method if not available
try:
    from scipy.ndimage import zoom
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _resize_with_interpolation(arr: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Resize array using proper interpolation (bilinear) instead of np.resize() which corrupts data.
    
    Args:
        arr: Input array of shape [H, W, C]
        target_shape: Target shape (H_target, W_target, C) - C must match arr.shape[2]
    
    Returns:
        Resized array of shape target_shape
    """
    H_src, W_src, C = arr.shape
    H_tgt, W_tgt, C_tgt = target_shape
    
    if C != C_tgt:
        raise ValueError(f"Channel dimension mismatch: {C} != {C_tgt}")
    
    # If already correct size, return as-is
    if H_src == H_tgt and W_src == W_tgt:
        return arr
    
    if _HAS_SCIPY:
        # Use scipy.ndimage.zoom for proper bilinear interpolation
        # zoom factors: (H_tgt/H_src, W_tgt/W_src, 1.0) - keep channels unchanged
        scale_h = H_tgt / H_src
        scale_w = W_tgt / W_src
        resized = zoom(arr, (scale_h, scale_w, 1.0), order=1, mode='constant', cval=0.0)
        return resized.astype(arr.dtype)
    else:
        # Fallback: Use torch's F.interpolate (requires conversion to torch tensor)
        # This is slower but provides proper interpolation
        import torch.nn.functional as F
        
        # Convert to torch tensor: [H, W, C] -> [1, C, H, W] (NCHW format)
        arr_torch = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
        
        # Interpolate using bilinear
        resized_torch = F.interpolate(
            arr_torch, 
            size=(H_tgt, W_tgt), 
            mode='bilinear', 
            align_corners=False
        )
        
        # Convert back: [1, C, H, W] -> [H, W, C]
        resized = resized_torch.squeeze(0).permute(1, 2, 0).numpy()
        return resized.astype(arr.dtype)


def _is_hex_uuid(s: str) -> bool:
    try:
        int(s, 16)
        return len(s) in (16, 32)
    except Exception:
        return False


def _quaternion_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    # Convert quaternion to yaw (z-rotation) in radians
    # yaw = atan2(2(wz + xy), 1 - 2(y^2 + z^2)) with (w,x,y,z)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _rotate_points(points_xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    return points_xy @ R.T


class BeamPlannerDataset(Dataset):
    """
    Dataset that loads BEAM tokens and robustness tokens, and produces
    aligned ego waypoints as supervision.
    
    This version includes dynamic pc_range loading from BEAM file metadata
    to support waypoint clamping that matches BEV grid coverage for any resolution
    (50x50, 200x200, etc.).

    Assumptions:
    - BEAM features saved as npz under outputs/beam_features with keys like
      {'bev': [H,W,C] or [HW,C] or [C,H,W]}, plus possibly metadata.
    - Robustness maps saved under outputs/robustness_results matching stem.
    - Filenames contain the nuscenes sample_token (hex uuid-like) as stem or
      within the filename. If not found, the sample is skipped.
    - Waypoints are 12 steps at 0.5s per step (matching planning_steps=12).
    """

    def __init__(
        self,
        nusc_dataroot: str = 'data/nuscenes',
        nusc_version: str = 'v1.0-mini',
        beam_dir: str = 'outputs/beam_features',
        robust_dir: str = 'outputs/robustness_results',
        bev_h: int = 50,
        bev_w: int = 50,
        d_model: int = 256,
        planning_steps: int = 12,
        filename_to_token_map: Optional[Dict[str, str]] = None,
    ):
        super().__init__()
        self.nusc_dataroot = nusc_dataroot
        self.nusc_version = nusc_version
        self.beam_dir = beam_dir
        self.robust_dir = robust_dir
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.d_model = d_model
        self.planning_steps = planning_steps
        self.filename_to_token_map = filename_to_token_map

        try:
            from nuscenes.nuscenes import NuScenes
        except Exception as e:
            raise RuntimeError(f"NuScenes devkit is required: {e}")
        self.nusc = NuScenes(version=self.nusc_version, dataroot=self.nusc_dataroot, verbose=False)

        self.samples: List[Tuple[str, str, str, str]] = []  # (sample_token, scene_token, beam_path, robust_path)
        
        # Default pc_range for NuScenes (will be overridden if found in BEAM files)
        # Format: [x_min, y_min, z_min, x_max, y_max, z_max]
        self.pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
        
        self._index_files()
        self._load_pc_range_from_beam_files()

    def _index_files(self) -> None:
        # search recursively and accept common numeric array formats
        beam_paths = []
        for ext in ('*.npz', '*.npy', '*.pt'):
            beam_paths.extend(glob.glob(os.path.join(self.beam_dir, '**', ext), recursive=True))
        beam_paths = sorted(beam_paths)

        robust_paths = []
        for ext in ('*.npz', '*.npy', '*.json', '*.pt'):
            robust_paths.extend(glob.glob(os.path.join(self.robust_dir, '**', ext), recursive=True))
        robust_map = {os.path.splitext(os.path.basename(p))[0]: p for p in robust_paths}

        for bp in beam_paths:
            filename = os.path.basename(bp)
            stem = os.path.splitext(filename)[0]
            token = None
            
            # Use filename-to-token mapping if available
            if self.filename_to_token_map is not None:
                token = self.filename_to_token_map.get(filename, None)
                if token is None:
                    # Try without extension
                    token = self.filename_to_token_map.get(stem, None)
            
            # Fallback to original heuristics if no mapping or not found
            if token is None:
                # heuristic 1: stem is uuid-like
                if _is_hex_uuid(stem):
                    token = stem
                else:
                    # heuristic 2: find first 32-length hex in stem parts
                    for part in stem.replace('-', '_').split('_'):
                        if _is_hex_uuid(part) and len(part) == 32:
                            token = part
                            break
            
            if token is None:
                continue
                
            rp = robust_map.get(stem, None)
            if rp is None:
                # try by token
                rp = robust_map.get(token, None)
            if rp is None:
                # try with _heat suffix (common pattern for robustness files)
                rp = robust_map.get(stem + '_heat', None)
            if rp is None:
                continue
                
            # verify token exists in nusc and get scene_token
            try:
                sample = self.nusc.get('sample', token)
                scene_token = sample['scene_token']
            except Exception:
                continue
            self.samples.append((token, scene_token, bp, rp))
            
        print(f"[BeamPlannerDataset] Indexed {len(self.samples)} samples")
        if len(self.samples) == 0:
            print(f"[BeamPlannerDataset] No samples indexed. beam_dir={self.beam_dir}, robust_dir={self.robust_dir}")
    
    def _load_pc_range_from_beam_files(self) -> None:
        """Load pc_range from BEAM file metadata. Uses first file that contains it."""
        if len(self.samples) == 0:
            return
        
        # Try to load pc_range from first few BEAM files
        for i in range(min(10, len(self.samples))):
            _, _, beam_path, _ = self.samples[i]
            try:
                arr = np.load(beam_path, allow_pickle=True)
                if 'meta_json' in arr:
                    meta_str = arr['meta_json']
                    if isinstance(meta_str, np.ndarray):
                        meta_str = str(meta_str.item())
                    meta = json.loads(meta_str)
                    if 'pc_range' in meta:
                        pc_range = meta['pc_range']
                        if isinstance(pc_range, list) and len(pc_range) == 6:
                            self.pc_range = pc_range
                            print(f"[BeamPlannerDataset] Loaded pc_range from BEAM file: {self.pc_range}")
                            return
            except Exception as e:
                # Continue to next file if this one fails
                continue
        
        # Fallback: use default or infer from BEV size
        print(f"[BeamPlannerDataset] Using default pc_range: {self.pc_range}")
        print(f"[BeamPlannerDataset] Waypoint clamp range will be: x=[{self.pc_range[0]}, {self.pc_range[3]}], y=[{self.pc_range[1]}, {self.pc_range[4]}]")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_beam(self, path: str) -> np.ndarray:
        arr = np.load(path)
        # try common keys
        if 'bev' in arr:
            bev = arr['bev']
        elif 'feat' in arr:
            bev = arr['feat']
        else:
            # take first array
            key0 = list(arr.keys())[0]
            bev = arr[key0]
        bev = np.array(bev)
        
        # normalize shape to [H,W,C]
        if bev.ndim == 2:  # [HW,C]
            bev = bev.reshape(self.bev_h, self.bev_w, -1)
        elif bev.ndim == 3 and bev.shape[0] == self.d_model:  # [C,H,W] -> [H,W,C]
            bev = np.transpose(bev, (1, 2, 0))
        elif bev.ndim == 3 and bev.shape[-1] == self.d_model:  # [H,W,C]
            pass
        else:
            raise RuntimeError(f"Unexpected BEAM shape in {path}: {bev.shape}")
        if bev.shape[0] != self.bev_h or bev.shape[1] != self.bev_w:
            # Use proper interpolation instead of np.resize() which corrupts data
            bev = _resize_with_interpolation(bev, (self.bev_h, self.bev_w, bev.shape[2]))
        
        return bev.astype(np.float32)

    def _load_robust(self, path: str) -> np.ndarray:
        if path.endswith('.npz'):
            r = np.load(path)
            key0 = list(r.keys())[0]
            rob = np.array(r[key0])
        elif path.endswith('.npy'):
            rob = np.load(path)
        elif path.endswith('.json'):
            with open(path, 'r') as f:
                obj = json.load(f)
            rob = np.array(obj.get('robust', obj.get('map', obj)))
        else:
            # try generic image-like array saved as .bin
            rob = np.load(path, allow_pickle=True)
        rob = np.array(rob)
        if rob.ndim == 2:
            rob = rob[..., None]
        if rob.shape[0] != self.bev_h or rob.shape[1] != self.bev_w:
            # Use proper interpolation instead of np.resize() which corrupts data
            rob = _resize_with_interpolation(rob, (self.bev_h, self.bev_w, rob.shape[2]))
        if rob.shape[2] != 1:
            # average channels to single robustness value
            rob = np.mean(rob, axis=2, keepdims=True)
        return rob.astype(np.float32)

    def _waypoints_from_nuscenes(self, sample_token: str) -> Optional[np.ndarray]:
        # Build 12-step, 0.5s interval waypoints in ego frame at t0
        try:
            sample = self.nusc.get('sample', sample_token)
        except Exception:
            return None
        sweeps = []
        cur = sample
        for _ in range(self.planning_steps):
            next_tok = cur['next']
            if next_tok == '':
                sweeps.append(cur['token'])
                break
            cur = self.nusc.get('sample', next_tok)
            sweeps.append(cur['token'])

        # get ego pose at t0
        cur_lid = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        cur_ep = self.nusc.get('ego_pose', cur_lid['ego_pose_token'])
        x0, y0 = cur_ep['translation'][0], cur_ep['translation'][1]
        qw, qx, qy, qz = cur_ep['rotation'][3], cur_ep['rotation'][0], cur_ep['rotation'][1], cur_ep['rotation'][2]
        yaw0 = _quaternion_yaw(qw, qx, qy, qz)

        pts = []
        cur = sample
        for k in range(self.planning_steps):
            tok = cur['token'] if k == 0 else (self.nusc.get('sample', cur['next'])['token'] if cur['next'] != '' else cur['token'])
            sd = self.nusc.get('sample_data', self.nusc.get('sample', tok)['data']['LIDAR_TOP'])
            ep = self.nusc.get('ego_pose', sd['ego_pose_token'])
            dx = ep['translation'][0] - x0
            dy = ep['translation'][1] - y0
            # rotate global delta into t0 ego frame
            local = _rotate_points(np.array([[dx, dy]], dtype=np.float32), -yaw0)[0]
            pts.append(local)
            if cur['next'] == '':
                break
            cur = self.nusc.get('sample', cur['next'])

        pts = np.array(pts, dtype=np.float32)
        if pts.shape[0] < self.planning_steps:
            pad = np.zeros((self.planning_steps - pts.shape[0], 2), dtype=np.float32)
            pts = np.concatenate([pts, pad], axis=0)
        return pts  # [T,2]

    def _future_agent_boxes_from_nuscenes(self, sample_token: str, max_agents: int = 60) -> Optional[np.ndarray]:
        """
        Build future agent bounding boxes for collision loss computation.
        
        Similar to _waypoints_from_nuscenes but:
        - Load sample_annotations instead of ego_pose
        - Extract agent boxes (translation, size, rotation)
        - Transform to ego-local frame
        - Return [T+1, N_max_agents, 7] where 7 is [x, y, z, w, l, h, yaw]
        
        Note: Planning head expects indices [1:planning_steps+1], so index 0 (t0) is
        included but not used. Indices 1..T contain future timesteps.
        
        Args:
            sample_token: Current sample token
            max_agents: Maximum number of agents per timestep (default: 60)
        
        Returns:
            np.ndarray: Shape [T+1, max_agents, 7] with agent boxes in ego-local frame
                       Index 0 = t0 (unused), indices 1..T = future timesteps
                       Returns None if sample_token is invalid
        """
        try:
            sample = self.nusc.get('sample', sample_token)
        except Exception:
            return None
        
        # Get ego pose at t0 for transformation reference (same as ego waypoints)
        cur_lid = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        cur_ep = self.nusc.get('ego_pose', cur_lid['ego_pose_token'])
        x0, y0, z0 = cur_ep['translation']
        qw0, qx0, qy0, qz0 = cur_ep['rotation'][3], cur_ep['rotation'][0], cur_ep['rotation'][1], cur_ep['rotation'][2]
        yaw0 = _quaternion_yaw(qw0, qx0, qy0, qz0)
        
        # Filter valid detection classes (same as in bevformer.py)
        valid_classes = {
            'vehicle.car', 'vehicle.truck', 'vehicle.bus', 'vehicle.trailer',
            'vehicle.construction_vehicle', 'vehicle.motorcycle', 'vehicle.bicycle',
            'human.pedestrian.adult', 'human.pedestrian.child', 'human.pedestrian.police_officer',
            'human.pedestrian.construction_worker', 'movable_object.trafficcone',
            'movable_object.barrier', 'static_object.bicycle_rack'
        }
        
        # Collect agent boxes for each future timestep
        # Note: planning head expects [1:planning_steps+1], so we need T+1 timesteps
        # Index 0 = t0 (current, not used by planning head), indices 1..T = future timesteps
        all_timestep_boxes = []  # List of [N_agents, 7] arrays
        cur = sample
        
        # First, add t0 (current sample) - index 0 won't be used by planning head but kept for consistency
        for k in range(self.planning_steps + 1):
            # Get current or next sample token
            if k == 0:
                tok = cur['token']
            else:
                if cur['next'] == '':
                    # No more future samples, pad with zeros
                    all_timestep_boxes.append(np.zeros((max_agents, 7), dtype=np.float32))
                    continue
                next_sample = self.nusc.get('sample', cur['next'])
                tok = next_sample['token']
                cur = next_sample
            
            # Get all annotations for this sample
            sample_obj = self.nusc.get('sample', tok)
            annotation_tokens = sample_obj['anns']
            
            agent_boxes = []  # List of [7] arrays for this timestep
            
            for ann_token in annotation_tokens:
                try:
                    ann = self.nusc.get('sample_annotation', ann_token)
                    
                    # Filter by valid detection class
                    instance = self.nusc.get('instance', ann['instance_token'])
                    category = self.nusc.get('category', instance['category_token'])
                    category_name = category['name']
                    
                    if category_name not in valid_classes:
                        continue
                    
                    # Extract agent box in global frame
                    global_translation = np.array(ann['translation'], dtype=np.float32)  # [x, y, z]
                    global_size = np.array(ann['size'], dtype=np.float32)  # [w, l, h]
                    global_rotation = ann['rotation']  # quaternion [x, y, z, w] format in NuScenes
                    
                    # Convert quaternion to yaw (same format as ego pose: [x, y, z, w])
                    if isinstance(global_rotation, list) and len(global_rotation) == 4:
                        qw, qx, qy, qz = global_rotation[3], global_rotation[0], global_rotation[1], global_rotation[2]
                    else:
                        continue
                    
                    yaw_global = _quaternion_yaw(qw, qx, qy, qz)
                    
                    # Transform from global to ego-local frame (same as ego waypoints)
                    # 1. Translate: subtract ego position
                    dx = global_translation[0] - x0
                    dy = global_translation[1] - y0
                    dz = global_translation[2] - z0
                    
                    # 2. Rotate: rotate by -yaw0 to get ego-local coordinates
                    local_xy = _rotate_points(np.array([[dx, dy]], dtype=np.float32), -yaw0)[0]
                    local_x, local_y = local_xy[0], local_xy[1]
                    local_z = dz  # z doesn't rotate around yaw
                    
                    # 3. Transform yaw: subtract ego yaw
                    yaw_local = yaw_global - yaw0
                    # Normalize to [-pi, pi]
                    while yaw_local > math.pi:
                        yaw_local -= 2 * math.pi
                    while yaw_local < -math.pi:
                        yaw_local += 2 * math.pi
                    
                    # Box format: [x, y, z, w, l, h, yaw]
                    box = np.array([local_x, local_y, local_z, global_size[0], global_size[1], global_size[2], yaw_local], dtype=np.float32)
                    agent_boxes.append(box)
                    
                except Exception as e:
                    # Skip invalid annotations
                    continue
            
            # Convert to array and pad/truncate to max_agents
            if len(agent_boxes) > 0:
                timestep_boxes = np.array(agent_boxes, dtype=np.float32)  # [N, 7]
            else:
                timestep_boxes = np.zeros((0, 7), dtype=np.float32)
            
            # Pad or truncate to max_agents
            if timestep_boxes.shape[0] < max_agents:
                pad = np.zeros((max_agents - timestep_boxes.shape[0], 7), dtype=np.float32)
                timestep_boxes = np.concatenate([timestep_boxes, pad], axis=0)
            elif timestep_boxes.shape[0] > max_agents:
                # Keep first max_agents (could also sort by distance/importance)
                timestep_boxes = timestep_boxes[:max_agents]
            
            all_timestep_boxes.append(timestep_boxes)
            
            # Advance to next sample
            if cur['next'] == '':
                break
        
        # Convert to array: [T+1, max_agents, 7]
        # Index 0 = t0 (not used by planning head), indices 1..T = future timesteps
        if len(all_timestep_boxes) == 0:
            return np.zeros((self.planning_steps + 1, max_agents, 7), dtype=np.float32)
        
        result = np.array(all_timestep_boxes, dtype=np.float32)  # [T+1, max_agents, 7]
        
        # Pad if we didn't get enough timesteps (should be T+1 total)
        if result.shape[0] < self.planning_steps + 1:
            pad = np.zeros((self.planning_steps + 1 - result.shape[0], max_agents, 7), dtype=np.float32)
            result = np.concatenate([result, pad], axis=0)
        
        return result  # [T+1, max_agents, 7]

    def __getitem__(self, idx: int):
        token, scene_token, beam_path, robust_path = self.samples[idx]
        bev = self._load_beam(beam_path)  # [H,W,C]
        rob = self._load_robust(robust_path)  # [H,W,1]
        waypoints = self._waypoints_from_nuscenes(token)  # [T,2]
        if waypoints is None:
            waypoints = np.zeros((self.planning_steps, 2), dtype=np.float32)

        # Load future agent boxes for collision loss
        future_gt_bbox = self._future_agent_boxes_from_nuscenes(token)  # [T+1, max_agents, 7]
        if future_gt_bbox is None:
            future_gt_bbox = np.zeros((self.planning_steps + 1, 60, 7), dtype=np.float32)

        # Convert to tensors and pack
        bev_tok = torch.from_numpy(bev.reshape(self.bev_h * self.bev_w, -1))  # [HW,C]
        rob_tok = torch.from_numpy(rob.reshape(self.bev_h * self.bev_w, -1))  # [HW,1]
        waypts = torch.from_numpy(waypoints)  # [T,2]
        future_gt_bbox_tensor = torch.from_numpy(future_gt_bbox)  # [T+1, max_agents, 7]
        meta = {
            'token': token,
            'scene_token': scene_token,
            'beam_path': beam_path,
            'robust_path': robust_path,
            'pc_range': self.pc_range,  # Include pc_range in meta for dynamic waypoint clamping
        }
        return bev_tok, rob_tok, waypts, future_gt_bbox_tensor, meta

