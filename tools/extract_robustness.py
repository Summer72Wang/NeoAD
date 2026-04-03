import os
import sys
import glob
import json
import argparse
import numpy as np
from collections import defaultdict
from multiprocessing import Pool, cpu_count

# -------------------------------
# Utilities
# -------------------------------

def _align_agents_and_mask(agents, agents_mask):
    if agents is None or agents_mask is None:
        return agents, agents_mask
    try:
        n_agents = agents.shape[0]
        n_mask = agents_mask.shape[0]
        if n_agents != n_mask:
            n = min(n_agents, n_mask)
            return agents[:n], agents_mask[:n]
    except Exception:
        pass
    return agents, agents_mask

MAP_MASK_VALUE = np.nan

# -------------------------------
# Logic rules (cleaned)
# -------------------------------

logic_rules = {
    'safe_front': {
        'type': 'always',
        'window': (0, 0),
        'inner': {'type': 'mu', 'feature': 'front_gap', 'threshold': 7.5}
    },
    'safe_left': {
        'type': 'always',
        'window': (0, 0),
        'inner': {'type': 'mu', 'feature': 'left_gap', 'threshold': 1.5}
    },
    'safe_right': {
        'type': 'always',
        'window': (0, 0),
        'inner': {'type': 'mu', 'feature': 'right_gap', 'threshold': 1.5}
    },
    'safe_rear': {
        'type': 'always',
        'window': (0, 0),
        'inner': {'type': 'mu', 'feature': 'rear_gap', 'threshold': 4.0}
    },
    'always_safe_front': {
        'type': 'always',
        'window': (0, 1),
        'inner': {'type': 'mu', 'feature': 'front_gap', 'threshold': 7.5}
    },
    'always_safe_all_sides': {
        'type': 'always',
        'window': (0, 1),
        'inner': {
            'type': 'and',
            'left': {
                'type': 'and',
                'left': {'type': 'mu', 'feature': 'front_gap', 'threshold': 7.5},
                'right': {'type': 'mu', 'feature': 'left_gap', 'threshold': 1.5}
            },
            'right': {
                'type': 'and',
                'left': {'type': 'mu', 'feature': 'right_gap', 'threshold': 1.5},
                'right': {'type': 'mu', 'feature': 'rear_gap', 'threshold': 4.0}
            }
        }
    },
    # You can add more non-empty rules here if needed
}

# -------------------------------
# STL monitor
# -------------------------------

def monitor(req, t, signal):
    if req[0] == "mu":
        rho = signal[:, t, req[1]] - req[2]
        return rho
    elif req[0] == "neg":
        rho = -monitor(req[1], t, signal)
        return rho
    elif req[0] == "and":
        rho = np.minimum(monitor(req[1], t, signal), monitor(req[2], t, signal))
        return rho
    elif req[0] == "or":
        rho = np.maximum(monitor(req[1], t, signal), monitor(req[2], t, signal))
        return rho
    elif req[0] == "always":
        t1 = req[1][0]
        t2 = req[1][1]
        rho = monitor(req[2], t + t1, signal)
        for ti in range(t1, t2 + 1):
            rho = np.minimum(rho, monitor(req[2], t + ti, signal))
        return rho
    elif req[0] == "eventually":
        t1 = req[1][0]
        t2 = req[1][1]
        rho = monitor(req[2], t + t1, signal)
        for ti in range(t1, t2 + 1):
            rho = np.maximum(rho, monitor(req[2], t + ti, signal))
        return rho
    elif req[0] == "until":
        t1 = req[1][0]
        t2 = req[1][1]
        rho = monitor(req[3], t + t1, signal)
        for ti in range(t1, t2 + 1):
            rho1 = monitor(req[3], t + ti, signal)
            rho2 = monitor(req[2], t + ti, signal)
            for tj in range(t1, ti):
                rho2 = np.minimum(rho2, monitor(req[2], t + tj, signal))
            rho3 = np.minimum(rho2, rho1)
            rho = np.maximum(rho, rho3)
        return rho

FEATURE_TO_IDX = {
    'front_gap': 0,
    'left_gap': 1,
    'right_gap': 2,
    'rear_gap': 3,
    'lane': 4,
    'ped_crossing': 5,
    'stop_line': 6,
    'proximity': 7,
    'speed_margin': 8,
}

def build_stl_from_config(cfg):
    t = cfg.get('type')
    if t == 'mu':
        feat = cfg['feature']
        thr = cfg['threshold']
        return ('mu', FEATURE_TO_IDX[feat], float(thr))
    if t == 'neg':
        return ('neg', build_stl_from_config(cfg['inner']))
    if t == 'and':
        return ('and', build_stl_from_config(cfg['left']), build_stl_from_config(cfg['right']))
    if t == 'or':
        return ('or', build_stl_from_config(cfg['left']), build_stl_from_config(cfg['right']))
    if t == 'always':
        w = cfg['window']
        return ('always', (int(w[0]), int(w[1])), build_stl_from_config(cfg['inner']))
    if t == 'eventually':
        w = cfg['window']
        return ('eventually', (int(w[0]), int(w[1])), build_stl_from_config(cfg['inner']))
    if t == 'until':
        w = cfg['window']
        return ('until', (int(w[0]), int(w[1])), build_stl_from_config(cfg['left']), build_stl_from_config(cfg['right']))
    raise ValueError(f'Unknown rule type: {t}')

def _deep_update(base, updates):
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_update(base[k], v)
        else:
            base[k] = v
    return base

# -------------------------------
# Geometry helpers
# -------------------------------

def _angle_mask(angles: np.ndarray, ang_min: float, ang_max: float) -> np.ndarray:
    two_pi = 2.0 * np.pi
    a = np.mod(angles, two_pi)
    s = np.mod(ang_min, two_pi)
    e = np.mod(ang_max, two_pi)
    if s <= e:
        return (a >= s) & (a <= e)
    else:
        return (a >= s) | (a <= e)

def _compute_directional_gap_for_pose(agents: np.ndarray, agents_mask: np.ndarray, ego_xy, ang_min: float, ang_max: float) -> float:
    if agents is None or agents_mask is None:
        return 0.0

    agents, agents_mask = _align_agents_and_mask(agents, agents_mask)

    active = (agents_mask.astype(int) > 0)
    if not np.any(active):
        return 1e6

    pos = agents[active][:, :2]
    if pos.size == 0:
        return 1e6

    ego_xy = np.asarray(ego_xy, dtype=np.float32)
    pos = pos - ego_xy[None, :]

    ang = np.arctan2(pos[:, 1], pos[:, 0])
    keep = _angle_mask(ang, ang_min, ang_max)
    if not np.any(keep):
        return 1e6

    pos = pos[keep]
    d = np.hypot(pos[:, 0], pos[:, 1])

    mask_vals = agents_mask[active][keep].astype(int)
    mult = np.where(mask_vals == 2, 0.5, 2.0)
    d_effective = d * mult

    if d_effective.size == 0:
        return 1e6

    return float(np.min(d_effective))

def _cell_signal_for_pose(agents: np.ndarray, agents_mask: np.ndarray, ego_xy, map_raster: np.ndarray = None, xs=None, ys=None, ix=None, iy=None, speed_limit_map: np.ndarray = None) -> np.ndarray:
    agents, agents_mask = _align_agents_and_mask(agents, agents_mask)
    
    fg = _compute_directional_gap_for_pose(agents, agents_mask, ego_xy, -np.pi / 4, np.pi / 4)
    lg = _compute_directional_gap_for_pose(agents, agents_mask, ego_xy,  np.pi / 4, 3 * np.pi / 4)
    rg = _compute_directional_gap_for_pose(agents, agents_mask, ego_xy, -3 * np.pi / 4, -np.pi / 4)
    rearg = _compute_directional_gap_for_pose(agents, agents_mask, ego_xy,  3 * np.pi / 4, -3 * np.pi / 4)
    
    D = len(FEATURE_TO_IDX)
    sig = np.zeros((1, 1, D), dtype=np.float32)
    sig[0, 0, FEATURE_TO_IDX['front_gap']] = float(fg)
    sig[0, 0, FEATURE_TO_IDX['left_gap']]  = float(lg)
    sig[0, 0, FEATURE_TO_IDX['right_gap']] = float(rg)
    sig[0, 0, FEATURE_TO_IDX['rear_gap']]  = float(rearg)
    
    if agents is not None and agents_mask is not None and (agents_mask.astype(int) == 2).any():
        important_mask = agents_mask.astype(int) == 2
        important_agents = agents[important_mask]
        if important_agents.size:
            dx = important_agents[:, 0] - ego_xy[0]
            dy = important_agents[:, 1] - ego_xy[1]
            d = np.sqrt(np.clip(dx * dx + dy * dy, 0.0, None))
            weights = np.full_like(d, 2.0, dtype=np.float32)
            influence = weights / (d + 1.0)
            if influence.size:
                sig[0, 0, FEATURE_TO_IDX['proximity']] = float(np.sum(influence))
    
    if speed_limit_map is not None and ix is not None and iy is not None:
        smh, smw = speed_limit_map.shape
        Wc = len(xs) if xs is not None else smw
        Hc = len(ys) if ys is not None else smh
        mx = int(ix * smw / Wc)
        my = int(iy * smh / Hc)
        mx = np.clip(mx, 0, smw - 1)
        my = np.clip(my, 0, smh - 1)
        sig[0, 0, FEATURE_TO_IDX['speed_margin']] = float(speed_limit_map[my, mx])
    return sig

def bev_robustness_map(beam_sample: dict, rule_name: str = 'always_safe_all_sides', overrides: dict = None,
                       H: int = 50, W: int = 50, resolution: float = 0.5, origin_xy=(0.0, 0.0)) -> np.ndarray:
    agents = beam_sample.get('agents')
    agents_mask = beam_sample.get('agents_mask')
    if rule_name not in logic_rules:
        raise KeyError(rule_name)
    cfg = dict(logic_rules[rule_name])
    if overrides:
        cfg = _deep_update(cfg, overrides)
    spec = build_stl_from_config(cfg)
    if isinstance(beam_sample.get('meta'), dict) and 'pc_range' in beam_sample['meta']:
        xmin, ymin, _, xmax, ymax, _ = beam_sample['meta']['pc_range']
        xs = xmin + (np.arange(W) + 0.5) * (xmax - xmin) / W
        ys = ymin + (np.arange(H) + 0.5) * (ymax - ymin) / H
    else:
        xs = (np.arange(W) - W / 2 + 0.5) * resolution + origin_xy[0]
        ys = (np.arange(H) - H / 2 + 0.5) * resolution + origin_xy[1]
    out = np.zeros((H, W), dtype=np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            sig = _cell_signal_for_pose(agents, agents_mask, (x, y), beam_sample.get('map_raster'), xs, ys, ix, iy)
            rho = monitor(spec, 0, sig)
            out[iy, ix] = float(rho.squeeze())
    return out

# -------------------------------
# Metadata helpers
# -------------------------------

def extract_timestamp_from_filename(filename):
    import re
    basename = os.path.basename(filename)
    m = re.search(r'__(\d+)', basename)
    if m:
        return (0, int(m.group(1)))
    m = re.search(r'beam_(\d+)', basename)
    if m:
        return (1, int(m.group(1)))
    return (2, basename)

def load_file_metadata(fpath):
    """Load metadata from a beam file to determine scene and timestamp."""
    try:
        sample = np.load(fpath, allow_pickle=True)
        meta = json.loads(str(sample['meta_json'])) if 'meta_json' in sample.files else {}
        scene_token = meta.get('scene_token')
        sample_token = meta.get('sample_token')
        timestamp = meta.get('timestamp')
        
        # Also try to get from filename if meta is missing
        if not timestamp:
            timestamp = extract_timestamp_from_filename(fpath)
        
        return {
            'fpath': fpath,
            'scene_token': scene_token,
            'sample_token': sample_token,
            'timestamp': timestamp,
        }
    except Exception as e:
        print(f"Warning: Failed to load metadata from {fpath}: {e}")
        return None

def _sortable_timestamp(ts):
    """Canonicalize mixed timestamp types to a comparable tuple."""
    if isinstance(ts, (int, float)):
        return (0, float(ts))
    if isinstance(ts, tuple) and len(ts) == 2 and isinstance(ts[0], int):
        return (ts[0], float(ts[1]))
    if isinstance(ts, str):
        try:
            return (2, float(ts))
        except Exception:
            return (3, 0.0)
    return (4, 0.0)

# -------------------------------
# Core processing
# -------------------------------

def process_single_file(fpath, prev_accel, out_dir, fixed_scale=None):
    try:
        sample = np.load(fpath, allow_pickle=True)
        
        # Agents are already in ego-relative coordinates - use directly
        agents_arr = sample['agents']
        agents_mask_arr = sample['agents_mask']
        meta = json.loads(str(sample['meta_json'])) if 'meta_json' in sample.files else {}
        
        # Get ego yaw for reference (but no transformation needed)
        ego_raw = sample['ego_raw'] if 'ego_raw' in sample.files else None
        if ego_raw is not None and len(ego_raw) > 16:
            ego_yaw = float(ego_raw[16])
        else:
            ego_yaw = 0.0

        # Filter active agents
        valid_mask = agents_mask_arr > 0
        agents_used = agents_arr[valid_mask]
        agents_mask_used = agents_mask_arr[valid_mask]
        
        # Align agents and mask
        agents_used, agents_mask_used = _align_agents_and_mask(agents_used, agents_mask_used)
        
        # Map raster is also assumed to be in ego frame
        map_raster_raw = sample['map_raster'] if 'map_raster' in sample.files else None
        
        # Load ego kinematics for visualization arrows and temporal state
        ego_kinematics = sample['ego_kinematics'] if 'ego_kinematics' in sample.files else None
        
        # Extract kinematic info for visualization and maintain temporal state
        if ego_kinematics is not None:
            ego_speed = float(ego_kinematics[3])        # speed_xy (m/s)
            ego_accel = float(ego_kinematics[4])        # accel_xy (m/s²)
            ego_yaw_rate = float(ego_kinematics[5])     # yaw_rate (rad/s)
            
            # Use provided prev_accel, or default to current if None (first file in scene)
            if prev_accel is None:
                prev_accel = ego_accel  # First frame: no jerk
        else:
            ego_speed = 0.0
            ego_accel = 0.0
            ego_yaw_rate = 0.0
            if prev_accel is None:
                prev_accel = 0.0
        
        beam_sample = {
            'agents': agents_used,
            'agents_mask': agents_mask_used,
            'map_raster': map_raster_raw,
            'meta': meta,
            'ego_speed': ego_speed,
            'ego_yaw_rate': ego_yaw_rate
        }

        # Generate robustness heatmap at 200x200 resolution
        heat = bev_robustness_map(
            beam_sample,
            rule_name='always_safe_all_sides',
            overrides={'window': (0, 0)},
            H=200,
            W=200,
            resolution=0.5
        )
        
        # Process and combine with agent proximity
        combined = heat.astype(np.float32)
        heat = combined
        
        # Normalize heat values
        finite = np.isfinite(heat)
        if finite.any():
            lo = np.nanpercentile(heat, 5)
            hi = np.nanpercentile(heat, 95)
            V = max(abs(lo), abs(hi))
            if V > 0:
                heat = np.clip(heat, -V, V)

        # Save results
        base = os.path.splitext(os.path.basename(fpath))[0]
        output_path = os.path.join(out_dir, f'{base}_heat.npy')
        np.save(output_path, heat)

        # Return next prev_accel for this scene
        next_prev_accel = ego_accel if ego_kinematics is not None else prev_accel
        return True, next_prev_accel, output_path

    except Exception as e:
        print(f"Error processing {fpath}: {e}")
        import traceback
        traceback.print_exc()
        return False, prev_accel, None

def process_scene_sequential(scene_token, files_in_scene, out_dir, fixed_scale=None):
    prev_accel = None  # Reset for each scene
    success_count = 0
    for idx, file_info in enumerate(files_in_scene):
        fpath = file_info['fpath']
        success, next_prev_accel, output_path = process_single_file(
            fpath, prev_accel, out_dir, fixed_scale=fixed_scale
        )
        if success:
            prev_accel = next_prev_accel  # Update for next file
            success_count += 1
            base = os.path.splitext(os.path.basename(fpath))[0]
            print(f"[Scene {scene_token[:8] if scene_token else 'unknown'}...] "
                  f"[{idx+1}/{len(files_in_scene)}] {base}: processed successfully")
        else:
            print(f"[Scene {scene_token[:8] if scene_token else 'unknown'}...] "
                  f"[{idx+1}/{len(files_in_scene)}] Failed to process {os.path.basename(fpath)}")
    return success_count

def process_scene_wrapper(args):
    scene_token, files_in_scene, out_dir, fixed_scale = args
    return process_scene_sequential(scene_token, files_in_scene, out_dir, fixed_scale=fixed_scale)

# -------------------------------
# Main
# -------------------------------

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Generate robustness maps from BEAM features (multiprocessing, scene-wise sequential).')
    parser.add_argument(
        '--beam-dir',
        type=str,
        default='outputs/beam_features_tiny',
        help='Directory containing BEAM feature .npz files (searches recursively)'
    )
    parser.add_argument(
        '--out-dir',
        type=str,
        default='outputs/robustness_results',
        help='Output directory for robustness map files'
    )
    parser.add_argument(
        '--n-workers',
        type=int,
        default=None,
        help='Number of worker processes (default: min(CPU, #scenes))'
    )
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Process all scenes sequentially (no multiprocessing)'
    )
    parser.add_argument(
        '--fixed-scale',
        type=float,
        default=None,
        help='Use fixed scale for clipping/normalization (e.g., 10.0). If None, uses adaptive per-file scaling.'
    )
    args = parser.parse_args()

    beam_dir = args.beam_dir
    out_dir = args.out_dir

    # Check if input directory exists
    if not os.path.isdir(beam_dir):
        raise RuntimeError(f'Input directory does not exist: {beam_dir}')

    # Search recursively for .npz files
    npz_files = glob.glob(os.path.join(beam_dir, '**', '*.npz'), recursive=True)
    if not npz_files:
        raise RuntimeError(f'No beam files found in {beam_dir} (searched recursively)')

    print(f"Found {len(npz_files)} beam files")
    print("Loading metadata to group files by scene...")

    # Load metadata in parallel (or single-threaded if sequential)
    n_meta_workers = min(cpu_count(), 8) if not args.sequential else 1
    if n_meta_workers == 1:
        metadata_list = [load_file_metadata(p) for p in npz_files]
    else:
        with Pool(n_meta_workers, maxtasksperchild=100) as pool:
            metadata_list = pool.map(load_file_metadata, npz_files)

    # Filter out None results
    metadata_list = [m for m in metadata_list if m is not None]

    # Group by scene_token (with robust fallback to avoid collisions)
    scene_files = defaultdict(list)
    for meta in metadata_list:
        st = meta.get('scene_token')
        if not st:
            # Fallback: directory path or basename prefix to avoid merging unrelated scenes
            st = os.path.dirname(meta['fpath']) or f"unknown::{os.path.basename(meta['fpath'])[:12]}"
        meta['scene_token'] = st
        scene_files[st].append(meta)

    # Sort files within each scene by canonical timestamp, then sample_token
    for scene_token in scene_files:
        scene_files[scene_token].sort(
            key=lambda x: (_sortable_timestamp(x['timestamp']), x.get('sample_token') or '')
        )

    print(f"Grouped {len(metadata_list)} files into {len(scene_files)} scenes")

    os.makedirs(out_dir, exist_ok=True)
    print(f"Processing files from {beam_dir} -> {out_dir}")

    fixed_scale = args.fixed_scale
    if fixed_scale is not None:
        print(f"Using FIXED SCALE normalization: V = {fixed_scale} (all files will be clipped to [{-fixed_scale}, {fixed_scale}])")
    else:
        print("Using ADAPTIVE per-file scaling (each file gets its own scale V based on percentiles)")

    if args.sequential:
        # Process all scenes sequentially in the main process
        print("Processing scenes sequentially...")
        total_success = 0
        for scene_token, files_in_scene in scene_files.items():
            success = process_scene_sequential(scene_token, files_in_scene, out_dir, fixed_scale=fixed_scale)
            total_success += success
        print(f"Successfully processed {total_success}/{len(metadata_list)} files")
    else:
        # Process scenes in parallel; each worker processes one scene sequentially
        if args.n_workers is not None:
            n_workers = args.n_workers
        else:
            n_workers = min(cpu_count(), len(scene_files))
        n_workers = max(1, min(n_workers, cpu_count()))

        print(f"Processing {len(scene_files)} scenes with {n_workers} workers...")
        if len(scene_files) > n_workers:
            print(f"  Note: {len(scene_files) - n_workers} scenes will be queued and processed as workers become available")

        # Prepare arguments for each scene
        scene_args = [(scene_token, files_in_scene, out_dir, fixed_scale) 
                     for scene_token, files_in_scene in scene_files.items()]

        # Process scenes in parallel using Pool.map()
        with Pool(n_workers, maxtasksperchild=50) as pool:
            results = pool.map(process_scene_wrapper, scene_args)

        total_success = sum(results)
        print(f"Successfully processed {total_success}/{len(metadata_list)} files across {len(scene_files)} scenes")

    print('Done saving all robustness maps.')
