# BEAM token
- Arrays:
  - `bev`: float32 [256, 50, 50]
    - CHW layout [C, H, W] with C=256, H=W=50; grid spans `pc_range` in ego frame.
    - Value range typically: min≈-5.0, max≈5.0, mean≈0.0
  - `ego_raw`: float32 [18]
    - [0] tx: absolute x (m, global frame)
    - [1] ty: absolute y (m, global frame)
    - [2] tz: absolute z (m, global frame)
    - [3] qw: quaternion w (global)
    - [4] qx: quaternion x (global)
    - [5] qy: quaternion y (global)
    - [6] qz: quaternion z (global)
    - [7:17] pose_signals(10): extra CAN pose fields as provided by devkit (content may vary)
    - [16] yaw_rad: absolute heading (radians)
    - [17] yaw_deg: absolute heading (degrees)
    - Export preserves values before the internal delta used for BEV alignment.
  - `ego_embed`: float32 [256]
    - From CAN-bus MLP: Linear(18→128) + ReLU + Linear(128→256) (+LayerNorm if enabled). NaNs are zeroed.
  - `ego_kinematics`: float32 [8]
    - [0] dtx (m), [1] dty (m), [2] dyaw (rad) over Δt to current frame (ego frame)
    - [3] speed_xy (m/s), [4] accel_xy (m/s²), [5] yaw_rate (rad/s)
    - [6] sin(yaw), [7] cos(yaw) at current frame
    - Δt exported as `meta_json['dt_s']` when available; absolute yaw as `ego_yaw_rad`.
  - `agents`: float32 [K, 16] (ego frame at time t)
    - K = `beam_agents_k` (default 60). All rows are present; use `agents_mask` to identify valid entries.
    - [0] cx (m), [1] cy (m), [2] cz (m)
    - [3] w (m), [4] l (m), [5] h (m)
    - [6] yaw (rad), [7] sin_yaw, [8] cos_yaw
    - [9] vx (m/s), [10] vy (m/s)
    - [11] score, [12] class_id
    - [13] track_id (reserved), [14] r1 (reserved), [15] r2 (reserved)
  - `agents_mask`: int32 [K]
    - Values: `0` = padded/invalid, `1` = valid ground truth agent, `2` = attention object (filtered annotation)
    - Used to distinguish valid agents from padding and to mark attention objects for special handling
  - `map_raster`: uint8 [50, 50, L]
    - Binary semantic raster aligned with BEV grid; values ∈ {0,1}
    - Default layers (L=7): ['drivable_area','road_segment','road_divider','lane','ped_crossing','stop_line','carpark_area']
    - Missing layers are zeros; channel order is preserved
  - `meta_json`: string (JSON)
    - Contains metadata as JSON string (see Metadata section below)

# Shapes, Frames, and Conventions
- BEV grid: H=W=50, C=256; `pc_range` = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
- Coordinate frame: ego-vehicle (x forward, y left, z up). Yaw in radians.
- Agents (positions/velocities/yaw) are in ego frame at time t.
- K is `beam_agents_k` (default 60). All K rows are present in `agents` array; use `agents_mask` to identify:
  - `0`: Padded/invalid entries (should be ignored)
  - `1`: Valid ground truth agents
  - `2`: Attention objects (filtered annotations from Cosmos/attention system)

# Map Raster
- Default channels (L=7): ["drivable_area","road_segment","road_divider","lane","ped_crossing","stop_line","carpark_area"].
- Alignment: each pixel (i,j) corresponds to the same BEV cell as `bev[:, i, j]`.
- Values: binary {0,1} as uint8. Missing layers yield all-zero channels.

# Ego State Details
- `ego_raw` (float32 [18]) comes from NuScenes CAN/pose with minimal processing:
  - [0:3] translation (x, y, z) meters, global frame.
  - [3:7] rotation quaternion (w, x, y, z), global frame.
  - [7:17] 10 pose signals from CAN (as provided by devkit).
  - [16] yaw_rad (radians), [17] yaw_deg (degrees), absolute heading.
  - Export preserves the pre-delta values used by the model internally.
- `ego_embed` (float32 [256]): output of CAN-bus MLP (18→128→256), NaNs→0.
- `ego_kinematics` (float32 [8]): [dtx, dty, dyaw, speed_xy, accel_xy, yaw_rate, sin(yaw), cos(yaw)]. `dt_s` and `ego_yaw_rad` also in metadata.

# Metadata (`meta_json`)
Stored as a numpy string array (dtype `<U703` or similar). To access it:
```python
import json
import numpy as np

data = np.load('beam_file.npz', allow_pickle=True)
meta = json.loads(str(data['meta_json'].item()))
```

The metadata JSON contains at least:
```json
{
  "scene_token": "...",
  "sample_token": "...",
  "timestamp": 1532402923456789,
  "frame_idx": 123,
  "frame": "ego_vehicle",
  "axis_convention": {"x":"forward","y":"left","z":"up"},
  "pc_range": [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
  "bev_size": [50, 50],
  "bev_layout": "CHW",
  "cell_size_m": [2.048, 2.048],
  "grid_origin_m": [-51.2, -51.2],
  "image_row_is_pos_y_down": true,
  "dt_s": 0.5,
  "ego_yaw_rad": 1.234,
  "agents_policy": "topK_by_range_then_size",
  "agents_K": 60,
  "agents_includes_GT": false,
  "map_layers": ["drivable_area","road_segment","road_divider","lane","ped_crossing","stop_line","carpark_area"],
  "map_binary": true
}
```

# Sanity Checks
- Shape and range checks run at export and log warnings.
- Verify BEV↔grid mapping and overlay agents on BEV to confirm alignment.


