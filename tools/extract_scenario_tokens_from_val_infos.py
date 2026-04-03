#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 data/nuscenes/nuscenes_infos_temporal_val.pkl 中挖掘场景相关的 sample_token，
并分别保存为：
  scenario_tokens/
    merge.txt
    cut_in.txt
    car_follow.txt
    hard_brake.txt
    left_turn.txt
    right_turn.txt
    intersection.txt
    full_val.txt          # 所有验证集样本（无过滤）

注意：
- 场景判断的规则是启发式的，用到的一些信号（speed/accel/distance/rel_vel/yaw_rate/steering）
  需要根据你自己的 pkl 字段名在 get_signal() 里调整。
- full_val.txt 包含所有验证集样本的 token，不进行任何场景过滤。
"""

import argparse
import os
import pickle
from typing import Dict, Any, Optional, Tuple

import numpy as np


# ---------- 工具函数：从 info 中取某个 time-series 信号 ----------

def _maybe_array(x):
    if x is None:
        return None
    x = np.asarray(x)
    if x.ndim == 0:
        return None
    return x


def get_signal(info: Dict[str, Any], key_candidates) -> Optional[np.ndarray]:
    """
    尝试从 info 中取出一个 1D 或 2D 的时间序列信号。
    你可以根据自己的 pkl 结构在这里加字段名。

    key_candidates: e.g. ["speed", "ego_speed", ("signals", "speed")]
    """
    # 1) 直接在 info 顶层找
    for k in key_candidates:
        if isinstance(k, str):
            if k in info:
                arr = _maybe_array(info[k])
                if arr is not None:
                    return arr
        elif isinstance(k, tuple) and len(k) == 2:
            root, sub = k
            if root in info and isinstance(info[root], dict) and sub in info[root]:
                arr = _maybe_array(info[root][sub])
                if arr is not None:
                    return arr

    return None


def extract_temporal_signal_from_sequence(infos_dict: Dict[str, Dict], start_token: str, 
                                         signal_key: str, max_frames: int = 20) -> Optional[np.ndarray]:
    """
    通过 prev/next 链接收集时间序列信号。
    
    Args:
        infos_dict: {token: info} 字典，用于快速查找
        start_token: 起始 sample token
        signal_key: 要提取的信号字段名（如 'can_bus'）
        max_frames: 最多收集多少帧
    
    Returns:
        收集到的信号数组，shape 为 (T, ...) 或 None
    """
    if start_token not in infos_dict:
        return None
    
    signals = []
    current_token = start_token
    visited = set()
    
    # 向前收集（prev）
    for _ in range(max_frames):
        if current_token in visited or current_token not in infos_dict:
            break
        visited.add(current_token)
        info = infos_dict[current_token]
        if signal_key in info:
            sig = _maybe_array(info[signal_key])
            if sig is not None:
                signals.insert(0, sig)  # 插入到开头，保持时间顺序
        if 'prev' in info and info['prev']:
            current_token = info['prev']
        else:
            break
    
    # 重置到起始点，向后收集（next）
    current_token = start_token
    visited = set()
    for _ in range(max_frames):
        if current_token in visited or current_token not in infos_dict:
            break
        visited.add(current_token)
        info = infos_dict[current_token]
        if signal_key in info:
            sig = _maybe_array(info[signal_key])
            if sig is not None:
                if len(signals) == 0 or not np.array_equal(signals[-1], sig):
                    signals.append(sig)  # 避免重复起始帧
        if 'next' in info and info['next']:
            current_token = info['next']
        else:
            break
    
    if len(signals) == 0:
        return None
    
    return np.stack(signals)  # (T, ...)


def get_token(info: Dict[str, Any]) -> str:
    """
    从 info 里拿 sample_token，兼容可能的 key 名。
    """
    if "token" in info:
        return info["token"]
    if "sample_token" in info:
        return info["sample_token"]
    raise KeyError("info has no 'token' or 'sample_token' key")


# ---------- 场景判定规则（启发式，后面可以慢慢调） ----------

def is_hard_brake(info: Dict[str, Any], infos_dict: Optional[Dict[str, Dict]] = None) -> bool:
    """强减速：纵向加速度有比较大的负值."""
    # Try direct signal first
    accel = get_signal(info, ["accelx", "accel_long", ("signals", "accelx")])
    if accel is not None:
        return np.nanmin(accel) < -3.0
    
    # Try to compute from gt_velocity (speed change over time)
    gt_vel = get_signal(info, ["gt_velocity"])
    if gt_vel is not None and len(gt_vel) >= 2:
        # Compute speed from velocity: sqrt(vx^2 + vy^2)
        speeds = np.sqrt(gt_vel[:, 0]**2 + gt_vel[:, 1]**2)
        # Compute acceleration as speed change
        if len(speeds) >= 2:
            accel_approx = np.diff(speeds)  # Approximate acceleration
            if len(accel_approx) > 0 and np.nanmin(accel_approx) < -3.0:
                return True
    
    # Try temporal can_bus if available
    if infos_dict is not None:
        try:
            token = get_token(info)
            can_bus_seq = extract_temporal_signal_from_sequence(infos_dict, token, "can_bus", max_frames=10)
            if can_bus_seq is not None and len(can_bus_seq) >= 2:
                # can_bus[9] might be velocity, try computing acceleration
                # This is heuristic - adjust based on your can_bus structure
                if can_bus_seq.shape[1] > 9:
                    vel_seq = can_bus_seq[:, 9]  # Try index 9 (might be speed/velocity)
                    if len(vel_seq) >= 2:
                        accel_approx = np.diff(vel_seq)
                        if len(accel_approx) > 0 and np.nanmin(accel_approx) < -3.0:
                            return True
        except:
            pass
    
    return False


def is_car_follow(info: Dict[str, Any], infos_dict: Optional[Dict[str, Dict]] = None) -> bool:
    """车随（car-following）：有稳定的前车，距离适中，速度差不大."""
    # Try direct signals first
    dist = get_signal(info, ["distance", "headway", ("signals", "distance")])
    rel_v = get_signal(info, ["rel_vel", ("signals", "rel_vel")])
    if dist is not None and rel_v is not None:
        dist_ok = (dist > 5.0) & (dist < 40.0)
        rel_ok = np.abs(rel_v) < 2.0
        if np.any(dist_ok & rel_ok):
            return True
    
    # Try to infer from gt_boxes (distance to nearest vehicle ahead)
    # This is a simplified heuristic - you may need to adjust
    gt_boxes = get_signal(info, ["gt_boxes"])
    if gt_boxes is not None and len(gt_boxes) > 0:
        # gt_boxes shape might be (N, 7) or (N, 9) with [x, y, z, w, l, h, yaw, ...]
        # Check for vehicles ahead (positive x in ego frame)
        if len(gt_boxes.shape) >= 2 and gt_boxes.shape[1] >= 2:
            # Filter vehicles ahead (x > 0) and within reasonable distance
            ahead_mask = gt_boxes[:, 0] > 0  # x > 0 means ahead
            if np.any(ahead_mask):
                ahead_boxes = gt_boxes[ahead_mask]
                distances = np.sqrt(ahead_boxes[:, 0]**2 + ahead_boxes[:, 1]**2)
                # Check for vehicles in car-following range
                dist_ok = (distances > 5.0) & (distances < 40.0)
                if np.any(dist_ok):
                    return True
    
    return False


def is_turn(info: Dict[str, Any], infos_dict: Optional[Dict[str, Dict]] = None) -> Tuple[bool, Optional[str]]:
    """
    左/右转：使用 yaw_rate 或 steering 的符号和绝对量。

    返回 (is_turn, "left"/"right"/None)
    """
    # 优先 yaw_rate，没有的话用 steering 代理
    yaw_rate = get_signal(info, ["yaw_rate", ("signals", "yaw_rate")])
    if yaw_rate is None:
        yaw_rate = get_signal(info, ["steering", ("signals", "steering")])
    
    # Try to compute yaw_rate from gt_velocity direction changes
    if yaw_rate is None:
        gt_vel = get_signal(info, ["gt_velocity"])
        if gt_vel is not None and len(gt_vel) >= 2:
            # Compute heading from velocity direction
            headings = np.arctan2(gt_vel[:, 1], gt_vel[:, 0])
            # Compute yaw_rate as heading change
            yaw_rate = np.diff(headings)
            # Unwrap angles
            yaw_rate = np.unwrap(yaw_rate)
    
    # Try temporal can_bus if available
    if yaw_rate is None and infos_dict is not None:
        try:
            token = get_token(info)
            can_bus_seq = extract_temporal_signal_from_sequence(infos_dict, token, "can_bus", max_frames=10)
            if can_bus_seq is not None and len(can_bus_seq) >= 2:
                # Try can_bus indices - might need adjustment based on your structure
                # Common indices: can_bus[6] or can_bus[7] might be yaw_rate
                for idx in [6, 7, 10, 11]:
                    if can_bus_seq.shape[1] > idx:
                        yaw_candidate = can_bus_seq[:, idx]
                        if np.any(np.abs(yaw_candidate) > 0.01):  # Non-zero values
                            yaw_rate = yaw_candidate
                            break
        except:
            pass

    if yaw_rate is None:
        return False, None

    # 积分近似：整体有明显方向偏转
    mean_yaw = float(np.nanmean(yaw_rate))
    # 阈值要根据你的数据量级调整
    if abs(mean_yaw) < 0.05:
        return False, None

    if mean_yaw > 0:
        return True, "left"
    else:
        return True, "right"


def is_intersection(info: Dict[str, Any], infos_dict: Optional[Dict[str, Dict]] = None) -> bool:
    """
    路口通过：只给一个弱规则示例。
    如果你的 pkl 里有明确的 intersection 标记，可以改这里。

    示例逻辑：
      - 如果 info 有 'is_at_intersection' 之类字段，直接用；
      - 否则，可以用速度降低 + yaw_rate 变化的组合近似。
    """
    # 1) 如果有现成 flag 最好
    for k in ["is_intersection", "is_at_intersection", "intersection_flag"]:
        if k in info:
            v = info[k]
            # 支持 bool 或 0/1
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            try:
                return bool(int(v))
            except Exception:
                pass

    # 2) 启发式：在转弯 & 速度降低较大 时，认为有一部分是路口场景
    speed = get_signal(info, ["speed", "ego_speed", ("signals", "speed")])
    yaw_rate = get_signal(info, ["yaw_rate", ("signals", "yaw_rate")])

    if speed is None or yaw_rate is None:
        return False

    # 速度变化
    if len(speed) < 2:
        return False
    dv = speed[-1] - speed[0]
    mean_yaw = float(np.nanmean(np.abs(yaw_rate)))

    # 例如：速度有明显下降，且 yaw_rate 有一定变化
    return (dv < -2.0) and (mean_yaw > 0.05)


def is_merge_or_cutin(info: Dict[str, Any], infos_dict: Optional[Dict[str, Dict]] = None) -> Tuple[bool, Optional[str]]:
    """
    合流 / cut-in：这个比较难，仅用很粗的启发式。

    思路（非常粗糙）：
      - 当有 car-following（前车在前方，距离有限），
      - 且横向位移 / 横向速度在短时间内有明显变化，
      - 则可能是 Cut-in 或 Merge。
    暂时区分困难，这里给出一个示例框架：
      - 如果 lateral displacement 稍向我们这条 lane 内缩，可以叫 cut-in；
      - 如果我们的 yaw/steering 变化更明显，可以叫 merge。

    实际使用中你可以直接把它俩合并成 “合流相关场景”。
    """
    # 这里假设有 lateral_offset 或类似信号
    lat_off = get_signal(info, ["lat_offset", "lateral_offset", ("signals", "lat_offset")])
    yaw_rate = get_signal(info, ["yaw_rate", ("signals", "yaw_rate")])
    dist = get_signal(info, ["distance", "headway", ("signals", "distance")])

    if dist is None:
        return False, None

    # 首先要有前车（车随的一部分）
    has_front = np.any((dist > 5.0) & (dist < 40.0))
    if not has_front:
        return False, None

    # 没有横向信号时，直接 False，避免乱标
    if lat_off is None or yaw_rate is None:
        return False, None

    # 粗糙判断：横向偏移的差值
    dlat = lat_off[-1] - lat_off[0]
    mean_yaw = float(np.nanmean(yaw_rate))

    # 阈值你可以自己调，这里只是示例
    if abs(dlat) < 0.5 and abs(mean_yaw) < 0.05:
        return False, None

    # dlat < 0: 别人往我们 lane “切进来”的感觉，叫 cut-in
    if dlat < -0.5:
        return True, "cut_in"
    # dlat > 0: 我们往别的 lane merge 的感觉
    if dlat > 0.5:
        return True, "merge"

    return False, None


# ---------- 主程序：遍历 val pkl，收集各场景 token ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--val-info-pkl",
        default="data/nuscenes/nuscenes_infos_temporal_val.pkl",
        help="只从 val pkl 中挖 sceneario sample_token"
    )
    ap.add_argument(
        "--out-dir",
        default="outputs/scenario_tokens",
        help="输出 txt 文件目录"
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading val infos from: {args.val_info_pkl}")
    with open(args.val_info_pkl, "rb") as f:
        data = pickle.load(f)
    
    # Handle both dict format {'infos': [...], 'metadata': {...}} and list format
    if isinstance(data, dict) and 'infos' in data:
        infos = data['infos']
    elif isinstance(data, list):
        infos = data
    else:
        raise ValueError(f"Unexpected pickle format: {type(data)}, keys: {list(data.keys()) if isinstance(data, dict) else 'N/A'}")
    
    print(f"Total val infos: {len(infos)}")

    merge_tokens = []
    cutin_tokens = []
    carfollow_tokens = []
    hardbrake_tokens = []
    left_tokens = []
    right_tokens = []
    inter_tokens = []
    all_tokens = []  # Collect all tokens without filtering

    # Build token -> info dict for fast lookup when following prev/next links
    infos_dict = {}
    for info in infos:
        try:
            token = get_token(info)
            infos_dict[token] = info
        except KeyError:
            continue

    print(f"Built lookup dict with {len(infos_dict)} samples")
    print("Checking first sample for available signals...")
    if len(infos) > 0:
        sample_info = infos[0]
        print(f"  Available keys: {list(sample_info.keys())[:15]}...")
        # Test signal extraction
        test_signals = ['speed', 'accelx', 'yaw_rate', 'can_bus', 'gt_velocity']
        for sig_name in test_signals:
            sig = get_signal(sample_info, [sig_name])
            if sig is not None:
                print(f"  Found '{sig_name}': shape={sig.shape}, dtype={sig.dtype}")
            else:
                print(f"  '{sig_name}': not found")
    print()

    processed = 0
    for info in infos:
        try:
            token = get_token(info)
        except KeyError:
            # 没 token 的 sample 直接跳过
            continue

        # Add to all_tokens (no filtering)
        all_tokens.append(token)

        # Hard brake
        if is_hard_brake(info, infos_dict):
            hardbrake_tokens.append(token)

        # Car-following
        if is_car_follow(info, infos_dict):
            carfollow_tokens.append(token)

        # Turn (left/right)
        turn_flag, turn_dir = is_turn(info, infos_dict)
        if turn_flag:
            if turn_dir == "left":
                left_tokens.append(token)
            elif turn_dir == "right":
                right_tokens.append(token)

        # Intersection
        if is_intersection(info, infos_dict):
            inter_tokens.append(token)

        # Merge / Cut-in
        merge_flag, kind = is_merge_or_cutin(info, infos_dict)
        if merge_flag:
            if kind == "merge":
                merge_tokens.append(token)
            elif kind == "cut_in":
                cutin_tokens.append(token)
        
        processed += 1
        if processed % 1000 == 0:
            print(f"Processed {processed}/{len(infos)} samples...")

    def save_list(name: str, toks):
        uniq = sorted(set(toks))
        out_path = os.path.join(args.out_dir, f"{name}.txt")
        with open(out_path, "w") as f:
            for t in uniq:
                f.write(t + "\n")
        print(f"Saved {len(uniq):5d} tokens to {out_path}")

    # 分别保存
    save_list("merge",        merge_tokens)
    save_list("cut_in",       cutin_tokens)
    save_list("car_follow",   carfollow_tokens)
    save_list("hard_brake",   hardbrake_tokens)
    save_list("left_turn",    left_tokens)
    save_list("right_turn",   right_tokens)
    save_list("intersection", inter_tokens)
    save_list("full_val",    all_tokens)  # Save all validation tokens without filtering

    print("Done.")


if __name__ == "__main__":
    main()