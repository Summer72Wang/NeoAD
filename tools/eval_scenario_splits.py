#!/usr/bin/env python3
"""
Evaluate checkpoint performance on scenario-specific splits.
Loads scenario tokens from scenario_tokens/*.txt and evaluates each scenario separately.
"""

import os
import sys
import argparse
import math
from typing import Dict, Optional, Set, List
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from projects.mmdet3d_plugin.bevformer.dense_heads.planning_head import PlanningHeadSingleMode
from projects.mmdet3d_plugin.bevformer.datasets.beam_planner_dataset import BeamPlannerDataset

# Import all metric functions from training script
# (Copy the metric functions here or import them - for now, we'll copy them)

import numpy as np



import math
import torch


import math
import torch


import torch

def collision_rate_endpoint_centerbox(
    pred_xy: torch.Tensor,
    gt_bboxes: list,
    step_size: float = 0.5,
):
    """
    pred_xy: [N,T,2]
    gt_bboxes: list of [T+1, max_agents, 7]
    - 只看 1s/2s/3s 的终点
    - 碰撞定义：车中心落在任一 agent bbox 内（无额外 safety_margin）
    """
    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]
    counts = {h: 0 for h in horizons}

    for i in range(N):
        traj = pred_xy[i]  # [T,2]
        if i < len(gt_bboxes) and gt_bboxes[i] is not None and gt_bboxes[i].numel() > 0:
            future = gt_bboxes[i][1:T+1]  # [T,max_agents,7]
        else:
            future = torch.zeros((T, 0, 7), device=traj.device)

        for h in horizons:
            hs = min(int(round(h / step_size)), T)
            if hs <= 0:
                continue
            t = hs - 1
            if t >= future.shape[0]:
                continue

            pt = traj[t]               # [2] (x,y)
            agent_boxes = future[t]    # [Na,7]
            hit = False
            for a in range(agent_boxes.shape[0]):
                box = agent_boxes[a]
                if torch.all(box[:3].abs() < 1e-6):
                    continue
                cx, cy = box[0].item(), box[1].item()
                w, l  = box[3].item(), box[4].item()
                # 这里用 axis-aligned bbox（简化版）
                # 半长宽:
                hx, hy = l / 2.0, w / 2.0
                if (abs(pt[0].item() - cx) <= hx) and (abs(pt[1].item() - cy) <= hy):
                    hit = True
                    break
            if hit:
                counts[h] += 1

    out = {}
    vals = []
    for h in horizons:
        rate = counts[h] / N if N > 0 else 0.0
        out[f"collision_rate_{int(h)}s"] = float(rate)
        vals.append(rate)
    out["collision_rate_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


    

def temporal_collision_rates_endpoint_adaptive(
    pred_xy: torch.Tensor,
    gt_bboxes: list,
    step_size: float = 0.5,
    # 这是“3s 及以上”的基准 margin
    base_margin_3s: float = 2.0,
):
    """
    pred_xy:   [N, T, 2]
    gt_bboxes: list of [T+1, max_agents, 7]
    endpoint 版 + time-dependent safety margin:
      - 1s: 很小的 margin（几乎只有真实几何撞上才算）
      - 2s: 中等
      - 3s: base_margin_3s
    """
    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]
    counts = {h: 0 for h in horizons}

    def margin_for_h(h_sec: float) -> float:
        # 你可以根据实验调这几个数字：
        if h_sec <= 1.0:
            return 0.0   # 1s 几乎只算“真撞上”
        elif h_sec <= 2.0:
            return 0.0   # 2s 稍微宽松
        else:
            return base_margin_3s  # 3s 及以上更严格

    for i in range(N):
        traj = pred_xy[i]  # [T, 2]
        if i < len(gt_bboxes) and gt_bboxes[i] is not None and gt_bboxes[i].numel() > 0:
            future = gt_bboxes[i][1:T+1]  # [T, max_agents, 7]
        else:
            future = torch.zeros((T, 0, 7), device=traj.device)

        # 预先算每个 t 是否“几何上可以算撞上”（这里不直接用 safety_margin，而是只看几何 overlap 附近）
        collided_t_geom = []
        for t in range(T):
            if t >= future.shape[0]:
                collided_t_geom.append(False)
                continue

            pt = traj[t]  # [2]
            agent_boxes = future[t]  # [Na, 7]
            hit = False
            for a in range(agent_boxes.shape[0]):
                box = agent_boxes[a]
                if torch.all(box[:3].abs() < 1e-6):
                    continue
                cx, cy = box[0].item(), box[1].item()
                w, l = box[3].item(), box[4].item()
                agent_r = math.sqrt(w*w + l*l) / 2.0
                dist = torch.norm(pt - torch.tensor([cx, cy], device=traj.device)).item()
                # 真正“接触”时 safe_d ~ 0
                safe_d = dist - agent_r
                # 给一点数值裕度（比如 0.05m），避免奇异
                if safe_d < 0.05:
                    hit = True
                    break
            collided_t_geom.append(hit)

        # 针对每个 horizon，只看 endpoint 的几何关系，再用 horizon-specific margin 判定
        for h in horizons:
            hs = min(int(round(h / step_size)), T)   # eg: 1s -> index 1
            if hs <= 0:
                continue
            idx = hs - 1
            if not collided_t_geom[idx]:
                # 连几何接触都没有，肯定不算 collision
                continue

            # 如果几何上接触了，再看 horizon 的 margin（可以更宽松）
            # 如果你只用几何接触，这一步可以省略，直接 counts[h] += 1
            margin_h = margin_for_h(h)
            # 这里可以额外计算 safe_d，如果你前面缓存了 dist 和 agent_r；
            # 简化起见，我们直接把几何接触视为 hit：
            counts[h] += 1

    out = {}
    vals = []
    for h in horizons:
        rate = counts[h] / N if N > 0 else 0.0
        out[f'collision_rate_{int(h)}s'] = float(rate)
        vals.append(rate)
    out['collision_rate_avg_1s_2s_3s'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out




def temporal_collision_rates_endpoint(pred_xy, gt_bboxes, step_size: float = 0.5, safety_margin: float = 0.0):
    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]
    counts = {h: 0 for h in horizons}

    for i in range(N):
        traj = pred_xy[i]  # [T, 2]
        if i < len(gt_bboxes) and gt_bboxes[i] is not None and gt_bboxes[i].numel() > 0:
            future = gt_bboxes[i][1:T+1]  # [T, max_agents, 7]
        else:
            future = torch.zeros((T, 0, 7), device=traj.device)

        # 预先算好每个 t 是否碰撞
        collided_t = []
        for t in range(T):
            if t >= future.shape[0]:
                collided_t.append(False)
                continue

            pt = traj[t]                           # [2]
            agent_boxes = future[t]                # [Na,7]
            hit = False
            for a in range(agent_boxes.shape[0]):
                box = agent_boxes[a]
                if torch.all(box[:3].abs() < 1e-6):
                    continue
                cx, cy = box[0].item(), box[1].item()
                w, l = box[3].item(), box[4].item()
                agent_r = math.sqrt(w*w + l*l) / 2.0
                dist = torch.norm(pt - torch.tensor([cx, cy], device=traj.device)).item()
                safe_d = dist - agent_r
                penalty = max(0.0, safety_margin - safe_d)
                if penalty > 0:
                    hit = True
                    break
            collided_t.append(hit)

        # 对每个 horizon，只看“该秒对应的终点 step”是否撞
        for h in horizons:
            hs = min(int(round(h / step_size)), T)  # eg: 1s -> 2
            if hs <= 0:
                continue
            idx = hs - 1                            # eg: use t=1 as 1s endpoint
            if collided_t[idx]:
                counts[h] += 1

    out, vals = {}, []
    for h in horizons:
        rate = counts[h] / N if N > 0 else 0.0
        out[f'collision_rate_{int(h)}s'] = float(rate)
        vals.append(rate)
    out['collision_rate_avg_1s_2s_3s'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out

def temporal_collision_rates_per_step(
    pred_xy: torch.Tensor,
    gt_bboxes: list,
    step_size: float = 0.5,
    safety_margin: float = 0.0,
):
    """
    per-step 版本的 collision rate：
    - 分子：在 1s / 2s / 3s 时间窗内，累计所有 (轨迹, time) 上的 'hit' 步数
    - 分母：对应时间窗内的总 (轨迹, time) 数量 = N * hs
    """
    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]

    total_hits = {h: 0.0 for h in horizons}
    total_steps = {h: 0.0 for h in horizons}

    for i in range(N):
        traj = pred_xy[i]              # [T,2]
        if i < len(gt_bboxes) and gt_bboxes[i] is not None and gt_bboxes[i].numel() > 0:
            future = gt_bboxes[i][1:T+1]  # [T, max_agents, 7]
        else:
            future = torch.zeros((T, 0, 7), device=traj.device)

        # compute collided_t per step
        collided_t = []
        for t in range(T):
            if t >= future.shape[0]:
                collided_t.append(False)
                continue
            pt = traj[t]              # [2]
            agent_boxes = future[t]   # [Na,7]
            hit = False
            for a in range(agent_boxes.shape[0]):
                box = agent_boxes[a]
                if torch.all(box[:3].abs() < 1e-6):
                    continue
                cx, cy = box[0].item(), box[1].item()
                w, l = box[3].item(), box[4].item()
                agent_r = math.sqrt(w*w + l*l) / 2.0
                dist = torch.norm(pt - torch.tensor([cx, cy], device=traj.device)).item()
                safe_d = dist - agent_r
                penalty = max(0.0, safety_margin - safe_d)
                if penalty > 0:
                    hit = True
                    break
            collided_t.append(hit)

        # per-step aggregation over different horizons
        for h in horizons:
            hs = min(int(round(h / step_size)), T)
            window_hits = sum(1 for flag in collided_t[:hs] if flag)
            total_hits[h] += window_hits
            total_steps[h] += hs

    out = {}
    vals = []
    for h in horizons:
        if total_steps[h] > 0:
            rate = total_hits[h] / total_steps[h]
        else:
            rate = 0.0
        out[f'collision_rate_{int(h)}s'] = float(rate)
        vals.append(rate)
    out['collision_rate_avg_1s_2s_3s'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def temporal_ade(pred_xy: torch.Tensor, gt_xy: torch.Tensor, masks: torch.Tensor, step_size: float = 0.5):
    """
    pred_xy, gt_xy: [N, T, 2]，masks: [N, T] (bool)
    返回 dict: ade_1s / ade_2s / ade_3s / ade_avg_1s_2s_3s
    """
    horizons = [1.0, 2.0, 3.0]
    l2 = torch.norm(pred_xy - gt_xy, dim=-1)  # [N, T]
    out = {}
    vals = []
    for h in horizons:
        hs = min(int(round(h / step_size)), pred_xy.shape[1])
        if hs <= 0:
            out[f'ade_{int(h)}s'] = 0.0
            vals.append(0.0)
            continue
        m = masks[:, :hs].float()
        denom = m.sum().clamp(min=1)
        ade_h = (l2[:, :hs] * m).sum() / denom
        ade_h = float(ade_h.item())
        out[f'ade_{int(h)}s'] = ade_h
        vals.append(ade_h)
    out['ade_avg_1s_2s_3s'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def temporal_l1(pred_xy: torch.Tensor,
                gt_xy: torch.Tensor,
                masks: torch.Tensor,
                step_size: float = 0.5) -> dict:
    """
    L1 距离随时间地平线的指标：
    返回键名：l1_1s, l1_2s, l1_3s, l1_avg_1s_2s_3s
    pred_xy, gt_xy: [N, T, 2]; masks: [N, T] (bool)
    """
    horizons = [1.0, 2.0, 3.0]
    # L1: |dx|+|dy|
    l1 = (pred_xy - gt_xy).abs().sum(dim=-1)  # [N, T]
    out = {}
    vals = []
    T = pred_xy.shape[1]
    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            out[f"l1_{int(h)}s"] = 0.0
            vals.append(0.0)
            continue
        m = masks[:, :hs].float()
        denom = m.sum().clamp(min=1)
        l1_h = (l1[:, :hs] * m).sum() / denom
        l1_h = float(l1_h.item())
        out[f"l1_{int(h)}s"] = l1_h
        vals.append(l1_h)
    out["l1_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0
    return out

    

def temporal_collision_rates(pred_xy: torch.Tensor, gt_bboxes: list, step_size: float = 0.5, safety_margin: float = 0.0):
    """
    pred_xy: [N, T, 2]; gt_bboxes: list of Tensors，每个是 [T+1, max_agents, 7] (0时刻未用, 用 1..T)
    返回 dict: collision_rate_1s / 2s / 3s / collision_rate_avg_1s_2s_3s
    """
    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]
    counts = {h: 0 for h in horizons}
    for i in range(N):
        traj = pred_xy[i]  # [T, 2]
        if i < len(gt_bboxes) and gt_bboxes[i] is not None and gt_bboxes[i].numel() > 0:
            future = gt_bboxes[i][1:T+1]  # [T, max_agents, 7]
        else:
            future = torch.zeros((T, 0, 7), device=traj.device)

        # 预先计算每个时刻是否发生过碰撞（≥1个 agent 达到惩罚 > 0）
        collided_t = []
        for t in range(T):
            if t >= future.shape[0]:
                collided_t.append(False); continue
            pt = traj[t]  # [2]
            agent_boxes = future[t]  # [Na, 7]
            hit = False
            max_penalty = 0.0
            for a in range(agent_boxes.shape[0]):
                box = agent_boxes[a]
                # 跳过 padding
                if torch.all(box[:3].abs() < 1e-6):
                    continue
                cx, cy = box[0].item(), box[1].item()
                w, l = box[3].item(), box[4].item()
                # 用半对角线近似 agent 半径
                agent_r = math.sqrt(w*w + l*l) / 2.0
                dist = torch.norm(pt - torch.tensor([cx, cy], device=traj.device)).item()
                safe_d = dist - agent_r
                penalty = max(0.0, safety_margin - safe_d)
                max_penalty = max(max_penalty, penalty)
                if max_penalty > 0:
                    hit = True
                    break
            collided_t.append(hit)

        # 统计各时间地平线内是否发生过碰撞
        for h in horizons:
            hs = min(int(round(h / step_size)), T)
            counts[h] += 1 if any(collided_t[:hs]) else 0

    out = {}
    vals = []
    for h in horizons:
        rate = counts[h] / N if N > 0 else 0.0
        out[f'collision_rate_{int(h)}s'] = float(rate)
        vals.append(rate)
    out['collision_rate_avg_1s_2s_3s'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out
    

def to_loss_units_cells(xy_m: torch.Tensor,
                        bev_h: int, bev_w: int,
                        bev_x_range: float, bev_y_range: float) -> torch.Tensor:
    """
    xy_m: [N,T,2] in meters -> return [N,T,2] in cells (loss units)
    """
    sx = bev_x_range / float(bev_w)  # meters per cell (x)
    sy = bev_y_range / float(bev_h)  # meters per cell (y)
    inv = torch.tensor([1.0/sx, 1.0/sy], device=xy_m.device, dtype=xy_m.dtype).view(1,1,2)
    return xy_m * inv

def to_meter_units(xy_cells: torch.Tensor,
                   bev_h: int, bev_w: int,
                   bev_x_range: float, bev_y_range: float) -> torch.Tensor:
    """
    xy_cells: [N,T,2] in cells (loss units) -> return [N,T,2] in meters
    """
    sx = bev_x_range / float(bev_w)  # meters per cell (x)
    sy = bev_y_range / float(bev_h)  # meters per cell (y)
    scale = torch.tensor([sx, sy], device=xy_cells.device, dtype=xy_cells.dtype).view(1, 1, 2)
    return xy_cells * scale


def compute_delta_l1_metrics(P, G, M, step_size=0.5):
    """
    Fully replicates PlanningHeadSingleMode.loss() L1 logic.
    Inputs:
        P: [N,T,2]  predicted absolute xy (meters)
        G: [N,T,2]  GT absolute xy (meters)
        M: [N,T]    mask (bool)
    Returns:
        dict with delta-L1 @1s @2s @3s 和 avg
    """
    # ----- 1) absolute -> delta -----
    P_delta = torch.zeros_like(P)
    G_delta = torch.zeros_like(G)
    P_delta[:, 1:, :] = P[:, 1:, :] - P[:, :-1, :]
    G_delta[:, 1:, :] = G[:, 1:, :] - G[:, :-1, :]

    # ----- 2) delta L1 -----
    # [N,T,2]
    l1 = torch.abs(P_delta - G_delta)

    # mask expand
    mask2 = M.unsqueeze(-1).float()  # [N,T,1]
    l1 = l1 * mask2

    # ----- 3) global mean L1 (this matches loss_ade) -----
    valid = mask2.sum().clamp_min(1.0)
    l1_full = l1.sum() / valid

    # ----- 4) horizons -----
    # Timestep index = t
    # time = t * step_size
    # get steps closest to 1s, 2s, 3s
    def idx_for(sec):
        return min(int(round(sec / step_size)), P.shape[1] - 1)

    i1 = idx_for(1.0)
    i2 = idx_for(2.0)
    i3 = idx_for(3.0)

    # per horizon L1 delta (|dx|+|dy|)
    # Note: must use masked mean at each horizon
    def horizon_l1(idx):
        l = l1[:, idx, :].sum(dim=-1)      # [N]
        m = M[:, idx].float()             # [N]
        if m.sum() < 1:
            return torch.tensor(0.0)
        return (l * m).sum() / m.sum()

    return dict(
        l1_full=float(l1_full),
        l1_1s=float(horizon_l1(i1)),
        l1_2s=float(horizon_l1(i2)),
        l1_3s=float(horizon_l1(i3)),
        l1_avg_1s_2s_3s=float((horizon_l1(i1) + horizon_l1(i2) + horizon_l1(i3)) / 3.0),
    )

def temporal_mse_in_cells(pred_cells: torch.Tensor,
                          gt_cells: torch.Tensor,
                          masks: torch.Tensor,
                          step_size: float = 0.5,
                          loss_weight: float = 10.0) -> dict:
    """
    在“loss 单位”（cells）上模拟 MSELoss：
    - pred_cells, gt_cells: [N, T, 2]，已经是 cell 坐标
    - masks: [N, T] (bool)
    返回：
      - mse_full: 全 T、全 batch 的 MSE（接近 loss_ade / loss_weight）
      - mse_full_weighted: 乘上 loss_weight 后的数值（接近 breakdown 里的 loss_ade）
      - mse_1s, mse_2s, mse_3s, mse_avg_1s_2s_3s：按时间窗的 MSE（同样是 loss 单位）
    """
    assert pred_cells.shape == gt_cells.shape
    N, T, C = pred_cells.shape
    assert C == 2, "expect last dim=2 for (x,y)"

    # 先准备好 mask
    m_all = masks.float().unsqueeze(-1)  # [N,T,1]

    # ---- 全时长 MSE（最接近 loss_ade 定义）----
    diff = (pred_cells - gt_cells)  # [N,T,2]
    sq   = diff.pow(2) * m_all      # [N,T,2]，mask 掉无效位置

    denom_full = (m_all.sum() * C).clamp(min=1.0)  # 有效元素个数 N_valid * 2
    mse_full = (sq.sum() / denom_full).item()      # 这大致对应 MSELoss 的 mean
    mse_full_weighted = mse_full * loss_weight     # 和 loss_planning 的 loss_weight 对齐

    out = {
        "mse_full": float(mse_full),
        "mse_full_weighted": float(mse_full_weighted),
    }

    # ---- 按 1s / 2s / 3s 时间窗做 MSE ----
    horizons = [1.0, 2.0, 3.0]
    vals = []
    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            out[f"mse_{int(h)}s"] = 0.0
            vals.append(0.0)
            continue

        mh = masks[:, :hs].float().unsqueeze(-1)  # [N,hs,1]
        diff_h = (pred_cells[:, :hs] - gt_cells[:, :hs])  # [N,hs,2]
        sq_h   = diff_h.pow(2) * mh                       # [N,hs,2]

        denom_h = (mh.sum() * C).clamp(min=1.0)
        mse_h = (sq_h.sum() / denom_h).item()
        out[f"mse_{int(h)}s"] = float(mse_h)
        vals.append(mse_h)

    out["mse_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def loss_style_l1_delta_metrics(
    pred_xy: torch.Tensor,  # [N,T,2] 绝对坐标（米）
    gt_xy: torch.Tensor,    # [N,T,2] 绝对坐标（米）
    masks: torch.Tensor,    # [N,T]   bool
    step_size: float = 0.5,
):
    """
    严格模拟 PlanningHeadSingleMode.loss 里 loss_ade 的定义，
    只不过额外给出 1s / 2s / 3s 的 time horizon 版本。
    返回的 'l1d_full' 应该和 loss_ade 非常接近（只是 batch 加权方式略有不同）。
    """
    device = pred_xy.device
    masks = masks.to(device)

    N, T, _ = pred_xy.shape
    horizons = [1.0, 2.0, 3.0]

    # 1) 先把绝对坐标 → 增量（Δ）
    pred_delta = torch.zeros_like(pred_xy)
    gt_delta   = torch.zeros_like(gt_xy)
    if T > 1:
        pred_delta[:, 1:, :] = pred_xy[:, 1:, :] - pred_xy[:, :-1, :]
        gt_delta[:, 1:, :]   = gt_xy[:, 1:, :]   - gt_xy[:, :-1, :]
    # 第 0 步保持为 0

    # 2) 构造 mask_2d，和 loss() 里一模一样
    mask_2d = masks.unsqueeze(-1).expand_as(gt_delta).float()  # [N,T,2]

    out = {}
    vals = []

    # --- 按 time horizon 计算 ---
    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            out[f"l1d_{int(h)}s"] = 0.0
            vals.append(0.0)
            continue

        pd = pred_delta[:, :hs, :]   # [N,hs,2]
        gd = gt_delta[:, :hs, :]     # [N,hs,2]
        m2 = mask_2d[:, :hs, :]      # [N,hs,2]

        l1 = (pd - gd).abs() * m2    # [N,hs,2]
        denom = m2.sum().clamp_min(1.0)
        val = (l1.sum() / denom).item()
        out[f"l1d_{int(h)}s"] = float(val)
        vals.append(val)

    # --- 全序列版本（和 loss_ade 直接可比）---
    l1_all = (pred_delta - gt_delta).abs() * mask_2d  # [N,T,2]
    denom_all = mask_2d.sum().clamp_min(1.0)
    out["l1d_full"] = float((l1_all.sum() / denom_all).item())

    out["l1d_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def l2_delta_loss_full(pred_xy_abs: torch.Tensor,
                       target_xy_abs: torch.Tensor,
                       mask_t: torch.Tensor,
                       predict_delta: bool = True) -> torch.Tensor:
    """
    模仿 PlanningHeadSingleMode.loss 里的 L1 逻辑，计算“真·L2”全序列 loss（欧式距离）。
    但是只做辅助打印，不参与反向传播。
    
    输入:
      pred_xy_abs:   [B,T,2]  —— 模型输出轨迹的绝对坐标（米）
      target_xy_abs: [B,T,2]  —— GT 绝对坐标（米），和 loss() 里的 target_xy_abs 一样
      mask_t:        [B,T]    —— sdc_planning_mask[:,0,0,:] 那个 bool mask
      predict_delta: True/False，要和 PlanningHeadSingleMode.predict_delta 保持一致
    输出:
      标量 Tensor，等价于“用 L2（欧式距离）替换掉 L1”之后的全序列 masked mean。
    """
    # ---- 1) 和 loss() 保持一致：如果是增量预测，就把监督也改成增量 ----
    if predict_delta:
        # 目标增量
        target_delta = torch.zeros_like(target_xy_abs)
        target_delta[:, 1:, :] = target_xy_abs[:, 1:, :] - target_xy_abs[:, :-1, :]
        # 预测增量（由绝对还原为增量）
        pred_delta = torch.zeros_like(pred_xy_abs)
        pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
        pred_use, target_use = pred_delta, target_delta
    else:
        pred_use, target_use = pred_xy_abs, target_xy_abs  # 直接用绝对坐标

    # ---- 2) mask 展开到 [B,T,2]，逻辑同 L1 部分 ----
    mask_2d = mask_t.unsqueeze(-1).expand_as(target_use).float()  # [B,T,2]

    # ---- 3) “真·L2”：每个 (x,y) 点做欧式距离，再做 masked mean ----
    # diff: [B,T,2]
    diff = (pred_use - target_use) * mask_2d
    # l2_per_timestep: [B,T]，每个时间步 sqrt(dx^2+dy^2)
    l2_per_timestep = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-9)

    # 有效元素个数（注意 mask_2d 是 [B,T,2]，所以 /2）
    valid = (mask_2d.sum() / 2.0).clamp_min(1.0)
    loss_l2 = l2_per_timestep.sum() / valid  # 标量

    return loss_l2

def temporal_l2_delta(pred_xy_abs: torch.Tensor,
                      target_xy_abs: torch.Tensor,
                      mask_t: torch.Tensor,
                      step_size: float = 0.5,
                      predict_delta: bool = True) -> dict:
    """
    计算 L2(delta) 在 1s/2s/3s 各时间地平线上的指标，以及全序列平均。
    定义方式与 PlanningHeadSingleMode.loss 中的 L1 delta 定义保持一致：
      - 若 predict_delta=True，则先把 pred/target 统一转成增量，再算误差。
      - 使用 mask_t 进行时间步过滤。

    输入:
      pred_xy_abs:   [N,T,2]  模型输出的绝对轨迹（米）
      target_xy_abs: [N,T,2]  GT 绝对轨迹（米）
      mask_t:        [N,T]    bool，时间步有效 mask（来自 sdc_planning_mask[:,0,0,:]）
      step_size:     每个 step 对应的秒数，例如 0.5s
      predict_delta: 要和 PlanningHeadSingleMode.predict_delta 保持一致（你现在是 True）

    输出 dict:
      {
        'l2delta_1s', 'l2delta_2s', 'l2delta_3s',
        'l2delta_avg_1s_2s_3s',
        'l2delta_full'   # 整个序列的平均 L2(delta)，直接可和 loss_ade 对比（只是 L2 vs L1）
      }
    """

    # ---- 1) 和 loss() 里的 delta 定义对齐 ----
    if predict_delta:
        # 目标增量
        target_delta = torch.zeros_like(target_xy_abs)
        target_delta[:, 1:, :] = target_xy_abs[:, 1:, :] - target_xy_abs[:, :-1, :]
        # 预测增量（由绝对还原为增量）
        pred_delta = torch.zeros_like(pred_xy_abs)
        pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
        pred_use, target_use = pred_delta, target_delta
    else:
        pred_use, target_use = pred_xy_abs, target_xy_abs

    N, T, _ = pred_use.shape

    # ---- 2) per-step L2(delta)：sqrt(dx^2 + dy^2)，单位米 ----
    diff = pred_use - target_use                        # [N,T,2]
    l2_per_step = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-9)  # [N,T]

    # ---- 3) 全序列 L2(delta)，和 loss_ade 只差 L1 vs L2 ----
    m_full = mask_t.float()                             # [N,T]
    denom_full = m_full.sum().clamp_min(1.0)
    l2_full = (l2_per_step * m_full).sum() / denom_full

    # ---- 4) 1s/2s/3s 时间窗 L2(delta) ----
    horizons = [1.0, 2.0, 3.0]
    out = {}
    vals = []

    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            out[f"l2delta_{int(h)}s"] = 0.0
            vals.append(0.0)
            continue
        m = mask_t[:, :hs].float()         # [N,hs]
        denom = m.sum().clamp_min(1.0)
        l2_h = (l2_per_step[:, :hs] * m).sum() / denom
        l2_h = float(l2_h.item())
        out[f"l2delta_{int(h)}s"] = l2_h
        vals.append(l2_h)

    out["l2delta_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0
    out["l2delta_full"] = float(l2_full.item())
    return out


def temporal_l1_delta_cum(
    pred_xy_abs: torch.Tensor,
    gt_xy_abs: torch.Tensor,
    masks: torch.Tensor,
    step_size: float = 0.5,
) -> dict:
    """
    累积版 L1(delta)，定义方式尽量对齐 PlanningHeadSingleMode.loss 里的 loss_ade：

    - 先从绝对坐标 P、G 还原出 delta_pred, delta_gt
    - 计算 |delta_pred - delta_gt| 的 L1
    - 分子：在不同时间地平线（1s/2s/3s）内累加更多时间步的误差
    - 分母：始终用「全序列所有有效时间步」的 mask 和，和 loss_ade 一致

    返回：
      l1delta_cum_1s, l1delta_cum_2s, l1delta_cum_3s,
      l1delta_cum_avg_1s_2s_3s,
      l1delta_cum_full   # full-seq，应该 ≈ loss_ade
    """
    assert pred_xy_abs.shape == gt_xy_abs.shape
    N, T, _ = pred_xy_abs.shape

    # 1) 绝对坐标 -> delta（和 loss() 里的逻辑一致）
    pred_delta = torch.zeros_like(pred_xy_abs)
    gt_delta   = torch.zeros_like(gt_xy_abs)
    pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
    gt_delta[:,   1:, :] = gt_xy_abs[:,   1:, :] - gt_xy_abs[:, :-1, :]

    # 2) L1(delta) 按步计算
    #    l1: [N,T,2]
    l1 = (pred_delta - gt_delta).abs()

    # 3) mask 展开到 [N,T,2]，和 loss() 的 mask_2d 一样
    if masks.dtype != torch.bool:
        masks_bool = masks > 0
    else:
        masks_bool = masks
    mask_2d = masks_bool.unsqueeze(-1).expand_as(l1).float()  # [N,T,2]

    # 4) 每步的 L1(delta) 标量：先 sum 最后一维
    #    per_step: [N,T]
    per_step = (l1 * mask_2d).sum(dim=-1)

    # 5) 分母：全序列的有效元素数量（和 loss_ade 一致）
    denom_full = mask_2d.sum().clamp_min(1.0)

    horizons = [1.0, 2.0, 3.0]
    out = {}
    vals = []

    for h in horizons:
        hs = min(int(round(h / step_size)), T)   # 在 1/2/3s 对应的时间步数内累积
        if hs <= 0:
            key = f"l1delta_cum_{int(h)}s"
            out[key] = 0.0
            vals.append(0.0)
            continue

        num_h = per_step[:, :hs].sum()          # 累积误差（分子随 horizon 递增）
        val_h = (num_h / denom_full).item()     # 分母固定 = full mask
        key = f"l1delta_cum_{int(h)}s"
        out[key] = float(val_h)
        vals.append(val_h)

    # full-seq：全部 T 步
    num_full = per_step.sum()
    out["l1delta_cum_full"] = float((num_full / denom_full).item())

    # 平均 1/2/3s
    out["l1delta_cum_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0

    return out


def temporal_l2_delta_cum(
    pred_xy_abs: torch.Tensor,
    gt_xy_abs: torch.Tensor,
    masks: torch.Tensor,
    step_size: float = 0.5,
) -> dict:
    """
    累积版 L2(delta)，与 temporal_l1_delta_cum 定义平行：

    - 输入是绝对坐标 P、G（米），内部先转成增量 delta_pred, delta_gt
    - 每个时间步的误差 = ||delta_pred - delta_gt||_2
    - horizon 越大，分子累积的步数越多；分母固定为全序列有效步数
    - full-seq 项和 loss_ade 是「同一个时间步集合」，只是 L2 vs L1

    返回:
      l2delta_cum_1s, l2delta_cum_2s, l2delta_cum_3s,
      l2delta_cum_avg_1s_2s_3s,
      l2delta_cum_full
    """
    assert pred_xy_abs.shape == gt_xy_abs.shape
    N, T, _ = pred_xy_abs.shape

    # 1) 绝对坐标 -> delta
    pred_delta = torch.zeros_like(pred_xy_abs)
    gt_delta   = torch.zeros_like(gt_xy_abs)
    pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
    gt_delta[:,   1:, :] = gt_xy_abs[:,   1:, :] - gt_xy_abs[:, :-1, :]

    # 2) L2(delta) 按步： [N, T]
    l2 = torch.norm(pred_delta - gt_delta, dim=-1)  # 每步的 L2 范数

    # 3) mask: [N, T] -> [N, T] 标量权重
    if masks.dtype != torch.bool:
        masks_bool = masks > 0
    else:
        masks_bool = masks
    mask = masks_bool.float()  # [N, T]

    # 4) 分子: 每步误差 * mask
    per_step = l2 * mask  # [N, T]

    # 5) 分母：全序列的有效元素数量（和 L1 累积版一致）
    #   这里 mask 表示「这个时间步是否参与」，每步只有一个标量，不再乘以 2
    denom_full = mask.sum().clamp_min(1.0)

    horizons = [1.0, 2.0, 3.0]
    out = {}
    vals = []

    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            key = f"l2delta_cum_{int(h)}s"
            out[key] = 0.0
            vals.append(0.0)
            continue

        num_h = per_step[:, :hs].sum()          # 1/2/3s 内累积更多时间步的误差
        val_h = (num_h / denom_full).item()     # 分母固定，用全序列的有效步数
        key = f"l2delta_cum_{int(h)}s"
        out[key] = float(val_h)
        vals.append(val_h)

    # full-seq：全部 T 步
    num_full = per_step.sum()
    out["l2delta_cum_full"] = float((num_full / denom_full).item())

    # 平均 1/2/3s
    out["l2delta_cum_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0

    return out




def cumulative_l1_l2_delta_loss_style(pred_xy: torch.Tensor,
                                      gt_xy: torch.Tensor,
                                      masks: torch.Tensor,
                                      step_size: float = 0.5) -> dict:
    """
    pred_xy, gt_xy: [N,T,2] —— 绝对坐标（米 或 cells，和 loss 里的单位保持一致）
    masks: [N,T] (bool or 0/1)

    返回：
      - L1_delta_cum_mean_1s / 2s / 3s / avg / full   （窗口内“平均”形式，loss-style）
      - L2_delta_cum_mean_1s / 2s / 3s / avg / full
      - L1_delta_cum_sum_1s  / 2s / 3s / avg / full   （几何“累积和”，随时间单调变大）
      - L2_delta_cum_sum_1s  / 2s / 3s / avg / full
    """
    # ---- AMP / dtype 修复：统一 float32 ----
    pred_xy = pred_xy.to(dtype=torch.float32)
    gt_xy   = gt_xy.to(dtype=torch.float32)
    masks   = masks.to(pred_xy.device, dtype=torch.float32)

    assert pred_xy.shape == gt_xy.shape
    N, T, _ = pred_xy.shape

    # ---- delta: [N,T,2]，第 0 帧 delta=0 ----
    pred_delta = torch.zeros_like(pred_xy)
    gt_delta   = torch.zeros_like(gt_xy)
    if T > 1:
        pred_delta[:, 1:, :] = pred_xy[:, 1:, :] - pred_xy[:, :-1, :]
        gt_delta[:, 1:, :]   = gt_xy[:, 1:, :]   - gt_xy[:, :-1, :]

    delta = pred_delta - gt_delta           # [N,T,2]
    l1_t = delta.abs().sum(dim=-1)          # [N,T]
    l2_t = torch.norm(delta, dim=-1)        # [N,T]
    m    = masks                            # [N,T], float32, 0/1

    horizons = [1.0, 2.0, 3.0]
    out = {}

    def agg_mean_up_to(h, vals):
        """
        在 [0,h] 内做 mask 加权平均（loss 风格），
        如果 per-step 误差平稳，则 1s ≈ 2s ≈ 3s。
        """
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            return vals.new_tensor(0.0, dtype=torch.float32)

        m_h = m[:, :hs]          # [N,hs]
        v_h = vals[:, :hs] * m_h # [N,hs]
        denom = m_h.sum().clamp_min(1.0)
        return v_h.sum() / denom

    def agg_sum_up_to(h, vals):
        """
        在 [0,h] 内累积“总误差”，只按 batch 归一，不按时间步归一。
        这样 2s 大约是 1s 的两倍（如果 per-step 误差平稳）。
        """
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            return vals.new_tensor(0.0, dtype=torch.float32)

        m_h = m[:, :hs]          # [N,hs]
        v_h = vals[:, :hs] * m_h # [N,hs]
        # 只除以样本数（有效序列数），不除以时间步，体现“累积”
        # 有效样本数 ~ 至少有一个有效时间步的轨迹
        valid_seq = (m_h.sum(dim=1) > 0).float()  # [N]
        denom = valid_seq.sum().clamp_min(1.0)
        return v_h.sum() / denom                  # 单位仍然是“米”，但随 h 增大会变大

    # ----- horizon: 1s / 2s / 3s -----
    l1_mean_list, l2_mean_list = [], []
    l1_sum_list,  l2_sum_list  = [], []

    for h in horizons:
        l1_h_mean = agg_mean_up_to(h, l1_t)
        l2_h_mean = agg_mean_up_to(h, l2_t)
        l1_h_sum  = agg_sum_up_to(h,  l1_t)
        l2_h_sum  = agg_sum_up_to(h,  l2_t)

        out[f"L1_delta_cum_mean_{int(h)}s"] = float(l1_h_mean.item())
        out[f"L2_delta_cum_mean_{int(h)}s"] = float(l2_h_mean.item())
        out[f"L1_delta_cum_sum_{int(h)}s"]  = float(l1_h_sum.item())
        out[f"L2_delta_cum_sum_{int(h)}s"]  = float(l2_h_sum.item())

        l1_mean_list.append(l1_h_mean)
        l2_mean_list.append(l2_h_mean)
        l1_sum_list.append(l1_h_sum)
        l2_sum_list.append(l2_h_sum)

    # ----- 1–3s 的平均（分别对 mean 和 sum）-----
    if l1_mean_list:
        out["L1_delta_cum_mean_avg_1s_2s_3s"] = float(torch.stack(l1_mean_list).mean().item())
        out["L2_delta_cum_mean_avg_1s_2s_3s"] = float(torch.stack(l2_mean_list).mean().item())
        out["L1_delta_cum_sum_avg_1s_2s_3s"]  = float(torch.stack(l1_sum_list).mean().item())
        out["L2_delta_cum_sum_avg_1s_2s_3s"]  = float(torch.stack(l2_sum_list).mean().item())
    else:
        out["L1_delta_cum_mean_avg_1s_2s_3s"] = 0.0
        out["L2_delta_cum_mean_avg_1s_2s_3s"] = 0.0
        out["L1_delta_cum_sum_avg_1s_2s_3s"]  = 0.0
        out["L2_delta_cum_sum_avg_1s_2s_3s"]  = 0.0

    # ----- full 序列 -----
    m_full = m
    l1_full = (l1_t * m_full).sum()
    l2_full = (l2_t * m_full).sum()
    denom_mean = m_full.sum().clamp_min(1.0)  # loss-style
    # sum-style：只除以有效轨迹数
    valid_seq_full = (m_full.sum(dim=1) > 0).float()
    denom_sum = valid_seq_full.sum().clamp_min(1.0)

    out["L1_delta_cum_mean_full"] = float((l1_full / denom_mean).item())
    out["L2_delta_cum_mean_full"] = float((l2_full / denom_mean).item())
    out["L1_delta_cum_sum_full"]  = float((l1_full / denom_sum).item())
    out["L2_delta_cum_sum_full"]  = float((l2_full / denom_sum).item())

    return out



def temporal_l1_l2_delta_cum_geom(
    pred_xy_abs: torch.Tensor,
    gt_xy_abs: torch.Tensor,
    masks: torch.Tensor,
    step_size: float = 0.5,
) -> dict:
    """
    几何版累积 L1/L2(delta)，保持 L2 <= L1 的几何性质：
      - L1_geom = |dx| + |dy|
      - L2_geom = sqrt(dx^2 + dy^2)
    累积形式：
      - 分子：0~h 秒内所有时间步的误差之和（随着 horizon 增大而增大）
      - 分母：全序列有效时间步总数（固定），所以是“累积越久，越大”。

    返回键：
      l1geom_cum_1s / 2s / 3s
      l1geom_cum_avg_1s_2s_3s
      l1geom_cum_full

      l2geom_cum_1s / 2s / 3s
      l2geom_cum_avg_1s_2s_3s
      l2geom_cum_full
    """
    assert pred_xy_abs.shape == gt_xy_abs.shape
    N, T, D = pred_xy_abs.shape
    assert D == 2, "这里只支持 2D (x,y)，否则请改 D 的处理"

    # 1) 绝对坐标 -> delta（和 loss() 的逻辑一致）
    pred_delta = torch.zeros_like(pred_xy_abs)
    gt_delta   = torch.zeros_like(gt_xy_abs)
    pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
    gt_delta[:,   1:, :] = gt_xy_abs[:,   1:, :] - gt_xy_abs[:, :-1, :]

    delta = pred_delta - gt_delta  # [N,T,2]

    # 2) 每步的几何 L1 / L2
    #    l1_geom_step: [N,T] = |dx| + |dy|
    #    l2_geom_step: [N,T] = sqrt(dx^2 + dy^2)
    l1_geom_step = delta.abs().sum(dim=-1)
    l2_geom_step = delta.pow(2).sum(dim=-1).sqrt()

    # 3) mask: [N,T]，转 float
    if masks.dtype != torch.bool:
        m_bool = masks > 0
    else:
        m_bool = masks
    m = m_bool.float()  # [N,T]

    # 4) 分母：全序列有效时间步数（固定），保证“累积”性质
    denom_full = m.sum().clamp_min(1.0)

    horizons = [1.0, 2.0, 3.0]
    out = {}
    l1_vals, l2_vals = [], []

    for h in horizons:
        hs = min(int(round(h / step_size)), T)  # 这个 horizon 对应的时间步数
        if hs <= 0:
            out[f"l1geom_cum_{int(h)}s"] = 0.0
            out[f"l2geom_cum_{int(h)}s"] = 0.0
            l1_vals.append(0.0)
            l2_vals.append(0.0)
            continue

        m_h = m[:, :hs]  # [N,hs]

        # 分子：0~h 秒所有步的误差和
        num_l1_h = (l1_geom_step[:, :hs] * m_h).sum()
        num_l2_h = (l2_geom_step[:, :hs] * m_h).sum()

        # 分母：全序列有效时间步，固定
        val_l1_h = (num_l1_h / denom_full).item()
        val_l2_h = (num_l2_h / denom_full).item()

        out[f"l1geom_cum_{int(h)}s"] = float(val_l1_h)
        out[f"l2geom_cum_{int(h)}s"] = float(val_l2_h)
        l1_vals.append(val_l1_h)
        l2_vals.append(val_l2_h)

    # full-seq：全部 T 步
    num_l1_full = (l1_geom_step * m).sum()
    num_l2_full = (l2_geom_step * m).sum()
    out["l1geom_cum_full"] = float((num_l1_full / denom_full).item())
    out["l2geom_cum_full"] = float((num_l2_full / denom_full).item())

    # 1/2/3s 的平均
    out["l1geom_cum_avg_1s_2s_3s"] = float(sum(l1_vals) / len(l1_vals)) if l1_vals else 0.0
    out["l2geom_cum_avg_1s_2s_3s"] = float(sum(l2_vals) / len(l2_vals)) if l2_vals else 0.0

    return out


def temporal_l2_delta_cum_dim(
    pred_xy_abs: torch.Tensor,
    gt_xy_abs: torch.Tensor,
    masks: torch.Tensor,
    step_size: float = 0.5,
) -> dict:
    """
    每个维度平均的累积 L2(delta)，几何上保证 <= temporal_l1_delta_cum 的 L1：

      L2_step_dim = ||[dx,dy]||_2 / 2
      L1_step_dim = (|dx|+|dy|) / 2

    归一化方式与 temporal_l1_delta_cum 完全一致：
      - 分子：在 horizon 内累加 step 误差
      - 分母：2 * 全序列有效时间步（= mask_2d.sum()）
    """
    assert pred_xy_abs.shape == gt_xy_abs.shape
    pred_xy_abs = pred_xy_abs.float()
    gt_xy_abs   = gt_xy_abs.float()

    N, T, _ = pred_xy_abs.shape

    # 1) 绝对坐标 -> delta（与 loss() & temporal_l1_delta_cum 一致）
    pred_delta = torch.zeros_like(pred_xy_abs)
    gt_delta   = torch.zeros_like(gt_xy_abs)
    pred_delta[:, 1:, :] = pred_xy_abs[:, 1:, :] - pred_xy_abs[:, :-1, :]
    gt_delta[:,   1:, :] = gt_xy_abs[:,   1:, :] - gt_xy_abs[:, :-1, :]

    # 2) L2(delta) 按步：||[dx,dy]||_2
    #    lengths: [N,T]
    err = pred_delta - gt_delta
    lengths = err.pow(2).sum(dim=-1).sqrt()  # sqrt(dx^2 + dy^2)

    # 3) mask：与 temporal_l1_delta_cum 一致，只是这里用 scalar mask
    if masks.dtype != torch.bool:
        masks_bool = masks > 0
    else:
        masks_bool = masks
    mask_scalar = masks_bool.float()  # [N,T]

    # 4) 分母：2 * 有效步数（= L1 那里的 mask_2d.sum()）
    denom_full = (mask_scalar.sum() * 2.0).clamp_min(1.0)

    # 5) 每步“per-dim L2” = length / 2
    per_step = (lengths * mask_scalar) / 2.0  # [N,T]

    horizons = [1.0, 2.0, 3.0]
    out = {}
    vals = []

    for h in horizons:
        hs = min(int(round(h / step_size)), T)
        if hs <= 0:
            key = f"l2delta_cum_dim_{int(h)}s"
            out[key] = 0.0
            vals.append(0.0)
            continue

        num_h = per_step[:, :hs].sum()       # horizon 内累积
        val_h = (num_h / denom_full).item()  # 分母固定 = full mask（per-dim 归一）
        key = f"l2delta_cum_dim_{int(h)}s"
        out[key] = float(val_h)
        vals.append(val_h)

    # full-seq
    num_full = per_step.sum()
    out["l2delta_cum_dim_full"] = float((num_full / denom_full).item())

    # 平均 1/2/3s
    out["l2delta_cum_dim_avg_1s_2s_3s"] = float(sum(vals) / len(vals)) if vals else 0.0

    return out

# # Helper functions from training script
def _infer_hw_from_flat_hw(HW: int) -> Optional[int]:
    r = int(round(HW ** 0.5))
    return r if r * r == HW else None

def robust_to_nchw_match_bev_downsample_only(x: torch.Tensor, target_H: int, target_W: int, expected_ch: int) -> torch.Tensor:
    if x is None:
        raise ValueError("robust_to_nchw_match_bev_downsample_only: input is None")
    if not torch.is_floating_point(x):
        x = x.float()
    if x.dim() == 4:
        if x.shape[2] >= 2 and x.shape[3] >= 2 and x.shape[1] <= 16:
            nchw = x
            Hin, Win = x.shape[2], x.shape[3]
        elif x.shape[1] >= 8 and x.shape[2] >= 2 and x.shape[3] <= 16:
            nchw = x
            Hin, Win = x.shape[2], x.shape[3]
        else:
            if x.shape[1] >= 2 and x.shape[2] >= 2:
                nchw = x.permute(0, 3, 1, 2).contiguous()
                Hin, Win = x.shape[1], x.shape[2]
            else:
                nchw = x
                Hin, Win = x.shape[2], x.shape[3]
    elif x.dim() == 3:
        B, HW, C = x.shape
        s = _infer_hw_from_flat_hw(HW)
        if s is None:
            raise ValueError(f"Robust tokens HW={HW} is not a perfect square; cannot infer H=W.")
        if C != expected_ch and not (expected_ch == 1 and C == 1):
            raise ValueError(f"Robust channels mismatch: expected {expected_ch}, got {C}")
        nchw = x.view(B, s, s, C).permute(0, 3, 1, 2).contiguous()
        Hin, Win = s, s
    elif x.dim() == 2:
        B, HW = x.shape
        s = _infer_hw_from_flat_hw(HW)
        if s is None:
            raise ValueError(f"Robust tokens HW={HW} is not a perfect square; cannot infer H=W.")
        nchw = x.view(B, 1, s, s).contiguous()
        Hin, Win = s, s
    else:
        raise ValueError(f"Expected robustness tokens with 2–4 dims, got {tuple(x.shape)}")
    if nchw.shape[1] != expected_ch:
        if not (expected_ch == 1 and nchw.shape[1] == 1):
            raise ValueError(f"Robust channels mismatch after reshape: expected {expected_ch}, got {nchw.shape[1]}")
    if Hin == target_H and Win == target_W:
        return nchw
    if target_H > Hin or target_W > Win:
        raise ValueError(f"Downsample-only policy: BEV {target_H}x{target_W} requires upsampling from robust {Hin}x{Win}.")
    return F.interpolate(nchw, size=(target_H, target_W), mode='bilinear', align_corners=False)

def downsample_beam_tokens_to_hw(bev_tok: torch.Tensor, target_H: int, target_W: int, expected_C: int, allow_upsample: bool = False) -> torch.Tensor:
    x = bev_tok
    if not torch.is_floating_point(x):
        x = x.float()
    if x.dim() == 3:
        B, HW, C = x.shape
        s = _infer_hw_from_flat_hw(HW)
        if s is None:
            raise ValueError(f"BEAM tokens HW={HW} is not a perfect square; cannot infer H=W.")
        nchw = x.view(B, s, s, C).permute(0, 3, 1, 2).contiguous()
        Hin, Win = s, s
    elif x.dim() == 4:
        if x.shape[1] == expected_C:
            B, C, Hin, Win = x.shape
            nchw = x
        elif x.shape[-1] == expected_C:
            B, Hin, Win, C = x.shape
            nchw = x.permute(0, 3, 1, 2).contiguous()
        else:
            if x.shape[1] <= 16:
                B, C, Hin, Win = x.shape
                nchw = x
            else:
                B, Hin, Win, C = x.shape
                nchw = x.permute(0, 3, 1, 2).contiguous()
    else:
        raise ValueError(f"Expected BEAM tokens with 3–4 dims, got {tuple(x.shape)}")
    if (Hin, Win) != (target_H, target_W):
        if target_H > Hin or target_W > Win:
            if not allow_upsample:
                raise ValueError(f"Downsample-only policy for BEAM: target {target_H}x{target_W} requires upsampling from {Hin}x{Win}.")
        nchw = F.interpolate(nchw, size=(target_H, target_W), mode='bilinear', align_corners=False)
    B, C, H2, W2 = nchw.shape
    return nchw.permute(0, 2, 3, 1).contiguous().view(B, H2 * W2, C)

def get_navi_slots(model: nn.Module, default_p: int = 4) -> int:
    """Try to read number of navigation slots (P) from model.navi_embed."""
    if not hasattr(model, 'navi_embed'):
        return default_p
    emb = getattr(model, 'navi_embed')
    if hasattr(emb, 'num_embeddings'):
        return int(emb.num_embeddings)
    if hasattr(emb, 'weight') and hasattr(emb.weight, 'size'):
        return int(emb.weight.size(0))
    if isinstance(emb, torch.Tensor):
        return int(emb.size(0))
    return default_p

class SimpleBEVChannelFuse(nn.Module):
    def __init__(self, embed_dims: int, map_channels: int, robust_channels: int):
        super().__init__()
        self.embed_dims = embed_dims
        self.map_ch = map_channels
        self.rob_ch = robust_channels
        in_ch = 0
        if self.map_ch > 0:
            self.map_proj = nn.Sequential(
                nn.Conv2d(self.map_ch, embed_dims, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dims),
                nn.SiLU(inplace=True),
            )
            in_ch += embed_dims
        else:
            self.map_proj = None
        if self.rob_ch > 0:
            self.rob_proj = nn.Sequential(
                nn.Conv2d(self.rob_ch, embed_dims, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dims),
                nn.SiLU(inplace=True),
            )
            in_ch += embed_dims
        else:
            self.rob_proj = None
        self.mix = nn.Sequential(
            nn.Conv2d(in_ch + embed_dims, embed_dims, kernel_size=1, bias=False),
            nn.GroupNorm(8, embed_dims),
            nn.SiLU(inplace=True),
        )
    def forward(self, bev_pos: torch.Tensor, map_tok: Optional[torch.Tensor], rob_tok: Optional[torch.Tensor]) -> torch.Tensor:
        feats = []
        if self.map_proj is not None and map_tok is not None:
            feats.append(self.map_proj(map_tok))
        if self.rob_proj is not None and rob_tok is not None:
            feats.append(self.rob_proj(rob_tok))
        if not feats:
            return bev_pos
        fused_in = torch.cat([bev_pos] + feats, dim=1)
        return self.mix(fused_in)

def build_front_cam_to_sample_token_map(nusc_dataroot: str, nusc_version: str) -> Dict[str, str]:
    """Build mapping from front camera filenames to sample tokens."""
    try:
        from nuscenes.nuscenes import NuScenes
    except Exception as e:
        raise RuntimeError(f"NuScenes devkit is required: {e}")
    nusc = NuScenes(version=nusc_version, dataroot=nusc_dataroot, verbose=False)
    filename_to_token = {}
    print("Building front camera filename to sample token mapping...")
    for sample in nusc.sample:
        front_cam_token = sample['data']['CAM_FRONT']
        front_cam_sd = nusc.get('sample_data', front_cam_token)
        filename = os.path.basename(front_cam_sd['filename'])
        filename_to_token[filename] = sample['token']
        stem = os.path.splitext(filename)[0]
        filename_to_token[stem + '.npz'] = sample['token']
    print(f"Built mapping for {len(filename_to_token)} front camera files")
    return filename_to_token

def load_scenario_tokens(scenario_dir: str) -> Dict[str, Set[str]]:
    """Load scenario tokens from txt files."""
    scenarios = {}
    scenario_files = {
        'merge': 'merge.txt',
        'cut_in': 'cut_in.txt',
        'car_follow': 'car_follow.txt',
        'hard_brake': 'hard_brake.txt',
        'left_turn': 'left_turn.txt',
        'right_turn': 'right_turn.txt',
        'intersection': 'intersection.txt',
    }
    for scenario_name, filename in scenario_files.items():
        filepath = os.path.join(scenario_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                tokens = {line.strip() for line in f if line.strip()}
            scenarios[scenario_name] = tokens
            print(f"Loaded {len(tokens)} tokens for scenario: {scenario_name}")
        else:
            print(f"Warning: Scenario file not found: {filepath}")
            scenarios[scenario_name] = set()
    return scenarios

def build_indices_for_tokens(full_dataset: BeamPlannerDataset, allowed_tokens: Set[str], filename_to_token_map: Dict[str, str]) -> List[int]:
    """Build dataset indices for given tokens."""
    def beam_filename_to_token(basename: str) -> Optional[str]:
        return filename_to_token_map.get(
            basename,
            filename_to_token_map.get(os.path.splitext(basename)[0] + '.npz', None)
        )
    
    def iter_basenames_from_candidate(candidate):
        if isinstance(candidate, str):
            yield os.path.basename(candidate)
        elif isinstance(candidate, (list, tuple)):
            for item in candidate:
                yield from iter_basenames_from_candidate(item)
    
    candidate_files = []
    for attr in ('beam_files', 'files', 'samples', '_files'):
        if hasattr(full_dataset, attr) and isinstance(getattr(full_dataset, attr), (list, tuple)):
            candidate_files = list(getattr(full_dataset, attr))
            break
    
    idxs = []
    if candidate_files:
        for i, p in enumerate(candidate_files):
            if isinstance(p, (list, tuple)):
                basenames = []
                for part in p:
                    basenames += list(iter_basenames_from_candidate(part))
            else:
                basenames = list(iter_basenames_from_candidate(p))
            hit = False
            for b in basenames:
                tok = beam_filename_to_token(b)
                if tok in allowed_tokens:
                    idxs.append(i)
                    hit = True
                    break
            if hit:
                continue
    else:
        # Fallback: probe meta['token']
        for i in range(len(full_dataset)):
            item = full_dataset[i]
            if isinstance(item, (list, tuple)) and len(item) >= 5:
                meta = item[-1]
            elif isinstance(item, dict):
                meta = item.get('meta', {})
            else:
                meta = {}
            tok = meta['token'] if isinstance(meta, dict) and ('token' in meta) else None
            if tok in allowed_tokens:
                idxs.append(i)
    return idxs

def evaluate_scenario(model, fuser, scenario_dataset, device, args, scenario_name: str):
    """Evaluate model on a scenario dataset."""
    model.eval()
    
    val_losses = []
    val_loss_breakdown = {}
    all_pred_xy, all_gt_xy, all_masks, all_gt_bxs = [], [], [], []
    STEP_SIZE = 0.5
    
    dataloader = DataLoader(
        scenario_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )
    
    iter_val = tqdm(dataloader, desc=f"Evaluating {scenario_name}")
    for bev_tok, rob_tok, waypts, future_gt_bbox, meta in iter_val:
        bev_tok = torch.nan_to_num(bev_tok, nan=0.0, posinf=10.0, neginf=-10.0).clamp_(-10, 10).to(device, non_blocking=True)
        rob_tok = torch.nan_to_num(rob_tok, nan=0.0, posinf=10.0, neginf=-10.0).clamp_(-10, 10).to(device, non_blocking=True)
        waypts = torch.nan_to_num(waypts, nan=0.0, posinf=10.0, neginf=-10.0).clamp_(-50, 50).to(device, non_blocking=True)
        future_gt_bbox = torch.nan_to_num(future_gt_bbox, nan=0.0, posinf=100.0, neginf=-100.0).clamp_(-100, 100).to(device, non_blocking=True)

        B = bev_tok.shape[0]
        C = args.d_model
        H, W = args.bev_h, args.bev_w

        bev_tok = downsample_beam_tokens_to_hw(bev_tok, target_H=H, target_W=W, expected_C=C, allow_upsample=False)

        bev_pos = torch.zeros((B, C, H, W), device=device, dtype=bev_tok.dtype)
        if args.fuse_map_robust and fuser is not None:
            rob_nchw = robust_to_nchw_match_bev_downsample_only(
                rob_tok, target_H=H, target_W=W, expected_ch=args.robust_channels
            )
            map_tok = torch.zeros((B, args.map_channels, H, W), device=device, dtype=bev_tok.dtype) \
                      if args.map_channels > 0 else None
            bev_pos_fused = fuser(bev_pos, map_tok, rob_nchw)
        else:
            bev_pos_fused = bev_pos

        NAVI = get_navi_slots(model, default_p=4)

        sdc_traj_query = torch.zeros((NAVI, B, 1, C), device=device, dtype=bev_tok.dtype)
        sdc_track_query = torch.zeros((B, C), device=device, dtype=bev_tok.dtype)

        outs_motion = dict(
            sdc_traj_query=sdc_traj_query,
            sdc_track_query=sdc_track_query,
            bev_pos=bev_pos_fused,
        )

        bev_embed = bev_tok.transpose(0, 1)
        waypts_2d = waypts.unsqueeze(1).unsqueeze(2)
        gt_future_boxes_list = [future_gt_bbox[b] for b in range(B)]
        sdc_planning_mask = torch.ones((B, 1, 1, waypts_2d.shape[3]), dtype=torch.bool, device=device)
        command = torch.zeros((B,), dtype=torch.long, device=device)

        with torch.cuda.amp.autocast(enabled=args.amp):
            ret = model.forward_train(
                bev_embed=bev_embed,
                outs_motion=outs_motion,
                sdc_planning=waypts_2d,
                sdc_planning_mask=sdc_planning_mask,
                command=command,
                gt_future_boxes=gt_future_boxes_list,
            )
            loss_values_val = {}
            for k, v in ret['losses'].items():
                vv = v.mean() if v.dim() > 0 else v
                loss_values_val[k] = vv
                val_loss_breakdown.setdefault(k, []).append(vv.item())

            val_loss = sum(loss_values_val.values()).item()

            # Collect predictions
            pred_all = ret['outs_motion']['sdc_traj_all']
            if pred_all.dim() == 4:
                pred_xy = pred_all[0, ..., :2]
            elif pred_all.dim() == 3:
                pred_xy = pred_all[..., :2]
            else:
                pred_xy = pred_all.squeeze(0)[..., :2]
        
            gt_xy = waypts  # [B, T, 2]
            mask = torch.ones(gt_xy.shape[:2], dtype=torch.bool, device=gt_xy.device)
        
            all_pred_xy.append(pred_xy.detach().cpu())
            all_gt_xy.append(gt_xy.detach().cpu())
            all_masks.append(mask.detach().cpu())
            all_gt_bxs += [gt_future_boxes_list[b].detach().cpu() for b in range(B)]

        val_losses.append(val_loss)
        iter_val.set_postfix({'val_loss': f'{val_loss:.4f}'})

    # Compute metrics
    if all_pred_xy:
        P = torch.cat(all_pred_xy, dim=0)  # [N, T, 2] 预测，单位：米
        G = torch.cat(all_gt_xy, dim=0)    # [N, T, 2] GT，单位：米
        M = torch.cat(all_masks, dim=0)    # [N, T]    mask
                
        # ---- 米 -> cells（loss 单位）----
        P_cell = to_loss_units_cells(P, args.bev_h, args.bev_w,
                                     args.bev_x_range, args.bev_y_range)
        G_cell = to_loss_units_cells(G, args.bev_h, args.bev_w,
                                     args.bev_x_range, args.bev_y_range)
                

        
        t_l2 = temporal_l2_delta_cum_dim(P, G, M, step_size=STEP_SIZE)
        t_l2_cell = temporal_l2_delta_cum_dim(P_cell, G_cell, M, step_size=STEP_SIZE)

        

        print("\n=== L2 Error (meters) ===")
        print(f"L2 @ 1s: {t_l2['l2delta_cum_dim_1s']:.4f} m")
        print(f"L2 @ 2s: {t_l2['l2delta_cum_dim_2s']:.4f} m")
        print(f"L2 @ 3s: {t_l2['l2delta_cum_dim_3s']:.4f} m")
        print(f"Avg L2 (1s-3s): {t_l2['l2delta_cum_dim_avg_1s_2s_3s']:.4f} m")
        # print(f"(Global) L2_delta_cum_dim full-seq: {t_l2['l2delta_cum_dim_full']:.4f} m")
        
        
        print("\n=== L2 Error (cell) ===")
        print(f"L2 @ 1s: {t_l2_cell['l2delta_cum_dim_1s']:.4f} m")
        print(f"L2 @ 2s: {t_l2_cell['l2delta_cum_dim_2s']:.4f} m")
        print(f"L2 @ 3s: {t_l2_cell['l2delta_cum_dim_3s']:.4f} m")
        print(f"Avg L2 (1s-3s): {t_l2_cell['l2delta_cum_dim_avg_1s_2s_3s']:.4f} m")
        #print(f"(Global) L2_delta_cum_dim full-seq: {t_l2_cell['l2delta_cum_dim_full']:.4f} m")



        tc_baseline = collision_rate_endpoint_centerbox(P, all_gt_bxs, step_size=STEP_SIZE)
        print("\n=== Collision Rate ===")
        print(f"Collision rate @ 1s: {tc_baseline['collision_rate_1s']:.4f}")
        print(f"Collision rate @ 2s: {tc_baseline['collision_rate_2s']:.4f}")
        print(f"Collision rate @ 3s: {tc_baseline['collision_rate_3s']:.4f}")
        print(f"Average collision rate (1s-3s): {tc_baseline['collision_rate_avg_1s_2s_3s']:.4f}")


        
        val_avg_loss = (sum(val_losses) / len(val_losses)) if val_losses else 0.0
        val_loss_breakdown_avg = {k: (sum(vs) / len(vs) if vs else 0.0) for k, vs in val_loss_breakdown.items()}
        
        return {
            'val_loss': val_avg_loss,
            'val_loss_breakdown': val_loss_breakdown_avg,
            'num_samples': len(P),
        }
    else:
        return {'val_loss': 0.0, 'num_samples': 0}

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate checkpoint on scenario splits')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--nusc-dataroot', type=str, default='data/nuscenes')
    parser.add_argument('--nusc-version', type=str, default='v1.0-trainval')
    parser.add_argument('--beam-dir', type=str, default='outputs/beam_features_tiny')
    parser.add_argument('--robust-dir', type=str, default='outputs/robustness_results')
    parser.add_argument('--scenario-dir', type=str, default='outputs/scenario_tokens', help='Directory containing scenario token txt files')
    
    parser.add_argument('--bev-h', type=int, default=50)
    parser.add_argument('--bev-w', type=int, default=50)
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--planning-steps', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    
    parser.add_argument('--fuse-map-robust', action='store_true')
    parser.add_argument('--map-channels', type=int, default=0)
    parser.add_argument('--robust-channels', type=int, default=1)
    parser.add_argument('--amp', action='store_true', default=False)
    
    parser.add_argument('--bev-x-range', type=float, default=102.4, help='BEV x range in meters')
    parser.add_argument('--bev-y-range', type=float, default=102.4, help='BEV y range in meters')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Build filename-to-token map
    filename_to_token_map = build_front_cam_to_sample_token_map(args.nusc_dataroot, args.nusc_version)
    
    # Build full dataset
    full_dataset = BeamPlannerDataset(
        nusc_dataroot=args.nusc_dataroot,
        nusc_version=args.nusc_version,
        beam_dir=args.beam_dir,
        robust_dir=args.robust_dir,
        bev_h=args.bev_h,
        bev_w=args.bev_w,
        d_model=args.d_model,
        planning_steps=args.planning_steps,
        filename_to_token_map=filename_to_token_map,
    )
    print(f"Full dataset size: {len(full_dataset)}")
    
    # Load scenario tokens
    scenario_tokens = load_scenario_tokens(args.scenario_dir)
    
    # Build model
    model = PlanningHeadSingleMode(
        bev_h=args.bev_h,
        bev_w=args.bev_w,
        embed_dims=args.d_model,
        planning_steps=args.planning_steps,
        loss_planning=dict(type='L1Loss', loss_weight=1.0),
        loss_collision=[dict(type='CollisionLoss', safety_margin=2.0, reduction='mean', loss_weight=1.0)],
        planning_eval=False,
        use_col_optim=False,
        col_optim_args=dict(occ_filter_range=5.0, sigma=1.0, alpha_collision=5.0),
        with_adapter=False,
        fuse_map_robust=args.fuse_map_robust,
        map_channels=args.map_channels,
        robust_channels=args.robust_channels,
        use_agents_as_memory=False,
    ).to(device)
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded model state from checkpoint")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model state (checkpoint was state_dict directly)")
    
    # Build fuser if needed
    fuser = None
    if args.fuse_map_robust:
        fuser = SimpleBEVChannelFuse(
            embed_dims=args.d_model,
            map_channels=args.map_channels,
            robust_channels=args.robust_channels
        ).to(device)
        if 'fuser_state_dict' in checkpoint:
            fuser.load_state_dict(checkpoint['fuser_state_dict'])
    
    # Evaluate each scenario
    print("\n" + "="*80)
    print("EVALUATING SCENARIOS")
    print("="*80)
    
    all_results = {}
    for scenario_name, tokens in scenario_tokens.items():
        if len(tokens) == 0:
            print(f"\nSkipping {scenario_name}: no tokens")
            continue
        
        print(f"\n{'='*80}")
        print(f"Scenario: {scenario_name} ({len(tokens)} tokens)")
        print(f"{'='*80}")
        
        # Build indices for this scenario
        indices = build_indices_for_tokens(full_dataset, tokens, filename_to_token_map)
        if len(indices) == 0:
            print(f"Warning: No matching samples found for scenario {scenario_name}")
            continue
        
        scenario_dataset = Subset(full_dataset, indices)
        print(f"Found {len(scenario_dataset)} matching samples")
        
        # Evaluate
        results = evaluate_scenario(model, fuser, scenario_dataset, device, args, scenario_name)
        all_results[scenario_name] = results
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for scenario_name, results in all_results.items():
        print(f"\n{scenario_name}:")
        print(f"  Samples: {results.get('num_samples', 0)}")
        print(f"  Val Loss: {results.get('val_loss', 0.0):.4f}")
        if 'val_loss_breakdown' in results:
            print(f"  Loss breakdown: {results['val_loss_breakdown']}")

if __name__ == '__main__':
    main()

