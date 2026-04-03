#!/usr/bin/env python3
# tools/filter_cosmos_anns.py
from __future__ import annotations

import argparse
import json
import math
import os
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np


# -------------------- helpers --------------------

def _stem(p: str) -> str:
    """Basename without the last extension (e.g., 'a.jpg.json' -> 'a.jpg')."""
    return os.path.splitext(os.path.basename(p))[0]


# -------------------- nuScenes table loading --------------------

def load_nuscenes_tables(nuscenes_root: str) -> Dict[str, List[Dict[str, Any]]]:
    v1 = os.path.join(nuscenes_root, "v1.0-mini") #trainval
    if not os.path.isdir(v1):
        raise FileNotFoundError(f"nuScenes v1.0-trainval not found at: {v1}")

    def _load(name: str):
        path = os.path.join(v1, name + ".json")
        with open(path, "r") as f:
            return json.load(f)

    return {
        "sample": _load("sample"),
        "sample_data": _load("sample_data"),
        "sample_annotation": _load("sample_annotation"),
        "calibrated_sensor": _load("calibrated_sensor"),
        "sensor": _load("sensor"),
        "ego_pose": _load("ego_pose"),
        "instance": _load("instance"),
        "category": _load("category"),
    }


def build_lookups(tables: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    L: Dict[str, Dict[str, Any]] = {}
    for k in ["sample", "sample_data", "sample_annotation", "calibrated_sensor",
              "sensor", "ego_pose", "instance", "category"]:
        L[k] = {row["token"]: row for row in tables[k]}

    # instance_token -> category name
    L["category_name_by_instance"] = {}
    for inst in tables["instance"]:
        cat = L["category"][inst["category_token"]]["name"]
        L["category_name_by_instance"][inst["token"]] = cat
    return L


# -------------------- geometry & projection --------------------

def quat_wxyz_to_R(q: List[float]) -> np.ndarray:
    w, x, y, z = q
    n = math.sqrt(w*w + x*x + y*y + z*z)
    if n == 0:
        return np.eye(3)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w),   1-2*(x*x+z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),   2*(y*z + x*w), 1-2*(x*x+y*y)]
    ], dtype=float)


def box3d_corners(center_xyz: List[float], size_wlh: List[float], quat_wxyz: List[float]) -> np.ndarray:
    # nuScenes size order: [width, length, height]
    w, l, h = size_wlh
    x, y, z = l/2.0, w/2.0, h/2.0
    corners = np.array([
        [ x,  y,  z],[ x, -y,  z],[-x, -y,  z],[-x,  y,  z],
        [ x,  y, -z],[ x, -y, -z],[-x, -y, -z],[-x,  y, -z]
    ]).T  # (3,8) local
    R = quat_wxyz_to_R(quat_wxyz)
    t = np.array(center_xyz, dtype=float).reshape(3,1)
    return R @ corners + t  # (3,8) world


def world_to_cam(Pw: np.ndarray, ego_pose: Dict[str, Any], calib: Dict[str, Any]) -> np.ndarray:
    # world -> ego
    Re = quat_wxyz_to_R(ego_pose['rotation'])
    te = np.array(ego_pose['translation']).reshape(3,1)
    P_ego = Re.T @ (Pw - te)
    # ego -> camera (inverse of sensor extrinsics; calib is cam->ego)
    Rc = quat_wxyz_to_R(calib['rotation'])
    tc = np.array(calib['translation']).reshape(3,1)
    P_cam = Rc.T @ (P_ego - tc)
    return P_cam


def project_cam(Pc: np.ndarray, K: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    X, Y, Z = Pc
    valid = Z > eps
    x = (K[0,0]*X + K[0,2]*Z) / (Z + 1e-12)
    y = (K[1,1]*Y + K[1,2]*Z) / (Z + 1e-12)
    return np.vstack([x, y]), valid


def bbox_from_points(pix: np.ndarray, valid: np.ndarray, W: int, H: int, clamp: bool = True):
    if not valid.any():
        return None, False
    x, y = pix[0, valid], pix[1, valid]
    x1, y1, x2, y2 = float(x.min()), float(y.min()), float(x.max()), float(y.max())
    if clamp:
        x1, y1 = max(0, min(W-1, x1)), max(0, min(H-1, y1))
        x2, y2 = max(0, min(W-1, x2)), max(0, min(H-1, y2))
    ok = (x2 > x1) and (y2 > y1)
    return [x1, y1, x2, y2], ok


# -------------------- Cosmos ↔ nuScenes category matching --------------------

def cosmos_to_nuscenes_prefix(cat: Optional[str]) -> Optional[str]:
    c = (cat or "").lower()
    return {
        "car": "vehicle.car",
        "truck": "vehicle.truck",
        "bus": "vehicle.bus",
        "trailer": "vehicle.trailer",
        "construction_vehicle": "vehicle.construction",
        "motorcycle": "vehicle.motorcycle",
        "bicycle": "vehicle.bicycle",
        "pedestrian": "human.pedestrian",
        "traffic_cone": "movable_object.trafficcone",
        "barrier": "static_object.barrier",
    }.get(c, None)


def cat_match(nus_cat: str, cosmos_cat: str) -> bool:
    pref = cosmos_to_nuscenes_prefix(cosmos_cat)
    return (pref is None) or nus_cat.startswith(pref)


# -------------------- Per-image assembly --------------------

def build_annotations_result_for_image(
    image_filename: str,
    tables: Dict[str, List[Dict[str, Any]]],
    L: Dict[str, Dict[str, Any]],
    camera_channel_filter: Optional[str] = "CAM_FRONT",
    verbose: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    image_filename may be '...jpg' or just the bare stem '...'.
    Matching is done by stem against sample_data['filename'] (also stem).
    """
    wanted_stem = _stem(image_filename)

    sd_match = None
    for sd in tables["sample_data"]:
        # only camera rows
        cs = L["calibrated_sensor"].get(sd["calibrated_sensor_token"])
        if not cs:
            continue
        sensor = L["sensor"].get(cs["sensor_token"])
        if not sensor or sensor.get("modality") != "camera":
            continue

        if camera_channel_filter and sensor.get("channel") != camera_channel_filter:
            continue

        sd_stem = _stem(sd["filename"])  # e.g., 'n008-...2404'
        if sd_stem == wanted_stem:
            sd_match = sd
            break

    if sd_match is None:
        if verbose:
            print(f"  WARN no match by stem='{wanted_stem}' in sample_data (channel={camera_channel_filter}).")
        return None

    sample = L["sample"][sd_match["sample_token"]]
    ego_pose = L["ego_pose"][sd_match["ego_pose_token"]]
    calib = L["calibrated_sensor"][sd_match["calibrated_sensor_token"]]
    sensor = L["sensor"][calib["sensor_token"]]
    channel = sensor.get("channel")

    anns = [a for a in tables["sample_annotation"] if a["sample_token"] == sample["token"]]
    anns_enriched = []
    for a in anns:
        enr = deepcopy(a)
        enr["category_name"] = L["category_name_by_instance"][a["instance_token"]]
        anns_enriched.append(enr)

    return {
        "image_filename": image_filename,  # keep as given (stem or with .jpg)
        "sample": sample,
        "sample_data": sd_match,
        "calibrated_sensor": calib,
        "ego_pose": ego_pose,
        "camera_channel": channel,
        "annotations_with_categories": anns_enriched,
    }


# -------------------- Attention filtering core --------------------

def filter_by_cosmos_attention(
    annotations_result: Dict[str, Any],
    cosmos_data: Dict[str, Any],
    verbose: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    calib = annotations_result["calibrated_sensor"]
    ego_pose = annotations_result["ego_pose"]
    sd = annotations_result["sample_data"]

    K = np.array(calib["camera_intrinsic"], dtype=float)
    W, H = int(sd.get("width")), int(sd.get("height"))

    # 1) project all anns, collect visible + area
    visible: List[Dict[str, Any]] = []
    for a in annotations_result["annotations_with_categories"]:
        Pw = box3d_corners(a["translation"], a["size"], a["rotation"])
        Pc = world_to_cam(Pw, ego_pose, calib)
        pix, valid = project_cam(Pc, K)
        bb, ok = bbox_from_points(pix, valid, W, H, clamp=True)
        if not ok:
            continue
        x1, y1, x2, y2 = bb
        if x2 <= 0 or y2 <= 0 or x1 >= W-1 or y1 >= H-1:
            continue
        area = (x2 - x1) * (y2 - y1)
        visible.append({
            "ann": a,
            "bbox": bb,
            "area": float(area),
            "category_name": a["category_name"]
        })

    # 2) how many per category does Cosmos want?
    want_counts: Dict[str, int] = {}
    for obj in cosmos_data.get("attention_objects", []):
        c = (obj.get("category") or "").lower()
        want_counts[c] = want_counts.get(c, 0) + 1

    # 3) for each category, take top-K by area
    selected_tokens: List[str] = []
    matches: List[Dict[str, Any]] = []
    for cosmos_cat, k_needed in want_counts.items():
        cands = [v for v in visible if cat_match(v["category_name"], cosmos_cat)]
        cands.sort(key=lambda d: d["area"], reverse=True)
        pick = cands[:k_needed]

        cosmos_ids = [o["id"] for o in cosmos_data.get("attention_objects", [])
                      if (o.get("category", "").lower() == cosmos_cat)]
        for i, v in enumerate(pick):
            selected_tokens.append(v["ann"]["token"])
            matches.append({
                "cosmos_id": cosmos_ids[i] if i < len(cosmos_ids) else f"{cosmos_cat}_{i}",
                "cosmos_category": cosmos_cat,
                "ann_token": v["ann"]["token"],
                "ann_category": v["ann"]["category_name"],
                "proj_bbox_xyxy": v["bbox"],
                "area": round(v["area"], 2)
            })

    token_set = set(selected_tokens)
    filtered_anns = [a for a in annotations_result["annotations_with_categories"]
                     if a["token"] in token_set]

    if verbose:
        print(f"  visible anns: {len(visible)} | selected: {len(filtered_anns)}")
    return filtered_anns, matches


# -------------------- I/O & driver --------------------

def main():
    ap = argparse.ArgumentParser(description="Build filtered nuScenes annotations from Cosmos attention JSONs.")
    ap.add_argument("--nuscenes-root", required=True)
    ap.add_argument("--cosmos-json-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--camera-channel", default="CAM_FRONT")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Ensure out dir exists
    try:
        os.makedirs(args.out_dir, exist_ok=True)
    except Exception as e:
        print(f"ERROR: could not create out dir {args.out_dir} -> {e}")
        return

    # Load nuScenes tables
    try:
        tables = load_nuscenes_tables(args.nuscenes_root)
        L = build_lookups(tables)
    except Exception as e:
        print(f"ERROR: failed to load nuScenes tables -> {e}")
        traceback.print_exc()
        return

    # Find cosmos JSONs (recursive), ignore any '.raw.txt'
    cosmos_dir = Path(args.cosmos_json_dir)
    if not cosmos_dir.exists():
        print(f"ERROR: cosmos-json-dir does not exist: {cosmos_dir}")
        return

    cosmos_paths = sorted(
        p for p in cosmos_dir.rglob("*.json")
        if not str(p).endswith(".raw.txt")
    )

    if args.verbose:
        print(f"Cosmos dir: {cosmos_dir}")
        print(f"Found {len(cosmos_paths)} cosmos JSON files")
        if cosmos_paths:
            print("  First few:")
            for p in cosmos_paths[:5]:
                print(f"   - {p}")

    ok, warn, fail = 0, 0, 0
    total = len(cosmos_paths)

    for i, cpath in enumerate(cosmos_paths, 1):
        base = os.path.basename(cpath)
        image_filename = _stem(base)  # e.g., '...jpg' or plain stem if source was '...json'
        out_path = os.path.join(args.out_dir, f"{image_filename}.filtered_anns.json")

        if args.verbose:
            print(f"[{i}/{total}] {base}")

        # load cosmos json
        try:
            with open(cpath, "r") as f:
                cosmos_data = json.load(f)
        except Exception as e:
            fail += 1
            if args.verbose:
                print(f"  FAIL read cosmos json -> {e}")
            continue

        # build per-image annotation bundle
        try:
            ar = build_annotations_result_for_image(
                image_filename=image_filename,
                tables=tables,
                L=L,
                camera_channel_filter=args.camera_channel,
                verbose=args.verbose,
            )
        except Exception as e:
            fail += 1
            if args.verbose:
                print(f"  FAIL build annotations -> {e}")
                traceback.print_exc()
            continue

        if ar is None:
            warn += 1
            if args.verbose:
                print(f"  WARN no matching sample_data for {image_filename}")
            with open(out_path, "w") as f:
                json.dump({
                    "image_filename": image_filename,
                    "sample_token": None,
                    "ego_pose_token": None,
                    "camera_channel": args.camera_channel,
                    "filtered_ann_tokens": [],
                    "matches": [],
                    "filtered_anns": []
                }, f, indent=2)
            continue

        # run filter & save
        try:
            filtered_anns, matches = filter_by_cosmos_attention(ar, cosmos_data, verbose=args.verbose)
            payload = {
                "image_filename": os.path.basename(ar["sample_data"]["filename"]),  # keep original .jpg name
                "sample_token": ar["sample"]["token"],
                "ego_pose_token": ar["sample_data"]["ego_pose_token"],
                "camera_channel": ar["camera_channel"],
                "filtered_ann_tokens": [a["token"] for a in filtered_anns],
                "matches": matches,
                "filtered_anns": filtered_anns,
            }
            with open(out_path, "w") as f:
                json.dump(payload, f, indent=2)
            ok += 1
            if args.verbose:
                print(f"  OK  -> {out_path}")
        except Exception as e:
            fail += 1
            if args.verbose:
                print(f"  FAIL filter/save -> {e}")
                traceback.print_exc()

    print(f"Done. OK={ok} WARN={warn} FAIL={fail} -> out: {args.out_dir}")


if __name__ == "__main__":
    main()
