#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import sys
import ast
import time
from collections import deque
from glob import glob
from typing import Iterable, Optional, Tuple
import shutil
import pathlib


DEFAULT_PY = sys.executable


ROOT = pathlib.Path(__file__).resolve().parents[1]


COSMOS_ROOT = ROOT / "cosmos-reason1"



EXPECTED_KEYS = ["scene","infrastructure","attention_objects","risks","recommendations"]
DEFAULTS = {
    "scene": {"road_type":"unknown","traffic":"unknown","visibility":"unknown","phase":"unknown","map_hints":[]},
    "infrastructure": {"lane_markings":"unknown","traffic_light":"unknown","signs":[]},
    "attention_objects": [],
    "risks": [],
    "recommendations": {"immediate":[],"primary":[],"secondary":[],"conditioned_on":[]},
}




def _is_pure_defaults(obj: dict) -> bool:
    return isinstance(obj, dict) and obj == DEFAULTS

def _looks_valid_result(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if any(k not in data for k in EXPECTED_KEYS):
        return False
    if _is_pure_defaults(data):
        return False
    return True

def run_inference(python_exe, inference_script, prompt_file, question, image_path):
    cmd = [
        python_exe, inference_script,
        "--prompt", prompt_file,
        "--question", question,
        "--images", image_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    return out.strip(), res.returncode

def _strip_fences(s: str) -> str:
    s = s.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL|re.IGNORECASE)
    return m.group(1) if m else s

def _try_parse_obj(s: str):
    s = _strip_fences(s).strip()
    if not s or '{' not in s or '}' not in s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        obj = ast.literal_eval(s)
        return obj
    except Exception:
        return None

def _score_planner_obj(obj: dict) -> int:
    if not isinstance(obj, dict):
        return -1
    return sum(1 for k in EXPECTED_KEYS if k in obj)

def _prune_fill(obj: dict):
    if not isinstance(obj, dict):
        return None
    result = {}
    for k in EXPECTED_KEYS:
        result[k] = obj[k] if (k in obj and obj[k] is not None) else DEFAULTS[k]
    return result

def _find_all_balanced_json(s: str):
    n = len(s); i = 0
    stack = []; in_str = False; esc = False; str_ch = ''
    while i < n:
        ch = s[i]
        if in_str:
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == str_ch: in_str = False
        else:
            if ch in ('"', "'"): in_str = True; str_ch = ch
            elif ch == '{': stack.append(i)
            elif ch == '}':
                if stack:
                    start = stack.pop()
                    if not stack:
                        yield s[start:i+1]
        i += 1

def _walk_and_collect(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_and_collect(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_and_collect(v)
    elif isinstance(obj, str):
        for block in re.findall(r"```(?:json)?\s*(.*?)\s*```", obj, flags=re.DOTALL|re.IGNORECASE):
            parsed = _try_parse_obj(block)
            if isinstance(parsed, (dict, list)):
                yield from _walk_and_collect(parsed)
        for block in _find_all_balanced_json(obj):
            parsed = _try_parse_obj(block)
            if isinstance(parsed, (dict, list)):
                yield from _walk_and_collect(parsed)

def extract_cosmos_json(transcript: str) -> dict:
    s = (transcript or "").replace("\r\n","\n").replace("\r","\n")
    lower = s.lower()
    idx = lower.rfind("assistant:")
    tail = s[idx:] if idx != -1 else s

    candidates = []
    for m in re.finditer(r"```json\s*(.*?)\s*```", tail, flags=re.IGNORECASE|re.DOTALL):
        candidates.append(m.group(1))
    for m in re.finditer(r"```\s*(.*?)\s*```", tail, flags=re.DOTALL):
        candidates.append(m.group(1))
    candidates.extend(list(_find_all_balanced_json(tail)))

    if not candidates:
        for m in re.finditer(r"```json\s*(.*?)\s*```", s, flags=re.IGNORECASE|re.DOTALL):
            candidates.append(m.group(1))
        for m in re.finditer(r"```\s*(.*?)\s*```", s, flags=re.DOTALL):
            candidates.append(m.group(1))
        candidates.extend(list(_find_all_balanced_json(s)))

    parsed_structs = []
    for c in candidates:
        obj = _try_parse_obj(c)
        if obj is not None:
            parsed_structs.append(obj)
    if not parsed_structs:
        for blob in (tail, s):
            big = _try_parse_obj(blob)
            if big is not None:
                parsed_structs.append(big)

    dict_candidates = []
    for st in parsed_structs:
        for d in _walk_and_collect(st):
            if isinstance(d, dict):
                dict_candidates.append(d)

    if not dict_candidates:
        raise ValueError("No JSON-like dicts found at all.")

    best = max(dict_candidates, key=_score_planner_obj)
    final = _prune_fill(best)
    if final is None:
        raise ValueError("Best candidate not usable after prune/fill.")
    return final

def _safe_delete_image(img_path: str, images_root: str) -> bool:
    try:
        img_abs = os.path.abspath(img_path)
        root_abs = os.path.abspath(images_root)
        if os.path.commonpath([img_abs, root_abs]) != root_abs:
            print(f"  WARN: skip delete (not under images root): {img_path}")
            return False
        os.remove(img_abs)
        return True
    except Exception as e:
        print(f"  WARN: failed to delete image: {img_path} ({e})", file=sys.stderr)
        return False


def _safe_move_image(img_path: str, images_root: str, fallback_dir: str) -> Optional[str]:
    """
    Move img_path (must be under images_root) into fallback_dir.
    Returns destination path on success, or None on failure.
    Skips if img_path is already inside fallback_dir.
    """
    try:
        img_abs = os.path.abspath(img_path)
        root_abs = os.path.abspath(images_root)
        fb_abs = os.path.abspath(fallback_dir)

        # Already in fallback? Do nothing.
        try:
            if os.path.commonpath([img_abs, fb_abs]) == fb_abs:
                return img_abs
        except Exception:
            pass

        if os.path.commonpath([img_abs, root_abs]) != root_abs:
            print(f"  WARN: skip move (not under images root): {img_path}")
            return None

        os.makedirs(fb_abs, exist_ok=True)
        base = os.path.basename(img_abs)
        dest = os.path.join(fb_abs, base)

        # Avoid overwrite by adding numeric suffix if needed
        if os.path.exists(dest):
            stem, ext = os.path.splitext(base)
            k = 1
            while True:
                cand = os.path.join(fb_abs, f"{stem}__m{k}{ext}")
                if not os.path.exists(cand):
                    dest = cand
                    break
                k += 1

        shutil.move(img_abs, dest)
        return dest
    except Exception as e:
        print(f"  WARN: failed to move image: {img_path} -> {fallback_dir} ({e})", file=sys.stderr)
        return None



# ------------- GPU HEALTH MONITORING -------------  ### NEW
def _gpu_free_mib_via_pynvml(device_idx: int) -> Optional[int]:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        return int(mem.free // (1024 * 1024))
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

def _gpu_free_mib_via_nvsmi() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True
        ).strip().splitlines()
        # Respect CUDA_VISIBLE_DEVICES by reading index 0 of what this process sees:
        return int(out[0])
    except Exception:
        return None

def get_gpu_free_mib(device_idx: int) -> Optional[int]:
    r = _gpu_free_mib_via_pynvml(device_idx)
    if r is not None:
        return r
    return _gpu_free_mib_via_nvsmi()

def health_check_gpu(min_free_mib: int, device_idx: int) -> Tuple[bool, Optional[int]]:
    free_mib = get_gpu_free_mib(device_idx)
    ok = (free_mib is not None and free_mib >= min_free_mib)
    return ok, free_mib


#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import sys
import ast
import time
from collections import deque
from glob import glob
from typing import Iterable, Optional, Tuple
import shutil  # NEW

# ... (unchanged code above)

def _safe_delete_image(img_path: str, images_root: str) -> bool:
    try:
        img_abs = os.path.abspath(img_path)
        root_abs = os.path.abspath(images_root)
        if os.path.commonpath([img_abs, root_abs]) != root_abs:
            print(f"  WARN: skip delete (not under images root): {img_path}")
            return False
        os.remove(img_abs)
        return True
    except Exception as e:
        print(f"  WARN: failed to delete image: {img_path} ({e})", file=sys.stderr)
        return False

def _safe_move_image(img_path: str, images_root: str, fallback_dir: str) -> Optional[str]:
    """
    Move img_path (must be under images_root) into fallback_dir.
    Returns destination path on success, or None on failure.
    Skips if img_path is already inside fallback_dir.
    """
    try:
        img_abs = os.path.abspath(img_path)
        root_abs = os.path.abspath(images_root)
        fb_abs = os.path.abspath(fallback_dir)

        # Already in fallback? Do nothing.
        try:
            if os.path.commonpath([img_abs, fb_abs]) == fb_abs:
                return img_abs
        except Exception:
            pass

        if os.path.commonpath([img_abs, root_abs]) != root_abs:
            print(f"  WARN: skip move (not under images root): {img_path}")
            return None

        os.makedirs(fb_abs, exist_ok=True)
        base = os.path.basename(img_abs)
        dest = os.path.join(fb_abs, base)

        # Avoid overwrite by adding numeric suffix if needed
        if os.path.exists(dest):
            stem, ext = os.path.splitext(base)
            k = 1
            while True:
                cand = os.path.join(fb_abs, f"{stem}__m{k}{ext}")
                if not os.path.exists(cand):
                    dest = cand
                    break
                k += 1

        shutil.move(img_abs, dest)
        return dest
    except Exception as e:
        print(f"  WARN: failed to move image: {img_path} -> {fallback_dir} ({e})", file=sys.stderr)
        return None

# ------------- MAIN -------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-exe", default=DEFAULT_PY)

    # paths into cosmos-reason1
    ap.add_argument(
        "--inference-script",
        default=str(COSMOS_ROOT / "scripts" / "inference.py"),
    )
    ap.add_argument(
        "--prompt",
        default=str(COSMOS_ROOT / "prompts" / "driving_schema.yaml"),
    )
    ap.add_argument(
        "--question",
        default="Return ONLY JSON. No prose. See schema.",
    )
    ap.add_argument(
        "--images-dir",
        default=str(ROOT / "data" / "nuscenes" / "samples" / "CAM_FRONT"),
    )
    ap.add_argument(
        "--glob",
        default="*.jpg",
    )

    # outputs under top-level outputs/
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "outputs" / "cosmos_json"),
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
    )
    ap.add_argument(
        "--delete-on-success",
        action="store_true",
        help="Delete source image after a valid JSON is saved.",
    )

    # ---- fallback handling (I’d keep this inside cosmos-reason1) ----
    ap.add_argument(
        "--move-on-failure",
        action="store_true",
        help="Move images that fail to parse/save into --fallback-dir to avoid reprocessing.",
    )
    ap.add_argument(
        "--fallback-dir",
        default=str(ROOT / "outputs" / "cosmos_fallbacks"),
        help="Directory to move failed images into when --move-on-failure is set.",
    )

    # ---- HEALTH / EARLY-STOP GUARDS ----
    ap.add_argument(
        "--health-interval",
        type=int,
        default=500,
        help="How often to check GPU memory (every N images). 0 = disable.",
    )
    ap.add_argument(
        "--min-gpu-free-mib",
        type=int,
        default=3000,
        help="Minimum free MiB required at health checks.",
    )
    ap.add_argument(
        "--health-sleep-secs",
        type=int,
        default=0,
        help="If >0, sleep this many seconds when health fails instead of exiting.",
    )
    ap.add_argument(
        "--cuda-visible-device-index",
        type=int,
        default=0,
        help="Device index as seen AFTER CUDA_VISIBLE_DEVICES remap. Usually 0.",
    )
    ap.add_argument(
        "--fail-window",
        type=int,
        default=200,
        help="Rolling window size for failure rate.",
    )
    ap.add_argument(
        "--max-fail-rate",
        type=float,
        default=0.85,
        help="Abort if failure rate within rolling window exceeds this fraction.",
    )
    ap.add_argument(
        "--max-fail-streak",
        type=int,
        default=100,
        help="Abort if this many consecutive failures occur.",
    )

    # ap = argparse.ArgumentParser()
    # ap.add_argument("--python-exe", default=DEFAULT_PY)
    # ap.add_argument("--inference-script", default="./scripts/inference.py")
    # ap.add_argument("--prompt", default="prompts/driving_schema.yaml")
    # ap.add_argument("--question", default="Return ONLY JSON. No prose. See schema.")
    # ap.add_argument("--images-dir", default="assets/CAM_FRONT")
    # ap.add_argument("--glob", default="*.jpg")
    # ap.add_argument("--out-dir", default="outputs/cosmos_json")
    # ap.add_argument("--overwrite", action="store_true")
    # ap.add_argument("--delete-on-success", action="store_true",
    #                 help="Delete source image after a valid JSON is saved.")

    # # ---- NEW: fallback handling
    # ap.add_argument("--move-on-failure", action="store_true",
    #                 help="Move images that fail to parse/save into --fallback-dir to avoid reprocessing.")
    # ap.add_argument("--fallback-dir", default="assets/fallbacks",
    #                 help="Directory to move failed images into when --move-on-failure is set.")

    # # ---- HEALTH / EARLY-STOP GUARDS ----
    # ap.add_argument("--health-interval", type=int, default=500,
    #                 help="How often to check GPU memory (every N images). 0 = disable.")
    # ap.add_argument("--min-gpu-free-mib", type=int, default=3000,
    #                 help="Minimum free MiB required at health checks.")
    # ap.add_argument("--health-sleep-secs", type=int, default=0,
    #                 help="If >0, sleep this many seconds when health fails instead of exiting.")
    # ap.add_argument("--cuda-visible-device-index", type=int, default=0,
    #                 help="Device index as seen AFTER CUDA_VISIBLE_DEVICES remap. Usually 0.")
    # ap.add_argument("--fail-window", type=int, default=200,
    #                 help="Rolling window size for failure rate.")
    # ap.add_argument("--max-fail-rate", type=float, default=0.85,
    #                 help="Abort if failure rate within rolling window exceeds this fraction.")
    # ap.add_argument("--max-fail-streak", type=int, default=100,
    #                 help="Abort if this many consecutive failures occur.")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    images = sorted(glob(os.path.join(args.images_dir, args.glob)))
    if not images:
        print(f"No images found under {args.images_dir}/{args.glob}", file=sys.stderr)
        sys.exit(1)

    total = len(images)
    ok = skipped = failed = deleted = moved = 0  # moved NEW
    fail_streak = 0
    recent = deque(maxlen=args.fail_window)  # 1=ok, 0=fail

    def _record(success: bool):
        nonlocal fail_streak
        recent.append(1 if success else 0)
        fail_streak = 0 if success else (fail_streak + 1)

    for i, img in enumerate(images, 1):
        base = os.path.basename(img)
        stem, _ = os.path.splitext(base)
        out_json = os.path.join(args.out_dir, stem + ".json")

        # Periodic GPU health check
        if args.health_interval > 0 and i % args.health_interval == 1 and i > 1:
            ok_mem, free_mib = health_check_gpu(args.min_gpu_free_mib, args.cuda_visible_device_index)
            if not ok_mem:
                msg = f"[HEALTH] GPU free={free_mib} MiB < min {args.min_gpu_free_mib} MiB"
                if args.health_sleep_secs > 0:
                    print(msg + f" -> sleeping {args.health_sleep_secs}s", file=sys.stderr)
                    time.sleep(args.health_sleep_secs)
                else:
                    print(msg + " -> aborting batch", file=sys.stderr)
                    break

            # Rolling failure checks
            if len(recent) == recent.maxlen:
                fail_rate = 1.0 - (sum(recent) / len(recent))
                if fail_rate >= args.max_fail_rate:
                    print(f"[HEALTH] High failure rate in last {len(recent)}: "
                          f"{fail_rate:.1%} >= {args.max_fail_rate:.1%} -> aborting", file=sys.stderr)
                    break

            if args.max_fail_streak > 0 and fail_streak >= args.max_fail_streak:
                print(f"[HEALTH] Consecutive failures {fail_streak} >= {args.max_fail_streak} -> aborting",
                      file=sys.stderr)
                break

        # Skip if already have valid json (unless overwrite)
        if not args.overwrite and _looks_valid_result(out_json):
            print(f"[{i}/{total}] SKIP valid: {out_json}")
            skipped += 1
            _record(True)
            continue

        print(f"[{i}/{total}] Processing: {img}")
        transcript, rc = run_inference(
            args.python_exe, args.inference_script, args.prompt, args.question, img
        )

        # Non-zero rc treated as failure
        if rc != 0:
            print(f"  ERROR: inference rc={rc} -> not saving", file=sys.stderr)
            print("  --- inference stdout/stderr ---", file=sys.stderr)
            print(transcript[:2000], file=sys.stderr)  # truncate if very long
            print("  --- end ---", file=sys.stderr)
            failed += 1
            _record(False)
            if args.move_on_failure:
                dest = _safe_move_image(img, args.images_dir, args.fallback_dir)
                if dest:
                    print(f"  MOV -> {dest}")
                    moved += 1
            continue

        try:
            obj = extract_cosmos_json(transcript)
        except Exception as e:
            print(f"  WARN: no usable JSON -> not saving (reason: {e})", file=sys.stderr)
            failed += 1
            _record(False)
            if args.move_on_failure:
                dest = _safe_move_image(img, args.images_dir, args.fallback_dir)
                if dest:
                    print(f"  MOV -> {dest}")
                    moved += 1
            continue

        if _is_pure_defaults(obj):
            print("  WARN: response equals DEFAULTS -> not saving")
            failed += 1
            _record(False)
            if args.move_on_failure:
                dest = _safe_move_image(img, args.images_dir, args.fallback_dir)
                if dest:
                    print(f"  MOV -> {dest}")
                    moved += 1
            continue

        # Save valid JSON
        try:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
                f.write("\n")
            print(f"  OK  -> {out_json}")
            ok += 1
            _record(True)

            if args.delete_on_success:
                if _safe_delete_image(img, args.images_dir):
                    print(f"  DEL -> {img}")
                    deleted += 1
        except Exception as e:
            print(f"  ERROR writing {out_json}: {e}", file=sys.stderr)
            failed += 1
            _record(False)
            if args.move_on_failure:
                dest = _safe_move_image(img, args.images_dir, args.fallback_dir)
                if dest:
                    print(f"  MOV -> {dest}")
                    moved += 1

        # Immediate fail-streak guard
        if args.max_fail_streak > 0 and fail_streak >= args.max_fail_streak:
            print(f"[HEALTH] Consecutive failures {fail_streak} >= {args.max_fail_streak} -> aborting",
                  file=sys.stderr)
            break

    print("\nDone.")
    print(f"  OK:      {ok}")
    print(f"  Deleted: {deleted}")
    print(f"  Moved:   {moved}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed:  {failed}")
    if len(recent) > 0:
        fail_rate = 1.0 - (sum(recent) / len(recent))
        print(f"  Recent window ({len(recent)}): fail_rate={fail_rate:.2%}")

if __name__ == "__main__":
    main()


