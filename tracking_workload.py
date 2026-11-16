"""
SkillCorner Analytics Cup 2 — Cumulative Distance Workload
==========================================================

Streams 10 fps tracking data and accumulates per-player cumulative distance
covered, with discontinuity/outlier filtering. Results are cached to Parquet
and exposed as dense frame-indexed NumPy arrays for O(1) lookup in
feature_eng.py.

Filtering rules (see FEATURE_ENG_DISTANCE_METRIC.md §3.2):
  1. Period transition boundary — no accumulation across period changes.
  2. Maximum frame gap — skip steps spanning > max_gap_frames.
  3. Anti-teleportation — reject steps faster than max_speed_mps.
  4. Substitute baseline — first detection starts at 0.0 m.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import polars as pl

_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MAX_SPEED_MPS: float = 12.0
DEFAULT_MAX_GAP_FRAMES: int = 20
DT_SECONDS: float = 0.1  # 10 fps -> 0.1 s per frame


def _tracking_path(root_dir: str, match_id: str) -> str:
    return os.path.join(
        root_dir, "opendata", "data", "matches", match_id, f"{match_id}_tracking_extrapolated.jsonl"
    )


def compute_match_cumulative_distance(
    tracking_jsonl_path: str,
    match_id: str,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    max_gap_frames: int = DEFAULT_MAX_GAP_FRAMES,
) -> pl.DataFrame:
    """Stream a 10 fps tracking jsonl and accumulate distance per player.

    Returns a Polars DataFrame with columns:
    ['match_id', 'player_id', 'frame', 'period', 'cum_total_distance_m']
    """
    player_state: Dict[int, dict] = {}
    records = {
        "match_id": [],
        "player_id": [],
        "frame": [],
        "period": [],
        "cum_total_distance_m": [],
    }

    with open(tracking_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            frame_obj = json.loads(line)
            frame_idx = frame_obj.get("frame")
            period = frame_obj.get("period")

            if period not in (1, 2):
                # Dead play / halftime: reset anchors so no gap bridging.
                for st in player_state.values():
                    st["prev_xy"] = None
                continue

            for p in frame_obj.get("player_data", []):
                pid = p.get("player_id")
                x = p.get("x")
                y = p.get("y")
                if pid is None or x is None or y is None:
                    continue

                if pid not in player_state:
                    # First detection: substitute baseline, cum_dist starts at 0.0
                    player_state[pid] = {
                        "cum_dist": 0.0,
                        "prev_xy": (float(x), float(y)),
                        "prev_frame": frame_idx,
                        "prev_period": period,
                    }
                else:
                    st = player_state[pid]
                    prev_xy = st["prev_xy"]
                    prev_frame = st["prev_frame"]
                    prev_period = st["prev_period"]

                    if (
                        prev_xy is not None
                        and prev_period == period
                        and (frame_idx - prev_frame) <= max_gap_frames
                    ):
                        dx = float(x) - prev_xy[0]
                        dy = float(y) - prev_xy[1]
                        step_dist = float(np.hypot(dx, dy))
                        dt = (frame_idx - prev_frame) * DT_SECONDS
                        speed = step_dist / dt if dt > 0 else 0.0
                        if speed <= max_speed_mps:
                            st["cum_dist"] += step_dist

                    st["prev_xy"] = (float(x), float(y))
                    st["prev_frame"] = frame_idx
                    st["prev_period"] = period

                records["match_id"].append(match_id)
                records["player_id"].append(pid)
                records["frame"].append(frame_idx)
                records["period"].append(period)
                records["cum_total_distance_m"].append(player_state[pid]["cum_dist"])

    return pl.DataFrame(records)


def get_cum_distance(
    lookup: Dict[int, np.ndarray], player_id: int, frame: int
) -> float:
    """O(1) lookup of cumulative distance at a given frame.

    Returns NaN when the player has no data or frame <= 0.
    """
    arr = lookup.get(player_id)
    if arr is None or frame <= 0:
        return float("nan")
    if frame >= len(arr):
        return float(arr[-1])
    return float(arr[frame])


def get_or_build_cumulative_distance_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Load cached cumulative distance table if available, else compute and cache.

    Returns an O(1) player_id -> dense cumulative distance array mapping.
    Arrays are dense (indexed by frame number 0..max_frame), forward-filled
    across undetected frames. Frames before a player's first detection are 0.0
    (substitute baseline / not yet on pitch); unavailable data is NaN.
    """
    cache_dir_abs = os.path.join(_ROOT, cache_dir)
    os.makedirs(cache_dir_abs, exist_ok=True)
    cache_path = os.path.join(cache_dir_abs, f"{match_id}_cumulative_distance.parquet")

    tracking_path = _tracking_path(root_dir, match_id)

    if not force_rebuild and os.path.exists(cache_path):
        df = pl.read_parquet(cache_path)
    else:
        df = compute_match_cumulative_distance(tracking_path, match_id)
        df.write_parquet(cache_path)

    if df.is_empty():
        return {}

    max_frame = int(df["frame"].max())
    size = max_frame + 1

    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full(size, np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        dists = group["cum_total_distance_m"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        frames = frames[order]
        dists = dists[order]
        arr[frames] = dists

        first_idx = int(frames[0])
        # Frames before first detection: substitute baseline = 0.0 m.
        arr[:first_idx] = 0.0

        # Forward fill detected values across undetected frames.
        last_valid = float(dists[0])
        for i in range(first_idx + 1, size):
            if np.isnan(arr[i]):
                arr[i] = last_valid
            else:
                last_valid = float(arr[i])

        lookup[pid_int] = arr

    return lookup
