"""
SkillCorner Analytics Cup 2 — Cumulative Workload (Distance & Speed-Zone Minutes)
=================================================================================

Streams 10 fps tracking data and accumulates per-player cumulative distance
covered and cumulative minutes spent in each SkillCorner speed zone, with
discontinuity/outlier filtering. Results are cached to Parquet and exposed
as dense frame-indexed NumPy arrays for O(1) lookup in feature_eng.py.

Speed zones (end-exclusive, km/h):
  jogging  <= 14 km/h
  running  15-19 km/h
  HSR      20-24 km/h
  sprint   >= 25 km/h

Filtering rules (see FEATURE_ENG_DISTANCE_METRIC.md §3.2):
  1. Period transition boundary — no accumulation across period changes.
  2. Maximum frame gap — skip steps spanning > max_gap_frames.
  3. Anti-teleportation — reject steps faster than max_speed_mps.
  4. Substitute baseline — first detection starts at 0.0 m / 0.0 min.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import polars as pl

_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MAX_SPEED_MPS: float = 12.0
DEFAULT_MAX_GAP_FRAMES: int = 20
DT_SECONDS: float = 0.1  # 10 fps -> 0.1 s per frame

# SkillCorner speed zones, in canonical order (jog, run, hsr, sprint).
SPEED_ZONE_NAMES: Tuple[str, ...] = ("jog", "run", "hsr", "sprint")
SPEED_ZONE_COLUMNS: Tuple[str, ...] = (
    "cum_min_jog",
    "cum_min_run",
    "cum_min_hsr",
    "cum_min_sprint",
)
# End-exclusive upper bounds of the first three zones, in km/h.
SPEED_ZONE_BOUNDARIES_KMH: Tuple[float, float, float] = (15.0, 20.0, 25.0)


def _zone_of(speed_mps: float) -> int:
    """Classify a step speed (m/s) into a SkillCorner speed zone index.

    Zones are end-exclusive in km/h:
      jog <= 14 km/h -> [0, 15), run 15-19 km/h -> [15, 20),
      hsr 20-24 km/h -> [20, 25), sprint >= 25 km/h -> [25, inf).
    """
    kmh = speed_mps * 3.6
    if kmh < SPEED_ZONE_BOUNDARIES_KMH[0]:
        return 0
    if kmh < SPEED_ZONE_BOUNDARIES_KMH[1]:
        return 1
    if kmh < SPEED_ZONE_BOUNDARIES_KMH[2]:
        return 2
    return 3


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


def compute_match_speed_zone_minutes(
    tracking_jsonl_path: str,
    match_id: str,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    max_gap_frames: int = DEFAULT_MAX_GAP_FRAMES,
) -> pl.DataFrame:
    """Stream a 10 fps tracking jsonl and accumulate minutes per player spent
    in each SkillCorner speed zone (see SPEED_ZONE_COLUMNS / _zone_of).

    Time is classified only for valid steps (period continuity, gap <=
    max_gap_frames, speed <= max_speed_mps), consistent with
    compute_match_cumulative_distance. Speeds within a multi-frame gap use the
    gap-average speed; stillness (0 m/s) falls into the jog zone.

    Returns a Polars DataFrame with columns:
    ['match_id', 'player_id', 'frame', 'period',
     'cum_min_jog', 'cum_min_run', 'cum_min_hsr', 'cum_min_sprint']
    """
    player_state: Dict[int, dict] = {}
    records: Dict[str, list] = {
        **{k: [] for k in ("match_id", "player_id", "frame", "period")},
        **{col: [] for col in SPEED_ZONE_COLUMNS},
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
                    # First detection: substitute baseline, zone minutes start at 0.0
                    player_state[pid] = {
                        "cum_zone_min": [0.0, 0.0, 0.0, 0.0],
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
                            zone = _zone_of(speed)
                            st["cum_zone_min"][zone] += dt / 60.0

                    st["prev_xy"] = (float(x), float(y))
                    st["prev_frame"] = frame_idx
                    st["prev_period"] = period

                records["match_id"].append(match_id)
                records["player_id"].append(pid)
                records["frame"].append(frame_idx)
                records["period"].append(period)
                cum = player_state[pid]["cum_zone_min"]
                for zone_i, col in enumerate(SPEED_ZONE_COLUMNS):
                    records[col].append(cum[zone_i])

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


def get_cum_speed_zone_minutes(
    lookup: Dict[int, np.ndarray], player_id: int, frame: int
) -> Dict[str, float]:
    """O(1) lookup of cumulative per-speed-zone minutes at a given frame.

    Returns a dict keyed by zone name ("jog", "run", "hsr", "sprint").
    Returns NaN values when the player has no data or frame <= 0.
    """
    arr = lookup.get(player_id)
    if arr is None or frame <= 0:
        return {name: float("nan") for name in SPEED_ZONE_NAMES}
    if frame >= len(arr):
        frame = len(arr) - 1
    return {name: float(arr[frame, i]) for i, name in enumerate(SPEED_ZONE_NAMES)}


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


def get_or_build_speed_zone_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Load cached per-player speed-zone minutes table if available, else
    compute and cache.

    Returns an O(1) player_id -> dense cumulative minutes array mapping.
    Arrays are shaped (max_frame + 1, 4): frames 0..max_frame on axis 0,
    zones in SPEED_ZONE_NAMES order on axis 1, forward-filled across
    undetected frames. Frames before a player's first detection are 0.0
    (substitute baseline / not yet on pitch); unavailable data is NaN.
    """
    cache_dir_abs = os.path.join(_ROOT, cache_dir)
    os.makedirs(cache_dir_abs, exist_ok=True)
    cache_path = os.path.join(cache_dir_abs, f"{match_id}_speed_zone_minutes.parquet")

    tracking_path = _tracking_path(root_dir, match_id)

    if not force_rebuild and os.path.exists(cache_path):
        df = pl.read_parquet(cache_path)
    else:
        df = compute_match_speed_zone_minutes(tracking_path, match_id)
        df.write_parquet(cache_path)

    if df.is_empty():
        return {}

    max_frame = int(df["frame"].max())
    size = max_frame + 1
    n_zones = len(SPEED_ZONE_COLUMNS)

    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full((size, n_zones), np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        zone_mat = group.select(SPEED_ZONE_COLUMNS).to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        frames = frames[order]
        zone_mat = zone_mat[order]
        arr[frames] = zone_mat

        first_idx = int(frames[0])
        # Frames before first detection: substitute baseline = 0.0 min.
        arr[:first_idx] = 0.0

        # Forward fill zone values across undetected frames (all zones move
        # together, so a single validity check suffices).
        last_valid = zone_mat[0]
        for i in range(first_idx + 1, size):
            if np.isnan(arr[i, 0]):
                arr[i] = last_valid
            else:
                last_valid = arr[i].copy()

        lookup[pid_int] = arr

    return lookup
