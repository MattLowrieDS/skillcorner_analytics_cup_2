"""
SkillCorner Analytics Cup 2 — Hierarchical Bayesian Fatigue Prediction
=====================================================================

Implements the feature-engineering and Bayesian model documented in
``IMPLEMENTATION_PLAN.md``:

* Phase 1 — streaming per-event biomechanical feature extraction for the two
  pose-enabled matches (``1925299`` and ``1996435``), restricted to
  ``off_ball_run`` events (``event_type_id == 1``).
* Phase 2 — hierarchical Bayesian fatigue model (PyMC) with partial pooling
  event → player → match and a latent per-player fatigue trajectory.

Constraints honoured (from AGENTS.md / IMPLEMENTATION_PLAN.md):
  * Never load an entire match into memory — byte-offset seeking reads only
    the frames inside each event window.
  * Joints filtered by ``p90_mae_cm`` (``max_error_cm=20``) before any
    fine-grained biomechanical metric.
  * Joint ``z`` is centroid-relative — never used for jump/elevation metrics.
  * Undetected / null-joint frames handled gracefully.

Outputs are written to ``.cache/features/`` as Parquet (Polars).
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from typing import Any, Dict, Final, List, Optional, Tuple

import numpy as np
import polars as pl

# Force PyTensor to use macOS's native Apple Clang C++ compiler instead of Conda's
# bundled compiler toolchain. On Intel Macs with newer macOS versions, Conda's
# clang/linker flags often conflict with Apple's system linker (causing garbled
# linker errors like "library imit=] is not found" during lazylinker compilation).
# Note: This must be set BEFORE importing pymc or pytensor so PyTensor reads the
# configuration during initialization.
if sys.platform == "darwin" and platform.machine() == "x86_64":
    os.environ.setdefault("PYTENSOR_FLAGS", "cxx=/usr/bin/clang++")

_ROOT = os.path.dirname(os.path.abspath(__file__))
_POSEVIZ_PATH = os.path.join(_ROOT, "skillcorner_pose_viz")
if _POSEVIZ_PATH not in sys.path:
    sys.path.insert(0, _POSEVIZ_PATH)

from skillcorner_pose_viz.constants import ALL_JOINTS  # noqa: E402
from skillcorner_pose_viz.data_loading import (  # noqa: E402
    get_line_offsets,
    load_player_position_map,
    load_player_team_map,
    load_pose_data,
)
from skillcorner_pose_viz.metrics import (  # noqa: E402
    StepMetrics,
    compute_hip_orientation,
    compute_knee_angles,
    compute_step_metrics,
    compute_turning_velocity,
)

from tracking_workload import (  # noqa: E402
    SPEED_ZONE_NAMES,
    get_cum_distance,
    get_cum_speed_zone_minutes,
    get_or_build_workload_tables,
    get_peak_accel_decel,
    get_peak_speed_mps,
    get_turn_radius_xy_m,
    get_turn_speed_deg_s,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The 2 match IDs in the dataset that have body pose data
MATCH_IDS: Final[Tuple[str, str]] = ("1925299", "1996435")
POSE_FPS: Final[float] = 25.0
TRACKING_FPS: Final[float] = 10.0
POSE_PER_TRACKING: Final[float] = POSE_FPS / TRACKING_FPS  # 2.5
MAX_ERROR_CM: Final[float] = 20.0

DATALOAD_CACHE = os.path.join(_ROOT, ".cache", "data")
FEATURES_CACHE = os.path.join(_ROOT, ".cache", "features")

EXCLUDED_POSITIONS: Final[frozenset[str]] = frozenset({"GK"})
POSITION_MERGE_MAP: Final[Dict[str, str]] = {"LM": "LDM", "RM": "RDM"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _nanmean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.any(~np.isnan(x)):
        return float("nan")
    return float(np.nanmean(x))


def _midhip_speed_mps(joint_trajectories: Dict[str, np.ndarray]) -> Tuple[float, float]:
    """Mean / max horizontal midHip speed (m/s) via finite differences."""
    mh = joint_trajectories.get("midHip")
    if mh is None:
        return float("nan"), float("nan")
    mh = np.asarray(mh, dtype=np.float64)
    n = len(mh)
    if n < 2:
        return float("nan"), float("nan")
    valid = ~np.isnan(mh[:, 0]) & ~np.isnan(mh[:, 1])
    speeds = np.full(n, np.nan, dtype=np.float64)
    if np.sum(valid) >= 2:
        idx = np.where(valid)[0]
        dt = np.diff(idx) / POSE_FPS
        dt = np.where(dt == 0, 1.0 / POSE_FPS, dt)
        dist = np.sqrt(
            np.diff(mh[idx, 0]) ** 2 + np.diff(mh[idx, 1]) ** 2
        )
        inst = dist / dt
        speeds[idx[1:]] = inst
        speeds[idx[0]] = inst[0] if len(inst) > 0 else np.nan
    valid_speeds = speeds[~np.isnan(speeds)]
    if valid_speeds.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid_speeds)), float(np.max(valid_speeds))


def _flexion_range(knee: Dict[str, np.ndarray]) -> float:
    """Range of motion (max - min) across left & right flexion angles."""
    vals = []
    for side in ("left", "right"):
        a = np.asarray(knee.get(side, np.array([])), dtype=np.float64)
        a = a[~np.isnan(a)]
        if a.size:
            vals.append(a)
    if not vals:
        return float("nan")
    all_vals = np.concatenate(vals)
    return float(np.nanmax(all_vals) - np.nanmin(all_vals))


@dataclass
class EventWindow:
    match_id: str
    event_index: int
    player_id: int
    team_id: Optional[int]
    period: int
    minute_start: float
    duration_s: float
    event_subtype: str
    start_frame: int
    num_frames: int


def _build_player_trajectories(
    all_players_frames: List[List[Dict[str, Any]]],
) -> Dict[int, Dict[str, List[List[float]]]]:
    """Group all_players_frames into per-player joint trajectories.

    Returns {player_id: {joint_name: [[x,y,z], ...]}} with NaN where a joint
    was missing/filtered in a given frame.
    """
    trajectories: Dict[int, Dict[str, List[List[float]]]] = {}
    for frame_players in all_players_frames:
        for p in frame_players:
            pid = p.get("player_id")
            if pid is None:
                continue
            traj = trajectories.setdefault(pid, {j: [] for j in ALL_JOINTS})
            joints = p.get("joints") or {}
            for jname in ALL_JOINTS:
                xyz = joints.get(jname)
                if xyz is None:
                    traj[jname].append([np.nan, np.nan, np.nan])
                else:
                    traj[jname].append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
    return trajectories


def _trajectories_to_arrays(
    trajectories: Dict[int, Dict[str, List[List[float]]]],
) -> Dict[int, Dict[str, np.ndarray]]:
    return {
        pid: {j: np.asarray(v, dtype=np.float64) for j, v in trajs.items()}
        for pid, trajs in trajectories.items()
    }


def _coverage(trajectories: Dict[int, Dict[str, List[List[float]]]]) -> Dict[int, float]:
    """Fraction of frames with at least one valid joint per player."""
    cov: Dict[int, float] = {}
    n_frames = None
    for pid, trajs in trajectories.items():
        first = next(iter(trajs.values()), None)
        if first is None:
            cov[pid] = float("nan")
            continue
        n_frames = len(first)
        arr = np.asarray([trajs[j] for j in ALL_JOINTS if j in trajs], dtype=np.float64)
        # valid frame = at least one joint with non-NaN x
        valid = np.any(~np.isnan(arr[:, :, 0]), axis=0)
        cov[pid] = float(np.mean(valid)) if n_frames else float("nan")
    return cov


def _coverage_single(joint_trajectories: Dict[str, np.ndarray]) -> float:
    """Fraction of frames with at least one valid (non-NaN) joint for a player trajectory."""
    first = next(iter(joint_trajectories.values()), None)
    if first is None or len(first) == 0:
        return float("nan")
    n_frames = len(first)
    xs = np.asarray([joint_trajectories[j][:, 0] for j in ALL_JOINTS if j in joint_trajectories], dtype=np.float64)
    if xs.size == 0:
        return 0.0
    valid = np.any(~np.isnan(xs), axis=0)
    return float(np.mean(valid)) if n_frames > 0 else float("nan")


def _tracking_mean_max(
    lookup: Optional[Dict[int, np.ndarray]],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """nanmean and nanmax of a dense per-frame tracking array over an event window."""
    if lookup is None:
        return float("nan"), float("nan")
    arr = lookup.get(player_id)
    if arr is None:
        return float("nan"), float("nan")
    s = max(0, int(start_frame))
    e = min(int(end_frame), len(arr) - 1)
    if e < s:
        return float("nan"), float("nan")
    window = arr[s : e + 1]
    if np.all(np.isnan(window)):
        return float("nan"), float("nan")
    return float(np.nanmean(window)), float(np.nanmax(window))


def _tracking_mean_min(
    lookup: Optional[Dict[int, np.ndarray]],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """nanmean and nanmin of a dense per-frame tracking array over an event window."""
    if lookup is None:
        return float("nan"), float("nan")
    arr = lookup.get(player_id)
    if arr is None:
        return float("nan"), float("nan")
    s = max(0, int(start_frame))
    e = min(int(end_frame), len(arr) - 1)
    if e < s:
        return float("nan"), float("nan")
    window = arr[s : e + 1]
    if np.all(np.isnan(window)):
        return float("nan"), float("nan")
    return float(np.nanmean(window)), float(np.nanmin(window))


def _tracking_abs_mean_max(
    lookup: Optional[Dict[int, np.ndarray]],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """nanmean and nanmax of |values| from a dense per-frame tracking array."""
    if lookup is None:
        return float("nan"), float("nan")
    arr = lookup.get(player_id)
    if arr is None:
        return float("nan"), float("nan")
    s = max(0, int(start_frame))
    e = min(int(end_frame), len(arr) - 1)
    if e < s:
        return float("nan"), float("nan")
    window = np.abs(arr[s : e + 1])
    if np.all(np.isnan(window)):
        return float("nan"), float("nan")
    return float(np.nanmean(window)), float(np.nanmax(window))


def _peak_step_mean(step: StepMetrics) -> float:
    """Mean peak step separation, with the approved zero-peak fallbacks.

    Falls back to the maximum of the smoothed foot-separation span when no
    peak is detected, then to the raw per-frame maximum when no smoothed span
    exists (keeps row coverage identical to the previous stride metric).
    """
    if not np.isnan(step.peak_separation_mean_m):
        return step.peak_separation_mean_m
    if not np.isnan(step.smoothed_separation_max_m):
        return step.smoothed_separation_max_m
    return step.foot_separation_max_m


def compute_player_features(
    joint_trajectories: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute all biomechanical feature statistics for one player window."""
    feats: Dict[str, float] = {}

    # Peak step separation at maximum extension + raw per-frame extent (m)
    step = compute_step_metrics(joint_trajectories)
    feats["stride_peak_separation_mean"] = _peak_step_mean(step)
    feats["stride_max"] = step.foot_separation_max_m

    # Steps & cadence (same peak set as above)
    feats["steps_total"] = float(step.steps_total)
    feats["cadence_spm"] = float(step.cadence_spm)

    # Knee flexion angles (deg)
    knee = compute_knee_angles(joint_trajectories, angle_convention="flexion")
    feats["knee_left_mean"] = _nanmean(knee.get("left", np.array([])))
    feats["knee_right_mean"] = _nanmean(knee.get("right", np.array([])))
    feats["knee_flexion_range"] = _flexion_range(knee)

    # Hip / pelvic orientation (deg)
    hip_orient = compute_hip_orientation(joint_trajectories)
    feats["hip_orient_mean_abs"] = _nanmean(np.abs(hip_orient))

    # Turning velocity (deg/s, absolute)
    turning = compute_turning_velocity(joint_trajectories, absolute=True)
    feats["turning_mean_abs"] = _nanmean(turning)

    # midHip speed (m/s)
    mh_mean, mh_max = _midhip_speed_mps(joint_trajectories)
    feats["midhip_speed_mean"] = mh_mean
    feats["midhip_speed_max"] = mh_max

    return feats


def extract_event_features(
    jsonl_path: str,
    match_id: str,
    event_index: int,
    row: Dict[str, Any],
    team_map: Dict[int, int],
    offsets: Optional[np.ndarray],
    distance_lookup: Optional[Dict[int, np.ndarray]] = None,
    zone_lookup: Optional[Dict[int, np.ndarray]] = None,
    accel_lookup: Optional[Dict[int, np.ndarray]] = None,
    speed_lookup: Optional[Dict[int, np.ndarray]] = None,
    turn_radius_xy_lookup: Optional[Dict[int, np.ndarray]] = None,
    turn_speed_deg_s_lookup: Optional[Dict[int, np.ndarray]] = None,
    position_map: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """Extract kinematics only for the actor tagged in the event window.

    Restricts extraction strictly to target_player_id = int(row["player_id"]),
    eliminating background walking/jogging noise from passive bystanders.

    ``distance_lookup`` / ``zone_lookup`` / ``accel_lookup`` /
    ``speed_lookup`` / ``turn_radius_xy_lookup`` / ``turn_speed_deg_s_lookup``
    are the O(1) per-player workload tables from tracking_workload.py
    (cumulative distance, per-speed-zone minutes, per-frame tangential
    acceleration, per-frame smoothed speed, per-frame planar turning radius,
    and per-frame course-turn speed); cumulative values are attached at the
    event's start frame, window metrics over [frame_start, frame_end] —
    NaN when unavailable.
    """
    target_player_id = row.get("player_id")
    if target_player_id is None:
        return []
    try:
        pid = int(target_player_id)
    except (ValueError, TypeError):
        return []

    raw_pos = row.get("player_position")
    if isinstance(raw_pos, str) and raw_pos.strip():
        player_position: Optional[str] = raw_pos.strip()
    elif position_map is not None:
        player_position = position_map.get(pid)
    else:
        player_position = None

    if player_position in EXCLUDED_POSITIONS:
        return []
    if player_position is not None:
        player_position = POSITION_MERGE_MAP.get(player_position, player_position)

    start_frame = int(row["frame_start"])
    end_frame = int(row["frame_end"])
    num_frames = end_frame - start_frame + 1

    # The events CSV lives on the 10 fps tracking timeline; the pose jsonl is
    # 25 fps (pose_frame = 2.5 × tracking_frame, see LOAD_POSE_DATA_FPS_FIX.md).
    # Convert the event window to pose-file indices so load_pose_data() reads
    # the correct wall-clock window. A 0.5-frame rounding at odd tracking
    # frames is ≤ 20 ms of pose time and negligible.
    pose_start = int(round(start_frame * POSE_PER_TRACKING))
    pose_num_frames = int(round(num_frames * POSE_PER_TRACKING))

    data = load_pose_data(
        jsonl_path,
        start_frame=pose_start,
        num_frames=pose_num_frames,
        player_id=pid,
        all_players=False,
        max_error_cm=MAX_ERROR_CM,
        offsets=offsets,
    )

    jt = data.get("joint_trajectories")
    if not jt:
        return []

    cov = _coverage_single(jt)
    if np.isnan(cov) or cov <= 0.0:
        return []

    feats = compute_player_features(jt)

    event_subtype = str(row.get("event_subtype", "") or "")
    duration_s = float(row.get("duration", 0.0) or 0.0)
    minute_start = float(row.get("minute_start", 0.0) or 0.0)
    period = int(row.get("period", 0) or 0)

    # Cumulative distance at event start frame (NaN if unavailable).
    cum_total_distance_m = get_cum_distance(distance_lookup, pid, start_frame) \
        if distance_lookup is not None else float("nan")

    # Cumulative speed-zone minutes at the event start frame
    # (NaN when the table is unavailable).
    zone_metrics = (
        get_cum_speed_zone_minutes(zone_lookup, pid, start_frame)
        if zone_lookup is not None
        else {name: float("nan") for name in SPEED_ZONE_NAMES}
    )

    # Peak tangential acceleration / deceleration (positive magnitude) over
    # the event window, from the tracking-extrapolated per-frame series
    # (NaN when unavailable).
    peak_accel_mps2, peak_decel_mps2 = (
        get_peak_accel_decel(accel_lookup, pid, start_frame, end_frame)
        if accel_lookup is not None
        else (float("nan"), float("nan"))
    )

    # Peak smoothed speed over the event window (NaN when unavailable).
    peak_speed_mps = (
        get_peak_speed_mps(speed_lookup, pid, start_frame, end_frame)
        if speed_lookup is not None
        else float("nan")
    )

    # Min/max planar turning radius over the event window (NaN when no
    # frame in the window has a valid turn — below the speed gate or
    # straight running).
    min_turn_radius_xy_m, max_turn_radius_xy_m = (
        get_turn_radius_xy_m(turn_radius_xy_lookup, pid, start_frame, end_frame)
        if turn_radius_xy_lookup is not None
        else (float("nan"), float("nan"))
    )

    # Mean/max absolute course-turn speed (deg/s) over the event window,
    # computed at all speeds (NaN when no valid frames in the window).
    course_turn_speed_mean_deg_s, course_turn_speed_max_deg_s = (
        get_turn_speed_deg_s(turn_speed_deg_s_lookup, pid, start_frame, end_frame)
        if turn_speed_deg_s_lookup is not None
        else (float("nan"), float("nan"))
    )

    # -- Mean+max tracking aggregations (consistent with pose feature pattern) --
    speed_mean_mps, speed_max_mps = _tracking_mean_max(
        speed_lookup, pid, start_frame, end_frame,
    )
    accel_mean_mps2, accel_max_mps2 = _tracking_abs_mean_max(
        accel_lookup, pid, start_frame, end_frame,
    )
    turn_radius_mean_m, turn_radius_min_m = _tracking_mean_min(
        turn_radius_xy_lookup, pid, start_frame, end_frame,
    )
    turn_speed_mean_deg_s, turn_speed_max_deg_s = _tracking_mean_max(
        turn_speed_deg_s_lookup, pid, start_frame, end_frame,
    )

    return [{
        "match_id": match_id,
        "player_id": pid,
        "team_id": team_map.get(pid),
        "player_position": player_position,
        "event_index": event_index,
        "period": period,
        "minute_start": minute_start,
        "cum_total_distance_m": cum_total_distance_m,
        "cum_min_jog": zone_metrics["jog"],
        "cum_min_run": zone_metrics["run"],
        "cum_min_hsr": zone_metrics["hsr"],
        "cum_min_sprint": zone_metrics["sprint"],
        "peak_accel_mps2": peak_accel_mps2,
        "peak_decel_mps2": peak_decel_mps2,
        "peak_speed_mps": peak_speed_mps,
        "min_turn_radius_xy_m": min_turn_radius_xy_m,
        "max_turn_radius_xy_m": max_turn_radius_xy_m,
        "course_turn_speed_mean_deg_s": course_turn_speed_mean_deg_s,
        "course_turn_speed_max_deg_s": course_turn_speed_max_deg_s,
        "speed_mean_mps": speed_mean_mps,
        "speed_max_mps": speed_max_mps,
        "accel_mean_mps2": accel_mean_mps2,
        "accel_max_mps2": accel_max_mps2,
        "turn_radius_mean_m": turn_radius_mean_m,
        "turn_radius_min_m": turn_radius_min_m,
        "turn_speed_mean_deg_s": turn_speed_mean_deg_s,
        "turn_speed_max_deg_s": turn_speed_max_deg_s,
        "duration_s": duration_s,
        "event_subtype": event_subtype,
        "start_frame": start_frame,
        "num_frames": num_frames,
        "coverage": cov,
        **feats,
    }]


def build_features_for_match(
    match_id: str,
    root_dir: str,
    raw_dir: str,
    force_rebuild_index: bool = False,
    event_type_id: Optional[int] = 1,
) -> pl.DataFrame:
    """Stream-extract features for events in one match.

    Args:
        event_type_id: If set, only events with this type are used (defaults to 1 for
            off_ball_run). If None, all event types are included.
    """
    if match_id not in MATCH_IDS:
        raise ValueError(f"Match {match_id} is not in the allowed set {MATCH_IDS}")

    jsonl_path = os.path.join(raw_dir, f"{match_id}.jsonl")
    events_path = os.path.join(
        root_dir, "opendata", "data", "matches", match_id, f"{match_id}_dynamic_events.csv"
    )

    team_map = load_player_team_map(root_dir, match_id)
    position_map = load_player_position_map(root_dir, match_id)

    offsets = get_line_offsets(jsonl_path, cache_dir=DATALOAD_CACHE, force_rebuild=force_rebuild_index)

    # Precompute workload lookups (cumulative distance, speed-zone minutes,
    # per-frame tangential acceleration, per-frame smoothed speed,
    # per-frame turning radius and course turn speed) for fast O(1) query
    # per event.
    workload_tables = get_or_build_workload_tables(
        match_id=match_id,
        root_dir=root_dir,
    )
    distance_lookup = workload_tables["distance"]
    zone_lookup = workload_tables["zones"]
    accel_lookup = workload_tables["accel"]
    speed_lookup = workload_tables["speed"]
    turn_radius_xy_lookup = workload_tables["turn_radius_xy"]
    turn_speed_deg_s_lookup = workload_tables["turn_speed_deg_s"]

    # Read events lazily with Polars; optionally filter by event_type_id.
    events = pl.read_csv(events_path)
    if event_type_id is not None:
        events = events.filter(pl.col("event_type_id") == event_type_id)
    off_ball = events.sort("frame_start")

    all_rows: List[Dict[str, Any]] = []
    for event_index, row in enumerate(off_ball.iter_rows(named=True)):
        rows = extract_event_features(
            jsonl_path, match_id, event_index, row, team_map, offsets,
            distance_lookup=distance_lookup,
            zone_lookup=zone_lookup,
            accel_lookup=accel_lookup,
            speed_lookup=speed_lookup,
            turn_radius_xy_lookup=turn_radius_xy_lookup,
            turn_speed_deg_s_lookup=turn_speed_deg_s_lookup,
            position_map=position_map,
        )
        all_rows.extend(rows)

    if not all_rows:
        return pl.DataFrame()

    df = pl.DataFrame(all_rows)
    # Stable, indexed key order.
    df = df.sort(["match_id", "player_id", "event_index"])
    return df


def persist_features(df: pl.DataFrame, match_id: str) -> str:
    os.makedirs(FEATURES_CACHE, exist_ok=True)
    out_path = os.path.join(FEATURES_CACHE, f"{match_id}_fatigue_features.parquet")
    df.write_parquet(out_path)
    return out_path

def main() -> None:
    """Build features for both pose-enabled matches and persist to Parquet.

    This is the standalone entry point for feature engineering. The Phase 2
    hierarchical Bayesian model (PyMC) lives in fatigue_prediction.py and is
    run separately by calling its ``main()``.
    """
    os.makedirs(FEATURES_CACHE, exist_ok=True)

    for match_id in MATCH_IDS:
        print(f"[*] Building fatigue features for match {match_id} ...")
        df = build_features_for_match(
            match_id,
            root_dir=_ROOT,
            raw_dir=os.path.join(_ROOT, "raw"),
            event_type_id=1,
        )
        if df.is_empty():
            print(f"[!] No feature rows produced for match {match_id}")
            continue
        out_path = persist_features(df, match_id)
        print(f"[✓] Wrote {len(df):,} feature rows -> {out_path}")

    print("[*] Feature engineering complete.")


if __name__ == "__main__":
    main()



