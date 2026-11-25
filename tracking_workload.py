"""
SkillCorner Analytics Cup 2 — Cumulative Workload (Distance, Speed-Zone Minutes, Acceleration, Smoothed Speed, Turning Radius & Turn Speed)
==========================================================================================================================================

Streams 10 fps tracking data and accumulates per-player cumulative distance
covered, cumulative minutes spent in each SkillCorner speed zone, per-frame
tangential acceleration, per-frame smoothed speed, per-frame planar turning
radius, and per-frame
absolute course-turn speed, with
discontinuity/outlier filtering. Results are
cached to a single consolidated ``<match_id>_workload.parquet`` and exposed as
dense frame-indexed NumPy arrays for O(1) lookup in feature_eng.py.

Speed zones (end-exclusive, km/h):
  jogging  <= 14 km/h
  running  15-19 km/h
  HSR      20-24 km/h
  sprint   >= 25 km/h

Acceleration (tangential / speed-based):
  Per valid step a gap-average speed is recorded, smoothed with a centered
  5-frame NaN-aware moving average (windows never bridge run boundaries, so
  invalid steps, period transitions and detection gaps break the series), and
  acceleration is the first difference of smoothed speed over time. Frames with
  |accel| > DEFAULT_MAX_ACCEL_MPS2 (9 m/s²) are treated as outliers and set to
  NaN. Acceleration is NOT forward-filled in the dense lookup arrays — absent
  or invalid frames remain NaN.

Smoothed speed:
  The same centered 5-frame NaN-aware smoothed speed series that feeds
  acceleration is cached per frame as ``speed_mps`` (stored for every frame
  with a valid step, including run edges where the smoothing window is
  clipped). It is NOT forward-filled — absent or invalid frames remain NaN.

Turning radius (planar, x/y):
  The x and y position series of every valid step is smoothed with the same
  centered 5-frame NaN-aware moving average (never bridging run boundaries).
  Per interior frame, v and heading theta are derived from the smoothed
  positions, angular velocity omega from the unwrapped heading differences, and
  R = v / |omega|. R is only computed when v >= DEFAULT_MIN_SPEED_TO_CALC_TURN_MPS
  (4.17 m/s, 15 km/h — the SkillCorner jogging boundary); below that, heading is
  noise and R is set to NaN. Straight running (|omega| below a small numerical
  floor, or R > MAX_TURN_RADIUS_XY_M = 100 m) is also NaN. Turn radius is NOT
  forward-filled.

Course turn speed (planar, x/y):
  The absolute value of omega, reported in degrees/s. Unlike the radius this
  is computed at all speeds (a stationary player turning into a run is a
  genuine turning effort). Frames are NaN only where the heading is
  unreliable (smoothed v < DEFAULT_TURN_SPEED_FLOOR_MPS = 0.3 m/s), where
  |omega| exceeds DEFAULT_MAX_TURN_SPEED_DEG_S = 900 deg/s (interpolation-kink
  artifact), or without full smoothing-window support. Turn speed is NOT
  forward-filled.

Filtering rules (see FEATURE_ENG_DISTANCE_METRIC.md §3.2):
  1. Period transition boundary — no accumulation across period changes.
  2. Maximum frame gap — skip steps spanning > max_gap_frames.
  3. Anti-teleportation — reject steps faster than max_speed_mps.
  4. Substitute baseline — first detection starts at 0.0 m / 0.0 min.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import polars as pl

_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MAX_SPEED_MPS: float = 12.0
DEFAULT_MAX_GAP_FRAMES: int = 20
DEFAULT_MAX_ACCEL_MPS2: float = 9.0  # |a| above this is an outlier -> NaN
DEFAULT_MIN_SPEED_TO_CALC_TURN_MPS: float = 4.17  # 15 km/h — SkillCorner jogging boundary
DEFAULT_TURN_SPEED_FLOOR_MPS: float = 0.3  # below this the heading is unreliable -> NaN
DEFAULT_MAX_TURN_SPEED_DEG_S: float = 900.0  # |turn speed| above this is an artifact -> NaN
MAX_TURN_RADIUS_XY_M: float = 100.0  # above this it is straight running, not a turn -> NaN
OMEGA_EPS: float = 1e-6  # |omega| below this is numerically straight -> R = NaN
DT_SECONDS: float = 0.1  # 10 fps -> 0.1 s per frame
SMOOTH_WINDOW_FRAMES: int = 5  # centered NaN-aware moving average window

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

# Consolidated workload cache schema (single Parquet, one row per player-frame).
WORKLOAD_COLUMNS: Tuple[str, ...] = (
    "match_id",
    "player_id",
    "frame",
    "period",
    "cum_total_distance_m",
    *SPEED_ZONE_COLUMNS,
    "accel_mps2",
    "speed_mps",
    "turn_radius_xy_m",
    "turn_speed_deg_s",
)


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


def _speed_and_accel_series(
    step_list: List[Tuple[int, float]],
    size: int,
    max_accel_mps2: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-frame smoothed speed and tangential acceleration.

    ``step_list`` holds ``(frame, speed)`` for every checked step, in order;
    speeds rejected by the anti-teleportation filter are stored as NaN so they
    break (never bridge) runs. Returns a pair of dense float64 arrays of
    length ``size``: the centered 5-frame NaN-aware smoothed speed (stored
    for every valid frame, including clipped run edges) and the acceleration
    (first difference of smoothed speed over time, NaN where |a| exceeds
    ``max_accel_mps2`` or undefined).
    """
    speed = np.full(size, np.nan, dtype=np.float64)
    accel = np.full(size, np.nan, dtype=np.float64)
    if len(step_list) < 1:
        return speed, accel

    v = np.full(size, np.nan, dtype=np.float64)
    for frame, spd in step_list:
        v[frame] = spd

    half = SMOOTH_WINDOW_FRAMES // 2
    valid_idx = np.flatnonzero(~np.isnan(v))
    if len(valid_idx) < 1:
        return speed, accel
    # Runs of consecutive frames (delta == 1) with a valid speed.
    runs = np.split(valid_idx, np.flatnonzero(np.diff(valid_idx) > 1) + 1)

    for run in runs:
        vv = v[run]
        # Centered moving average; window is clipped at run boundaries so it
        # never bridges invalid steps / period transitions / detection gaps.
        ws = np.empty(len(run), dtype=np.float64)
        for j in range(len(run)):
            lo = max(0, j - half)
            hi = min(len(run), j + half + 1)
            ws[j] = vv[lo:hi].mean()
        speed[run] = ws
        if len(run) < 2:
            continue
        dt = np.diff(run).astype(np.float64) * DT_SECONDS
        a = np.diff(ws) / dt
        a[np.abs(a) > max_accel_mps2] = np.nan
        accel[run[1:]] = a
    return speed, accel


def _accel_series(
    step_list: List[Tuple[int, float]],
    size: int,
    max_accel_mps2: float,
) -> np.ndarray:
    """Per-frame tangential acceleration; see ``_speed_and_accel_series``."""
    _, accel = _speed_and_accel_series(step_list, size, max_accel_mps2)
    return accel


def _centered_move_average(values: np.ndarray, half: int) -> np.ndarray:
    """Centered moving average, clipped at array edges (inputs are finite)."""
    out = np.empty(len(values), dtype=np.float64)
    for j in range(len(values)):
        lo = max(0, j - half)
        hi = min(len(values), j + half + 1)
        out[j] = values[lo:hi].mean()
    return out


def _turn_xy_series(
    positions: List[Tuple[int, float, float]],
    size: int,
    min_speed_to_calc_turn_mps: float,
    max_turn_radius_xy_m: float = MAX_TURN_RADIUS_XY_M,
    turn_speed_floor_mps: float = DEFAULT_TURN_SPEED_FLOOR_MPS,
    max_turn_speed_deg_s: float = DEFAULT_MAX_TURN_SPEED_DEG_S,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-frame planar (x/y) turn kinematics for one player.

    ``positions`` holds ``(frame, x, y)`` for every *valid* step, in order;
    invalid (anti-teleport-rejected) steps are absent so runs never bridge
    them. Returns a dense float64 pair of arrays of length ``size``:

    ``radius`` — turning radius (m). NaN where smoothed speed is below
    ``min_speed_to_calc_turn_mps``, on a straight line (|omega| < OMEGA_EPS
    or R > ``max_turn_radius_xy_m``), or in runs too short to difference twice.

    ``turn_speed_deg_s`` — absolute angular speed of the course heading
    (degrees/s). Computed at all speeds, unlike ``radius``; NaN only where
    smoothed speed is below ``turn_speed_floor_mps`` (heading unreliable),
    above ``max_turn_speed_deg_s`` (interpolation-kink artifact), or in runs
    too short to difference twice.

    Both arrays are NaN for frames without full (unclipped) smoothing-window
    support, and neither is forward-filled.
    """
    radius = np.full(size, np.nan, dtype=np.float64)
    turn_speed = np.full(size, np.nan, dtype=np.float64)
    if len(positions) < 3:
        # Need at least two headings (>= 3 smoothed points) to get omega.
        return radius, turn_speed

    xs = np.full(size, np.nan, dtype=np.float64)
    ys = np.full(size, np.nan, dtype=np.float64)
    for frame, x, y in positions:
        xs[frame] = x
        ys[frame] = y

    half = SMOOTH_WINDOW_FRAMES // 2
    valid_idx = np.flatnonzero(~np.isnan(xs) & ~np.isnan(ys))
    if len(valid_idx) < 3:
        return radius, turn_speed
    # Runs of consecutive frames (delta == 1) with a valid position.
    runs = np.split(valid_idx, np.flatnonzero(np.diff(valid_idx) > 1) + 1)

    for run in runs:
        if len(run) < 3:
            continue
        xs_s = _centered_move_average(xs[run], half)
        ys_s = _centered_move_average(ys[run], half)

        d_frames = np.diff(run).astype(np.float64)
        dt = d_frames * DT_SECONDS
        dx = np.diff(xs_s)
        dy = np.diff(ys_s)
        v = np.hypot(dx, dy) / dt          # speed at frames run[1:]
        theta = np.arctan2(dy, dx)          # heading at frames run[1:]
        theta_u = np.unwrap(theta)

        # Angular velocity between consecutive headings -> frames run[2:].
        d_theta = np.diff(theta_u)
        dt2 = d_frames[1:] * DT_SECONDS
        omega = d_theta / dt2
        omega_deg = np.abs(omega) * (180.0 / np.pi)
        v2 = v[1:]                          # speed at frames run[2:]

        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(v2 < min_speed_to_calc_turn_mps, np.nan, v2 / np.abs(omega))
        r = np.where(np.abs(omega) < OMEGA_EPS, np.nan, r)
        r = np.where(r > max_turn_radius_xy_m, np.nan, r)  # straight -> NaN

        s = np.where(v2 < turn_speed_floor_mps, np.nan, omega_deg)
        s = np.where(omega_deg > max_turn_speed_deg_s, np.nan, s)  # artifact

        # Only keep values whose two headings both had full (unclipped)
        # smoothing-window support; clipped windows at run edges produce
        # spurious huge/tiny values.
        r_full = np.full_like(r, np.nan)
        s_full = np.full_like(s, np.nan)
        lo_i = half
        hi_i = len(theta) - 2 - half  # inclusive
        if hi_i >= lo_i:
            r_full[lo_i : hi_i + 1] = r[lo_i : hi_i + 1]
            s_full[lo_i : hi_i + 1] = s[lo_i : hi_i + 1]
        radius[run[2:]] = r_full
        turn_speed[run[2:]] = s_full
    return radius, turn_speed


def compute_match_workload(
    tracking_jsonl_path: str,
    match_id: str,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    max_gap_frames: int = DEFAULT_MAX_GAP_FRAMES,
    max_accel_mps2: float = DEFAULT_MAX_ACCEL_MPS2,
    min_speed_to_calc_turn_mps: float = DEFAULT_MIN_SPEED_TO_CALC_TURN_MPS,
    max_turn_radius_xy_m: float = MAX_TURN_RADIUS_XY_M,
    turn_speed_floor_mps: float = DEFAULT_TURN_SPEED_FLOOR_MPS,
    max_turn_speed_deg_s: float = DEFAULT_MAX_TURN_SPEED_DEG_S,
) -> pl.DataFrame:
    """Stream a 10 fps tracking jsonl and accumulate workload per player.

    Single pass over the file. Returns a Polars DataFrame with columns:
    ['match_id', 'player_id', 'frame', 'period', 'cum_total_distance_m',
     'cum_min_jog', 'cum_min_run', 'cum_min_hsr', 'cum_min_sprint',
     'accel_mps2', 'speed_mps', 'turn_radius_xy_m', 'turn_speed_deg_s']

    ``accel_mps2`` is the per-frame tangential (speed-based) acceleration from
    a smoothed speed series; NaN where undefined or an outlier.
    ``speed_mps`` is the per-frame smoothed speed (same 5-frame moving
    average that feeds acceleration); NaN where no valid step.
    ``turn_radius_xy_m`` is the per-frame planar turning radius, computed only
    when the smoothed speed is >= ``min_speed_to_calc_turn_mps``; NaN where
    undefined or on a straight line.
    ``turn_speed_deg_s`` is the per-frame absolute angular speed of the
    course heading in degrees/s, computed at all speeds; NaN where the
    heading is unreliable or an artifact. See module docstring for details.
    """
    player_state: Dict[int, dict] = {}
    steps: Dict[int, List[Tuple[int, float]]] = {}
    positions: Dict[int, List[Tuple[int, float, float]]] = {}
    records = {
        "match_id": [],
        "player_id": [],
        "frame": [],
        "period": [],
        "cum_total_distance_m": [],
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
                frame_idx_int = int(frame_idx)

                if pid not in player_state:
                    # First detection: substitute baseline, cum_dist starts at 0.0
                    player_state[pid] = {
                        "cum_dist": 0.0,
                        "cum_zone_min": [0.0, 0.0, 0.0, 0.0],
                        "prev_xy": (float(x), float(y)),
                        "prev_frame": frame_idx_int,
                        "prev_period": period,
                    }
                    steps.setdefault(pid, [])
                    positions.setdefault(pid, [])
                else:
                    st = player_state[pid]
                    prev_xy = st["prev_xy"]
                    prev_frame = st["prev_frame"]
                    prev_period = st["prev_period"]

                    if (
                        prev_xy is not None
                        and prev_period == period
                        and (frame_idx_int - prev_frame) <= max_gap_frames
                    ):
                        dx = float(x) - prev_xy[0]
                        dy = float(y) - prev_xy[1]
                        step_dist = float(np.hypot(dx, dy))
                        dt = (frame_idx_int - prev_frame) * DT_SECONDS
                        speed = step_dist / dt if dt > 0 else 0.0
                        steps[pid].append(
                            (frame_idx_int, speed if speed <= max_speed_mps else float("nan"))
                        )
                        if speed <= max_speed_mps:
                            positions[pid].append((frame_idx_int, float(x), float(y)))
                            st["cum_dist"] += step_dist
                            zone = _zone_of(speed)
                            st["cum_zone_min"][zone] += dt / 60.0

                    st["prev_xy"] = (float(x), float(y))
                    st["prev_frame"] = frame_idx_int
                    st["prev_period"] = period

                records["match_id"].append(match_id)
                records["player_id"].append(pid)
                records["frame"].append(frame_idx_int)
                records["period"].append(period)
                st = player_state[pid]
                records["cum_total_distance_m"].append(st["cum_dist"])
                cum = st["cum_zone_min"]
                for zone_i, col in enumerate(SPEED_ZONE_COLUMNS):
                    records[col].append(cum[zone_i])

    if not records["frame"]:
        return pl.DataFrame({col: [] for col in WORKLOAD_COLUMNS})

    # Post-process: per-frame acceleration and turn kinematics per player,
    # then align to records.
    max_frame = max(records["frame"])
    size = max_frame + 1
    speed_accel_arrays: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        pid: _speed_and_accel_series(step_list, size, max_accel_mps2)
        for pid, step_list in steps.items()
    }
    speed_arrays: Dict[int, np.ndarray] = {
        pid: pair[0] for pid, pair in speed_accel_arrays.items()
    }
    accel_arrays: Dict[int, np.ndarray] = {
        pid: pair[1] for pid, pair in speed_accel_arrays.items()
    }
    turn_arrays: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        pid: _turn_xy_series(
            pos_list,
            size,
            min_speed_to_calc_turn_mps,
            max_turn_radius_xy_m,
            turn_speed_floor_mps,
            max_turn_speed_deg_s,
        )
        for pid, pos_list in positions.items()
    }
    turn_radius_arrays: Dict[int, np.ndarray] = {
        pid: pair[0] for pid, pair in turn_arrays.items()
    }
    turn_speed_arrays: Dict[int, np.ndarray] = {
        pid: pair[1] for pid, pair in turn_arrays.items()
    }
    nan_arr = np.full(size, np.nan, dtype=np.float64)
    records["accel_mps2"] = [
        float(accel_arrays.get(pid, nan_arr)[frame])
        for pid, frame in zip(records["player_id"], records["frame"])
    ]
    records["speed_mps"] = [
        float(speed_arrays.get(pid, nan_arr)[frame])
        for pid, frame in zip(records["player_id"], records["frame"])
    ]
    records["turn_radius_xy_m"] = [
        float(turn_radius_arrays.get(pid, nan_arr)[frame])
        for pid, frame in zip(records["player_id"], records["frame"])
    ]
    records["turn_speed_deg_s"] = [
        float(turn_speed_arrays.get(pid, nan_arr)[frame])
        for pid, frame in zip(records["player_id"], records["frame"])
    ]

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


def get_peak_accel_decel(
    lookup: Dict[int, np.ndarray],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """Peak tangential acceleration / deceleration over an event window.

    ``lookup`` is the dense per-frame acceleration table (NaN where undefined).
    Returns ``(peak_accel_mps2, peak_decel_mps2)`` where ``peak_decel_mps2`` is
    reported as a positive magnitude (>= 0) — the magnitude of the strongest
    deceleration in the window, clipped at 0. Both values are NaN when the
    player is missing or the window contains no valid acceleration frames.
    """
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
    peak_accel = float(np.nanmax(window))
    peak_decel = float(max(0.0, -np.nanmin(window)))
    return peak_accel, peak_decel


def get_peak_speed_mps(
    lookup: Dict[int, np.ndarray],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> float:
    """Peak smoothed speed over an event window.

    ``lookup`` is the dense per-frame smoothed-speed table (NaN where
    undefined). Returns the window ``nanmax`` in m/s, or NaN when the
    player is missing or the window contains no valid frames.
    """
    arr = lookup.get(player_id)
    if arr is None:
        return float("nan")
    s = max(0, int(start_frame))
    e = min(int(end_frame), len(arr) - 1)
    if e < s:
        return float("nan")
    window = arr[s : e + 1]
    if np.all(np.isnan(window)):
        return float("nan")
    return float(np.nanmax(window))


def get_turn_radius_xy_m(
    lookup: Dict[int, np.ndarray],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """Min/max planar turning radius over an event window.

    ``lookup`` is the dense per-frame turn-radius table (NaN where undefined:
    below the speed gate, on straight line, or in invalid runs).
    Returns ``(min_turn_radius_xy_m, max_turn_radius_xy_m)`` where ``min`` is
    the tightest genuine turn in the window and ``max`` the widest one.
    Both are NaN when the player is missing or the window contains no valid
    turning frames.
    """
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
    return float(np.nanmin(window)), float(np.nanmax(window))


def get_turn_speed_deg_s(
    lookup: Dict[int, np.ndarray],
    player_id: int,
    start_frame: int,
    end_frame: int,
) -> Tuple[float, float]:
    """Mean/max absolute course-turn speed over an event window.

    ``lookup`` is the dense per-frame turn-speed table (degrees/s, NaN-filled,
    never forward-filled). Returns ``(mean_turn_speed_deg_s,
    max_turn_speed_deg_s)`` — NaN-aware mean/max over the window, or a NaN
    pair when the player is missing or the window contains no valid frames.
    """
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


def _last_valid_source_indices(
    size: int, frames: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """For each frame position, the index of the latest valid source frame.

    ``frames`` must be sorted ascending and ``valid`` is a same-length boolean
    mask selecting source frames. Entries are -1 before the first valid frame.
    Vectorising this avoids a Python-level loop over every frame per player.
    """
    is_source = np.zeros(size, dtype=np.int64)
    is_source[frames[valid]] = 1
    return np.maximum.accumulate(np.where(is_source == 1, np.arange(size), -1))


def _dense_distance_lookup(
    df: pl.DataFrame, size: int
) -> Dict[int, np.ndarray]:
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        frames = group["frame"].to_numpy().astype(np.int64)
        dists = group["cum_total_distance_m"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        frames = frames[order]
        dists = dists[order]

        # values[0] is the pre-first-detection baseline of 0.0 m and
        # values[f + 1] is the distance recorded at frame f. Carrying the last
        # valid source index forward gives the same result as a per-frame loop:
        # substitute baseline before first detection, forward-fill afterwards.
        last = _last_valid_source_indices(size, frames, ~np.isnan(dists))
        values = np.zeros(size + 1, dtype=np.float64)
        values[frames + 1] = dists
        lookup[pid_int] = values[last + 1]
    return lookup


def _dense_zone_lookup(
    df: pl.DataFrame, size: int, n_zones: int
) -> Dict[int, np.ndarray]:
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        frames = group["frame"].to_numpy().astype(np.int64)
        zone_mat = group.select(SPEED_ZONE_COLUMNS).to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        frames = frames[order]
        zone_mat = zone_mat[order]

        # values[0] is the pre-first-detection baseline of 0.0 min and
        # values[f + 1] holds the zone minutes at frame f. All zones move
        # together, so checking the first zone column suffices for validity.
        last = _last_valid_source_indices(size, frames, ~np.isnan(zone_mat[:, 0]))
        values = np.zeros((size + 1, n_zones), dtype=np.float64)
        values[frames + 1] = zone_mat
        lookup[pid_int] = values[last + 1]
    return lookup


def _dense_accel_lookup(
    df: pl.DataFrame, size: int
) -> Dict[int, np.ndarray]:
    # Acceleration is NOT forward-filled: absent/invalid frames stay NaN.
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full(size, np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        accels = group["accel_mps2"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        arr[frames[order]] = accels[order]
        lookup[pid_int] = arr
    return lookup


def _dense_speed_mps_lookup(
    df: pl.DataFrame, size: int
) -> Dict[int, np.ndarray]:
    # Smoothed speed is NOT forward-filled: absent/invalid frames stay NaN.
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full(size, np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        speeds = group["speed_mps"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        arr[frames[order]] = speeds[order]
        lookup[pid_int] = arr
    return lookup


def _dense_turn_radius_xy_lookup(
    df: pl.DataFrame, size: int
) -> Dict[int, np.ndarray]:
    # Turn radius is NOT forward-filled: absent/invalid frames stay NaN.
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full(size, np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        radii = group["turn_radius_xy_m"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        arr[frames[order]] = radii[order]
        lookup[pid_int] = arr
    return lookup


def _dense_turn_speed_deg_s_lookup(
    df: pl.DataFrame, size: int
) -> Dict[int, np.ndarray]:
    # Turn speed is NOT forward-filled: absent/invalid frames stay NaN.
    lookup: Dict[int, np.ndarray] = {}
    for group_key, group in df.group_by("player_id"):
        pid_int = int(group_key[0])
        arr = np.full(size, np.nan, dtype=np.float64)
        frames = group["frame"].to_numpy().astype(np.int64)
        speeds = group["turn_speed_deg_s"].to_numpy().astype(np.float64)
        order = np.argsort(frames, kind="stable")
        arr[frames[order]] = speeds[order]
        lookup[pid_int] = arr
    return lookup


def get_or_build_workload_tables(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Load cached workload table if available, else compute and cache.

    Returns a dict with six O(1) player_id -> dense array mappings:
      ``distance``: shape (max_frame + 1,), cumulative distance in metres,
                    forward-filled, 0.0 before first detection (substitute baseline).
      ``zones``:    shape (max_frame + 1, 4), cumulative speed-zone minutes in
                    SPEED_ZONE_NAMES order, forward-filled, 0.0 before first detection.
      ``accel``:    shape (max_frame + 1,), tangential acceleration (m/s²),
                    NaN where unavailable/invalid — NOT forward-filled.
      ``speed``:    shape (max_frame + 1,), smoothed speed (m/s), the same
                    5-frame moving average that feeds acceleration;
                    NaN where unavailable/invalid — NOT forward-filled.
      ``turn_radius_xy``: shape (max_frame + 1,), planar turning radius (m),
                    only computed when smoothed speed >= 4.17 m/s and
                    R <= MAX_TURN_RADIUS_XY_M (100 m); NaN elsewhere —
                    NOT forward-filled.
      ``turn_speed_deg_s``: shape (max_frame + 1,), absolute course-turn
                    speed (degrees/s), computed at all speeds; NaN where the
                    heading is unreliable or an artifact — NOT forward-filled.

    Cached as ``.cache/workload/<match_id>_workload.parquet`` (long table,
    one row per player-frame). If a cached file is missing required columns
    (e.g. a legacy-format file), it is recomputed and overwritten.
    """
    cache_dir_abs = os.path.join(_ROOT, cache_dir)
    os.makedirs(cache_dir_abs, exist_ok=True)
    cache_path = os.path.join(cache_dir_abs, f"{match_id}_workload.parquet")

    tracking_path = _tracking_path(root_dir, match_id)

    if not force_rebuild and os.path.exists(cache_path):
        df = pl.read_parquet(cache_path)
        if not set(WORKLOAD_COLUMNS).issubset(df.columns):
            print(
                f"[*] Cached workload table {cache_path} is missing columns; "
                "recomputing."
            )
            df = compute_match_workload(tracking_path, match_id)
            df.write_parquet(cache_path)
    else:
        df = compute_match_workload(tracking_path, match_id)
        df.write_parquet(cache_path)

    if df.is_empty():
        return {"distance": {}, "zones": {}, "accel": {}, "speed": {},
                "turn_radius_xy": {}, "turn_speed_deg_s": {}}

    max_frame = int(df["frame"].max())
    size = max_frame + 1

    return {
        "distance": _dense_distance_lookup(df, size),
        "zones": _dense_zone_lookup(df, size, len(SPEED_ZONE_COLUMNS)),
        "accel": _dense_accel_lookup(df, size),
        "speed": _dense_speed_mps_lookup(df, size),
        "turn_radius_xy": _dense_turn_radius_xy_lookup(df, size),
        "turn_speed_deg_s": _dense_turn_speed_deg_s_lookup(df, size),
    }


def get_or_build_cumulative_distance_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Backward-compatible wrapper: returns only the cumulative-distance lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["distance"]


def get_or_build_speed_zone_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Backward-compatible wrapper: returns only the speed-zone minutes lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["zones"]


def get_or_build_acceleration_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Returns only the per-frame tangential acceleration lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["accel"]


def get_or_build_turn_radius_xy_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Returns only the per-frame planar turning-radius lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["turn_radius_xy"]


def get_or_build_speed_mps_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Returns only the per-frame smoothed-speed lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["speed"]


def get_or_build_turn_speed_deg_s_table(
    match_id: str,
    root_dir: str,
    cache_dir: str = ".cache/workload",
    force_rebuild: bool = False,
) -> Dict[int, np.ndarray]:
    """Returns only the per-frame course-turn speed lookup."""
    return get_or_build_workload_tables(
        match_id, root_dir, cache_dir=cache_dir, force_rebuild=force_rebuild
    )["turn_speed_deg_s"]
