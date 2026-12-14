"""
SkillCorner Analytics Cup 2 — Fatigue-Model Visualisation Library
================================================================

Plotting library for the hierarchical Bayesian fatigue model implemented in
``fatigue_model.py``.

Public plotting API:
  * ``plot_convergence_trace`` — save the posterior convergence trace plot.
  * ``plot_fatigue_shift``     — save the 3-panel fatigue-shift plot for a held-out event.
  * ``animate_holdout_shifts`` — animate those 3-panel plots across a minute range.

All generated figures are written to the ``visuals/`` folder in the repository
root (created if it does not already exist).

The animation can also be driven as a standalone script::

    python visualize.py --minute_start 40 --minute_end 60 --player_id 11897 \
        --trace_path model_data/fatigue_idata_full.nc \
        --feature_parquet .cache/features/1925299_fatigue_features.parquet \
                          .cache/features/1996435_fatigue_features.parquet \
        --output_format mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
import polars as pl
from scipy.signal import butter, filtfilt
from scipy.stats import gaussian_kde, mannwhitneyu

matplotlib.use("Agg")

import arviz as az  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from tracking_workload import (  # noqa: E402
    compute_match_workload,
    get_or_build_workload_tables,
)

_ROOT = os.path.dirname(os.path.abspath(__file__))
_VISUALS_DIR = os.path.join(_ROOT, "visuals")


def _visuals_path(filename: str) -> str:
    """Resolve ``filename`` into the ``visuals/`` output folder (created if missing)."""
    os.makedirs(_VISUALS_DIR, exist_ok=True)
    return os.path.join(_VISUALS_DIR, filename)


# Shared colour palette for the fatigue-shift figures.
_BASELINE_COL  = "#58a6ff"   # blue   — fresh / baseline
_EVENT_COL     = "#f78166"   # salmon — above-avg / fatigued direction
_FRESH_COL     = "#58a6ff"   # blue   — freshness contribution
_FATIGUE_COL   = "#f78166"   # salmon — fatigue contribution
_NEUTRAL_COL   = "#8b949e"   # neutral gray — baseline KDE
_LOADING_COL   = "#3fb950"   # green  — phi dots
_GRID_COL      = "#21262d"
_TEXT_COL      = "#c9d1d9"
_TITLE_COL     = "#e6edf3"
_BG_PANEL      = "#161b22"
_BG_FIG        = "#0d1117"

_DEFAULT_SUPTITLE = "SkillCorner Fatigue Model — Holdout Event Inference"

# Empirical hyperprior traces are re-read once per frame during animation;
# cache them by path so we don't parse multi-MB NetCDF files repeatedly.
_EMPIRICAL_TRACE_CACHE: Dict[str, Any] = {}


def _load_empirical_trace(path: str):
    """Load (and cache) a fitted trace used for empirical hyperprior stats."""
    if path not in _EMPIRICAL_TRACE_CACHE:
        try:
            _EMPIRICAL_TRACE_CACHE[path] = az.from_netcdf(path)
        except Exception:
            _EMPIRICAL_TRACE_CACHE[path] = None
    return _EMPIRICAL_TRACE_CACHE[path]


# ---------------------------------------------------------------------------
# Fatigue-shift inference & visualisation for the held-out event
# ---------------------------------------------------------------------------

def _compute_holdout_fatigue_factor(
    holdout_row: pl.DataFrame,
    model_inputs: Dict[str, Any],
    trace,
    feature_cols: List[str],
    train_mode: str = "full",
    joint: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (baseline_f, event_f) posterior samples for the held-out event.

    *Baseline* is the latent fatigue sampled from the global hyperprior
    at the held-out event's match progress (the prior predictive for a new,
    unseen event at that minute).

    *Event-adjusted* fatigue incorporates the held-out event's observed feature
    values via the posterior factor loadings (phi) and intercepts (lam):

        f_event = f_baseline + sum_k[ phi_k * (y_k_obs - lam_k) ] / sum_k[phi_k^2]

    This is the posterior least-squares projection of the observation onto the
    fatigue axis — essentially a likelihood-weighted update given the new data.

    Returns two flat 1-D arrays of posterior samples (n_chains * n_draws each).
    """
    # ---- posterior samples (flatten chain × draw) ----
    def _flat(da) -> np.ndarray:
        arr = np.asarray(da)
        return arr.reshape(-1, *arr.shape[2:])

    alpha_p = _flat(trace["alpha_p"])   # (S, n_players)
    beta_p  = _flat(trace["beta_p"])    # (S, n_players)
    phi     = _flat(trace["phi"])       # (S, n_features)
    lam     = _flat(trace["lam"])       # (S, n_features)

    # Match progress for the held-out event via normalized cumulative distance.
    if "cum_total_distance_m" in holdout_row.columns and holdout_row["cum_total_distance_m"][0] is not None:
        t = float(holdout_row["cum_total_distance_m"][0]) / 10000.0
    else:
        t = 0.5  # fallback: mid-match

    # ---- Baseline fatigue: prior predictive at time t ----
    # We draw from the global hyperprior: Normal(mu=0, sigma=1) for alpha,
    # Normal(mu=0, sigma=0.5) for beta.  If a previously fitted trace exists
    # under model_data/, use its posterior means as empirical-hyperprior
    # location/scale instead of the fixed defaults.  The trace search is
    # mode-aware: closest match first (same mode + joint-ness), then full-mode
    # traces, then same-mode other joint-ness, then remaining mode suffixes.
    S = alpha_p.shape[0]
    rng = np.random.default_rng(42)

    baseline_mu, baseline_sigma = 0.0, 1.0
    baseline_nu,  baseline_tau  = 0.0, 0.5

    joint_suffix = "_joint" if joint else ""
    mode_suffix = f"_{train_mode}"
    full_pool = ["_full_joint", "_full"] if joint else ["_full", "_full_joint"]
    same_mode_other_joint = f"{mode_suffix}{'_joint' if not joint else ''}"
    remaining = [s for s in ("_pose", "_pose_joint",
                             "_tracking", "_tracking_joint",
                             "_full", "_full_joint")]
    candidates, seen = [], set()
    for s in [f"{mode_suffix}{joint_suffix}", *full_pool, same_mode_other_joint, *remaining]:
        if s not in seen:
            seen.add(s)
            candidates.append(s)

    emperical_data = None
    for suffix in candidates:
        candidate = os.path.join(_ROOT, "model_data", f"fatigue_idata{suffix}.nc")
        if os.path.exists(candidate):
            emperical_data = _load_empirical_trace(candidate)
            if emperical_data is not None:
                break

    def _trace_var(data, name):
        """Fetch a posterior variable from either arviz >= 1.0's flat DataTree
        layout or the legacy grouped InferenceData layout."""
        try:
            return data[name]
        except Exception:
            return data["posterior"][name]

    if emperical_data is not None:
        try:
            mu_match_post    = _trace_var(emperical_data, "mu_match").values
            nu_match_post    = _trace_var(emperical_data, "nu_match").values
            sigma_match_post = _trace_var(emperical_data, "sigma_match").values
            tau_match_post   = _trace_var(emperical_data, "tau_match").values
            baseline_mu   = float(mu_match_post.mean())
            baseline_nu   = float(nu_match_post.mean())
            baseline_sigma = float(sigma_match_post.mean())
            baseline_tau  = float(tau_match_post.mean())
        except Exception:
            baseline_mu, baseline_sigma = 0.0, 1.0
            baseline_nu,  baseline_tau  = 0.0, 0.5

    # Add posterior mean position offset when available in the empirical trace or current trace.
    if "player_position" in holdout_row.columns and holdout_row["player_position"][0] is not None:
        pos_label = str(holdout_row["player_position"][0])
        for src in (emperical_data, trace):
            if src is None:
                continue
            try:
                da_a = _trace_var(src, "delta_alpha_pos")
                da_b = _trace_var(src, "delta_beta_pos")
                if "position" in da_a.coords:
                    pos_coords = [str(p) for p in da_a.coords["position"].values]
                else:
                    pos_coords = list(model_inputs.get("position_uniques", []))
                if pos_label in pos_coords:
                    p_idx = pos_coords.index(pos_label)
                    baseline_mu += float(da_a.values[..., p_idx].mean())
                    baseline_nu += float(da_b.values[..., p_idx].mean())
                    break
            except Exception:
                continue

    baseline_alpha = rng.normal(baseline_mu,   baseline_sigma,   size=S)
    baseline_beta  = rng.normal(baseline_nu,   baseline_tau,     size=S)
    baseline_f     = baseline_alpha + baseline_beta * t   # (S,)

    # ---- Event-adjusted fatigue ----
    # Standardize the held-out features using the training mean/std.
    y_mean = model_inputs["y_mean"]   # (n_features,)
    y_std  = model_inputs["y_std"]    # (n_features,)

    y_obs_raw = np.array(
        [float(holdout_row[col][0]) if holdout_row[col][0] is not None else np.nan
         for col in feature_cols],
        dtype=np.float64,
    )
    y_obs = (y_obs_raw - y_mean) / y_std  # (n_features,) standardised

    # For each posterior sample, project the observation onto the fatigue axis.
    # residual_k = y_obs_k - lam_k  =>  (S, n_features)
    residual = y_obs[None, :] - lam           # broadcast over samples

    # Projection weight: phi_k / sum(phi_k^2)
    phi_sq_sum = np.sum(phi ** 2, axis=1, keepdims=True)   # (S, 1)
    phi_sq_sum = np.where(phi_sq_sum == 0, 1.0, phi_sq_sum)

    # event_delta: how much the observed features shift the fatigue estimate
    event_delta = np.sum(phi * residual, axis=1) / phi_sq_sum[:, 0]  # (S,)

    # Combine with the global-prior baseline at this time.
    event_f = baseline_f + event_delta   # (S,)

    return baseline_f, event_f


def _feature_display_label(col: str, sep: str = "\n") -> str:
    """Short human-facing label for a feature column in the fatigue-shift plot."""
    if col.startswith("cum_min_"):
        return f"{col[len('cum_min_'):]} min"
    return col.replace("_mean", "").replace("_", sep)


def _style_ax(ax) -> None:
    """Apply the dark-theme styling shared by all fatigue-shift panels."""
    ax.set_facecolor(_BG_PANEL)
    ax.tick_params(colors=_TEXT_COL)
    ax.xaxis.label.set_color(_TEXT_COL)
    ax.yaxis.label.set_color(_TEXT_COL)
    ax.title.set_color(_TITLE_COL)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")


def _build_fatigue_shift_figure(
    include_speed_panel: bool = False,
    n_timeline_axes: int = 1,
):
    """Create the figure/axes used by the static and animated plots.

    When ``include_speed_panel`` is False (default for static plot), returns
    ``(fig, ax_kde, ax_feat, ax_cont, ax2)`` (size 24x6).

    When ``include_speed_panel`` is True (for animations), returns
    ``(fig, timeline_axes, ax_kde, ax_feat, ax_cont, ax2)`` (size 24x10), where
    ``timeline_axes`` is a list of ``max(1, n_timeline_axes)`` axes sharing the
    top panel's x-axis (base axis + ``twinx()`` axes stacked on the left), and
    the 3 fatigue-shift panels occupy the bottom row.
    """
    if not include_speed_panel:
        fig = plt.figure(figsize=(24, 6), facecolor=_BG_FIG)
        gs_outer = gridspec.GridSpec(
            1, 2, figure=fig, wspace=0.35, width_ratios=[2.4, 1.0]
        )
        gs_left = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=gs_outer[0], wspace=0.38, width_ratios=[1.1, 1.3]
        )
        ax_kde  = fig.add_subplot(gs_left[0])
        ax_feat = fig.add_subplot(gs_left[1])
        ax_cont = fig.add_subplot(gs_outer[1])
        ax2 = ax_feat.twinx()
        return fig, ax_kde, ax_feat, ax_cont, ax2

    fig = plt.figure(figsize=(24, 10), facecolor=_BG_FIG)
    gs_main = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.0, 2.3], hspace=0.35
    )
    ax_base = fig.add_subplot(gs_main[0])
    extra_count = max(0, int(n_timeline_axes) - 1)
    timeline_axes = [ax_base] + [ax_base.twinx() for _ in range(extra_count)]

    gs_bottom = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_main[1], wspace=0.35, width_ratios=[2.4, 1.0]
    )
    gs_left = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_bottom[0], wspace=0.38, width_ratios=[1.1, 1.3]
    )

    ax_kde  = fig.add_subplot(gs_left[0])
    ax_feat = fig.add_subplot(gs_left[1])
    ax_cont = fig.add_subplot(gs_bottom[1])
    ax2 = ax_feat.twinx()

    return fig, timeline_axes, ax_kde, ax_feat, ax_cont, ax2


def compute_metabolic_power(
    x: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    speed: Optional[np.ndarray] = None,
    accel: Optional[np.ndarray] = None,
    fps: float = 25.0,
    cutoff_hz: float = 1.2,
    terrain_factor: float = 1.29,
) -> Dict[str, np.ndarray]:
    """Calculates instantaneous metabolic power (W/kg).

    Can be computed from raw 2D (x, y) coordinates using Butterworth filtering
    and numerical differentiation, or directly from pre-computed speed and
    acceleration series, using the di Prampero (2005) / Osgnach et al. (2010) model.
    """
    g = 9.81

    if speed is None or accel is None:
        if x is None or y is None:
            raise ValueError(
                "Either (x, y) coordinates or (speed, accel) arrays must be provided."
            )
        dt = 1.0 / fps
        nyquist = 0.5 * fps
        b, a = butter(N=4, Wn=cutoff_hz / nyquist, btype="low")
        x_smooth = filtfilt(b, a, x)
        y_smooth = filtfilt(b, a, y)
        vx = np.gradient(x_smooth, dt)
        vy = np.gradient(y_smooth, dt)
        speed = np.hypot(vx, vy)
        accel = np.gradient(speed, dt)

    accel_clamped = np.clip(accel, -4.41, 4.41)
    es = accel_clamped / g
    em = np.sqrt(es**2 + 1.0)
    ec_flat_eq = (
        155.4 * es**5
        - 30.4 * es**4
        - 43.3 * es**3
        + 46.3 * es**2
        + 19.5 * es
        + 3.6
    )
    ec = ec_flat_eq * em * terrain_factor
    metabolic_power = ec * speed

    return {
        "speed": speed,
        "accel": accel,
        "energy_cost": ec,
        "metabolic_power": metabolic_power,
    }


def _select_workload_columns(lf: pl.LazyFrame) -> List[str]:
    """Return available workload columns needed by ``_load_player_workload_metrics``."""
    base_cols = ["frame", "period", "speed_mps", "accel_mps2"]
    schema_names = set(lf.collect_schema().names())
    if "cum_total_distance_m" in schema_names:
        base_cols.append("cum_total_distance_m")
    return base_cols


def _load_player_workload_metrics(
    match_id: Optional[str],
    player_id: int,
    root_dir: str = _ROOT,
    rolling_window_min: int = 1,
    tracking_path: Optional[str] = None,
    candidate_rows: Optional[pl.DataFrame] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract and compute minute-by-minute workload metrics for a player:
    - Speed (rolling average, m/s)
    - Acceleration (mean absolute acceleration |a|, m/s^2)
    - Metabolic Power (mean metabolic power, W/kg)
    - Cumulative Distance (metres)

    Returns ``(minutes, metrics_dict)`` where ``metrics_dict`` contains:
      - ``"speed"``: 1D array of rolling-average speed (m/s)
      - ``"accel"``: 1D array of mean |accel| (m/s^2)
      - ``"metabolic_power"``: 1D array of mean metabolic power (W/kg)
      - ``"cumulative_distance"``: 1D array of cumulative distance (m)
    """
    df_data: Optional[pl.DataFrame] = None

    # 1. Explicit tracking path provided
    if tracking_path and os.path.exists(tracking_path):
        if tracking_path.endswith(".parquet"):
            try:
                lf = pl.scan_parquet(tracking_path)
                cols = _select_workload_columns(lf)
                df_data = lf.filter(
                    pl.col("player_id") == player_id
                ).select(cols).collect()
            except Exception as exc:
                print(f"[!] Could not read player workload from {tracking_path}: {exc}")
        elif tracking_path.endswith(".jsonl"):
            try:
                m_id = match_id or "unknown"
                wl_df = compute_match_workload(tracking_path, m_id)
                cols = [
                    c
                    for c in ["frame", "period", "speed_mps", "accel_mps2", "cum_total_distance_m"]
                    if c in wl_df.columns
                ]
                df_data = wl_df.filter(pl.col("player_id") == player_id).select(cols)
            except Exception as exc:
                print(f"[!] Could not compute workload from {tracking_path}: {exc}")

    # 2. Check cached workload parquet under .cache/workload/
    if df_data is None and match_id:
        cache_path = os.path.join(root_dir, ".cache", "workload", f"{match_id}_workload.parquet")
        if os.path.exists(cache_path):
            try:
                lf = pl.scan_parquet(cache_path)
                cols = _select_workload_columns(lf)
                df_data = lf.filter(
                    pl.col("player_id") == player_id
                ).select(cols).collect()
            except Exception as exc:
                print(f"[!] Could not load cached workload {cache_path}: {exc}")

    # 3. Check tracking extrapolated in opendata/
    if df_data is None and match_id:
        extrap_path = os.path.join(
            root_dir, "opendata", "data", "matches", match_id, f"{match_id}_tracking_extrapolated.jsonl"
        )
        if os.path.exists(extrap_path):
            try:
                tables = get_or_build_workload_tables(match_id, root_dir)
                arr_sp = tables.get("speed", {}).get(player_id)
                arr_ac = tables.get("accel", {}).get(player_id)
                arr_dist = tables.get("distance", {}).get(player_id)
                if arr_sp is not None and arr_ac is not None:
                    data_dict: Dict[str, Any] = {
                        "frame": np.arange(len(arr_sp), dtype=np.int64),
                        "period": np.where(np.arange(len(arr_sp)) < 30250, 1, 2),
                        "speed_mps": arr_sp,
                        "accel_mps2": arr_ac,
                    }
                    if arr_dist is not None and len(arr_dist) == len(arr_sp):
                        data_dict["cum_total_distance_m"] = arr_dist
                    df_data = pl.DataFrame(data_dict)
            except Exception as exc:
                print(f"[!] Could not compute workload tables for match {match_id}: {exc}")

    # Process extracted frame/period/speed/accel/distance data
    if df_data is not None and not df_data.is_empty():
        sp_raw = df_data["speed_mps"].to_numpy().astype(np.float64)
        ac_raw = df_data["accel_mps2"].to_numpy().astype(np.float64)
        mp_dict = compute_metabolic_power(speed=sp_raw, accel=ac_raw)
        df_data = df_data.with_columns(
            pl.Series("metabolic_power", mp_dict["metabolic_power"])
        )

        p1 = df_data.filter(pl.col("period") == 1)
        p2 = df_data.filter(pl.col("period") == 2)
        p1_start = int(p1["frame"].min()) if not p1.is_empty() and p1["frame"].min() is not None else 0
        p2_start = int(p2["frame"].min()) if not p2.is_empty() and p2["frame"].min() is not None else 30250

        df_calc = df_data.with_columns(
            pl.when(pl.col("period") == 1)
              .then((pl.col("frame") - p1_start) / 600.0)
              .when(pl.col("period") == 2)
              .then(45.0 + (pl.col("frame") - p2_start) / 600.0)
              .otherwise(None)
              .alias("minute")
        ).filter(pl.col("minute").is_not_null())

        df_calc = df_calc.with_columns(
            pl.col("minute").floor().cast(pl.Int64).alias("minute_bucket")
        )
        aggs = [
            pl.col("speed_mps").filter(pl.col("speed_mps").is_not_nan()).mean().alias("speed_mean_mps"),
            pl.col("accel_mps2").abs().filter(pl.col("accel_mps2").is_not_nan()).mean().alias("accel_mean_mps2"),
            pl.col("metabolic_power").filter(pl.col("metabolic_power").is_not_nan()).mean().alias("metabolic_power_mean_wkg"),
        ]
        has_cum_dist = "cum_total_distance_m" in df_calc.columns
        if has_cum_dist:
            aggs.append(
                pl.col("cum_total_distance_m")
                .filter(pl.col("cum_total_distance_m").is_not_nan())
                .max()
                .alias("cum_distance_m")
            )
        min_agg = df_calc.group_by("minute_bucket").agg(aggs).sort("minute_bucket")

        max_m = int(max(95, min_agg["minute_bucket"].max() if not min_agg.is_empty() else 95))
        full_mins = pl.DataFrame({"minute_bucket": np.arange(0, max_m + 1, dtype=np.int64)})
        merged = full_mins.join(min_agg, on="minute_bucket", how="left")
        fill_exprs = [
            pl.col("speed_mean_mps").interpolate().fill_null(strategy="forward").fill_null(strategy="backward").fill_null(0.0),
            pl.col("accel_mean_mps2").interpolate().fill_null(strategy="forward").fill_null(strategy="backward").fill_null(0.0),
            pl.col("metabolic_power_mean_wkg").interpolate().fill_null(strategy="forward").fill_null(strategy="backward").fill_null(0.0),
        ]
        if has_cum_dist:
            fill_exprs.append(
                pl.col("cum_distance_m").interpolate().fill_null(strategy="forward").fill_null(0.0)
            )
        merged = merged.with_columns(fill_exprs)

        win = max(1, int(rolling_window_min))
        merged = merged.with_columns(
            pl.col("speed_mean_mps").rolling_mean(
                window_size=win,
                min_samples=1,
                center=True,
            ).alias("rolling_speed_mean_mps")
        )

        minutes = merged["minute_bucket"].to_numpy().astype(np.float64)
        speed_arr = merged["rolling_speed_mean_mps"].to_numpy().astype(np.float64)
        cum_dist_arr = (
            merged["cum_distance_m"].to_numpy().astype(np.float64)
            if has_cum_dist
            else np.cumsum(merged["speed_mean_mps"].to_numpy().astype(np.float64) * 60.0)
        )
        metrics = {
            "speed": speed_arr,
            "accel": merged["accel_mean_mps2"].to_numpy().astype(np.float64),
            "metabolic_power": merged["metabolic_power_mean_wkg"].to_numpy().astype(np.float64),
            "cumulative_distance": cum_dist_arr,
        }
        return minutes, metrics

    # 4. Fallback: Interpolate from candidate_rows if tracking unavailable
    print(f"[!] Warning: Tracking workload data unavailable for player {player_id}; falling back to event metrics.")
    max_m = 95
    if candidate_rows is not None and not candidate_rows.is_empty() and "minute_start" in candidate_rows.columns:
        p_rows = candidate_rows.filter(pl.col("player_id") == player_id) if "player_id" in candidate_rows.columns else candidate_rows
        ev_m = p_rows["minute_start"].to_numpy().astype(float)
        ev_sp = (
            p_rows["speed_mean_mps"].to_numpy().astype(float)
            if "speed_mean_mps" in p_rows.columns
            else np.full(len(ev_m), 3.0)
        )
        ev_ac = (
            p_rows["accel_mean_mps2"].abs().to_numpy().astype(float)
            if "accel_mean_mps2" in p_rows.columns
            else np.full(len(ev_m), 0.8)
        )
        if len(ev_m) > 0:
            max_m = int(max(95, np.nanmax(ev_m)))
            mins = np.arange(0, max_m + 1, dtype=np.float64)
            sp = np.interp(mins, ev_m, ev_sp)
            ac = np.interp(mins, ev_m, ev_ac)
            win = max(1, int(rolling_window_min))
            kernel = np.ones(win) / win
            roll_sp = np.convolve(sp, kernel, mode="same")
            mp_res = compute_metabolic_power(speed=roll_sp, accel=ac)
            if "cum_total_distance_m" in p_rows.columns:
                ev_dist = p_rows["cum_total_distance_m"].to_numpy().astype(float)
                cum_dist = np.interp(mins, ev_m, ev_dist, left=0.0, right=float(ev_dist[-1]))
            else:
                cum_dist = np.cumsum(sp * 60.0)
            return mins, {
                "speed": roll_sp,
                "accel": ac,
                "metabolic_power": mp_res["metabolic_power"],
                "cumulative_distance": cum_dist,
            }

    mins = np.arange(0, max_m + 1, dtype=np.float64)
    return mins, {
        "speed": np.full(len(mins), 2.5),
        "accel": np.full(len(mins), 0.7),
        "metabolic_power": np.full(len(mins), 10.0),
        "cumulative_distance": np.cumsum(np.full(len(mins), 2.5 * 60.0)),
    }


def _load_player_rolling_speed(
    match_id: Optional[str],
    player_id: int,
    root_dir: str = _ROOT,
    rolling_window_min: int = 1,
    tracking_path: Optional[str] = None,
    candidate_rows: Optional[pl.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible wrapper returning (minutes, raw_speed, rolling_speed)."""
    minutes, metrics = _load_player_workload_metrics(
        match_id, player_id, root_dir, rolling_window_min, tracking_path, candidate_rows
    )
    return minutes, metrics["speed"], metrics["speed"]


_TIMELINE_METRIC_SPECS: Dict[str, Dict[str, Any]] = {
    "metabolic_power": {
        "short_name": "Metabolic Power",
        "ylabel": "Metabolic Power (W/kg)",
        "color": "#bc8cff",
        "lw": 2.0,
        "ls": "-",
        "default_max": 20.0,
        "fill_alpha": 0.15,
        "title": "Match Metabolic Power Profile (di Prampero / Osgnach W/kg)",
    },
    "speed": {
        "short_name": "Speed",
        "ylabel": "Speed (m/s)",
        "color": _BASELINE_COL,
        "lw": 2.2,
        "ls": "-",
        "default_max": 5.0,
        "fill_alpha": 0.15,
        "title": "Match Speed Profile ({rolling_window_min}-min Rolling Average)",
    },
    "accel": {
        "short_name": "Mean |Accel|",
        "ylabel": "Acceleration (m/s²)",
        "color": "#3fb950",
        "lw": 1.8,
        "ls": "-",
        "default_max": 2.0,
        "fill_alpha": 0.15,
        "title": "Match Acceleration Profile (Mean |a| per minute)",
    },
    "cumulative_distance": {
        "short_name": "Cumulative Distance",
        "ylabel": "Cumulative Distance (m)",
        "color": "#39c5cf",
        "lw": 2.0,
        "ls": "-",
        "default_max": 10000.0,
        "fill_alpha": 0.15,
        "title": "Match Cumulative Distance Profile (m)",
    },
}


def _parse_timeline_metrics(
    timeline_metrics: Union[str, Sequence[str]],
) -> Tuple[str, ...]:
    """Parse and validate a comma-separated string or sequence of timeline metric names."""
    if isinstance(timeline_metrics, str):
        raw_items = timeline_metrics.split(",")
    else:
        raw_items = list(timeline_metrics)

    parsed: List[str] = []
    for item in raw_items:
        name = str(item).strip()
        if not name:
            continue
        if name not in _TIMELINE_METRIC_SPECS:
            valid = ", ".join(_TIMELINE_METRIC_SPECS.keys())
            raise ValueError(
                f"Unknown timeline metric {name!r}. Valid choices: {valid}."
            )
        if name not in parsed:
            parsed.append(name)

    if not parsed:
        valid = ", ".join(_TIMELINE_METRIC_SPECS.keys())
        raise ValueError(f"At least one timeline metric is required ({valid}).")

    return tuple(parsed)


def _timeline_metric_label(metric_name: str, rolling_window_min: int) -> str:
    """Return legend label for a timeline metric."""
    if metric_name == "speed":
        return f"Speed ({rolling_window_min}-min Rolling Avg)"
    if metric_name == "accel":
        return "Mean |Acceleration| (m/s²)"
    if metric_name == "cumulative_distance":
        return "Cumulative Distance (m)"
    return "Metabolic Power (W/kg)"


def _load_match_player_metadata(
    match_id: Optional[str],
    player_id: Optional[int],
    root_dir: str = _ROOT,
) -> Dict[str, Any]:
    """Load player short name, position acronym, team short names, and score from ``<match_id>_match.json``."""
    info: Dict[str, Any] = {
        "player_short_name": f"#{player_id}" if player_id is not None else "Unknown",
        "player_position_acronym": None,
        "player_team_short_name": None,
        "home_team_short_name": None,
        "away_team_short_name": None,
        "home_team_score": None,
        "away_team_score": None,
    }
    if not match_id:
        return info

    match_path = os.path.join(
        root_dir, "opendata", "data", "matches", str(match_id), f"{match_id}_match.json"
    )
    if not os.path.exists(match_path):
        return info

    try:
        with open(match_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return info

    home = data.get("home_team") or {}
    away = data.get("away_team") or {}
    home_short = home.get("short_name") or home.get("name")
    away_short = away.get("short_name") or away.get("name")
    info["home_team_short_name"] = home_short
    info["away_team_short_name"] = away_short
    info["home_team_score"] = data.get("home_team_score")
    info["away_team_score"] = data.get("away_team_score")

    team_by_id = {}
    if home.get("id") is not None and home_short:
        team_by_id[home["id"]] = home_short
    if away.get("id") is not None and away_short:
        team_by_id[away["id"]] = away_short

    if player_id is not None:
        for p in data.get("players") or []:
            if p.get("id") == player_id:
                short_name = p.get("short_name")
                if short_name:
                    info["player_short_name"] = short_name
                role = p.get("player_role") or {}
                info["player_position_acronym"] = role.get("acronym")
                info["player_team_short_name"] = team_by_id.get(p.get("team_id"))
                break

    return info


def _format_animation_headline(
    match_id: Optional[str],
    player_id: Optional[int],
    meta: Dict[str, Any],
) -> str:
    """Format the top-level animation suptitle from match/player metadata."""
    p_name = meta.get("player_short_name") or (
        f"#{player_id}" if player_id is not None else "Unknown"
    )
    p_id_str = str(player_id) if player_id is not None else "N/A"
    player_parts = [f"Player: {p_name} ({p_id_str})"]
    if meta.get("player_position_acronym"):
        player_parts.append(str(meta["player_position_acronym"]))
    if meta.get("player_team_short_name"):
        player_parts.append(str(meta["player_team_short_name"]))
    player_part = ", ".join(player_parts)

    m_id_str = str(match_id) if match_id else "N/A"
    match_part = f"Match: {m_id_str}"

    home_short = meta.get("home_team_short_name")
    away_short = meta.get("away_team_short_name")
    home_score = meta.get("home_team_score")
    away_score = meta.get("away_team_score")

    if (
        home_short is not None
        and away_short is not None
        and home_score is not None
        and away_score is not None
    ):
        return (
            f"{player_part} | {match_part} | "
            f"{home_short} {home_score}\u2014{away_score} {away_short}"
        )
    return f"{player_part} | {match_part}"


def _draw_top_workload_panel(
    timeline_axes: Union[Any, Sequence[Any]],
    minutes: np.ndarray,
    metrics: Dict[str, np.ndarray],
    timeline_metrics: Union[str, Sequence[str]] = ("metabolic_power", "cumulative_distance"),
    current_minute: float = 0.0,
    event_minutes: np.ndarray = np.array([]),
    window_range: Optional[Tuple[float, float]] = None,
    player_id: Optional[int] = None,
    rolling_window_min: int = 1,
    title_override: Optional[str] = None,
) -> None:
    """Draw the top animated match-minute workload panel.

    Each selected metric in ``timeline_metrics`` is plotted on its own y-axis,
    with all y-axes stacked outward on the left side via ``twinx()``.
    """
    parsed_metrics = _parse_timeline_metrics(timeline_metrics)
    axes_list = (
        list(timeline_axes)
        if isinstance(timeline_axes, (list, tuple))
        else [timeline_axes]
    )
    if len(axes_list) < len(parsed_metrics):
        raise ValueError(
            f"Expected at least {len(parsed_metrics)} timeline axes, got {len(axes_list)}."
        )

    ax_base = axes_list[0]
    _style_ax(ax_base)
    x_max = max(95.0, float(np.nanmax(minutes)) if len(minutes) else 95.0)

    # Half-time marker at minute 45 when it falls within the visible window
    if window_range is not None:
        ht_lo, ht_hi = window_range
    else:
        ht_lo = float(np.nanmin(minutes)) if len(minutes) else 0.0
        ht_hi = float(np.nanmax(minutes)) if len(minutes) else x_max
    if ht_lo <= 45.0 <= ht_hi:
        ax_base.axvline(
            45.0, color="#8b949e", lw=1.0, ls=":", alpha=0.75, zorder=2,
            label="Half Time",
        )

    p_str = f"Player {player_id} · " if player_id is not None else ""
    multi_axis = len(parsed_metrics) > 1
    primary_y = np.array([])

    for idx, (metric_name, ax_m) in enumerate(zip(parsed_metrics, axes_list)):
        spec = _TIMELINE_METRIC_SPECS[metric_name]
        y = metrics[metric_name]
        if idx == 0:
            primary_y = y
        else:
            _style_ax(ax_m)
            ax_m.patch.set_visible(False)
            # ax.clear() resets spine & tick positions on every animation frame,
            # so re-pin each extra twinx() axis to the left and offset outward.
            ax_m.yaxis.set_label_position("left")
            ax_m.yaxis.tick_left()
            ax_m.spines["right"].set_visible(False)
            ax_m.spines["left"].set_visible(True)
            ax_m.spines["left"].set_position(("outward", 64 * idx))
            ax_m.spines["left"].set_color(spec["color"])

        ax_m.plot(
            minutes,
            y,
            color=spec["color"],
            lw=spec["lw"],
            ls=spec["ls"],
            zorder=3,
            label=_timeline_metric_label(metric_name, rolling_window_min),
        )
        if not multi_axis:
            ax_m.fill_between(
                minutes, 0, y, color=spec["color"], alpha=spec["fill_alpha"], zorder=2
            )

        max_y = float(np.nanmax(y)) if len(y) else spec["default_max"]
        if not np.isfinite(max_y) or max_y <= 0:
            max_y = spec["default_max"]
        ax_m.set_ylim(0, max_y * 1.30)
        ax_m.set_ylabel(spec["ylabel"], color=spec["color"], fontsize=10)
        ax_m.tick_params(axis="y", colors=spec["color"])
        if idx == 0 and multi_axis:
            ax_m.spines["left"].set_color(spec["color"])

    if title_override is not None:
        ax_base.set_title(title_override, fontsize=11, pad=8)
    else:
        if len(parsed_metrics) == 1:
            title_body = _TIMELINE_METRIC_SPECS[parsed_metrics[0]]["title"].format(
                rolling_window_min=rolling_window_min
            )
        else:
            names = ", ".join(
                _TIMELINE_METRIC_SPECS[m]["short_name"] for m in parsed_metrics
            )
            title_body = f"Match Workload Profile: {names}"
        ax_base.set_title(f"{p_str}{title_body}", fontsize=11, pad=8)

    # Dim everything OUTSIDE the selected minute window so the selection itself
    # renders on the plain panel background. The veil lives on the last axis
    # in ``axes_list`` because twinned axes paint in creation order.
    dim_ax = axes_list[len(parsed_metrics) - 1]
    if window_range is not None:
        lo = min(max(float(window_range[0]), 0.0), x_max)
        hi = min(max(float(window_range[1]), 0.0), x_max)
        outside = [(x0, x1) for x0, x1 in ((0.0, lo), (hi, x_max)) if x1 > x0]
        for i, (x0, x1) in enumerate(outside):
            dim_ax.axvspan(
                x0, x1, color="#000000", alpha=0.55, zorder=4.5,
                label="Outside Window" if i == 0 else None,
            )

    # Event markers placed along primary metric curve
    if len(event_minutes) > 0 and len(primary_y) > 0:
        ev_y = np.interp(event_minutes, minutes, primary_y)
        past_mask = event_minutes <= current_minute
        if np.any(past_mask):
            ax_base.scatter(
                event_minutes[past_mask], ev_y[past_mask],
                color=_LOADING_COL, s=36, zorder=5, marker="o", edgecolors="#ffffff", lw=0.6,
                label="Triggered Event",
            )
        if np.any(~past_mask):
            ax_base.scatter(
                event_minutes[~past_mask], ev_y[~past_mask],
                color=_NEUTRAL_COL, s=28, zorder=4, marker="o", alpha=0.7,
                label="Upcoming Event",
            )

    # Animated vertical ticker line (on ``dim_ax`` so the veil never dims it)
    dim_ax.axvline(current_minute, color=_EVENT_COL, lw=2.0, ls="-", zorder=6)

    # Ticker timestamp badge
    cur_y_max = float(dim_ax.get_ylim()[1])
    y_badge = cur_y_max * 0.88
    dim_ax.text(
        current_minute, y_badge, f" min {current_minute:.1f} ",
        color=_TITLE_COL, fontsize=9, fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=_EVENT_COL, edgecolor="none", alpha=0.95),
        zorder=7,
    )

    ax_base.set_xlabel("Match Minute", fontsize=10)
    ax_base.set_xlim(0, x_max)
    ax_base.xaxis.grid(True, color=_GRID_COL, lw=0.6)
    ax_base.yaxis.grid(True, color=_GRID_COL, lw=0.6)
    ax_base.set_axisbelow(True)

    # Legends — created on ``dim_ax`` so the outside-window veil is painted underneath.
    handles: List[Any] = []
    labels: List[str] = []
    for ax_m in axes_list[: len(parsed_metrics)]:
        h_m, l_m = ax_m.get_legend_handles_labels()
        handles.extend(h_m)
        labels.extend(l_m)
    dim_ax.legend(
        handles, labels,
        loc="upper right", fontsize=8.5, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=_TEXT_COL,
        ncol=min(max(len(handles), 1), 6),
    )


def _draw_speed_panel(
    ax_speed,
    minutes: np.ndarray,
    rolling_speeds: np.ndarray,
    current_minute: float,
    event_minutes: np.ndarray,
    window_range: Optional[Tuple[float, float]] = None,
    player_id: Optional[int] = None,
    rolling_window_min: int = 1,
) -> None:
    """Backwards-compatible wrapper drawing only speed."""
    _draw_top_workload_panel(
        timeline_axes=[ax_speed],
        minutes=minutes,
        metrics={"speed": rolling_speeds},
        timeline_metrics=("speed",),
        current_minute=current_minute,
        event_minutes=event_minutes,
        window_range=window_range,
        player_id=player_id,
        rolling_window_min=rolling_window_min,
    )


def _hdi_width(samples: np.ndarray, prob: float = 0.94) -> float:
    """Return the width (upper - lower) of the highest density interval."""
    lo, hi = np.asarray(
        az.hdi(np.asarray(samples, dtype=np.float64), prob=prob),
        dtype=np.float64,
    )
    return float(hi - lo)


def _prob_superiority(x: np.ndarray, y: np.ndarray) -> float:
    """Return P(X > Y) + 0.5 * P(X == Y) across all pairs (Mann-Whitney CLES)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) == 0 or len(y_arr) == 0:
        return float("nan")
    u_stat = mannwhitneyu(x_arr, y_arr, alternative="two-sided").statistic
    return float(u_stat / (len(x_arr) * len(y_arr)))


def _draw_fatigue_shift(
    fig,
    ax_kde,
    ax_feat,
    ax_cont,
    ax2,
    holdout_row: pl.DataFrame,
    model_inputs: Dict[str, Any],
    trace,
    feature_cols: List[str],
    train_mode: str = "full",
    joint: bool = False,
    suptitle_text: Optional[str] = None,
    suptitle_y: float = 1.02,
    z_lim: Optional[float] = None,
) -> None:
    """Draw the 3-panel fatigue-shift figure onto pre-created axes.

    Shared by :func:`plot_fatigue_shift` (single static figure) and
    :func:`animate_holdout_shifts` (one redraw per event).  All axes are
    restyled on every call so the drawing works on freshly-cleared axes.

    ``z_lim`` optionally fixes the symmetric y-limit of the z-score axis
    (e.g. a global limit shared across all animation frames).  When None,
    the limit is derived from the current event's z-scores.
    """
    baseline_f, event_f = _compute_holdout_fatigue_factor(
        holdout_row, model_inputs, trace, feature_cols, train_mode, joint
    )

    # ---- Collect metadata for the titles ----
    player_id  = holdout_row["player_id"][0]
    event_sub  = holdout_row["event_subtype"][0] if "event_subtype" in holdout_row.columns else "N/A"
    minute_val = holdout_row["minute_start"][0] if "minute_start" in holdout_row.columns else None
    minute_str = f"{minute_val:.0f}" if minute_val is not None else "N/A"

    # ---- Posterior phi samples ----
    def _flat(da) -> np.ndarray:
        arr = np.asarray(da)
        return arr.reshape(-1, *arr.shape[2:])

    phi_post = _flat(trace["phi"])     # (S, n_features)
    phi_mean = phi_post.mean(axis=0)   # (n_features,)
    phi_std  = phi_post.std(axis=0)    # (n_features,)

    # ---- Standardised feature values ----
    y_mean = model_inputs["y_mean"]
    y_std  = model_inputs["y_std"]
    y_obs_raw = np.array(
        [float(holdout_row[col][0]) if holdout_row[col][0] is not None else np.nan
         for col in feature_cols],
        dtype=np.float64,
    )
    y_obs_z = (y_obs_raw - y_mean) / y_std  # (n_features,)

    # ---- Per-feature fatigue contribution: φ_mean × z ----
    contrib      = phi_mean * y_obs_z          # (n_features,) signed contribution
    contrib_err  = phi_std  * np.abs(y_obs_z)  # uncertainty from φ posterior spread

    # ---- Re-apply styling (axes may have just been cleared for a new frame) ----
    for ax in (ax_kde, ax_feat, ax_cont):
        _style_ax(ax)
    ax2.set_facecolor(_BG_PANEL)
    ax2.tick_params(colors=_TEXT_COL)
    ax2.yaxis.label.set_color(_TEXT_COL)
    # ax.clear() on a twinx() axis resets the label position to "left",
    # making the φ label overlap the z label.  Re-pin both to the right.
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    for sp in ["top", "left", "bottom", "right"]:
        ax2.spines[sp].set_edgecolor("#30363d")

    n_feat      = len(feature_cols)
    x_pos       = np.arange(n_feat)
    # Keep each x-axis label on a single line: a space separator avoids the
    # internal line breaks that made neighbouring labels collide.  The 45°
    # rotation on the tick labels gives the longer single-line text room.
    short_labels = [_feature_display_label(c, " ") for c in feature_cols]

    # ==================================================================
    # Panel 1: KDE — baseline vs event-adjusted fatigue
    # ==================================================================
    all_vals = np.concatenate([baseline_f, event_f])
    x_lo, x_hi = all_vals.min() - 0.5, all_vals.max() + 0.5
    xs = np.linspace(x_lo, x_hi, 400)

    kde_base  = gaussian_kde(baseline_f, bw_method=0.3)
    kde_event = gaussian_kde(event_f,    bw_method=0.3)

    shift     = np.median(event_f) - np.median(baseline_f)
    hdi_base  = _hdi_width(baseline_f, prob=0.94)
    hdi_event = _hdi_width(event_f,    prob=0.94)
    hdi_ratio = hdi_event / hdi_base if hdi_base > 0 else np.nan
    hdi_ratio_str = f"{hdi_ratio:.2f}" if np.isfinite(hdi_ratio) else "N/A"
    prob_sup = _prob_superiority(event_f, baseline_f)
    prob_sup_str = f"{prob_sup:.2f}" if np.isfinite(prob_sup) else "N/A"

    # Baseline KDE is neutral; event-adjusted KDE is blue when the shift is
    # negative (less fatigued) and salmon when the shift is positive (more fatigued).
    event_col = _BASELINE_COL if shift < 0 else _EVENT_COL

    ax_kde.fill_between(xs, kde_base(xs),  alpha=0.25, color=_NEUTRAL_COL)
    ax_kde.fill_between(xs, kde_event(xs), alpha=0.25, color=event_col)
    ax_kde.plot(xs, kde_base(xs),  color=_NEUTRAL_COL, lw=2)
    ax_kde.plot(xs, kde_event(xs), color=event_col,    lw=2)
    ax_kde.axvline(np.median(baseline_f), color=_NEUTRAL_COL, lw=1.2, ls="--", alpha=0.7)
    ax_kde.axvline(np.median(event_f),    color=event_col,    lw=1.2, ls="--", alpha=0.7)

    ax_kde.set_title("Posterior Fatigue Distribution Median Shift", fontsize=10, pad=10)
    ax_kde.set_xlabel("Latent Fatigue (std. units)", fontsize=10)
    ax_kde.set_ylabel("Posterior Density", fontsize=10)
    ax_kde.yaxis.grid(True, color=_GRID_COL, lw=0.6)
    ax_kde.set_axisbelow(True)
    ax_kde.legend(
        handles=[
            Line2D([0], [0], color=_NEUTRAL_COL, lw=2, label="Global baseline prior"),
            Line2D([0], [0], color=event_col,   lw=2, label="Event-adjusted"),
        ],
        loc="upper left", fontsize=9, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=_TEXT_COL,
    )
    ax_kde.text(
        0.97, 0.97,
        f"Median shift: {shift:+.3f}\n94% HDI ratio: {hdi_ratio_str}\nProb. superiority: {prob_sup_str}",
        transform=ax_kde.transAxes, ha="right", va="top", fontsize=9,
        color=_TITLE_COL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d", alpha=0.9),
    )

    # ==================================================================
    # Panel 2: Feature z-scores + φ loadings (secondary axis)
    # ==================================================================
    bar_colors = [_NEUTRAL_COL for v in y_obs_z]
    ax_feat.bar(x_pos, y_obs_z, color=bar_colors, alpha=0.7, zorder=3, width=0.6)
    ax_feat.axhline(0, color="#30363d", lw=0.8)

    ax2.errorbar(
        x_pos, phi_mean, yerr=phi_std,
        fmt="o", color=_LOADING_COL, ms=5, lw=1.5, elinewidth=1,
        capsize=3, zorder=5, label="φ (loading ± 1σ)",
    )
    ax2.axhline(0, color=_LOADING_COL, lw=0.6, ls=":", alpha=0.5)

    # Align zero lines between left (z) and right (phi) axes by making both
    # axes symmetric around zero, padded to contain all bars, dots, and
    # error bars.  This keeps zero at the same vertical position on both
    # axes and guarantees nothing is clipped.
    phi_max = float(
        np.max(np.abs(phi_mean) + phi_std)
    ) if len(phi_mean) else 1.0
    pad = 0.10
    if z_lim is not None and np.isfinite(z_lim) and z_lim > 0:
        z_hi = float(z_lim)  # fixed across animation frames
    else:
        z_max = float(np.nanmax(np.abs(y_obs_z))) if np.isfinite(y_obs_z).any() else 1.0
        z_hi = z_max * (1.0 + pad)
    phi_hi = phi_max * (1.0 + pad)
    ax_feat.set_ylim(-z_hi, z_hi)
    ax2.set_ylim(-phi_hi, phi_hi)

    ax2.set_ylabel("Factor Loading φ (posterior mean ± 1σ)", fontsize=9)

    ax_feat.set_xticks(x_pos)
    ax_feat.set_xticklabels(short_labels, fontsize=7, ha="right", rotation=45)
    ax_feat.set_ylabel("Standardised Feature Value (z)", fontsize=10)
    ax_feat.set_title("Feature z-scores & Factor Loadings φ", fontsize=10, pad=10)
    ax_feat.yaxis.grid(True, color=_GRID_COL, lw=0.6)
    ax_feat.set_axisbelow(True)
    ax2.legend(
        fontsize=9, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=_TEXT_COL, loc="upper right",
    )

    # ==================================================================
    # Panel 3: Signed fatigue contribution  φ_mean × z  per feature
    # ==================================================================
    cont_colors = [_FATIGUE_COL if v > 0 else _FRESH_COL for v in contrib]
    ax_cont.barh(
        x_pos, contrib, xerr=contrib_err,
        color=cont_colors, alpha=0.8, height=0.6,
        error_kw=dict(ecolor="#8b949e", lw=1.0, capsize=3),
        zorder=3,
    )
    ax_cont.axvline(0, color="#8b949e", lw=1.0, zorder=4)

    # Sort labels bottom-to-top to match horizontal bar chart orientation.
    ax_cont.set_yticks(x_pos)
    ax_cont.set_yticklabels(
        [_feature_display_label(c, " ") for c in feature_cols],
        fontsize=8,
    )
    ax_cont.tick_params(axis="y", colors=_TEXT_COL)
    ax_cont.tick_params(axis="x", colors=_TEXT_COL)
    ax_cont.set_xlabel("Fatigue Contribution  (φ × z)", fontsize=10)
    ax_cont.set_title("Per-feature Fatigue Contribution\n(+ = toward fatigue, − = toward freshness)", fontsize=10, pad=10)
    ax_cont.xaxis.grid(True, color=_GRID_COL, lw=0.6)
    ax_cont.set_axisbelow(True)

    # Net contribution annotation
    net = float(np.sum(contrib))
    net_dir = "net fatigued" if net > 0 else "net fresh"
    ax_cont.text(
        0.97, 0.03,
        f"Net: {net:+.3f} ({net_dir})",
        transform=ax_cont.transAxes, ha="right", va="bottom", fontsize=9,
        color=_TITLE_COL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d", alpha=0.9),
    )

    # Legend for contribution colours
    ax_cont.legend(
        handles=[
            Patch(facecolor=_FATIGUE_COL, alpha=0.8, label="→ fatigue"),
            Patch(facecolor=_FRESH_COL,   alpha=0.8, label="→ freshness"),
        ],
        fontsize=9, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=_TEXT_COL, loc="upper left",
    )

    # ==================================================================
    # Super-title
    # ==================================================================
    default_suptitle = (
        f"Fatigue Model Inference - Player: {player_id} | Event: {event_sub} | "
        f"Match Minute: {minute_str}"
    )
    fig.suptitle(
        suptitle_text or default_suptitle,
        fontsize=13, color=_TITLE_COL, y=suptitle_y, fontweight="bold",
    )


def plot_fatigue_shift(
    holdout_row: pl.DataFrame,
    model_inputs: Dict[str, Any],
    trace,
    feature_cols: List[str],
    out_path: Optional[str] = None,
    train_mode: str = "full",
    joint: bool = False,
) -> None:
    """Generate and save the fatigue-shift plot for the held-out event.

    The figure shows three panels:
    - Panel 1 (left): KDE of the baseline vs event-adjusted fatigue distributions.
    - Panel 2 (centre): Bar chart of the held-out event's standardised feature
      values (z-scores) with posterior factor loadings φ overlaid (secondary axis).
    - Panel 3 (right): Signed per-feature fatigue contribution (φ_mean × z),
      coloured by direction — positive = toward fatigue, negative = toward freshness.
      Error bars reflect φ uncertainty (φ_std × |z|).

    If ``out_path`` is None, the figure is saved to
    ``<repo root>/visuals/fatigue_shift_holdout_<mode>.png`` (created if missing).
    """
    if out_path is None:
        mode_suffix = f"_{train_mode}"
        out_path = _visuals_path(f"fatigue_shift_holdout{mode_suffix}.png")

    fig, ax_kde, ax_feat, ax_cont, ax2 = _build_fatigue_shift_figure()
    _draw_fatigue_shift(
        fig, ax_kde, ax_feat, ax_cont, ax2,
        holdout_row, model_inputs, trace, feature_cols, train_mode, joint,
    )

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[✓] Fatigue-shift plot saved -> {out_path}")


# ---------------------------------------------------------------------------
# Standalone animation of the holdout shift plots
# ---------------------------------------------------------------------------

# Mirrors ``fatigue_model.TRAIN_MODES``. Kept local so the animation CLI is
# self-contained and does not import the model module.
_POSE_FEATURE_COLS: List[str] = [
    "stride_peak_separation_mean",
    "stride_max",
    "steps_total",
    "cadence_spm",
    "knee_left_mean",
    "knee_right_mean",
    "knee_flexion_range",
    "hip_orient_mean_abs",
    "turning_mean_abs",
    "midhip_speed_mean",
    "midhip_speed_max",
]
_TRACKING_FEATURE_COLS: List[str] = [
    "speed_mean_mps",
    "speed_max_mps",
    "accel_mean_mps2",
    "accel_max_mps2",
    "turn_radius_mean_m",
    "turn_radius_min_m",
    "turn_speed_mean_deg_s",
    "turn_speed_max_deg_s",
]
_MODE_FEATURE_COLS: Dict[str, List[str]] = {
    "pose": _POSE_FEATURE_COLS,
    "tracking": _TRACKING_FEATURE_COLS,
    "full": _TRACKING_FEATURE_COLS + _POSE_FEATURE_COLS,
}


def _load_animation_data(
    parquet_paths: List[str],
    feature_cols: List[str],
    minute_start: Optional[float] = None,
    minute_end: Optional[float] = None,
    player_id: Optional[int] = None,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Load feature parquets, filter to the minute window, and rebuild the
    standardization stats needed by the fatigue-shift computation.

    ``player_id`` further restricts frames to a single player. If that player
    is absent from the data, or has no events in the requested window, a
    diagnostic is printed and an empty candidate frame is returned (rather
    than raising) so callers can skip the animation cleanly.

    Returns ``(candidate_rows, model_inputs)`` where ``candidate_rows`` is
    sorted by ``minute_start`` (one animation frame per row) and
    ``model_inputs`` holds ``y_mean`` / ``y_std`` computed over all valid rows.
    """
    if not parquet_paths:
        raise ValueError("At least one feature parquet path is required.")

    frames = [pl.read_parquet(p) for p in parquet_paths]
    df = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature parquet is missing columns: {missing}")

    # Drop rows with null/NaN values in the response features (Polars'
    # drop_nulls does not catch NaN floats). Also require the columns the
    # shift computation reads for the time axis and titles.
    check_cols = list(feature_cols)
    if "cum_total_distance_m" in df.columns:
        check_cols.append("cum_total_distance_m")
    bad = []
    for c in check_cols:
        if df.schema[c].is_float():
            bad.append(pl.col(c).is_null() | pl.col(c).is_nan())
        else:
            bad.append(pl.col(c).is_null())
    valid = df.filter(~pl.any_horizontal(bad)) if bad else df

    if valid.is_empty():
        raise ValueError("No valid feature rows after filtering nulls/NaNs.")

    # Standardization stats from all valid rows. In the model run these are
    # computed on training data (all rows minus one holdout); with hundreds
    # of rows, dropping one changes the result negligibly.
    y_raw = valid.select(feature_cols).to_numpy().astype(np.float64)
    y_mean = np.nanmean(y_raw, axis=0)
    y_std = np.nanstd(y_raw, axis=0)
    y_std[y_std == 0] = 1.0
    model_inputs = {"y_mean": y_mean, "y_std": y_std}

    # Restrict to the requested minute range.
    if minute_start is not None or minute_end is not None:
        if "minute_start" not in valid.columns:
            raise ValueError("Minute flags require a 'minute_start' column.")
        lo = float(minute_start) if minute_start is not None else float("-inf")
        hi = float(minute_end) if minute_end is not None else float("inf")
        candidates = valid.filter(
            (pl.col("minute_start") >= lo) & (pl.col("minute_start") <= hi)
        )
    else:
        candidates = valid

    # Optional per-player restriction, applied after the minute filter.
    player_rows_all = None
    if player_id is not None:
        if "player_id" not in candidates.columns:
            raise ValueError("--player_id requires a 'player_id' column.")
        player_rows_all = valid.filter(pl.col("player_id") == player_id)
        if player_rows_all.is_empty():
            print(
                f"[!] player_id {player_id} not found in the loaded feature files; "
                "no animation produced."
            )
            return candidates.head(0), model_inputs
        candidates = candidates.filter(pl.col("player_id") == player_id)

    if candidates.is_empty():
        if player_id is not None and player_rows_all is not None:
            lo_str = "-inf" if minute_start is None else f"{float(minute_start):g}"
            hi_str = "inf" if minute_end is None else f"{float(minute_end):g}"
            avail = ""
            if "minute_start" in player_rows_all.columns:
                pmin = player_rows_all["minute_start"].min()
                pmax = player_rows_all["minute_start"].max()
                if pmin is not None and pmax is not None:
                    avail = (
                        f" Available minutes for this player: {pmin:g}–{pmax:g}."
                    )
            print(
                f"[!] player_id {player_id} has no events in minute range "
                f"[{lo_str}, {hi_str}].{avail} No animation produced."
            )
            return candidates, model_inputs
        raise ValueError(
            f"No feature rows with minute_start in [{minute_start}, {minute_end}]."
        )

    sort_col = "minute_start" if "minute_start" in candidates.columns else None
    candidates = candidates.sort(sort_col) if sort_col else candidates

    return candidates, model_inputs


def _make_animation_progress_callback(total_frames: int):
    """Return a ``FuncAnimation.save`` progress_callback printing a console status bar."""
    start = time.monotonic()
    bar_width = 30
    is_tty = sys.stdout.isatty()
    last_bucket = -1

    def _on_progress(frame_idx: int, total: int) -> None:
        nonlocal last_bucket
        n = max(int(total or total_frames), 1)
        done = min(int(frame_idx) + 1, n)
        frac = done / n
        if not is_tty:
            bucket = int(frac * 10)
            if done < n and bucket == last_bucket:
                return
            last_bucket = bucket

        filled = int(round(bar_width * frac))
        bar = "█" * filled + "░" * (bar_width - filled)
        elapsed = time.monotonic() - start
        eta = (elapsed / done) * (n - done) if done > 0 else 0.0
        if is_tty:
            end_char = "\n" if done >= n else ""
            sys.stdout.write(
                f"\r    [{bar}] {frac * 100:5.1f}% ({done}/{n}) | "
                f"{elapsed:5.1f}s elapsed | ETA {eta:4.1f}s{end_char}"
            )
        else:
            sys.stdout.write(
                f"    [{bar}] {frac * 100:5.1f}% ({done}/{n}) | "
                f"{elapsed:5.1f}s elapsed | ETA {eta:4.1f}s\n"
            )
        sys.stdout.flush()

    return _on_progress


def animate_holdout_shifts(
    candidate_rows: pl.DataFrame,
    model_inputs: Dict[str, Any],
    trace,
    feature_cols: List[str],
    minute_start: Optional[float] = None,
    minute_end: Optional[float] = None,
    player_id: Optional[int] = None,
    train_mode: str = "full",
    joint: bool = False,
    out_dir: Optional[str] = None,
    fps: float = 5.0,
    output_format: str = "mp4",
    max_frames: Optional[int] = None,
    minute_step: Optional[float] = None,
    rolling_window_min: int = 1,
    tracking_path: Optional[str] = None,
    timeline_metrics: Union[str, Sequence[str]] = ("metabolic_power", "cumulative_distance"),
) -> str:
    """Create a matplotlib animation of the fatigue-shift plots synchronized
    with an animated top workload panel.

    The top panel plots continuous workload metric(s) across all match minutes
    with an animated vertical ticker line advancing at an even physical pace.
    The bottom 3-panel fatigue-shift plots update to display each event as the
    ticker reaches that event's ``minute_start``. If the window begins before
    the first event, the upcoming first event is previewed (Option A). If the
    window extends past the last event, the last event remains displayed.

    ``timeline_metrics`` accepts a comma-separated string or sequence of metric
    names from ``{"metabolic_power", "cumulative_distance", "speed", "accel"}``
    (default: ``("metabolic_power", "cumulative_distance")``). When multiple
    metrics are specified, their y-axes are stacked on the left side of the
    top panel via ``twinx()``.
    """
    if output_format not in ("mp4", "gif"):
        raise ValueError("output_format must be 'mp4' or 'gif'.")

    parsed_metrics = _parse_timeline_metrics(timeline_metrics)

    out_dir = out_dir or _VISUALS_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Resolve player_id if not explicitly provided
    if player_id is None:
        if "player_id" in candidate_rows.columns:
            unique_pids = candidate_rows["player_id"].unique().to_list()
            if len(unique_pids) == 1:
                player_id = int(unique_pids[0])
            else:
                raise ValueError(
                    f"Multiple players ({unique_pids}) found in candidate rows; "
                    "please specify --player_id for the animated speed chart."
                )

    # Sort candidate events chronologically
    sort_col = "minute_start" if "minute_start" in candidate_rows.columns else None
    event_rows = candidate_rows.sort(sort_col) if sort_col else candidate_rows
    n_events = len(event_rows)
    if n_events == 0:
        raise ValueError("No events to animate.")

    event_minutes = (
        event_rows["minute_start"].to_numpy().astype(float)
        if "minute_start" in event_rows.columns
        else np.zeros(n_events, dtype=float)
    )

    # Determine match_id from candidate rows
    match_id = (
        str(event_rows["match_id"][0])
        if "match_id" in event_rows.columns and len(event_rows) > 0
        else None
    )

    # Load match-wide workload metrics for top panel (speed, accel, metabolic power)
    match_minutes, metrics = _load_player_workload_metrics(
        match_id=match_id,
        player_id=player_id or 0,
        root_dir=_ROOT,
        rolling_window_min=rolling_window_min,
        tracking_path=tracking_path,
        candidate_rows=candidate_rows,
    )

    # Construct uniform timeline across the requested minute range
    anim_start = float(minute_start) if minute_start is not None else float(event_minutes.min())
    anim_end = float(minute_end) if minute_end is not None else float(event_minutes.max())
    if anim_end <= anim_start:
        anim_end = anim_start + 1.0

    if minute_step is not None and minute_step > 0:
        timeline = np.arange(anim_start, anim_end + minute_step / 2.0, minute_step)
    elif max_frames is not None and max_frames > 0:
        timeline = np.linspace(anim_start, anim_end, max_frames)
    else:
        # Default even pace: 0.25 min (15 s match time per frame)
        dur = anim_end - anim_start
        step = 0.25
        n_steps = max(int(np.ceil(dur / step)) + 1, 10)
        timeline = np.linspace(anim_start, anim_end, n_steps)

    if max_frames is not None and max_frames > 0 and len(timeline) > max_frames:
        timeline = np.linspace(anim_start, anim_end, max_frames)

    n_frames = len(timeline)

    mode_suffix = f"_{train_mode}" if train_mode != "full" else ""
    joint_suffix = "_joint" if joint else ""
    player_suffix = "" if player_id is None else f"_player{player_id}"
    metric_suffix = (
        ""
        if parsed_metrics == ("metabolic_power", "cumulative_distance")
        else f"_{'_'.join(parsed_metrics)}"
    )
    lo = "none" if minute_start is None else f"{float(minute_start):g}"
    hi = "none" if minute_end is None else f"{float(minute_end):g}"
    filename = (
        f"fatigue_shift_holdout_animation{player_suffix}{metric_suffix}{mode_suffix}{joint_suffix}"
        f"_{lo}_{hi}.{output_format}"
    )
    out_path = os.path.join(out_dir, filename)

    meta = _load_match_player_metadata(match_id=match_id, player_id=player_id, root_dir=_ROOT)
    headline_text = _format_animation_headline(match_id=match_id, player_id=player_id, meta=meta)

    fig, timeline_axes, ax_kde, ax_feat, ax_cont, ax2 = _build_fatigue_shift_figure(
        include_speed_panel=True,
        n_timeline_axes=len(parsed_metrics),
    )
    left_margin = 0.06 + 0.042 * max(0, len(parsed_metrics) - 1)
    fig.subplots_adjust(top=0.93, bottom=0.10, left=left_margin, right=0.96, hspace=0.35)

    # Fixed z-score axis limit for the feature panel: global max |z| across
    # every event in this animation (+10% padding) so the scale does not jump
    # between frames and no bar is ever clipped.
    y_mean_arr = np.asarray(model_inputs["y_mean"], dtype=np.float64)
    y_std_arr = np.asarray(model_inputs["y_std"], dtype=np.float64)
    z_all = (
        event_rows.select(feature_cols).cast(pl.Float64).to_numpy() - y_mean_arr
    ) / y_std_arr
    z_lim_global = (
        float(np.nanmax(np.abs(z_all))) * 1.10 if np.isfinite(z_all).any() else None
    )

    def update(i: int):
        t = float(timeline[i])
        for ax in (*timeline_axes, ax_kde, ax_feat, ax_cont, ax2):
            ax.clear()

        # 1. Synchronized event selection
        idx = int(np.searchsorted(event_minutes, t, side="right") - 1)
        if idx < 0:
            # Pre-event: Option A (preview first event with upcoming tag)
            active_idx = 0
            status_tag = f"[Upcoming Event at min {event_minutes[0]:.1f}]"
        else:
            # Post-event / during events: keep latest triggered event (held through end)
            active_idx = min(idx, n_events - 1)
            status_tag = f"Event {active_idx + 1}/{n_events}"

        row = event_rows[active_idx]
        ev_min = row["minute_start"][0] if "minute_start" in row.columns else None
        ev_sub = row["event_subtype"][0] if "event_subtype" in row.columns else "event"
        ev_str = f"min {ev_min:.1f}" if ev_min is not None else "n/a"

        subtitle_text = (
            f"Match Min {t:.1f} | Frame {i + 1}/{n_frames} | "
            f"{status_tag} {ev_sub} ({ev_str})"
        )

        # 2. Redraw top workload panel with animated vertical ticker
        _draw_top_workload_panel(
            timeline_axes=timeline_axes,
            minutes=match_minutes,
            metrics=metrics,
            timeline_metrics=parsed_metrics,
            current_minute=t,
            event_minutes=event_minutes,
            window_range=(anim_start, anim_end),
            player_id=player_id,
            rolling_window_min=rolling_window_min,
            title_override=subtitle_text,
        )

        # 3. Redraw bottom 3 panels
        _draw_fatigue_shift(
            fig, ax_kde, ax_feat, ax_cont, ax2,
            row, model_inputs, trace, feature_cols, train_mode, joint,
            suptitle_text=headline_text,
            suptitle_y=0.98,
            z_lim=z_lim_global,
        )
        return (*timeline_axes, ax_kde, ax_feat, ax_cont, ax2)

    msg = f"[*] Rendering {n_frames} frames "
    if player_id:
        msg += f"for player {player_id} "
    print(f"{msg}...")
    anim = FuncAnimation(
        fig, update, frames=n_frames, interval=1000.0 / float(fps), blit=False,
    )
    writer = (
        FFMpegWriter(fps=fps)
        if output_format == "mp4"
        else PillowWriter(fps=fps)
    )
    anim.save(
        out_path,
        writer=writer,
        dpi=100,
        progress_callback=_make_animation_progress_callback(n_frames),
    )
    plt.close(fig)
    print(f"[✓] Fatigue-shift animation saved -> {out_path}")
    return out_path


def main() -> None:
    """Standalone CLI: animate holdout shift plots over a minute range."""
    parser = argparse.ArgumentParser(
        description=(
            "Animate the 3-panel fatigue-shift plot for every event in a "
            "minute range using a single fitted trace, synchronized with a "
            "top workload panel (speed, acceleration, metabolic power). "
            "Writes one file (mp4 or gif) to the visuals/ folder."
        )
    )
    parser.add_argument(
        "--minute_start", type=float, default=None,
        help="Earliest match minute (inclusive) for animation frames.",
    )
    parser.add_argument(
        "--minute_end", type=float, default=None,
        help="Latest match minute (inclusive) for animation frames.",
    )
    parser.add_argument(
        "--player_id", type=int, default=None,
        help="Only animate events for this player_id (default: all players).",
    )
    parser.add_argument(
        "--trace_path", type=str, required=True,
        help="Path to a fitted fatigue InferenceData NetCDF file (e.g. model_data/fatigue_idata_full.nc).",
    )
    parser.add_argument(
        "--feature_parquet", type=str, nargs="+", required=True,
        help="One or more feature parquet files to load events from.",
    )
    parser.add_argument(
        "--train_mode", type=str, default="full",
        choices=list(_MODE_FEATURE_COLS.keys()),
        help="Response feature set (default: full).",
    )
    parser.add_argument(
        "--joint", action="store_true",
        help="Joint-likelihood trace (used for output naming / trace lookup).",
    )
    parser.add_argument(
        "--fps", type=float, default=5.0,
        help="Animation frames per second (default: 5).",
    )
    parser.add_argument(
        "--output_format", type=str, choices=["mp4", "gif"], default="mp4",
        help="Output format written to visuals/ (default: mp4).",
    )
    parser.add_argument(
        "--out_dir", type=str, default=None,
        help="Output folder (default: <repo root>/visuals).",
    )
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="Optional cap on the number of evenly-spaced frames.",
    )
    parser.add_argument(
        "--minute_step", type=float, default=None,
        help="Match minute step per animation frame (default: auto, approx 0.25 min).",
    )
    parser.add_argument(
        "--rolling_window", type=int, default=1,
        help="Rolling window size in minutes for top speed line chart (default: 5).",
    )
    parser.add_argument(
        "--timeline_metrics", type=str, default="metabolic_power,cumulative_distance",
        help=(
            "Comma-separated list of metrics to plot on the top animated match-minute "
            "timeline: any combination of 'metabolic_power', 'cumulative_distance', "
            "'speed', 'accel' (default: 'metabolic_power,cumulative_distance')."
        ),
    )
    parser.add_argument(
        "--tracking_path", type=str, default=None,
        help="Path to tracking extrapolated jsonl or workload parquet (default: auto-detected).",
    )
    args = parser.parse_args()

    feature_cols = _MODE_FEATURE_COLS[args.train_mode]

    candidates, model_inputs = _load_animation_data(
        args.feature_parquet, feature_cols,
        args.minute_start, args.minute_end, args.player_id,
    )
    if candidates.is_empty():
        return  # diagnostic already printed by _load_animation_data

    trace = az.from_netcdf(args.trace_path)
    # Support both arviz >= 1.0's flat DataTree and the legacy grouped layout:
    # the drawing helpers access variables directly as trace["phi"].
    try:
        trace["phi"]
    except Exception:
        trace = trace["posterior"]

    n_features_trace = int(np.asarray(trace["phi"]).shape[-1])
    if n_features_trace != len(feature_cols):
        raise ValueError(
            f"Trace has {n_features_trace} features but --train_mode "
            f"'{args.train_mode}' expects {len(feature_cols)}. "
            "Check --train_mode / --joint against the trace file."
        )

    animate_holdout_shifts(
        candidates,
        model_inputs,
        trace,
        feature_cols,
        minute_start=args.minute_start,
        minute_end=args.minute_end,
        player_id=args.player_id,
        train_mode=args.train_mode,
        joint=args.joint,
        out_dir=args.out_dir,
        fps=args.fps,
        output_format=args.output_format,
        max_frames=args.max_frames,
        minute_step=args.minute_step,
        rolling_window_min=args.rolling_window,
        tracking_path=args.tracking_path,
        timeline_metrics=args.timeline_metrics,
    )


def plot_convergence_trace(
    trace,
    out_path: Optional[str] = None,
    mode_suffix: str = "",
) -> Optional[str]:
    """Generate and save the posterior convergence trace plot.

    Saves a KDE trace plot for the latent fatigue variable (``f_latent``,
    first 39 events) to ``out_path`` (defaults to
    ``<repo root>/visuals/fatigue_convergence<mode>.png``, created if missing).
    """
    if out_path is None:
        out_path = _visuals_path(f"fatigue_convergence{mode_suffix}.png")

    try:
        # prune variables so the subplot count stays under
        # rcParams['plot.max_subplots'] (default 40). plot_trace raises
        # before returning a figure, so we must limit the input data.
        az.plot_trace(trace, var_names=["f_latent"], coords={"event": slice(0, 39)}) #, compact=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[✓] Convergence plot saved -> {out_path}")
        return out_path
    except Exception as exc:
        print(f"[!] Could not save convergence plot: {exc}")
        return None


if __name__ == "__main__":
    main()
