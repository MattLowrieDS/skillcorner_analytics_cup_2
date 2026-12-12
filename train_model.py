"""
SkillCorner Analytics Cup 2 — Fatigue model training pipeline
=============================================================

Training / inference driver for the hierarchical Bayesian fatigue model.
The PyMC model definition itself lives in ``fatigue_model.py``
(``build_fatigue_model``); this module loads the feature tables, builds the
model inputs, runs NUTS, persists traces and produces the holdout plots.

Modelled responses (``y``) are selected with ``--train_mode`` (default
``full``) via ``TRAIN_MODES``:

* ``pose``     — the 11 per-event pose biomechanical metrics
  (25 fps body-pose data).
* ``tracking`` — 8 tracking-derived mean+max/min features
  (10 fps tracking data: speed, accel, turn radius, turn speed).
* ``full``     — default: tracking + pose (19 features).

Cumulative distance (``cum_total_distance_m``) is the time/effort axis of the
latent fatigue trajectory, not a modelled response. Per-mode anchors: pose/full
anchor ``midhip_speed_mean`` (φ = −1.0); tracking anchors ``speed_mean_mps``
(φ = −1.0, provisional). Pass ``feature_cols`` / ``anchor_feature`` /
``anchor_value`` to override the mode defaults; ``anchor_feature=""`` runs
unanchored (all φ loadings free — only useful for diagnostics).

``--match_pooling {none,partial,complete}`` selects how the match-level
hyperpriors are pooled across matches (see ``fatigue_model.py``).

Outputs are namespaced per mode (``fatigue_idata_<mode>.nc``,
``fatigue_convergence_<mode>.png``, ``fatigue_shift_holdout_<mode>.png``;
``full`` keeps the unsuffixed figure names). Model artefacts (InferenceData) live in
``model_data/``; generated figures live in ``visuals/`` (see ``visualize.py``).

The speed-zone minute columns remain in the feature table but are *not*
modelled here (see ``plan_docs/PROGRESS_VS_ACCUMULATION_METRICS.md``).

Feature engineering lives in ``feature_eng.py``; this module consumes the
Parquet feature tables it produces.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import Any, Dict, Final, List, Optional, Tuple

import arviz as az
import numpy as np
import polars as pl
import xarray as xr

from utils import configure_pytensor_compiler

# Must run BEFORE pymc / pytensor are imported (PyTensor reads the flags once).
configure_pytensor_compiler()

import pymc as pm  # noqa: E402
import pytensor  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

from feature_eng import FEATURES_CACHE, MATCH_IDS  # noqa: E402
from fatigue_model import POSITION_EFFECT_MODES, build_fatigue_model  # noqa: E402

from visualize import plot_convergence_trace, plot_fatigue_shift  # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _factorize_series(s: pl.Series) -> Tuple[np.ndarray, List[str]]:
    """Factorize a Polars Series into integer codes + ordered unique values.

    Codes are assigned in order of first appearance (like ``pandas.factorize``
    with the default ordering). Pure Polars/numpy — no pandas dependency.
    """
    uniques = s.unique(maintain_order=True)
    unique_list = uniques.to_list()
    code_of = {v: i for i, v in enumerate(unique_list)}
    codes = np.array([code_of[v] for v in s.to_list()], dtype=np.int64)
    return codes, unique_list


def _valid_rows_mask(df: pl.DataFrame, cols: List[str]) -> pl.Expr:
    """Boolean expression: True for rows where every column in ``cols`` is non-null (and, for
    float columns, non-NaN — Polars ``drop_nulls`` does NOT catch NaN floats)."""
    exprs: List[pl.Expr] = []
    for c in cols:
        if df.schema[c].is_float():
            exprs.append(pl.col(c).is_null() | pl.col(c).is_nan())
        else:
            exprs.append(pl.col(c).is_null())
    return ~pl.any_horizontal(exprs)


# ---------------------------------------------------------------------------
# Model inputs
# ---------------------------------------------------------------------------

def _to_model_inputs(
    df: pl.DataFrame,
    feature_cols: List[str],
) -> Dict[str, Any]:
    """Convert a Polars feature frame into arrays for the PyMC model."""
    keep_cols = feature_cols + ["event_subtype", "match_id", "player_id", "duration_s"]
    has_distance = "cum_total_distance_m" in df.columns
    if has_distance:
        keep_cols.append("cum_total_distance_m")
    has_position = "player_position" in df.columns
    if has_position:
        keep_cols.append("player_position")
    # Drop rows with any missing/NaN values (Polars drop_nulls does not catch
    # NaN floats; PyMC cannot model NaN observations cleanly under partial pooling).
    pdf = df.select(keep_cols).filter(_valid_rows_mask(df, keep_cols))

    # Encode categorical covariates.
    subtype_codes, subtype_uniques = _factorize_series(pdf["event_subtype"])

    # Map match_id & player_id to integer indices for partial pooling.
    # match_idx / player_idx are PER-EVENT (one code per event row).
    match_codes, match_uniques = _factorize_series(pdf["match_id"])
    player_codes, player_uniques = _factorize_series(pdf["player_id"])

    # Per-player match (and optional position) assignment, aligned to player_uniques order.
    unique_cols = ["player_id", "match_id"]
    if has_position:
        unique_cols.append("player_position")
    uniques_df = (
        pdf.select(unique_cols)
        .unique(subset=["player_id"], keep="first", maintain_order=True)
    )
    player_to_match = dict(
        zip(uniques_df["player_id"].to_list(), uniques_df["match_id"].to_list())
    )
    match_code_of = {m: i for i, m in enumerate(match_uniques)}
    player_match_idx = np.array(
        [match_code_of[player_to_match[p]] for p in player_uniques], dtype=np.int64
    )

    pos_extras: Dict[str, Any] = {}
    if has_position:
        player_to_pos = dict(
            zip(uniques_df["player_id"].to_list(), uniques_df["player_position"].to_list())
        )
        position_uniques = sorted({player_to_pos[p] for p in player_uniques})
        pos_code_of = {pos: i for i, pos in enumerate(position_uniques)}
        player_pos_idx = np.array(
            [pos_code_of[player_to_pos[p]] for p in player_uniques], dtype=np.int64
        )
        pos_extras = {
            "player_pos_idx": player_pos_idx,
            "n_positions": int(len(position_uniques)),
            "position_uniques": position_uniques,
        }

    # Standardize features (z-score) so all metrics have mean 0, variance 1.
    # This aligns feature scales with standard Normal(0, 1) and HalfNormal(1) priors
    # and prevents numerical overflow in HMC gradients.
    y_raw = pdf.select(feature_cols).to_numpy().astype(np.float64)
    y_mean = np.nanmean(y_raw, axis=0)
    y_std = np.nanstd(y_raw, axis=0)
    y_std[y_std == 0] = 1.0
    y = (y_raw - y_mean) / y_std

    # Match progress normalized to [0, 1] via cumulative distance / 10 km.
    if has_distance:
        progress = pdf["cum_total_distance_m"].to_numpy().astype(np.float64) / 10000.0
    else:
        progress = np.arange(len(pdf), dtype=np.float64) / max(len(pdf), 1)

    # Standardize duration
    dur_raw = pdf["duration_s"].to_numpy().astype(np.float64)
    dur_std = float(np.std(dur_raw)) if float(np.std(dur_raw)) > 0 else 1.0
    duration = (dur_raw - float(np.mean(dur_raw))) / dur_std

    return {
        "y": y,
        "y_mean": y_mean,
        "y_std": y_std,
        "dur_mean": float(np.mean(dur_raw)),
        "dur_std": dur_std,
        "match_progress": progress,
        "n_events": int(len(pdf)),
        "n_features": int(len(feature_cols)),
        "n_matches": int(len(match_uniques)),
        "n_players": int(len(player_uniques)),
        "match_idx": match_codes,
        "player_idx": player_codes,
        "player_match_idx": player_match_idx,
        "subtype_idx": subtype_codes,
        "n_subtypes": int(len(subtype_uniques)),
        "duration": duration,
        "feature_cols": feature_cols,
        "match_uniques": list(match_uniques),
        "player_uniques": list(player_uniques),
        "subtype_uniques": list(subtype_uniques),
        **pos_extras,
    }


# ---------------------------------------------------------------------------
# Hierarchical Bayesian model (PyMC)
# ---------------------------------------------------------------------------


def run_inference(
    model_inputs: Dict[str, Any],
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    target_accept: float = 0.9,
    joint: bool = False,
    anchor_feature: Optional[str] = "midhip_speed_mean",
    anchor_value: float = -1.0,
    match_pooling: str = "complete",
    player_noncentered: bool = False,
    position_effect: str = "none",
    random_seed: Optional[int] = None,
    return_idata: bool = False,
):
    """Sample the fatigue model with NUTS and return ``(model, posterior_ds)``.

    With ``return_idata=True`` returns ``(model, posterior_ds, idata)`` where
    ``idata`` is the full InferenceData including sample_stats and an
    event-level ``log_likelihood["y_event"]`` (summed over features) used for
    PSIS-LOO model comparison. ``idata.attrs["sample_time_s"]`` holds the
    sampling wall time.


    Uses PyMC's default ``nutpie`` sampler when the C toolchain can compile it;
    otherwise falls back to a pure-Python PyTensor linker + PyMC legacy NUTS
    (needed on macOS toolchains that can't compile pytensor's C extension).
    ``pm.sample`` returns an ArviZ ``InferenceData`` / ``DataTree``; this
    function extracts and returns the posterior ``xarray.Dataset`` for
    downstream compatibility.
    """
    def _c_linker_usable() -> bool:
        """Return True if pytensor can compile its C extension (needed by nutpie)."""
        cache_dir = os.path.expanduser(
            "~/.pytensor/compiledir_macOS-26.6.2-x86_64-i386-64bit-i386-3.12.16-64"
        )
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
        saved_linker = pytensor.config.linker
        pytensor.config.linker = "cvm"
        pytensor.config.cxx = ""
        try:
            f = pytensor.function([], pt.constant(1.0))
            f()
            return True
        except Exception:
            return False
        finally:
            pytensor.config.linker = saved_linker

    # Check both that the C toolchain compiles AND that nutpie is importable.
    try:
        import nutpie  # noqa: F401

        nutpie_available = True
    except Exception:
        nutpie_available = False

    use_nutpie = _c_linker_usable() and nutpie_available
    print(f"Using nutpie: {use_nutpie}")
    if not use_nutpie:
        # nutpie requires C compilation; hide it so PyMC uses its legacy NUTS sampler.
        sys.modules["nutpie"] = None
        pytensor.config.linker = "py"
        pytensor.config.cxx = ""

    if position_effect != "none" and "player_pos_idx" not in model_inputs:
        raise ValueError(
            "position_effect requires 'player_position' in feature table; "
            "re-run `python feature_eng.py`."
        )

    model = build_fatigue_model(
        model_inputs,
        joint=joint,
        anchor_feature=anchor_feature,
        anchor_value=anchor_value,
        match_pooling=match_pooling,
        player_noncentered=player_noncentered,
        position_effect=position_effect,
    )

    t0 = time.time()
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            compute_convergence_checks=False,
            progressbar=True,
            random_seed=random_seed,
        )
    sample_time_s = time.time() - t0

    posterior = idata.posterior
    posterior_ds = posterior.to_dataset() if hasattr(posterior, "to_dataset") else posterior

    if not return_idata:
        return model, posterior_ds

    # Event-level pointwise log-likelihood (summed over features): one value per
    # event, so "leave one out" means leaving out a whole event. Summing and
    # dropping the (event, feature) array keeps the file small.
    with model:
        pm.compute_log_likelihood(idata, var_names=["y_obs"], progressbar=False)
    # ArviZ >= 1.0 returns a DataTree (groups are nodes); older versions return
    # an InferenceData with Dataset attributes. Handle both.
    is_tree = hasattr(idata, "children") and not hasattr(idata.log_likelihood, "drop_vars")
    ll_ds = idata["log_likelihood"].to_dataset() if is_tree else idata.log_likelihood
    new_ll = xr.Dataset({"y_event": ll_ds["y_obs"].sum("feature")})
    if is_tree:
        del idata["log_likelihood"]
        idata["log_likelihood"] = xr.DataTree(new_ll)
    else:
        idata.log_likelihood = new_ll
    try:
        idata.attrs["sample_time_s"] = float(sample_time_s)
    except Exception:
        pass

    return model, posterior_ds, idata


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

# The 11 per-event pose biomechanical metrics (25 fps body-pose data) --
# the response set previously found to converge on the current 2-match data
# (the canonical "pose" mode). Cumulative distance (cum_total_distance_m,
# tracking-derived) serves as the fatigue time axis (progress), not a response.
#
# Three train modes are supported via TRAIN_MODES below:
#   * pose     — 11 pose biomechanical metrics, anchor midhip_speed_mean = -1.0
#   * tracking — 8 tracking mean+max/min metrics (speed, accel, turn radius,
#                turn speed), anchor speed_mean_mps = -1.0 (provisional;
#                anchor_experiment.py did not find a converged anchor at
#                200/200/4 chains on this dataset)
#   * full     — tracking + pose (19 features), anchor midhip_speed_mean = -1.0
#
# The speed-zone minute columns (jog <= 14 / run 15-19 / HSR 20-24 /
# sprint >= 25 km/h, end-exclusive) remain in the feature table
# (feature_eng.py / tracking_workload.py) but are NOT responses here:
# with 517 events / 41 players / 2 matches every design that adds them to
# y fails convergence (R-hat ~ 1.5-1.8 even at 500/500), including the
# 11+4 "all zones", 11+3 (no jog), 11+sprint-alone, and the tracking-only
# 4-zone variants (distance axis and match-minutes axis alike).  See
# plan_docs/PROGRESS_VS_ACCUMULATION_METRICS.md for the evidence and the
# recipe to admit them as known covariates (the one remaining sound role)
# if ever desired.
DEFAULT_FEATURE_COLS: List[str] = [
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

# The 8 tracking-derived per-event mean+max/min features (10 fps tracking data).
TRACKING_FEATURE_COLS: List[str] = [
    "speed_mean_mps",
    "speed_max_mps",
    "accel_mean_mps2",
    "accel_max_mps2",
    "turn_radius_mean_m",
    "turn_radius_min_m",
    "turn_speed_mean_deg_s",
    "turn_speed_max_deg_s",
]

# The 11 per-event pose biomechanical metrics (25 fps body-pose data).
POSE_FEATURE_COLS: List[str] = DEFAULT_FEATURE_COLS  # alias

# Combined: tracking + pose (19 features).
FULL_FEATURE_COLS: List[str] = TRACKING_FEATURE_COLS + POSE_FEATURE_COLS

# Mode -> (feature_cols, anchor_feature, anchor_value).
# None anchor means "use the mode default from TRAIN_MODES".
# To run unanchored, pass anchor_feature="" (falsy — the existing
# `if anchor_feature and anchor_feature in feature_cols` guard skips anchoring).
TRAIN_MODES: Dict[str, Tuple[List[str], Optional[str], float]] = {
    "pose":     (POSE_FEATURE_COLS,     "midhip_speed_mean", -1.0),
    "tracking": (TRACKING_FEATURE_COLS, "speed_mean_mps",    -1.0),
    "full":     (FULL_FEATURE_COLS,     "midhip_speed_mean", -1.0),
}


def model_file_suffix(
    train_mode: str = "full",
    match_pooling: str = "complete",
    position_effect: str = "random",
    player_noncentered: bool = False,
    joint: bool = False,
) -> str:
    """Return the canonical filename suffix for ``fatigue_idata*.nc``.

    Always includes ``_{train_mode}`` (and ``_joint`` if ``joint=True``).
    Options matching their defaults (``match_pooling="complete"``,
    ``position_effect="random"``, ``player_noncentered=False``) are omitted;
    non-default options are appended in fixed order:
    ``_{train_mode}[_joint][_{match_pooling}][_{position_effect}][_{player_noncentered}]``.
    """
    parts: List[str] = [f"_{train_mode}"]
    if joint:
        parts.append("_joint")
    if match_pooling != "complete":
        if match_pooling == "none":
            parts.append("_nopool")
        else:
            parts.append(f"_{match_pooling}")
    if position_effect != "random":
        if position_effect == "none":
            parts.append("_noeffect")
        else:
            parts.append(f"_{position_effect}")
    if player_noncentered:
        parts.append("_noncenter")
    return "".join(parts)


def _select_holdout_row(
    df: pl.DataFrame,
    *,
    holdout_seed: Optional[int] = None,
    holdout_minute_start: Optional[float] = None,
    holdout_minute_end: Optional[float] = None,
    holdout_player_id: Optional[int] = None,
) -> Tuple[pl.DataFrame, pl.DataFrame, int]:
    """Filter candidate rows by player/minute constraints and hold out one random row.

    Returns ``(holdout_row, train_df, holdout_pos)`` where ``holdout_row`` is a
    1-row DataFrame and ``train_df`` has the held-out row excluded.
    """
    rng = np.random.default_rng(holdout_seed)
    candidate_df: pl.DataFrame = df

    if holdout_player_id is not None:
        if "player_id" not in df.columns:
            raise ValueError(
                "--holdout_player_id requires a player_id column in the feature table."
            )
        candidate_df = candidate_df.filter(pl.col("player_id") == int(holdout_player_id))
        if candidate_df.is_empty():
            raise ValueError(
                f"No feature rows with player_id={holdout_player_id}; "
                "cannot select a holdout row."
            )

    if holdout_minute_start is not None or holdout_minute_end is not None:
        if "minute_start" not in df.columns:
            raise ValueError(
                "--holdout_minute_start/--holdout_minute_end require a "
                "minute_start column in the feature table."
            )
        lo = (
            float(holdout_minute_start)
            if holdout_minute_start is not None
            else float("-inf")
        )
        hi = (
            float(holdout_minute_end)
            if holdout_minute_end is not None
            else float("inf")
        )
        candidate_df = candidate_df.filter(
            (pl.col("minute_start") >= lo) & (pl.col("minute_start") <= hi)
        )
        if candidate_df.is_empty():
            player_ctx = (
                f" and player_id={holdout_player_id}"
                if holdout_player_id is not None
                else ""
            )
            raise ValueError(
                f"No feature rows with minute_start in [{lo}, {hi}]{player_ctx}; "
                "cannot select a holdout row."
            )

    holdout_pos = int(rng.integers(0, len(candidate_df)))
    holdout_row: pl.DataFrame = candidate_df[holdout_pos]
    train_df: pl.DataFrame = df.filter(
        pl.col("__i__") != holdout_row["__i__"][0]
    ).drop("__i__")
    return holdout_row, train_df, holdout_pos


def run_fatigue_model(
    feature_cols: Optional[List[str]] = None,
    train_mode: str = "full",
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    target_accept: float = 0.9,
    joint: bool = False,
    anchor_feature: Optional[str] = None,
    anchor_value: Optional[float] = None,
    out_dir: Optional[str] = None,
    holdout_seed: Optional[int] = None,
    plot_path: Optional[str] = None,
    holdout_minute_start: Optional[float] = None,
    holdout_minute_end: Optional[float] = None,
    holdout_player_id: Optional[int] = None,
    output_model_diagram: bool = False,
    output_convergence_plot: bool = False,
    match_pooling: str = "complete",
    nuts_sampling_seed: Optional[int] = None,
    player_noncentered: bool = False,
    position_effect: str = "random",
) -> str:
    """Load features, hold out one random sample, build the hierarchical
    Bayesian model, run NUTS, persist the InferenceData trace to NetCDF, and generate
    a fatigue-shift plot for the held-out event.

    Modelled responses are determined by ``train_mode`` (default: ``full``),
    which maps to a feature set and anchor via ``TRAIN_MODES``. Explicit
    ``feature_cols`` / ``anchor_feature`` / ``anchor_value`` arguments override
    the mode defaults; pass ``anchor_feature=""`` to run unanchored.

    The fatigue time axis is cumulative distance (``cum_total_distance_m``).

    Args:
        train_mode: Feature-set mode — ``"pose"`` (11 pose features),
            ``"tracking"`` (8 tracking features), or ``"full"`` (19 features).
            Default: ``"full"``.
        anchor_feature: Feature to anchor for sign/scale identification.
            None -> use the mode default from TRAIN_MODES. Empty string ""
            -> unanchored (all phi loadings free). Explicit value overrides
            the mode default.
        anchor_value: Value to fix the anchored loading at. None -> use the
            mode default from TRAIN_MODES.
        holdout_seed: Random seed for reproducible holdout selection (None = random).
        plot_path: Output path for the fatigue-shift PNG.  Defaults to
            ``visuals/fatigue_shift_holdout_{train_mode}.png`` in the
            ``visuals/`` folder of the repository root (no suffix for full mode).
        holdout_minute_start: Earliest match minute (inclusive) the holdout event
            may occur at. If only this is set, minute must be >= start.
        holdout_minute_end: Latest match minute (inclusive) the holdout event
            may occur at. If only this is set, minute must be <= end.
            If both are unset, the holdout row is chosen uniformly at random as
            before.
        holdout_player_id: Optional player_id to restrict holdout event
            selection to. Composes with holdout_minute_start/holdout_minute_end.
    """
    # ---- Resolve train mode ----
    if train_mode not in TRAIN_MODES:
        raise ValueError(
            f"Unknown train_mode {train_mode!r}; choose from {list(TRAIN_MODES.keys())}"
        )
    mode_cols, mode_anchor, mode_anchor_val = TRAIN_MODES[train_mode]

    # Explicit args override mode defaults.
    if feature_cols is None:
        feature_cols = mode_cols
    if anchor_feature is None:
        anchor_feature = mode_anchor
    if anchor_value is None:
        anchor_value = mode_anchor_val

    print(f"[*] Train mode: {train_mode}  ({len(feature_cols)} response features)")
    print(f"[*] Anchor: {anchor_feature} = {anchor_value}")

    model_data_dir = out_dir or os.path.join(_ROOT, "model_data")
    os.makedirs(model_data_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Load & clean feature data                                        #
    # ------------------------------------------------------------------ #
    frames: List[pl.DataFrame] = []
    for match_id in MATCH_IDS:
        p = os.path.join(FEATURES_CACHE, f"{match_id}_fatigue_features.parquet")
        if not os.path.exists(p):
            print(f"[!] Feature parquet missing for {match_id}: {p}")
            continue
        frames.append(pl.read_parquet(p))
    if not frames:
        raise FileNotFoundError("No feature parquets found to model.")

    df = pl.concat(frames)
    print(f"[*] Loaded {len(df):,} combined feature rows across {df['match_id'].n_unique()} matches.")

    # Drop rows with missing/NaN feature values (PyMC cannot handle NaN observations).
    # Note: Polars drop_nulls does not catch NaN floats — use a NaN-aware mask.
    before = len(df)
    df = df.filter(_valid_rows_mask(df, feature_cols))
    after = len(df)
    if after < before:
        print(f"[!] Dropped {before - after} rows with missing/NaN feature values ({after} remain).")

    # Add a stable row id so we can exclude the holdout row from training
    # irrespective of which (possibly filtered) frame it was drawn from.
    df = df.with_row_index("__i__")

    # ------------------------------------------------------------------ #
    # 2. Hold out ONE random event row                                    #
    # ------------------------------------------------------------------ #
    holdout_row, train_df, holdout_pos = _select_holdout_row(
        df,
        holdout_seed=holdout_seed,
        holdout_minute_start=holdout_minute_start,
        holdout_minute_end=holdout_minute_end,
        holdout_player_id=holdout_player_id,
    )

    print(
        f"[*] Held out row {holdout_pos}: "
        f"player_id={holdout_row['player_id'][0]}  "
        f"match_id={holdout_row['match_id'][0]}  "
        f"event_subtype={holdout_row['event_subtype'][0]}  "
        f"minute_start={holdout_row['minute_start'][0] if 'minute_start' in holdout_row.columns else 'N/A'}"
    )
    print(f"[*] Training on {len(train_df):,} rows (holdout excluded).")

    # ------------------------------------------------------------------ #
    # 3. Build model inputs (standardization stats) on training data     #
    # ------------------------------------------------------------------ #
    model_inputs = _to_model_inputs(train_df, feature_cols)

    mode_suffix = f"_{train_mode}"
    file_suffix = model_file_suffix(
        train_mode=train_mode,
        match_pooling=match_pooling,
        position_effect=position_effect,
        player_noncentered=player_noncentered,
        joint=joint,
    )
    idata_path = os.path.join(
        model_data_dir,
        f"fatigue_idata{file_suffix}.nc",
    )
    print(f"[*] Match pooling: {match_pooling}")
    print(f"[*] Position effect: {position_effect}")

    # ------------------------------------------------------------------ #
    # 3b. Build model on training data & run NUTS                        #
    # ------------------------------------------------------------------ #
    model, trace, idata = run_inference(
        model_inputs,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        joint=joint,
        anchor_feature=anchor_feature,
        anchor_value=anchor_value,
        match_pooling=match_pooling,
        player_noncentered=player_noncentered,
        position_effect=position_effect,
        random_seed=nuts_sampling_seed,
        return_idata=True,
    )

    # Full InferenceData (posterior + sample_stats + event-level log-likelihood)
    # for model comparison (experiments/compare_models.py).
    idata.to_netcdf(idata_path)
    print(f"[✓] Wrote full InferenceData -> {idata_path}")

    if output_model_diagram:
        graph = pm.model_to_graphviz(model)
        graph.render(f"pymc_model_diagram{mode_suffix}", directory=model_data_dir, format="png", cleanup=True)
        print(f"[✓] Wrote GraphViz model diagram -> {model_data_dir}/pymc_model_diagram{mode_suffix}.png")

    # Model convergence plot saved to model_data/.
    if output_convergence_plot:
        plot_convergence_trace(trace, out_path=f"{model_data_dir}/fatigue_convergence{mode_suffix}.png")

    # Summary of the fatigue slope (primary quantity of interest).
    try:
        print("Summary of beta_p:")
        summary = az.summary(trace, var_names=["beta_p"], round_to=3)
        # print(summary.to_string())
        print(summary.describe())
        # print("Summary of f_latent:")
        # lat_summ = az.summary(trace, var_names=["f_latent"], round_to=3)
        # print(lat_summ.describe())
    except Exception:
        pass

    # ------------------------------------------------------------------ #
    # 4. Fatigue-shift plot for the held-out event                       #
    # ------------------------------------------------------------------ #
    plot_fatigue_shift(holdout_row, model_inputs, trace, feature_cols, plot_path, train_mode, joint)

    return idata_path


def main() -> None:
    """Run the hierarchical Bayesian fatigue model (PyMC).

    Holds out one random event, trains on the remainder, runs NUTS inference,
    and produces a fatigue-shift plot for the held-out sample.

    Expects feature Parquet files to already exist in FEATURES_DIR
    (produced by the ``feature_eng.py`` script).
    """
    parser = argparse.ArgumentParser(
        description="Run the hierarchical Bayesian fatigue model."
    )
    parser.add_argument(
        "--holdout_seed",
        type=int,
        default=None,
        help="Random seed for reproducible holdout selection (None = random each run).",
    )
    parser.add_argument(
        "--holdout_minute_start",
        type=float,
        default=None,
        help="Earliest match minute (inclusive) the holdout event may occur at. "
        "If only this is set, minute must be >= start.",
    )
    parser.add_argument(
        "--holdout_minute_end",
        type=float,
        default=None,
        help="Latest match minute (inclusive) the holdout event may occur at. "
        "If only this is set, minute must be <= end.",
    )
    parser.add_argument(
        "--holdout_player_id",
        type=int,
        default=None,
        help="Restrict holdout event selection to this player_id "
        "(composable with --holdout_minute_*).",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=100,
        help="Number of posterior draws per chain.",
    )
    parser.add_argument(
        "--tune",
        type=int,
        default=100,
        help="Number of tuning steps per chain.",
    )
    parser.add_argument(
        "--chains",
        type=int,
        default=4,
        help="Number of chains.",
    )
    parser.add_argument(
        "--train_mode",
        type=str,
        default="full",
        choices=list(TRAIN_MODES.keys()),
        help="Feature set mode: 'pose' (11 pose features only), "
             "'tracking' (8 tracking mean+max features only), "
             "or 'full' (tracking + pose, 19 total). Default: full.",
    )
    parser.add_argument(
        "--match_pooling",
        type=str,
        default="complete",
        choices=["none", "partial", "complete"],
        help="Pooling of match-level hyperpriors: 'none' (independent per match), "
             "'partial' (shared global distribution) or 'complete' "
             "(one shared set, default).",
    )
    parser.add_argument(
        "--player_noncentered",
        action="store_true",
        help="Non-centred player-level alpha_p/beta_p (mu + sigma*z). Output files get a '_noncenter' suffix.",
    )
    parser.add_argument(
        "--position_effect",
        type=str,
        default="random",
        choices=list(POSITION_EFFECT_MODES),
        help="Player position effect on alpha_p/beta_p priors: 'none', 'fixed' (ZeroSumNormal), "
             "or 'random' (default, non-centred hierarchical Normal).",
    )
    parser.add_argument(
        "--nuts_sampling_seed",
        type=int,
        default=None,
        help="Seed for NUTS sampling (None = random).",
    )
    parser.add_argument(
        "--anchor_feature",
        type=str,
        default=None,
        help="Feature to anchor for sign/scale identification (None = mode default; '' = unanchored).",
    )
    parser.add_argument(
        "--anchor_value",
        type=float,
        default=None,
        help="Value to fix the anchored loading at (None = mode default).",
    )
    parser.add_argument(
        "--output_model_diagram",
        action="store_true",
        help="Outputs a graphviz diagram of the model to a file named 'pymc_model_diagram.png' in the model_data directory.",
    )
    parser.add_argument(
        "--output_convergence_plot",
        action="store_true",
        help="Write the convergence trace plot (fatigue_convergence_<mode>.png) to model_data/.",
    )
    args = parser.parse_args()

    run_fatigue_model(
        train_mode=args.train_mode,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        holdout_seed=args.holdout_seed,
        holdout_minute_start=args.holdout_minute_start,
        holdout_minute_end=args.holdout_minute_end,
        holdout_player_id=args.holdout_player_id,
        output_model_diagram=args.output_model_diagram,
        output_convergence_plot=args.output_convergence_plot,
        match_pooling=args.match_pooling,
        nuts_sampling_seed=args.nuts_sampling_seed,
        player_noncentered=args.player_noncentered,
        position_effect=args.position_effect,
        anchor_feature=args.anchor_feature,
        anchor_value=args.anchor_value,
    )


if __name__ == "__main__":
    main()
