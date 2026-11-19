"""
SkillCorner Analytics Cup 2 — Hierarchical Bayesian Fatigue Model (PyMC)
========================================================================

Hierarchical Bayesian model for the fatigue-prediction pipeline:
hierarchical Bayesian model with partial pooling event → player → match
and a latent per-player fatigue trajectory.

Modelled responses (``y``) are selected with ``--train_mode`` (default
``full``) via ``TRAIN_MODES``:

* ``pose``     — the 12 per-event pose biomechanical metrics
  (25 fps body-pose data). This is the canonical set previously found to
  converge on the current 2-match data.
* ``tracking`` — 8 tracking-derived mean+max/min features
  (10 fps tracking data: speed, accel, turn radius, turn speed). New and
  unproven — the anchor experiment found no anchor that clears R-hat 1.01
  at 200/200/4 chains, so tracking mode should be treated as exploratory.
* ``full``     — default: tracking + pose (20 features). New and unproven.

Cumulative distance (``cum_total_distance_m``) is the time/effort axis of the
latent fatigue trajectory, not a modelled response. Per-mode anchors: pose/full
anchor ``midhip_speed_mean`` (φ = −1.0); tracking anchors ``speed_mean_mps``
(φ = −1.0, provisional). Pass ``feature_cols`` / ``anchor_feature`` /
``anchor_value`` to override the mode defaults; ``anchor_feature=""`` runs
unanchored (all φ loadings free — only useful for diagnostics).
Outputs are namespaced per mode (``fatigue_trace_pose.nc``,
``fatigue_trace_tracking.nc``, ``fatigue_convergence_<mode>.png``,
``fatigue_shift_holdout_<mode>.png``; ``full`` keeps the unsuffixed names).

The speed-zone minute columns (jog <= 14 / run 15-19 / HSR 20-24 /
sprint >= 25 km/h, end-exclusive, 10 fps tracking data) remain in the
feature table (``feature_eng.py`` / ``tracking_workload.py``) but are
*not* modelled here: on the current 2-match data every design that puts
them in ``y`` fails to converge (see
``plan_docs/PROGRESS_VS_ACCUMULATION_METRICS.md`` Sec. 3-4). Their one
remaining sound role is as known covariates (recipe: Sec. 9 of that doc).

Feature engineering lives in ``feature_eng.py``; this module
consumes the Parquet feature tables it produces.

Model metadata is written to ``model_data/`` as NetCDF (ArviZ InferenceData).

Holdout plots are written to the current working directory.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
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

from feature_eng import FEATURES_CACHE, MATCH_IDS  # noqa: E402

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
    # Drop rows with any missing/NaN values (Polars drop_nulls does not catch
    # NaN floats; PyMC cannot model NaN observations cleanly under partial pooling).
    pdf = df.select(keep_cols).filter(_valid_rows_mask(df, keep_cols))

    # Encode categorical covariates.
    subtype_codes, subtype_uniques = _factorize_series(pdf["event_subtype"])

    # Map match_id & player_id to integer indices for partial pooling.
    # match_idx / player_idx are PER-EVENT (one code per event row).
    match_codes, match_uniques = _factorize_series(pdf["match_id"])
    player_codes, player_uniques = _factorize_series(pdf["player_id"])

    # Per-player match assignment (aligned to player_uniques order), used as the
    # match-level prior mean for the player-level intercept/slope.
    uniques_df = (
        pdf.select(["player_id", "match_id"])
        .unique(subset=["player_id"], keep="first", maintain_order=True)
    )
    player_to_match = dict(
        zip(uniques_df["player_id"].to_list(), uniques_df["match_id"].to_list())
    )
    match_code_of = {m: i for i, m in enumerate(match_uniques)}
    player_match_idx = np.array(
        [match_code_of[player_to_match[p]] for p in player_uniques], dtype=np.int64
    )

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
    }


# ---------------------------------------------------------------------------
# Hierarchical Bayesian model (PyMC)
# ---------------------------------------------------------------------------

def build_fatigue_model(
    model_inputs: Dict[str, Any],
    joint: bool = False,
    anchor_feature: Optional[str] = "midhip_speed_mean",
    anchor_value: float = -1.0,
):
    """Build the hierarchical Bayesian fatigue model.

    Latent fatigue state per player in match at normalized match progress t in [0, 1]::

        f[m, p, t] = alpha_p + beta_p * t + eps

    with player-level partial pooling to match-level hyperpriors, and a
    per-feature likelihood::

        y[k] ~ Normal(lambda_k + phi_k * f + gamma_k * covariates, sigma_k)

    ``y`` is the standardised response set (the 12 pose biomechanical
    metrics, see DEFAULT_FEATURE_COLS).
    The fatigue time axis ``t`` is ``cum_total_distance_m`` / 10 km
    (tracking-derived) and is a coordinate of the latent trajectory, not
    a response.

    The factor loading phi for `anchor_feature` (default: midhip_speed_mean) is
    anchored to `anchor_value` (default: -1.0). Because physical fatigue reduces
    running speed, the default fixes both sign reflection across MCMC chains and
    factor scale indeterminacy, ensuring that a positive beta_p unambiguously
    represents accumulated fatigue.

    Returns the PyMC model (requires ``pymc`` to be installed).
    """
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ImportError as exc:  # pragma: no cover - guarded optional dep
        raise ImportError(
            "pymc is required to build/fit the Bayesian fatigue model. "
            "Install it with `uv add pymc`."
        ) from exc

    y = model_inputs["y"]
    n_events = model_inputs["n_events"]
    n_features = model_inputs["n_features"]
    n_matches = model_inputs["n_matches"]
    n_players = model_inputs["n_players"]
    match_idx = model_inputs["match_idx"]
    player_idx = model_inputs["player_idx"]
    subtype_idx = model_inputs["subtype_idx"]
    n_subtypes = model_inputs["n_subtypes"]
    duration = model_inputs["duration"]
    player_match_idx = model_inputs["player_match_idx"]
    feature_cols = model_inputs["feature_cols"]

    coords = {
        "event": np.arange(n_events),
        "feature": np.arange(n_features),
        "match": np.arange(n_matches),
        "player": np.arange(n_players),
        "subtype": np.arange(n_subtypes),
    }

    with pm.Model(coords=coords) as model:
        # ------- Match-level hyperpriors -------
        mu_match = pm.Normal("mu_match", mu=0.0, sigma=1.0, dims="match")
        sigma_match = pm.HalfNormal("sigma_match", sigma=1.0, dims="match")
        nu_match = pm.Normal("nu_match", mu=0.0, sigma=0.5, dims="match")
        tau_match = pm.HalfNormal("tau_match", sigma=0.5, dims="match")

        # ------- Player-level fatigue intercept & slope (partial pooling) -------
        # match_idx is per-event; player_match_idx is per-player (size n_players),
        # so the player-level priors are keyed by the player's own match.
        alpha_p = pm.Normal(
            "alpha_p", mu=mu_match[player_match_idx], sigma=sigma_match[player_match_idx], dims="player"
        )
        beta_p = pm.Normal(
            "beta_p", mu=nu_match[player_match_idx], sigma=tau_match[player_match_idx], dims="player"
        )

        # Match progress (normalized: cumulative distance / 10 km) as the time covariate.
        match_progress = model_inputs["match_progress"]
        progress = pm.Data("match_progress", match_progress, dims="event")
        f_latent = alpha_p[player_idx] + beta_p[player_idx] * progress
        f_latent = pm.Deterministic("f_latent", f_latent, dims="event")

        # ------- Covariates: event duration + subtype -------
        gamma_dur = pm.Normal("gamma_dur", mu=0.0, sigma=1.0, dims="feature")
        gamma_subtype = pm.Normal(
            "gamma_subtype", mu=0.0, sigma=1.0, dims=("feature", "subtype")
        )
        covariate_effect = (
            gamma_dur[:, None] * duration[None, :]
            + gamma_subtype[:, subtype_idx]
        )  # (feature, event)

        # ------- Per-feature likelihood & factor loadings -------
        lam = pm.Normal("lam", mu=0.0, sigma=1.0, dims="feature")
        sigma = pm.HalfNormal("sigma", sigma=1.0, dims="feature")

        if anchor_feature and anchor_feature in feature_cols:
            anchor_idx = feature_cols.index(anchor_feature)
            # Anchor loading: fixes sign reflection across chains and identifies scale.
            # Default -1.0 on midhip_speed_mean (fatigue reduces running speed) guarantees
            # that positive beta_p unambiguously represents accumulated fatigue (measured in
            # standard deviations of speed reduction).  For a tracking-only response set the
            # convention flips (e.g. cum_min_sprint = +1: positive f = above-peers sprint
            # accumulation); pass anchor_value explicitly in that case.
            phi_anchor = pt.as_tensor_variable(np.array([anchor_value]))
            phi_free = pm.Normal("phi_free", mu=0.0, sigma=1.0, shape=n_features - 1)
            if anchor_idx == 0:
                phi_tensor = pt.concatenate([phi_anchor, phi_free])
            elif anchor_idx == n_features - 1:
                phi_tensor = pt.concatenate([phi_free, phi_anchor])
            else:
                phi_tensor = pt.concatenate([phi_free[:anchor_idx], phi_anchor, phi_free[anchor_idx:]])
            phi = pm.Deterministic("phi", phi_tensor, dims="feature")
        else:
            phi = pm.Normal("phi", mu=0.0, sigma=1.0, dims="feature")

        mu = lam[:, None] + phi[:, None] * f_latent[None, :] + covariate_effect

        if joint:
            # Optional multivariate likelihood with LKJ correlation prior.
            chol_corr = pm.LKJCholeskyCov(
                "chol_corr", n=n_features, eta=2.0, sd_dist=pm.HalfNormal.dist(1.0)
            )
            pm.MvNormal(
                "y_obs",
                mu=mu.T,
                chol=chol_corr,
                observed=y,
                dims=("event", "feature"),
            )
        else:
            pm.Normal("y_obs", mu=mu.T, sigma=sigma, observed=y, dims=("event", "feature"))

    return model


def run_inference(
    model_inputs: Dict[str, Any],
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    target_accept: float = 0.9,
    joint: bool = False,
    anchor_feature: Optional[str] = "midhip_speed_mean",
    anchor_value: float = -1.0,
):
    """Sample the fatigue model with NUTS and return the model + an InferenceData.

    Uses PyMC's default ``nutpie`` sampler when the C toolchain can compile it;
    otherwise falls back to a pure-Python PyTensor linker + PyMC legacy NUTS
    (needed on macOS toolchains that can't compile pytensor's C extension).
    The InferenceData is rebuilt with explicit dims from
    ``model.named_vars_to_dims`` (PyMC's auto-ArviZ conversion mis-infers dims
    for the per-event latent variable).
    """
    import shutil
    import sys

    import arviz as az
    import pytensor
    import xarray as xr
    from pymc.backends.arviz import coords_and_dims_for_inferencedata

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
            import pytensor.tensor as pt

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

    import pymc as pm

    model = build_fatigue_model(
        model_inputs, joint=joint, anchor_feature=anchor_feature, anchor_value=anchor_value
    )

    model_coords, model_dims = coords_and_dims_for_inferencedata(model)

    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=False,
            compute_convergence_checks=False,
            progressbar=True,
        )

    observed_names = {rv.name for rv in model.observed_RVs}
    posterior_arrays = {}
    for name in trace.varnames:
        if name in observed_names or name not in model_dims:
            continue
        arr = np.asarray(trace.get_values(name, combine=False))
        n_var = len(model_dims[name])
        sample_shape = arr.shape[: arr.ndim - n_var]
        if arr.ndim == n_var:
            # a single chain/draw collapsed; promote to (1, 1, *shape)
            arr = arr[None, None, ...]
            sample_shape = (1, 1)
        elif len(sample_shape) == 1:
            # one sample axis -> treat as draws, prepend chain=1
            arr = arr[None, ...]
            sample_shape = (1, sample_shape[0])
        var_coords = {"chain": np.arange(sample_shape[0]), "draw": np.arange(sample_shape[1])}
        for i, dname in enumerate(model_dims[name]):
            var_coords[dname] = model_coords[dname]
        posterior_arrays[name] = xr.DataArray(
            arr, dims=["chain", "draw"] + model_dims[name], coords=var_coords
        )

    idata = xr.Dataset(posterior_arrays)

    return model, idata


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

# The 12 per-event pose biomechanical metrics (25 fps body-pose data) --
# the response set previously found to converge on the current 2-match data
# (the canonical "pose" mode). Cumulative distance (cum_total_distance_m,
# tracking-derived) serves as the fatigue time axis (progress), not a response.
#
# Three train modes are supported via TRAIN_MODES below:
#   * pose     — 12 pose biomechanical metrics, anchor midhip_speed_mean = -1.0
#   * tracking — 8 tracking mean+max/min metrics (speed, accel, turn radius,
#                turn speed), anchor speed_mean_mps = -1.0 (provisional;
#                anchor_experiment.py did not find a converged anchor at
#                200/200/4 chains on this dataset)
#   * full     — tracking + pose (20 features), anchor midhip_speed_mean = -1.0
#
# The speed-zone minute columns (jog <= 14 / run 15-19 / HSR 20-24 /
# sprint >= 25 km/h, end-exclusive) remain in the feature table
# (feature_eng.py / tracking_workload.py) but are NOT responses here:
# with 517 events / 41 players / 2 matches every design that adds them to
# y fails convergence (R-hat ~ 1.5-1.8 even at 500/500), including the
# 12+4 "all zones", 12+3 (no jog), 12+sprint-alone, and the tracking-only
# 4-zone variants (distance axis and match-minutes axis alike).  See
# plan_docs/PROGRESS_VS_ACCUMULATION_METRICS.md for the evidence and the
# recipe to admit them as known covariates (the one remaining sound role)
# if ever desired.
DEFAULT_FEATURE_COLS: List[str] = [
    "stride_mean",
    "stride_median",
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

# The 12 per-event pose biomechanical metrics (25 fps body-pose data).
POSE_FEATURE_COLS: List[str] = DEFAULT_FEATURE_COLS  # alias

# Combined: tracking + pose (20 features).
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
        train_mode: Feature-set mode — ``"pose"`` (12 pose features),
            ``"tracking"`` (8 tracking features), or ``"full"`` (20 features).
            Default: ``"full"``.
        anchor_feature: Feature to anchor for sign/scale identification.
            None -> use the mode default from TRAIN_MODES. Empty string ""
            -> unanchored (all phi loadings free). Explicit value overrides
            the mode default.
        anchor_value: Value to fix the anchored loading at. None -> use the
            mode default from TRAIN_MODES.
        holdout_seed: Random seed for reproducible holdout selection (None = random).
        plot_path: Output path for the fatigue-shift PNG.  Defaults to
            ``fatigue_shift_holdout{mode_suffix}.png`` in the current working
            directory (no suffix for full mode).
        holdout_minute_start: Earliest match minute (inclusive) the holdout event
            may occur at. If only this is set, minute must be >= start.
        holdout_minute_end: Latest match minute (inclusive) the holdout event
            may occur at. If only this is set, minute must be <= end.
            If both are unset, the holdout row is chosen uniformly at random as
            before.
    """
    try:
        import arviz as az
    except ImportError as exc:
        raise ImportError("arviz is required to save the trace.") from exc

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

    out_dir = out_dir or os.path.join(_ROOT, "model_data")
    os.makedirs(out_dir, exist_ok=True)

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
    rng = np.random.default_rng(holdout_seed)

    # Optional minute-range filter for the holdout row.
    candidate_df: pl.DataFrame = df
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
        candidate_df = df.filter(
            (pl.col("minute_start") >= lo) & (pl.col("minute_start") <= hi)
        )
        if candidate_df.is_empty():
            raise ValueError(
                f"No feature rows with minute_start in [{lo}, {hi}]; "
                "cannot select a holdout row."
            )

    holdout_pos = int(rng.integers(0, len(candidate_df)))
    holdout_row: pl.DataFrame = candidate_df[holdout_pos]  # 1-row DataFrame
    train_df: pl.DataFrame = df.filter(
        pl.col("__i__") != holdout_row["__i__"][0]
    ).drop("__i__")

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

    mode_suffix = f"_{train_mode}" if train_mode != "full" else ""
    joint_suffix = "_joint" if joint else ""
    trace_path = os.path.join(out_dir, f"fatigue_trace{mode_suffix}{joint_suffix}.nc")

    # ------------------------------------------------------------------ #
    # 3b. Build model on training data & run NUTS                        #
    # ------------------------------------------------------------------ #
    model, trace = run_inference(
        model_inputs,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        joint=joint,
        anchor_feature=anchor_feature,
        anchor_value=anchor_value,
    )

    trace.to_netcdf(trace_path)
    print(f"[✓] Wrote InferenceData trace -> {trace_path}")

    # Model convergence plot saved to model_data/.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # prune variables so the subplot count stays under
        # rcParams['plot.max_subplots'] (default 40). plot_trace raises
        # before returning a figure, so we must limit the input data.
        print(trace.data_vars)
        print("Coord names:", trace._coord_names)
        for name, var in trace.data_vars.items():
          print(f"{name:20s} dims={var.dims}  shape={var.shape}")
        az.plot_trace(trace, var_names=["f_latent"], coords={"event": slice(0, 39)}) #, compact=True)
        conv_path = os.path.join(out_dir, f"fatigue_convergence{mode_suffix}.png")
        plt.savefig(conv_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[✓] Convergence plot saved -> {conv_path}")
    except Exception as exc:
        print(f"[!] Could not save convergence plot: {exc}")

    # Summary of the fatigue slope (primary quantity of interest).
    try:
        print("Summary of beta_p:")
        summary = az.summary(trace, var_names=["beta_p"], round_to=3)
        print(summary.to_string())
        print("Summary of f_latent:")
        lat_summ = az.summary(trace, var_names=["f_latent"], round_to=3)
        print(lat_summ.describe())
    except Exception:
        pass

    # ------------------------------------------------------------------ #
    # 4. Fatigue-shift plot for the held-out event                       #
    # ------------------------------------------------------------------ #
    out_png = plot_path or os.path.join(os.getcwd(), f"fatigue_shift_holdout{mode_suffix}.png")
    plot_fatigue_shift(holdout_row, model_inputs, trace, feature_cols, out_png, train_mode, joint)

    return trace_path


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
    mode_suffix = f"_{train_mode}" if train_mode != "full" else ""
    full_pool = ["_joint", ""] if joint else ["", "_joint"]
    same_mode_other_joint = f"{mode_suffix}{'_joint' if not joint else ''}"
    remaining = [s for s in ("_pose", "_pose_joint",
                             "_tracking", "_tracking_joint",
                             "", "_joint")]
    candidates, seen = [], set()
    for s in [f"{mode_suffix}{joint_suffix}", *full_pool, same_mode_other_joint, *remaining]:
        if s not in seen:
            seen.add(s)
            candidates.append(s)

    emperical_data = None
    for suffix in candidates:
        candidate = os.path.join(_ROOT, "model_data", f"fatigue_trace{suffix}.nc")
        if os.path.exists(candidate):
            try:
                import arviz as az
                emperical_data = az.from_netcdf(candidate)
                break
            except Exception:
                emperical_data = None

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


def plot_fatigue_shift(
    holdout_row: pl.DataFrame,
    model_inputs: Dict[str, Any],
    trace,
    feature_cols: List[str],
    out_path: str,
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
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde

    baseline_f, event_f = _compute_holdout_fatigue_factor(
        holdout_row, model_inputs, trace, feature_cols, train_mode, joint
    )

    # ---- Collect metadata for the title ----
    player_id  = holdout_row["player_id"][0]
    match_id   = holdout_row["match_id"][0]
    event_sub  = holdout_row["event_subtype"][0] if "event_subtype" in holdout_row.columns else "N/A"
    minute_val = holdout_row["minute_start"][0] if "minute_start" in holdout_row.columns else None
    minute_str = f"min {minute_val:.0f}" if minute_val is not None else "mid-match"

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

    print("\n=== Panel 2 & 3 debug values ===")
    for i, col in enumerate(feature_cols):
        z_pos   = y_obs_z[i] > 0
        phi_pos = phi_mean[i] > 0
        print(
            f"{i:2d}: {col:25s}  z={y_obs_z[i]:+9.3f}  phi={phi_mean[i]:+9.3f}  "
            f"contrib={contrib[i]:+9.3f}  "
            f"panel2={'pos' if z_pos else 'neg'}  "
            f"panel3={'salmon' if contrib[i] > 0 else 'blue'}  "
            f"expected3={'salmon' if z_pos == phi_pos else 'blue'}"
        )

    # ------------------------------------------------------------------ #
    # Figure layout: three panels                                         #
    # ------------------------------------------------------------------ #
    BASELINE_COL  = "#58a6ff"   # blue  — fresh / baseline
    EVENT_COL     = "#f78166"   # salmon — above-avg / fatigued direction
    FRESH_COL     = "#58a6ff"   # blue  — freshness contribution
    FATIGUE_COL   = "#f78166"   # salmon — fatigue contribution
    NEUTRAL_COL   = "#8b949e"   # neutral gray — baseline KDE (pairs w/ blue & salmon)
    LOADING_COL   = "#3fb950"   # green — phi dots
    GRID_COL      = "#21262d"
    TEXT_COL      = "#c9d1d9"
    TITLE_COL     = "#e6edf3"
    BG_PANEL      = "#161b22"
    BG_FIG        = "#0d1117"

    fig = plt.figure(figsize=(20, 6), facecolor=BG_FIG)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38, width_ratios=[1.1, 1.3, 1.0])

    ax_kde  = fig.add_subplot(gs[0])
    ax_feat = fig.add_subplot(gs[1])
    ax_cont = fig.add_subplot(gs[2])

    def _style_ax(ax):
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_COL)
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        ax.title.set_color(TITLE_COL)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    for ax in (ax_kde, ax_feat, ax_cont):
        _style_ax(ax)

    n_feat      = len(feature_cols)
    x_pos       = np.arange(n_feat)
    short_labels = [_feature_display_label(c, "\n") for c in feature_cols]

    # ==================================================================
    # Panel 1: KDE — baseline vs event-adjusted fatigue
    # ==================================================================
    all_vals = np.concatenate([baseline_f, event_f])
    x_lo, x_hi = all_vals.min() - 0.5, all_vals.max() + 0.5
    xs = np.linspace(x_lo, x_hi, 400)

    kde_base  = gaussian_kde(baseline_f, bw_method=0.3)
    kde_event = gaussian_kde(event_f,    bw_method=0.3)

    shift     = np.median(event_f) - np.median(baseline_f)
    shift_pct = abs(shift / (np.median(baseline_f) if abs(np.median(baseline_f)) > 1e-6 else 1.0)) * 100
    direction = "↑ more fatigued" if shift > 0 else "↓ less fatigued"

    # Baseline KDE is neutral; event-adjusted KDE is blue when the shift is
    # negative (less fatigued) and salmon when the shift is positive (more fatigued).
    event_col = BASELINE_COL if shift < 0 else EVENT_COL

    ax_kde.fill_between(xs, kde_base(xs),  alpha=0.25, color=NEUTRAL_COL)
    ax_kde.fill_between(xs, kde_event(xs), alpha=0.25, color=event_col)
    ax_kde.plot(xs, kde_base(xs),  color=NEUTRAL_COL, lw=2)
    ax_kde.plot(xs, kde_event(xs), color=event_col,    lw=2)
    ax_kde.axvline(np.median(baseline_f), color=NEUTRAL_COL, lw=1.2, ls="--", alpha=0.7)
    ax_kde.axvline(np.median(event_f),    color=event_col,    lw=1.2, ls="--", alpha=0.7)

    ax_kde.set_title(
        f"Fatigue Distribution Shift\n"
        f"Player {player_id} · {event_sub} · {minute_str}",
        fontsize=10, pad=10,
    )
    ax_kde.set_xlabel("Latent Fatigue (std. units)", fontsize=10)
    ax_kde.set_ylabel("Posterior Density", fontsize=10)
    ax_kde.yaxis.grid(True, color=GRID_COL, lw=0.6)
    ax_kde.set_axisbelow(True)
    ax_kde.legend(
        handles=[
            Line2D([0], [0], color=NEUTRAL_COL, lw=2, label="Global baseline prior"),
            Line2D([0], [0], color=event_col,   lw=2, label="Event-adjusted"),
        ],
        fontsize=9, facecolor="#21262d", edgecolor="#30363d", labelcolor=TEXT_COL,
    )
    ax_kde.text(
        0.97, 0.97,
        f"Median shift: {shift:+.3f}\n{direction}\n({shift_pct:.1f}%)",
        transform=ax_kde.transAxes, ha="right", va="top", fontsize=9,
        color=TITLE_COL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d", alpha=0.9),
    )

    # ==================================================================
    # Panel 2: Feature z-scores + φ loadings (secondary axis)
    # ==================================================================
    bar_colors = [NEUTRAL_COL for v in y_obs_z]
    ax_feat.bar(x_pos, y_obs_z, color=bar_colors, alpha=0.7, zorder=3, width=0.6)
    ax_feat.axhline(0, color="#30363d", lw=0.8)

    ax2 = ax_feat.twinx()
    ax2.set_facecolor(BG_PANEL)
    ax2.tick_params(colors=TEXT_COL)
    ax2.yaxis.label.set_color(TEXT_COL)
    ax2.spines["right"].set_edgecolor("#30363d")
    for sp in ["top", "left", "bottom"]:
        ax2.spines[sp].set_edgecolor("#30363d")
    ax2.errorbar(
        x_pos, phi_mean, yerr=phi_std,
        fmt="o", color=LOADING_COL, ms=5, lw=1.5, elinewidth=1,
        capsize=3, zorder=5, label="φ (loading ± 1σ)",
    )
    ax2.axhline(0, color=LOADING_COL, lw=0.6, ls=":", alpha=0.5)

    # Align zero lines between left (z) and right (phi) axes by making both
    # axes symmetric around zero, padded to contain all bars, dots, and
    # error bars.  This keeps zero at the same vertical position on both
    # axes and guarantees nothing is clipped.
    z_max = float(np.max(np.abs(y_obs_z))) if len(y_obs_z) else 1.0
    phi_max = float(
        np.max(np.abs(phi_mean) + phi_std)
    ) if len(phi_mean) else 1.0
    pad = 0.10
    z_hi = z_max * (1.0 + pad)
    phi_hi = phi_max * (1.0 + pad)
    ax_feat.set_ylim(-z_hi, z_hi)
    ax2.set_ylim(-phi_hi, phi_hi)

    ax2.set_ylabel("Factor Loading φ (posterior mean ± 1σ)", fontsize=9)

    ax_feat.set_xticks(x_pos)
    ax_feat.set_xticklabels(short_labels, fontsize=7, ha="center")
    ax_feat.set_xlabel("Feature", fontsize=10)
    ax_feat.set_ylabel("Standardised Feature Value (z)", fontsize=10)
    ax_feat.set_title("Feature z-scores & Factor Loadings φ", fontsize=10, pad=10)
    ax_feat.yaxis.grid(True, color=GRID_COL, lw=0.6)
    ax_feat.set_axisbelow(True)
    ax2.legend(
        fontsize=9, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=TEXT_COL, loc="upper right",
    )

    # ==================================================================
    # Panel 3: Signed fatigue contribution  φ_mean × z  per feature
    # ==================================================================
    cont_colors = [FATIGUE_COL if v > 0 else FRESH_COL for v in contrib]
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
    ax_cont.tick_params(axis="y", colors=TEXT_COL)
    ax_cont.tick_params(axis="x", colors=TEXT_COL)
    ax_cont.set_xlabel("Fatigue Contribution  (φ × z)", fontsize=10)
    ax_cont.set_title("Per-feature Fatigue Contribution\n(+ = toward fatigue, − = toward freshness)", fontsize=10, pad=10)
    ax_cont.xaxis.grid(True, color=GRID_COL, lw=0.6)
    ax_cont.set_axisbelow(True)

    # Net contribution annotation
    net = float(np.sum(contrib))
    net_dir = "net fatigued" if net > 0 else "net fresh"
    ax_cont.text(
        0.97, 0.03,
        f"Net: {net:+.3f} ({net_dir})",
        transform=ax_cont.transAxes, ha="right", va="bottom", fontsize=9,
        color=TITLE_COL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d", alpha=0.9),
    )

    # Legend for contribution colours
    ax_cont.legend(
        handles=[
            Patch(facecolor=FATIGUE_COL, alpha=0.8, label="→ fatigue"),
            Patch(facecolor=FRESH_COL,   alpha=0.8, label="→ freshness"),
        ],
        fontsize=9, facecolor="#21262d", edgecolor="#30363d",
        labelcolor=TEXT_COL, loc="upper left",
    )

    # ==================================================================
    # Super-title & save
    # ==================================================================
    fig.suptitle(
        "SkillCorner Fatigue Model — Holdout Event Inference",
        fontsize=13, color=TITLE_COL, y=1.02, fontweight="bold",
    )

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[✓] Fatigue-shift plot saved -> {out_path}")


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
        help="Feature set mode: 'pose' (12 pose features only), "
             "'tracking' (8 tracking mean+max features only), "
             "or 'full' (tracking + pose, 20 total). Default: full.",
    )
    args = parser.parse_args()

    try:
        run_fatigue_model(
            train_mode=args.train_mode,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            holdout_seed=args.holdout_seed,
            holdout_minute_start=args.holdout_minute_start,
            holdout_minute_end=args.holdout_minute_end,
        )
    except ImportError as exc:
        print(f"[!] Skipping model training (missing dependency): {exc}")


if __name__ == "__main__":
    main()
