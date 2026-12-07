"""
Unified model comparison script for the hierarchical Bayesian fatigue model.

Replaces ``compare_modes.py``, ``compare_noncentered.py`` and
``compare_pooling.py`` with a single CLI whose flags match ``train_model.py``
(``--train_mode``, ``--match_pooling``, ``--player_noncentered``,
``--position_effect``) plus ``--compare`` to select the comparison axis:

  * ``modes``       — compares pose / tracking / full
  * ``pooling``     — compares match_pooling: none / partial / complete
  * ``noncentered`` — compares centred vs non-centred player parameterisation
  * ``position``    — compares position_effect: none / fixed / random

All other flags hold the remaining model dimensions fixed so the exact
``.nc`` files written by ``train_model.py`` in ``model_data/`` are loaded.

Usage examples::

    python experiments/compare_models.py --compare modes
    python experiments/compare_models.py --compare pooling --train_mode tracking
    python experiments/compare_models.py --compare noncentered --train_mode full --match_pooling partial --position_effect random
    python experiments/compare_models.py --compare position --train_mode full --match_pooling none
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import warnings
from typing import Any

# Ensure repo root is on sys.path so feature_eng / fatigue_model / train_model are importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import arviz as az  # noqa: E402
import arviz_stats  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from tabulate import tabulate  # noqa: E402

from fatigue_model import MATCH_POOLING_MODES, POSITION_EFFECT_MODES  # noqa: E402
from feature_eng import FEATURES_CACHE, MATCH_IDS  # noqa: E402
from train_model import TRAIN_MODES, _to_model_inputs, model_file_suffix  # noqa: E402

MODEL_DATA = os.path.join(_ROOT, "model_data")

WEAK_FAMILY_VARS = ["alpha_p", "beta_p", "phi", "f_latent"]
GATE_VARS = [
    "alpha_p", "beta_p", "phi", "f_latent",
    "mu_match", "nu_match", "sigma_match", "tau_match",
    "delta_alpha_pos", "delta_beta_pos", "sigma_pos_alpha", "sigma_pos_beta",
]

STRICT_RHAT = 1.01
WORKING_RHAT = 1.05

MODE_LABELS = {
    "pose": "Pose-only",
    "tracking": "Tracking-only",
    "full": "Full (pose + tracking)",
}


# ---------------------------------------------------------------------------
# Path resolution & loading
# ---------------------------------------------------------------------------

def idata_path(
    train_mode: str = "full",
    match_pooling: str = "complete",
    player_noncentered: bool = False,
    position_effect: str = "random",
    joint: bool = False,
) -> str:
    """Return the InferenceData NetCDF path matching ``train_model.py``."""
    suffix = model_file_suffix(
        train_mode=train_mode,
        match_pooling=match_pooling,
        position_effect=position_effect,
        player_noncentered=player_noncentered,
        joint=joint,
    )
    return os.path.join(MODEL_DATA, f"fatigue_idata{suffix}.nc")


def load_model(
    train_mode: str = "full",
    match_pooling: str = "complete",
    player_noncentered: bool = False,
    position_effect: str = "random",
    joint: bool = False,
) -> tuple[xr.DataTree | None, dict[str, xr.Dataset | None], dict[str, Any], str]:
    """Load InferenceData for a model config.

    Returns ``(tree, groups, attrs, loaded_path)``.
    """
    ipath = idata_path(
        train_mode=train_mode,
        match_pooling=match_pooling,
        player_noncentered=player_noncentered,
        position_effect=position_effect,
        joint=joint,
    )
    if os.path.exists(ipath):
        groups: dict[str, xr.Dataset | None] = {}
        for g in ("posterior", "sample_stats", "log_likelihood"):
            groups[g] = xr.open_dataset(ipath, group=g)
        tree = xr.DataTree.from_dict({k: v for k, v in groups.items() if v is not None})
        attrs = dict(xr.open_dataset(ipath).attrs)
        return tree, groups, attrs, ipath

    raise FileNotFoundError(f"Missing {ipath}")


def load_trace(
    mode: str,
    match_pooling: str = "complete",
    player_noncentered: bool = False,
    position_effect: str = "random",
    joint: bool = False,
) -> xr.Dataset:
    """Load a saved posterior Dataset (compatible with ``generate_presentation_figures.py``)."""
    ipath = idata_path(
        train_mode=mode,
        match_pooling=match_pooling,
        player_noncentered=player_noncentered,
        position_effect=position_effect,
        joint=joint,
    )
    if os.path.exists(ipath):
        return xr.open_dataset(ipath, group="posterior")

    raise FileNotFoundError(f"InferenceData not found for mode {mode}: {ipath}")


def build_inputs_for_mode(mode: str) -> tuple[dict[str, Any], pl.DataFrame]:
    """Rebuild model_inputs for a mode so we can map trace indices -> player_ids / progress."""
    cols, _, _ = TRAIN_MODES[mode]
    frames = []
    for mid in MATCH_IDS:
        p = os.path.join(FEATURES_CACHE, f"{mid}_fatigue_features.parquet")
        frames.append(pl.read_parquet(p))
    df = pl.concat(frames)
    df = df.drop_nulls(subset=cols)
    return _to_model_inputs(df, cols), df


# ---------------------------------------------------------------------------
# Statistical & diagnostic helpers
# ---------------------------------------------------------------------------

def posterior_mean(trace: xr.Dataset | dict[str, Any], var: str) -> np.ndarray:
    """Return posterior mean of ``var`` over (chain, draw) as a numpy array."""
    ds = trace["posterior"] if isinstance(trace, dict) else trace
    if "chain" in ds[var].dims and "draw" in ds[var].dims:
        return np.asarray(ds[var].mean(("chain", "draw")).values)
    arr = np.asarray(ds[var])
    flat = arr.reshape(arr.shape[0] * arr.shape[1], *arr.shape[2:])
    return flat.mean(axis=0)


def align_by_player(
    trace_a: xr.Dataset | dict[str, Any],
    inputs_a: dict[str, Any],
    trace_b: xr.Dataset | dict[str, Any],
    inputs_b: dict[str, Any],
    var: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Match players by player_id across two models and return (player_ids, vals_a, vals_b)."""
    players_a = inputs_a["player_uniques"]
    players_b = inputs_b["player_uniques"]

    vals_a = posterior_mean(trace_a, var)
    vals_b = posterior_mean(trace_b, var)

    if vals_a.ndim > 1 or vals_b.ndim > 1:
        return [], np.array([]), np.array([])

    idx_a = {pid: i for i, pid in enumerate(players_a)}
    idx_b = {pid: i for i, pid in enumerate(players_b)}
    common = [
        pid
        for pid in sorted(set(idx_a) & set(idx_b))
        if idx_a[pid] < len(vals_a) and idx_b[pid] < len(vals_b)
    ]

    a_vals = np.array([vals_a[idx_a[pid]] for pid in common])
    b_vals = np.array([vals_b[idx_b[pid]] for pid in common])
    return common, a_vals, b_vals


def _reduce_over_vars(
    ds: xr.Dataset,
    fn,
    names: list[str],
    reduce: str = "max",
) -> dict[str, float]:
    """Apply an arviz_stats diagnostic per variable and return max or min finite value."""
    out: dict[str, float] = {}
    for n in names:
        if n not in ds:
            continue
        sub = ds[[n]]
        try:
            res = fn(sub)[n].values
            res = res[np.isfinite(res)]
            out[n] = float(res.max() if reduce == "max" else res.min()) if res.size else float("nan")
        except Exception:
            out[n] = float("nan")
    return out


def bfmi(energy: np.ndarray) -> float:
    """Minimum E-BFMI over chains; energy shape (chain, draw)."""
    vals = []
    for e in energy:
        denom = np.sum((e - e.mean()) ** 2)
        vals.append(float(np.sum(np.diff(e) ** 2) / denom) if denom > 0 else float("nan"))
    return float(np.nanmin(vals)) if vals else float("nan")


def convergence_stats(
    label: str,
    groups: dict[str, xr.Dataset | None],
    attrs: dict[str, Any],
) -> tuple[list[Any], dict[str, float], float, int]:
    """Compute convergence gate row and per-variable R-hat summary for one variant."""
    post = groups["posterior"]
    stats = groups.get("sample_stats")
    assert post is not None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rhat = _reduce_over_vars(post, arviz_stats.rhat, GATE_VARS, "max")
        ess_b = _reduce_over_vars(post, lambda d: arviz_stats.ess(d, method="bulk"), GATE_VARS, "min")
        ess_t = _reduce_over_vars(post, lambda d: arviz_stats.ess(d, method="tail"), GATE_VARS, "min")

    finite_rhat = [v for v in rhat.values() if v == v]
    max_rhat = max(finite_rhat) if finite_rhat else float("nan")
    finite_b = [v for v in ess_b.values() if v == v]
    finite_t = [v for v in ess_t.values() if v == v]
    min_b = float(min(finite_b)) if finite_b else float("nan")
    min_t = float(min(finite_t)) if finite_t else float("nan")

    if stats is not None and "diverging" in stats:
        ndiv = int(stats["diverging"].sum())
        ndiv_str: Any = ndiv
    else:
        ndiv = -1
        ndiv_str = "n/a"

    b = bfmi(np.asarray(stats["energy"])) if stats is not None and "energy" in stats else float("nan")
    t = float(attrs.get("sample_time_s", float("nan")))
    ess_s = min_b / t if t == t and t > 0 and min_b == min_b else float("nan")

    if max_rhat != max_rhat:
        status = "n/a"
    elif max_rhat < STRICT_RHAT and (ndiv == 0 or ndiv == -1):
        status = "PASS (strict)" if ndiv == 0 else "PASS (strict, no stats)"
    elif max_rhat < WORKING_RHAT and (ndiv == 0 or ndiv == -1):
        status = "PASS (working)" if ndiv == 0 else "PASS (working, no stats)"
    else:
        status = "FAIL"

    row = [
        label,
        fmt_rhat(max_rhat),
        f"{min_b:.0f}" if min_b == min_b else "n/a",
        f"{min_t:.0f}" if min_t == min_t else "n/a",
        ndiv_str,
        f"{b:.3f}" if b == b else "n/a",
        f"{t:.0f}s" if t == t else "n/a",
        f"{ess_s:.2f}" if ess_s == ess_s else "n/a",
        status,
    ]
    return row, rhat, max_rhat, ndiv


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(a) != len(b):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def fmt_rho(r: float) -> str:
    if r != r:
        return "n/a"
    return f"{r:+.4f}"


def fmt_rhat(r: float) -> str:
    if r != r:
        return "n/a"
    return f"{r:.4f}"


# ---------------------------------------------------------------------------
# Comparison specifications
# ---------------------------------------------------------------------------

def _build_variants(args: argparse.Namespace) -> list[tuple[str, dict[str, Any]]]:
    """Build ordered (label, model_config) pairs for the requested --compare axis."""
    base = {
        "train_mode": args.train_mode,
        "match_pooling": args.match_pooling,
        "player_noncentered": args.player_noncentered,
        "position_effect": args.position_effect,
    }
    if args.compare == "modes":
        return [(MODE_LABELS[m], {**base, "train_mode": m}) for m in ("pose", "tracking", "full")]
    if args.compare == "pooling":
        return [(p, {**base, "match_pooling": p}) for p in MATCH_POOLING_MODES]
    if args.compare == "noncentered":
        return [
            ("centred", {**base, "player_noncentered": False}),
            ("non-centred", {**base, "player_noncentered": True}),
        ]
    if args.compare == "position":
        return [(pos, {**base, "position_effect": pos}) for pos in POSITION_EFFECT_MODES]
    raise ValueError(f"Unknown --compare axis: {args.compare}")


def _train_cmd_hint(cfg: dict[str, Any]) -> str:
    parts = [
        "python train_model.py",
        f"--train_mode {cfg['train_mode']}",
        f"--match_pooling {cfg['match_pooling']}",
        f"--position_effect {cfg['position_effect']}",
    ]
    if cfg["player_noncentered"]:
        parts.append("--player_noncentered")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified comparison across modes, match pooling, player parameterisation, or position effects."
    )
    ap.add_argument(
        "--compare",
        type=str,
        default="modes",
        choices=["modes", "pooling", "noncentered", "position"],
        help="Comparison axis: 'modes' (pose/tracking/full), 'pooling' (none/partial/complete), "
             "'noncentered' (centred vs non-centred), or 'position' (none/fixed/random). Default: modes.",
    )
    ap.add_argument(
        "--train_mode",
        type=str,
        default="full",
        choices=list(TRAIN_MODES.keys()),
        help="Feature set mode (fixed unless --compare modes). Default: full.",
    )
    ap.add_argument(
        "--match_pooling",
        type=str,
        default="complete",
        choices=list(MATCH_POOLING_MODES),
        help="Match-level hyperprior pooling (fixed unless --compare pooling). Default: complete.",
    )
    ap.add_argument(
        "--player_noncentered",
        action="store_true",
        help="Use non-centred player-level alpha_p/beta_p (fixed unless --compare noncentered).",
    )
    ap.add_argument(
        "--position_effect",
        type=str,
        default="random",
        choices=list(POSITION_EFFECT_MODES),
        help="Position abbreviation effect (fixed unless --compare position). Default: random.",
    )
    args = ap.parse_args()

    variants = _build_variants(args)

    loaded_labels: list[str] = []
    configs: dict[str, dict[str, Any]] = {}
    trees: dict[str, xr.DataTree | None] = {}
    groups: dict[str, dict[str, xr.Dataset | None]] = {}
    attrs: dict[str, dict[str, Any]] = {}
    paths: dict[str, str] = {}
    missing_msgs: list[str] = []

    for label, cfg in variants:
        try:
            tree, grp, attr, path = load_model(**cfg)
            loaded_labels.append(label)
            configs[label] = cfg
            trees[label] = tree
            groups[label] = grp
            attrs[label] = attr
            paths[label] = path
        except FileNotFoundError as exc:
            missing_msgs.append(f"  - {label}: {exc} (train with: {_train_cmd_hint(cfg)})")

    if missing_msgs:
        for msg in missing_msgs:
            print(f"[!] Skipping missing variant:\n{msg}")

    if len(loaded_labels) < 2:
        raise FileNotFoundError(
            f"Need at least 2 variants to compare for --compare {args.compare}; "
            f"found {len(loaded_labels)}.\n" + "\n".join(missing_msgs)
        )

    # Cache model_inputs per unique train_mode so same-mode comparisons only read parquets once.
    inputs_by_mode: dict[str, dict[str, Any]] = {}
    for label in loaded_labels:
        tm = configs[label]["train_mode"]
        if tm not in inputs_by_mode:
            inputs_by_mode[tm], _ = build_inputs_for_mode(tm)

    print("=" * 76)
    print(
        f"MODEL COMPARISON: --compare {args.compare}  "
        f"(train_mode={args.train_mode}, match_pooling={args.match_pooling}, "
        f"player_noncentered={args.player_noncentered}, position_effect={args.position_effect})"
    )
    print("=" * 76)
    for label in loaded_labels:
        mi = inputs_by_mode[configs[label]["train_mode"]]
        print(
            f"[{label}] {mi['n_events']} events, {mi['n_players']} players, "
            f"{mi['n_features']} features  <- {os.path.basename(paths[label])}"
        )

    # ---- 1. Anchor verification ----
    print("\n" + "-" * 76)
    print("1. ANCHOR VERIFICATION (phi[anchor] held exactly?)")
    print("-" * 76)
    anchor_rows = []
    for label in loaded_labels:
        tm = configs[label]["train_mode"]
        cols, anchor, anchor_val = TRAIN_MODES[tm]
        phi = posterior_mean(groups[label], "phi")
        held = float(phi[cols.index(anchor)]) if anchor is not None else float("nan")
        ok = "OK" if abs(held - anchor_val) < 1e-9 else "DRIFTED"
        anchor_rows.append([label, anchor, f"{anchor_val:+.1f}", f"{held:+.6f}", ok])
    print(tabulate(
        anchor_rows,
        headers=["Variant", "Anchor feature", "Target value", "Held value", "Status"],
        tablefmt="github",
        stralign="left",
        numalign="right",
    ))
    print("Guide: Held value must match Target value exactly (within 1e-9; Status = OK confirms scale/sign identification).")

    # ---- 2. Convergence gate & weak-family R-hat breakdown ----
    print("\n" + "-" * 76)
    print("2. CONVERGENCE GATE")
    print("-" * 76)
    gate_rows, rhats_by_var, max_rhats = [], {}, {}
    for label in loaded_labels:
        row, rhat_map, max_r, _ = convergence_stats(label, groups[label], attrs[label])
        gate_rows.append(row)
        rhats_by_var[label] = rhat_map
        max_rhats[label] = max_r
    print(tabulate(
        gate_rows,
        headers=["Variant", "Max R-hat", "Min ESS bulk", "Min ESS tail",
                 "Divergences", "Min E-BFMI", "Time", "ESS/s", "Gate"],
        tablefmt="github",
    ))
    print("Guide: Max R-hat — lower is better (< 1.01 strict, < 1.05 working); Min ESS bulk / tail — higher is better (target >= 400);")
    print("       Divergences — lower is better (must be 0); Min E-BFMI — higher is better (>= 0.3); Time — lower is better; ESS/s — higher is better.")
    if not any(r == r and r < STRICT_RHAT for r in max_rhats.values()):
        print(f"\n[!] No variant reached strict R-hat < {STRICT_RHAT}: elpd results are PROVISIONAL.")

    print("\nWeak-family R-hat breakdown:")
    weak_rows = []
    for label in loaded_labels:
        rm = rhats_by_var[label]
        weak_rows.append([label] + [fmt_rhat(rm.get(v, float("nan"))) for v in WEAK_FAMILY_VARS])
    print(tabulate(
        weak_rows,
        headers=["Variant"] + WEAK_FAMILY_VARS,
        tablefmt="github",
        stralign="left",
        numalign="right",
    ))
    print("Guide: All columns (alpha_p, beta_p, phi, f_latent) — lower is better (< 1.01 strict, < 1.05 working).")

    # ---- 3. PSIS-LOO ----
    print("\n" + "-" * 76)
    print("3. PSIS-LOO (event-level elpd; each event = all features)")
    print("-" * 76)
    unique_modes = {configs[label]["train_mode"] for label in loaded_labels}
    has_ll = all(
        trees[label] is not None
        and groups[label].get("log_likelihood") is not None
        and "y_event" in groups[label]["log_likelihood"]
        for label in loaded_labels
    )
    event_sizes = {
        int(groups[label]["log_likelihood"].sizes["event"])
        for label in loaded_labels
        if groups[label].get("log_likelihood") is not None
    }

    if len(unique_modes) > 1:
        print("[!] Skipped: PSIS-LOO / az.compare requires identical response sets (not valid across --compare modes).")
    elif not has_ll:
        print("[!] Skipped: one or more variants lack log_likelihood['y_event'] (loaded trace-only .nc).")
    elif len(event_sizes) > 1:
        print(f"[!] Skipped: variants have different event counts ({sorted(event_sizes)}); re-train with identical --holdout_seed.")
    else:
        loo_res = {}
        valid_trees = {label: trees[label] for label in loaded_labels if trees[label] is not None}
        for label, tree in valid_trees.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loo_res[label] = az.loo(tree, var_name="y_event", pointwise=True)
            print(f"\n--- {label} ---")
            print(loo_res[label])
        print("\naz.compare:")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print(az.compare(valid_trees, var_name="y_event"))
        except Exception as exc:
            print(f"[!] az.compare failed ({exc}); falling back to manual elpd differences")
            base_label = loaded_labels[0]
            base = loo_res[base_label]
            for label in loaded_labels:
                pw = np.asarray(loo_res[label].elpd_i) - np.asarray(base.elpd_i)
                print(f"  {label} - {base_label}: d_elpd={pw.sum():+.2f}  SE={np.sqrt(len(pw) * pw.var()):.2f}")
        print("\nRule: a variant wins only if it passes the gate AND d_elpd > 2*dSE; otherwise treat as equivalent.")
        print("Guide: elpd_loo / elpd — higher (less negative) is better; Pareto k — lower is better (< 0.7 good);")
        print("       rank — lower is better (0 = best); elpd_diff — higher (closer to 0) is better; weight — higher is better.")

    # ---- 4. Player-level parameter agreement ----
    print("\n" + "-" * 76)
    print("4. PLAYER-LEVEL PARAMETER AGREEMENT (aligned by player_id)")
    print("-" * 76)
    pair_rows = []
    for a, b in itertools.combinations(loaded_labels, 2):
        mi_a = inputs_by_mode[configs[a]["train_mode"]]
        mi_b = inputs_by_mode[configs[b]["train_mode"]]
        common_b, ba, bb = align_by_player(groups[a], mi_a, groups[b], mi_b, "beta_p")
        common_a, aa, ab = align_by_player(groups[a], mi_a, groups[b], mi_b, "alpha_p")
        rho_b = spearman(ba, bb)
        rho_a = spearman(aa, ab)
        diff_b = f"{np.abs(ba - bb).max():.3f}" if len(ba) else "n/a"
        diff_a = f"{np.abs(aa - ab).max():.3f}" if len(aa) else "n/a"
        pair_rows.append([
            f"{a} vs {b}",
            max(len(common_b), len(common_a)),
            fmt_rho(rho_b),
            diff_b,
            fmt_rho(rho_a),
            diff_a,
        ])
    print(tabulate(
        pair_rows,
        headers=["Pair", "n_players", "Spearman beta_p", "max|diff beta_p|", "Spearman alpha_p", "max|diff alpha_p|"],
        tablefmt="github",
        stralign="left",
        numalign="right",
    ))
    print("Guide: Spearman beta_p / alpha_p — higher (closer to +1.0) means stronger rank agreement; max|diff beta_p| / max|diff alpha_p| — lower (closer to 0) means closer posterior means.")

    # ---- 5. External validity ----
    print("\n" + "-" * 76)
    print("5. EXTERNAL VALIDITY: f_latent vs match progress (cum_distance / 10km)")
    print("-" * 76)
    ext_rows = []
    for label in loaded_labels:
        mi = inputs_by_mode[configs[label]["train_mode"]]
        f_latent = posterior_mean(groups[label], "f_latent")
        progress = mi["match_progress"]
        n = min(len(f_latent), len(progress))
        if n >= 3:
            rho = spearman(progress[:n], f_latent[:n])
            ext_rows.append([label, n, fmt_rho(rho)])
        else:
            ext_rows.append([label, n, "insufficient data"])
    print(tabulate(
        ext_rows,
        headers=["Variant", "n_events", "Spearman(f_latent, progress)"],
        tablefmt="github",
        stralign="left",
        numalign="right",
    ))
    print("Guide: Spearman(f_latent, progress) — higher positive value is better (stronger alignment of inferred fatigue with match progress).")

    # ---- 6. Substantive summary ----
    print("\n" + "-" * 76)
    print("6. SUBSTANTIVE SUMMARY")
    print("-" * 76)
    sub_rows = []
    for label in loaded_labels:
        post = groups[label]["posterior"]
        assert post is not None
        bp = post["beta_p"]
        q = bp.quantile([0.05, 0.95], dim=("chain", "draw"))
        width = float((q.sel(quantile=0.95) - q.sel(quantile=0.05)).median())
        if "nu_match" in post and post["nu_match"].sizes.get("match", 0) >= 2:
            nu = post["nu_match"]
            diff = (nu.isel(match=0) - nu.isel(match=1)).values.ravel()
            nu_mean = f"{diff.mean():+.3f}"
            nu_ci = f"[{np.quantile(diff, 0.05):+.3f}, {np.quantile(diff, 0.95):+.3f}]"
        else:
            nu_mean, nu_ci = "n/a", "n/a"
        sub_rows.append([label, f"{width:.3f}", nu_mean, nu_ci])
    print(tabulate(
        sub_rows,
        headers=["Variant", "Median beta_p 90% width", "nu[0]-nu[1] mean", "nu[0]-nu[1] 90% CI"],
        tablefmt="github",
    ))
    print("Guide: Median beta_p 90% width — lower means tighter/more precise player slope estimates; nu[0]-nu[1] — descriptive (closer to 0 means smaller between-match slope difference).")

    for label in loaded_labels:
        post = groups[label]["posterior"]
        assert post is not None
        if "s_nu" in post:
            print(f"\n[{label}] Between-match SDs (priors: s_mu~HalfN(0.5), s_nu~HalfN(0.25)):")
            for n in ("s_mu", "s_nu", "s_log_scale"):
                if n in post:
                    d = post[n].values.ravel()
                    print(f"  {n}: mean={d.mean():.3f}  90% CI=[{np.quantile(d, 0.05):.3f}, {np.quantile(d, 0.95):.3f}]")

    for label in loaded_labels:
        post = groups[label]["posterior"]
        assert post is not None
        has_pos = any(v in post for v in ("sigma_pos_alpha", "sigma_pos_beta", "delta_alpha_pos", "delta_beta_pos"))
        if not has_pos:
            continue
        print(f"\n[{label}] Position-effect summary:")
        for n in ("sigma_pos_alpha", "sigma_pos_beta"):
            if n in post:
                d = post[n].values.ravel()
                print(f"  {n}: mean={d.mean():.3f}  90% CI=[{np.quantile(d, 0.05):.3f}, {np.quantile(d, 0.95):.3f}]")
        if "delta_alpha_pos" in post and "delta_beta_pos" in post:
            pos_coords = (
                list(post.coords["position"].values)
                if "position" in post.coords
                else list(range(post["delta_beta_pos"].sizes["position"]))
            )
            pos_rows = []
            da = post["delta_alpha_pos"]
            db = post["delta_beta_pos"]
            for i, pos_name in enumerate(pos_coords):
                a_vals = da.isel(position=i).values.ravel()
                b_vals = db.isel(position=i).values.ravel()
                pos_rows.append([
                    str(pos_name),
                    f"{a_vals.mean():+.3f}",
                    f"[{np.quantile(a_vals, 0.05):+.3f}, {np.quantile(a_vals, 0.95):+.3f}]",
                    f"{b_vals.mean():+.3f}",
                    f"[{np.quantile(b_vals, 0.05):+.3f}, {np.quantile(b_vals, 0.95):+.3f}]",
                ])
            print(tabulate(
                pos_rows,
                headers=["Position", "delta_alpha mean", "delta_alpha 90% CI", "delta_beta mean", "delta_beta 90% CI"],
                tablefmt="github",
            ))
            print("Guide: delta_alpha / delta_beta — descriptive position offsets relative to average (90% CI excluding 0 indicates a credible position effect; narrower CI = higher precision).")


if __name__ == "__main__":
    main()
