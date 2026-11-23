"""
SkillCorner Analytics Cup 2 — Fatigue-Model Visualisation Library
================================================================

Plotting library for the hierarchical Bayesian fatigue model implemented in
``fatigue_model.py``.

Public plotting API:
  * ``plot_convergence_trace`` — save the posterior convergence trace plot.
  * ``plot_fatigue_shift``     — save the 3-panel fatigue-shift plot for a held-out event.

All generated figures are written to the ``visuals/`` folder in the repository
root (created if it does not already exist).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

_ROOT = os.path.dirname(os.path.abspath(__file__))
_VISUALS_DIR = os.path.join(_ROOT, "visuals")


def _visuals_path(filename: str) -> str:
    """Resolve ``filename`` into the ``visuals/`` output folder (created if missing)."""
    os.makedirs(_VISUALS_DIR, exist_ok=True)
    return os.path.join(_VISUALS_DIR, filename)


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
    ``<repo root>/visuals/fatigue_shift_holdout<mode>.png`` (created if missing).
    """
    if out_path is None:
        mode_suffix = f"_{train_mode}" if train_mode != "full" else ""
        out_path = _visuals_path(f"fatigue_shift_holdout{mode_suffix}.png")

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

    # ------------------------------------------------------------------
    # Figure layout: three panels
    # ------------------------------------------------------------------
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

    fig = plt.figure(figsize=(24, 6), facecolor=BG_FIG)

    # Panels 1 & 2 share a nested (left-hand) grid; panel 3 occupies the right
    # column.  Splitting the layout into two levels lets us widen *only* the
    # gap between panels 2 and 3, leaving the 1→2 gap unchanged.  This stops the
    # right-hand secondary-axis label of panel 2 ("Factor Loading φ ...") from
    # colliding with the left-hand y-axis label of panel 3 ("Factor: ...").
    # The original column widths [1.1, 1.3, 1.0] are preserved: 1.1 + 1.3 = 2.4.
    gs_outer = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.35, width_ratios=[2.4, 1.0]
    )
    gs_left = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], wspace=0.38, width_ratios=[1.1, 1.3]
    )

    ax_kde  = fig.add_subplot(gs_left[0])
    ax_feat = fig.add_subplot(gs_left[1])
    ax_cont = fig.add_subplot(gs_outer[1])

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
    ax_feat.set_xticklabels(short_labels, fontsize=7, ha="right", rotation=45)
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
        import arviz as az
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
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[✓] Convergence plot saved -> {out_path}")
        return out_path
    except Exception as exc:
        print(f"[!] Could not save convergence plot: {exc}")
        return None
