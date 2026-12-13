"""
SkillCorner Analytics Cup 2 — Hierarchical Bayesian Fatigue Model (PyMC)
========================================================================

Model definition only. Training, inference, feature loading and plotting live
in ``train_model.py``.

Latent fatigue state per player in match at match progress ``t``
(``cum_total_distance_m`` / 10 km)::

    f[p, t] = alpha_p + beta_p * t

with player-level partial pooling to match-level hyperpriors, and a
per-feature likelihood::

    y[k] ~ Normal(lambda_k + phi_k * f + gamma_k * covariates, sigma_k)

``y`` is the z-scored response set (features have mean 0 / SD 1), and the
loading ``phi`` of the anchor feature is fixed (default ``-1``), so ``f`` is
measured in "standard deviations of anchor-feature (speed) loss".

The match-level hyperpriors can be pooled across matches in three ways
(``match_pooling``):

* ``"none"``     — each match has independent hyperpriors (original model).
* ``"partial"``  — match parameters are drawn from a shared global
  distribution (non-centred parameterisation).
* ``"complete"`` — one shared set of hyperparameters for all matches.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from utils import configure_pytensor_compiler

# Must run BEFORE pymc / pytensor are imported (PyTensor reads the flags once).
configure_pytensor_compiler()

import numpy as np  # noqa: E402
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

MATCH_POOLING_MODES = ("none", "partial", "complete")
POSITION_EFFECT_MODES = ("none", "fixed", "random")


def build_fatigue_model(
    model_inputs: Dict[str, Any],
    joint: bool = False,
    anchor_feature: Optional[str] = "midhip_speed_mean",
    anchor_value: float = -1.0,
    match_pooling: str = "none",
    player_noncentered: bool = False,
    position_effect: str = "none",
):
    """Build the hierarchical Bayesian fatigue model.

    The factor loading phi for `anchor_feature` (default: midhip_speed_mean) is
    anchored to `anchor_value` (default: -1.0). Because physical fatigue reduces
    running speed, the default fixes both sign reflection across MCMC chains and
    factor scale indeterminacy, ensuring that a positive beta_p unambiguously
    represents accumulated fatigue.

    ``match_pooling`` selects how match-level hyperpriors are pooled:
    ``"none"`` (default, independent per match), ``"partial"`` or ``"complete"``.
    The variables ``mu_match``, ``sigma_match``, ``nu_match`` and ``tau_match``
    (dims ``match``) exist in every variant.

    ``player_noncentered`` reparameterises player-level ``alpha_p`` / ``beta_p``
    as ``mu + sigma * z`` (same model, avoids the funnel); ``alpha_p`` and
    ``beta_p`` keep their names and become Deterministics.

    ``position_effect`` adds a per-position offset to the prior means of
    ``alpha_p`` and ``beta_p``: ``"none"`` (default, no position effect),
    ``"fixed"`` (``ZeroSumNormal`` offsets ``delta_alpha_pos`` and
    ``delta_beta_pos``), or ``"random"`` (non-centred hierarchical Normal
    offsets with learned scales ``sigma_pos_alpha`` and ``sigma_pos_beta``).

    Returns the PyMC model.
    """
    if match_pooling not in MATCH_POOLING_MODES:
        raise ValueError(
            f"Unknown match_pooling {match_pooling!r}; choose from {list(MATCH_POOLING_MODES)}"
        )
    if position_effect not in POSITION_EFFECT_MODES:
        raise ValueError(
            f"Unknown position_effect {position_effect!r}; choose from {list(POSITION_EFFECT_MODES)}"
        )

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
    if position_effect != "none":
        player_pos_idx = model_inputs["player_pos_idx"]
        position_uniques = model_inputs["position_uniques"]
        coords["position"] = position_uniques

    with pm.Model(coords=coords) as model:
        # ================= Match-level hyperpriors =================
        # Features are z-scored and phi(anchor) = -1, so f is on a unit
        # ("SD of speed lost") scale. All priors below are chosen relative to it.
        if match_pooling == "none":
            # --- Variant A: independent hyperpriors per match (original model) ---
            # mu_match[m]: mean fatigue *intercept* (fatigue at 0 km) of players in match m.
            #   Normal(0, 1): f is on a unit scale, so a match-average baseline within
            #   about +/-2 SD is a weakly-informative range centred on "no offset".
            mu_match = pm.Normal("mu_match", mu=0.0, sigma=1.0, dims="match")
            # sigma_match[m]: between-player spread of intercepts within match m.
            #   HalfNormal(1): median ~0.67 SD; allows up to ~2 SD player-to-player
            #   baseline differences while discouraging implausibly large spreads.
            sigma_match = pm.HalfNormal("sigma_match", sigma=1.0, dims="match")
            # nu_match[m]: mean fatigue *slope* (SD of speed lost per 10 km) in match m.
            #   Normal(0, 0.5): progress t ~ 1 at full time, so 95% prior mass allows up
            #   to ~+/-1 SD change over a whole match (generous). Centred at 0 so the
            #   data, not the prior, must show fatigue accumulating.
            nu_match = pm.Normal("nu_match", mu=0.0, sigma=0.5, dims="match")
            # tau_match[m]: between-player spread of slopes within match m.
            #   HalfNormal(0.5): half the intercept-spread scale; players are expected to
            #   differ less in fatigue *rate* than in baseline level.
            tau_match = pm.HalfNormal("tau_match", sigma=0.5, dims="match")

        elif match_pooling == "partial":
            # --- Variant B: partial pooling across matches (non-centred) ---
            if n_matches >= 2:
                # s_mu: between-match SD of the intercept means.
                #   HalfNormal(0.5): half the between-player scale (1.0); whole matches are
                #   expected to differ less than individual players. With only 2 matches this
                #   is largely prior-driven, so it is kept moderately tight.
                s_mu = pm.HalfNormal("s_mu", sigma=0.5)
                # z_mu[m]: zero-sum standardised match intercept offsets (non-centred;
                #   sum-to-zero breaks additive collinearity with per-feature `lam`
                #   and prevents the s_mu * z_mu global-shift funnel).
                z_mu = pm.ZeroSumNormal("z_mu", sigma=1.0, dims="match")
                # mu_match[m]: match intercept = global mean (fixed at 0) + scaled offset.
                #   The global intercept mu_0 is fixed at 0 because it is not identifiable
                #   separately from the per-feature intercepts `lam`.
                mu_match = pm.Deterministic("mu_match", s_mu * z_mu, dims="match")
            else:
                mu_match = pm.Deterministic("mu_match", pt.zeros(n_matches), dims="match")
            # nu_0: global (all-match) mean fatigue slope, the headline fatigue effect.
            #   Normal(0, 0.5): identical to Variant A's per-match slope prior, so the
            #   comparison isolates the effect of pooling rather than a prior change.
            nu_0 = pm.Normal("nu_0", mu=0.0, sigma=0.5)
            # s_nu: between-match SD of the slope means.
            #   HalfNormal(0.25): half the nu_0 scale; matches are expected to differ in
            #   fatigue rate by less than the size of the rate itself.
            s_nu = pm.HalfNormal("s_nu", sigma=0.25)
            # z_nu[m]: standardised match slope offsets (non-centred).
            z_nu = pm.Normal("z_nu", mu=0.0, sigma=1.0, dims="match")
            # nu_match[m]: match slope = global slope + scaled offset.
            nu_match = pm.Deterministic("nu_match", nu_0 + s_nu * z_nu, dims="match")
            # log_sigma_0: global log intercept-spread.
            #   Normal(log 0.67, 0.5): centred on the median of Variant A's HalfNormal(1),
            #   so the typical spread matches the current model; SD 0.5 covers ~0.25-1.8.
            log_sigma_0 = pm.Normal("log_sigma_0", mu=np.log(0.67), sigma=0.5)
            # log_tau_0: global log slope-spread.
            #   Normal(log 0.34, 0.5): centred on the median of Variant A's HalfNormal(0.5).
            log_tau_0 = pm.Normal("log_tau_0", mu=np.log(0.34), sigma=0.5)
            # s_log_scale: how much match spreads differ from the global spread (log scale).
            #   HalfNormal(0.25): ~+/-25% multiplicative match-to-match variation. Shared by
            #   sigma and tau to save parameters, given only 2 matches.
            s_log_scale = pm.HalfNormal("s_log_scale", sigma=0.25)
            # z_sig[m], z_tau[m]: standardised match offsets for the spreads (non-centred).
            z_sig = pm.Normal("z_sig", mu=0.0, sigma=1.0, dims="match")
            z_tau = pm.Normal("z_tau", mu=0.0, sigma=1.0, dims="match")
            # sigma_match[m], tau_match[m]: log-normally pooled per-match spreads (always > 0).
            sigma_match = pm.Deterministic(
                "sigma_match", pt.exp(log_sigma_0 + s_log_scale * z_sig), dims="match"
            )
            tau_match = pm.Deterministic(
                "tau_match", pt.exp(log_tau_0 + s_log_scale * z_tau), dims="match"
            )

        else:
            # --- Variant C: complete pooling (one set shared by all matches) ---
            # mu_match: fixed at 0 for every match (global intercept absorbed by `lam`).
            mu_match = pm.Deterministic("mu_match", pt.zeros(n_matches), dims="match")
            # nu_0: single fatigue slope shared by all matches; same prior as Variant A.
            nu_0 = pm.Normal("nu_0", mu=0.0, sigma=0.5)
            # sigma_0: single between-player intercept spread; same prior as Variant A.
            sigma_0 = pm.HalfNormal("sigma_0", sigma=1.0)
            # tau_0: single between-player slope spread; same prior as Variant A.
            tau_0 = pm.HalfNormal("tau_0", sigma=0.5)
            # Broadcast to per-match vectors so downstream code/plots work unchanged.
            nu_match = pm.Deterministic("nu_match", pt.repeat(nu_0, n_matches), dims="match")
            sigma_match = pm.Deterministic(
                "sigma_match", pt.repeat(sigma_0, n_matches), dims="match"
            )
            tau_match = pm.Deterministic("tau_match", pt.repeat(tau_0, n_matches), dims="match")

        # ================= Position-level effects (optional) =================
        if position_effect == "fixed":
            # Sum-to-zero constraint breaks additive collinearity with mu_match / nu_match
            # without privileging an arbitrary reference position.
            if len(position_uniques) >= 2:
                delta_alpha_pos = pm.ZeroSumNormal(
                    "delta_alpha_pos", sigma=0.5, dims="position"
                )
                delta_beta_pos = pm.ZeroSumNormal(
                    "delta_beta_pos", sigma=0.25, dims="position"
                )
            else:
                delta_alpha_pos = pm.Deterministic(
                    "delta_alpha_pos", pt.zeros(len(position_uniques)), dims="position"
                )
                delta_beta_pos = pm.Deterministic(
                    "delta_beta_pos", pt.zeros(len(position_uniques)), dims="position"
                )
            mu_alpha_p = mu_match[player_match_idx] + delta_alpha_pos[player_pos_idx]
            mu_beta_p = nu_match[player_match_idx] + delta_beta_pos[player_pos_idx]
        elif position_effect == "random":
            # Non-centred hierarchical Normal random effects across positions.
            sigma_pos_alpha = pm.HalfNormal("sigma_pos_alpha", sigma=0.5)
            sigma_pos_beta = pm.HalfNormal("sigma_pos_beta", sigma=0.25)
            z_pos_alpha = pm.Normal("z_pos_alpha", mu=0.0, sigma=1.0, dims="position")
            z_pos_beta = pm.Normal("z_pos_beta", mu=0.0, sigma=1.0, dims="position")
            delta_alpha_pos = pm.Deterministic(
                "delta_alpha_pos", sigma_pos_alpha * z_pos_alpha, dims="position"
            )
            delta_beta_pos = pm.Deterministic(
                "delta_beta_pos", sigma_pos_beta * z_pos_beta, dims="position"
            )
            mu_alpha_p = mu_match[player_match_idx] + delta_alpha_pos[player_pos_idx]
            mu_beta_p = nu_match[player_match_idx] + delta_beta_pos[player_pos_idx]
        else:
            mu_alpha_p = mu_match[player_match_idx]
            mu_beta_p = nu_match[player_match_idx]

        # ================= Player-level intercept & slope ==========================
        # match_idx is per-event; player_match_idx is per-player (size n_players),
        # so the player-level priors are keyed by the player's own match.
        # alpha_p[p]: player p's fatigue intercept, partially pooled toward their match's
        #   mu_match (plus any position offset) with spread sigma_match.
        if player_noncentered:
            # z_alpha[p]: standardised intercept offset, Normal(0, 1); independent of sigma_match
            #   so NUTS avoids the funnel. alpha_p = mu_alpha_p + sigma_match * z_alpha.
            z_alpha = pm.Normal("z_alpha", mu=0.0, sigma=1.0, dims="player")
            # z_beta[p]: standardised slope offset, Normal(0, 1). beta_p = mu_beta_p + tau_match * z_beta.
            z_beta = pm.Normal("z_beta", mu=0.0, sigma=1.0, dims="player")
            alpha_p = pm.Deterministic(
                "alpha_p",
                mu_alpha_p + sigma_match[player_match_idx] * z_alpha,
                dims="player",
            )
            beta_p = pm.Deterministic(
                "beta_p",
                mu_beta_p + tau_match[player_match_idx] * z_beta,
                dims="player",
            )
        else:
            alpha_p = pm.Normal(
                "alpha_p", mu=mu_alpha_p, sigma=sigma_match[player_match_idx], dims="player"
            )
            # beta_p[p]: player p's fatigue slope (SD speed lost per 10 km), pooled toward
            #   mu_beta_p with spread tau_match. Positive = accumulating fatigue.
            beta_p = pm.Normal(
                "beta_p", mu=mu_beta_p, sigma=tau_match[player_match_idx], dims="player"
            )

        # progress: match progress (cumulative distance / 10 km), the time covariate
        #   of the latent fatigue trajectory (data, not a parameter).
        match_progress = model_inputs["match_progress"]
        progress = pm.Data("match_progress", match_progress, dims="event")
        # f_latent[i]: latent fatigue at event i = alpha_p + beta_p * progress.
        f_latent = alpha_p[player_idx] + beta_p[player_idx] * progress
        f_latent = pm.Deterministic("f_latent", f_latent, dims="event")

        # ================= Covariates: event duration + subtype =================
        # gamma_dur[k]: effect of (standardised) event duration on feature k.
        #   Normal(0, 1): a 1 SD longer event shifts a z-scored feature by up to ~+/-2 SD.
        gamma_dur = pm.Normal("gamma_dur", mu=0.0, sigma=1.0, dims="feature")
        # gamma_subtype[k, s]: per-feature offset for event subtype s. Normal(0, 1), same rationale.
        gamma_subtype = pm.Normal(
            "gamma_subtype", mu=0.0, sigma=1.0, dims=("feature", "subtype")
        )
        covariate_effect = (
            gamma_dur[:, None] * duration[None, :]
            + gamma_subtype[:, subtype_idx]
        )  # (feature, event)

        # ================= Per-feature likelihood & factor loadings =================
        # lam[k]: feature intercept. Normal(0, 1): features are z-scored so the mean is ~0.
        lam = pm.Normal("lam", mu=0.0, sigma=1.0, dims="feature")
        # sigma[k]: residual SD of feature k. HalfNormal(1): the residual SD cannot
        #   plausibly exceed the total SD (= 1 after z-scoring).
        sigma = pm.HalfNormal("sigma", sigma=1.0, dims="feature")

        if anchor_feature and anchor_feature in feature_cols:
            anchor_idx = feature_cols.index(anchor_feature)
            # Anchor loading: fixes sign reflection across chains and identifies scale.
            # Default -1.0 on midhip_speed_mean (fatigue reduces running speed) guarantees
            # that positive beta_p unambiguously represents accumulated fatigue (measured in
            # standard deviations of speed reduction).  For a tracking-only response set the
            # convention flips (e.g. cum_min_sprint = +1: positive f = above-peers sprint
            # accumulation); pass anchor_value explicitly in that case.
            #
            # When anchor_value < 0, also constrain any other speed loadings in
            # feature_cols to be strictly negative (-HalfNormal(1)) so a chain cannot
            # settle into a sign-flipped local mode where f_latent flips sign and the
            # non-anchor speed loadings flip positive to outvote the single anchor.
            neg_speed_features = (
                "speed_mean_mps",
                "speed_max_mps",
                "midhip_speed_mean",
                "midhip_speed_max",
            )
            neg_indices = (
                [
                    i for i, col in enumerate(feature_cols)
                    if i != anchor_idx and col in neg_speed_features
                ]
                if anchor_value < 0
                else []
            )
            free_indices = [
                i for i in range(n_features)
                if i != anchor_idx and i not in neg_indices
            ]

            phi_tensor = pt.zeros(n_features)
            phi_tensor = pt.set_subtensor(phi_tensor[anchor_idx], anchor_value)
            if neg_indices:
                # phi_neg_mag[k]: magnitude of negative-constrained speed loadings.
                phi_neg = -pm.HalfNormal("phi_neg_mag", sigma=1.0, shape=len(neg_indices))
                phi_tensor = pt.set_subtensor(phi_tensor[neg_indices], phi_neg)
            if free_indices:
                # phi_free[k]: loadings of the remaining non-anchor features on f.
                phi_free = pm.Normal("phi_free", mu=0.0, sigma=1.0, shape=len(free_indices))
                phi_tensor = pt.set_subtensor(phi_tensor[free_indices], phi_free)
            # phi[k]: full loading vector with the anchor value spliced in (Deterministic).
            phi = pm.Deterministic("phi", phi_tensor, dims="feature")
        else:
            # phi[k]: unanchored loadings, Normal(0, 1) (diagnostics only).
            phi = pm.Normal("phi", mu=0.0, sigma=1.0, dims="feature")

        mu = lam[:, None] + phi[:, None] * f_latent[None, :] + covariate_effect

        if joint:
            # chol_corr: Cholesky of the residual covariance. LKJ(eta=2) mildly favours
            #   weaker residual correlations; HalfNormal(1) SDs for the same reason as sigma.
            chol_corr = pm.LKJCholeskyCov(
                "chol_corr", n=n_features, eta=2.0, sd_dist=pm.HalfNormal.dist(1.0)
            )
            # y_obs: observed standardised features, MvNormal(lam + phi*f + covariates, chol_corr).
            pm.MvNormal(
                "y_obs",
                mu=mu.T,
                chol=chol_corr,
                observed=y,
                dims=("event", "feature"),
            )
        else:
            # y_obs: observed standardised features, Normal(lam + phi*f + covariates, sigma).
            pm.Normal("y_obs", mu=mu.T, sigma=sigma, observed=y, dims=("event", "feature"))

    return model
