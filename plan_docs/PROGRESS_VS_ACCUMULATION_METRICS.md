# Why Symptom (Progress) Metrics Can't Share the Response Vector with Accumulation Metrics

**Scope.** This note explains, with the evidence from this codebase, why the
hierarchical fatigue model converges cleanly when its modelled responses are
the 12 per-event *symptom* metrics (pose-derived instantaneous states), and
fails — reproducibly and for a structural reason — when any *accumulation*
metric (cumulative distance, cumulative minutes at SpeedCorner speed zone) is
added to the same response vector.

The rule of thumb it justifies:

> **In this model, an accumulation metric may serve as the time axis, or as a
> known covariate (input) — and *has been proposed* as the entire response
> set, but that last role did not identify on the current 2-match data (§6).
> It never works as an additional response sitting next to symptom metrics.**

---

## 1. The model in one page

The fatigue model (see `fatigue_model.py::build_fatigue_model`) is a
one-factor hierarchical model with a per-player latent trajectory:

```text
latency state:     f(p, e) = alpha_p + beta_p · progress(e)

likewise (k = each response feature):
y_obs[k, e] ~ Normal( lam_k + phi_k · f(p, e)
                      + gamma_dur_k · duration(e)
                      + gamma_subtype[k, s_e] ,  sigma_k )
```

- `progress(e) = cum_total_distance_m(e) / 10 000` — the fatigue **time axis**,
  i.e. the effort a player has already accumulated *as of the event's start
  frame*. Already an accumulation metric — but in the **coordinate** role.
- `alpha_p`, `beta_p` — per-player intercept and slope of fatigue over the
  effort axis (partially pooled to match-level hyperpriors).
- `phi_k` — how sensitive response `k` is to the latent state.
- `lam_k`, `sigma_k` — per-response location / scale.
- `duration(e)`, subtype — small event-level covariates (the
  `gamma_*` family); notably `duration_s` is also an accumulation-type
  quantity (the event's length), and the model converges fine with it as an
  **input**.

All responses are **standardised per column on the training data** before
entering the likelihood, so the priors
(`Normal(0, 1)`, `HalfNormal(1)`) see unit-scale columns in the same shape.

---

## 2. The two kinds of metrics

### Symptom (progress) metrics — what we call "state" columns

Per-event, **instantaneous** measurements around the event window. They
*report the player's condition at that moment*; the condition is what the
latent state is supposed to explain. In this project, 11 of them, all derived
from the 25 fps body-pose data:

| `feature_eng.py` output | what it measures |
|---|---|
| `stride_peak_separation_mean`, `stride_max` | peak step separation / raw maximum separation (m) |
| `steps_total`, `cadence_spm` | step count / cadence |
| `knee_left_mean`, `knee_right_mean`, `knee_flexion_range` | knee flexion angles |
| `hip_orient_mean_abs` | pelvis orientation variability |
| `turning_mean_abs` | turning speed |
| `midhip_speed_mean`, `midhip_speed_max` | running speed (m/s) |

Fatigue *causes* these to shift (slower, shorter strides, lower speed), so
modelling them as outputs of the latent state is causally well-posed, and
each event adds ~4–10 independent degrees of freedom to the joint likelihood.

> **Note (stride refactor):** the pose set was reduced from 12 to 11 responses
> when the frame-averaged `stride_mean` / `stride_median` pair was replaced by
> `stride_peak_separation_mean`. All R-hat/WAIC tables below are pre-refactor
> results (labelled "12 symptom"). The 11-response set was re-validated at
> 1000 × 1000 / 4 chains: max R-hat **1.022** (pose) and **1.033** (full), 0–4
> divergences — but at **500 × 500 it is only marginal** (1.10, and one of two
> runs fell into a secondary mode at 1.53), so use 1000 draws for reporting.
> See `plan_docs/STRIDE_REFACTOR.md` §8.5.

### Accumulation metrics

Per-event, **cumulative** workload *as of the event's start frame* — they
*precede* the event and describe the history of effort:

- `cum_total_distance_m` — the time axis itself.
- `cum_min_jog / _run / _hsr / _sprint` — minutes accumulated in the four
  SpeedCorner speed zones (end-exclusive `≤14 / 15–19 / 20–24 / ≥25 km/h`).

Structural property that matters for identifiability: **any single
accumulation column is, for each player, a monotonic function of
`progress` (plus a small "composition" wiggle)** — and it differs across
players mainly through *how fast that player accumulates*, i.e. through
player-specific slopes of exactly the kind `beta_p` is.

---

## 3. Why "symptom + accumulation in `y`" is structurally degenerate

Consider adding one accumulation column `a(p, e)` (e.g.
`cum_min_sprint`) to the response vector. Its row of the linear predictor is

```text
mu_a(e) = lam_a + phi_a · (alpha_p(e) + beta_p(e) · progress(e)) + ...
```

and its likelihood is a Normal with scale sigma_a. Now look at what has to be
learned together:

1. `beta_p` for each of the 41 players (per-player accumulation speed);
2. `phi_a` (the *single* direction in which the whole latent state is
   allowed to tilt accumulation);
3. `alpha_p` and `lam_a` (location of the trajectory and the response).

The data's per-player information about `a(p, e)` is precisely "how this
player's accumulation looks relative to the pool" — which is *almost
entirely* a statement about player-specific slopes over `progress`. So the
likelihood is flat (or worse, multimodal) in the joint `(beta_p, phi_a)`
direction — many combinations of the pair give the same `a(p, e)` surface:

```text
(beta_p, phi_a)    (beta_p · (1 + c · phi_a / beta_p'), ...)
```

The only thing keeping this identifiable is the *other* responses
(symptom columns), and they don't help: **the symptom columns explain the
instantaneous state of `f`, not what `f` itself is made of.** They trade
with `phi_a` through `f` but never touch the `beta_p × progress` term
directly — so they can't break the degeneracy, they can only tilt it.

In short:

```text
y_symptom ──(phi_s · f)──> f  =  alpha_p + beta_p · progress
                                │
                                └──> collides with
                                     │
y_accum   ──(phi_a · f)──>  f  =  alpha_p + beta_p · progress
                                    ▲
                                    └── per-player accumulation slope
                                        (phi_a · beta_p direction is the
                                        same as the beta_p direction)
```

Concretely, the near-collinear flat direction is:

```text
beta_p  →  beta_p + δ_p
phi_a   →  phi_a − δ_p · (correction)
(fitting the same "player-specific accumulation speed" twice, in two
different slots)
```

With `N = 517` events, `P = 41` players, and only 4 (at most) response
columns of accumulation content, the data has ~2–3 effective
accumulation degrees of freedom per event — nowhere enough to pin
`beta_p` and `phi_a` apart from each other. The MCMC chains split: each
chain settles on a different trade-off between per-player slope and
global loading. This is a **structural weak identifiability**, not a
sampling pathology.

### Symmetries make it worse

For two (or more) accumulation columns simultaneously, the
*composition* degrees of freedom are also nearly flat:

```text
a_jog(e)     ≈ total_time(e) − a_run − a_hsr − a_sprint
progress(e)  ≈ total_effort(e) / avg_speed
```

so the four zone minutes share a near-exact linear constraint, and the
`sprint` column is *nearly parallel* to `progress` itself (the sprint pool
trend fitted during diagnostics was `≈ +0.003 min per 10 km — i.e.
~95 % of sprint-minutes variance is composition, not accumulated distance).
That's why the four-zone response case is even more degenerate than the
`sprint-only` response case.

---

## 4. Empirical evidence from this repo

All runs: 4 HMC/NUTS chains, PyMC `nutpie`, same training data
(517 events, 41 players, 2 matches), same priors. "Weak family" =
`alpha_p / beta_p / phi (free) / f_latent / mu_match / nu_match`.
R̂ (split R-hat) is reported as max across dimensions.

| Response set in `y` | Draws | R̂ (weak family) | Verdict |
|---|---|---|---|
| **12 symptom metrics only** (pose) | 100 (tune 100) | **1.01 – 1.05** | **✓ healthy** |
| **12 symptom only, "Mode P"** (500 × 4, holdout seed 42) | 500 | **1.014** (worst: `gamma_subtype`) | **✓ healthy** |
| 11 symptom only (after stride refactor, 1000 × 4) | 1000 | **1.022** | **✓ healthy** |
| 12 symptom + all 4 zone minutes | 500 (tune 500) | 1.5 – 1.8 | ✗ not converged |
| 12 symptom + 3 zone minutes (no jog) | 500 (tune 500) | 1.55 – 1.58 | ✗ not converged |
| 12 symptom + 4 zones, *axis-orthogonalised* (zone − trend(zone ∥ progress)) | 500 (tune 500) | 1.55 – 1.81 | ✗ not converged |
| 12 symptom + `cum_min_sprint` only | 500 (tune 500) | 1.4 – 1.75 (sprint φ sd ≈ 4.9) | ✗ not converged |
| **4 zone minutes only, "Mode T"** (distance axis, sprint anchored +1) | 500 | **1.53 – 1.59** | ✗ not converged |
| **4 zone minutes only, "Mode T"** (*match-minutes axis*, sprint anchored +1) | 500 | **1.52 – 1.58** | ✗ not converged (axis change: no effect) |

Reading the table:

- The single clean configuration is the **symptom-only** one.
- Removing the "most redundant" zone (jog) did not help (1.55–1.58), as
  expected — the degeneracy is shared, not specific to one column.
- Orthogonalising against the distance axis did not help either
  (1.55–1.81): the flat direction is the *per-player slope* degeneracy
  (`beta_p` vs `phi_a`), not the population-level accumulation trend.
  This is the cleanest piece of evidence that the mechanism in §3 is
  per-player, not aggregate.
- Reducing to a single zone column (sprint minutes) did not help
  either (1.4–1.75) — the model still has to fit 41 per-player
  `beta_p` and 41 `alpha_p` alongside a single `phi_a` that carries the
  full "player-slope" load.
- **The tracking-only hypothesis (§6) was tested and not supported on
  this data.** Mode T — 4 zone minutes as the *entire* response set,
  sprint loading anchored at `+1` (held exactly), 500/500 × 4 chains,
  holdout seed 42 — left the weak family at R̂ 1.53–1.59
  (`alpha_p` 1.587, `beta_p` 1.556, `phi (free)` 1.561, match
  hyperpriors 1.53–1.56). The growth-curve geometry predicted in §6 did
  not rescue identifiability: with only 2 matches the zones carry
  almost no *between-player independent variance* beyond the shared
  time trend, so 41 players' `alpha_p`/`beta_p` still trade against the
  shared `phi`. See §6 for the full result, including the
  minutes-axis follow-up (run, rejected).

The `anchor = −1` on `midhip_speed_mean` held exactly in every run
(`max = min = −1.000000000`); the anchor fixes *the sign and global
scale of the latent factor* but does not, and cannot, pin down the
per-player slope vs. shared loading split — that's the direction that's
flat by construction in §3.

---

## 5. What *can* do what — design rules

| Role in the model | Symptom metric | Accumulation metric |
|---|---|---|
| **Time axis / coordinate** | ✓ (`progress`) | ✓ (already: `progress = distance`) |
| **Known input (covariate**, `gamma_*` family, e.g. `duration_s`) | ✓ | ✓ (e.g. `cum_min_sprint` as a *known* player-history input) |
| **Modelled response (`y`)** — mixed with symptom responses | ✓ (clean) | ✗ (degenerate in §3) |
| **Modelled response (`y`)** — *as the entire* response set | — (possible, but then the latent state is "condition" not "fatigue") | **△ tested, not identified at this data size** (§6) |

Two corollaries:

1. **"Use the zone minutes to *explain* the symptom columns"** (zones as
   `gamma*` inputs) is structurally sound: the input is *known* per
   observation, so the likelihood doesn't have to identify *it*; it only
   has to fit its effect, which is per-response `gamma_sprint[k]` —
   small, regular, and identifiable like `gamma_dur`. (Recipe: §9.)
2. **"Build a tracking-only model whose responses are the zone minutes"**
   (§6) is structurally sound too, because then the zones *define* the
   latent trajectory being measured instead of colliding with it.

---

## 6. The tracking-only hypothesis — tested, not supported at this data size

The hypothesis was: if the response set is *only* the 4 zone minutes
(and the time axis is still distance), then the near-collision in §3
turns into an *alignment* — the player-slope degeneracy becomes
**precisely the direction that is measured**, i.e. a classical
hierarchical growth-curve model ("each player accumulates sprint/HSR/
run-jog minutes at speed `beta_p` in a shared shape direction `phi`").

Two prerequisites were in place before the test:

1. **Anchor sign / scale** — without any symptom column the model is
   invariant under `(f, phi, beta) → (−f, −phi, −beta)`, a bimodal
   posterior by construction (R̂ would read ≥ ~2 for `phi`/`beta_p`/
   `f_latent` even if everything else were healthy). The existing
   single-anchor mechanism in `build_fatigue_model` now takes an
   `anchor_value` parameter (default `-1.0`), so the tracking-only run
   anchors `phi[cum_min_sprint] = +1` (convention: "positive `f` =
   above-peers sprint accumulation"). Implemented, not a new mechanism.
2. **Enough independent variance** — the 4 zone columns share a
   near-exact linear constraint (§3 composition plane); with 2 matches
   the *between-player, within-match* variance a growth curve needs is
   exactly the questionable part.

### The experiment (run 2026, scratch: `/tmp/opencode/modeT*`)

Mode T — tracking-only: `feature_cols = [cum_min_jog, cum_min_run,
cum_min_hsr, cum_min_sprint]`, `anchor_feature = cum_min_sprint`,
`anchor_value = +1.0`, 500 (tune 500) × 4 chains, holdout seed 42
(517 training events, 41 players).

| Check | Result |
|---|---|
| Anchor `phi[cum_min_sprint]` | held **exactly** at `+1.000000` ✓ — the anchor mechanism works in both directions |
| `alpha_p` | R̂ **1.587** ✗ |
| `beta_p` | R̂ **1.556** ✗ |
| `phi` (free 3) | R̂ **1.561** ✗ |
| `mu_match / nu_match / sigma_match / tau_match` | 1.527 – 1.561 ✗ |
| max split R̂ over all families | **1.59** ✗ (gate: < 1.05) |

**Verdict: the hypothesis is refuted on this dataset.** With 2 matches,
zone minutes carry almost no *independent between-player* variance
beyond the shared within-match time trend (Pearson correlations among
the accumulation columns: distance↔jog 0.985, distance↔sprint 0.62,
jog↔run 0.91, jog↔hsr 0.85, run↔hsr 0.91, hsr↔sprint 0.78 — a near
collinear block). 41 players' `alpha_p`/`beta_p` still trade against the
shared `phi`, and no number of draws fixes that (500/500 already
exceeded any practical budget). The growth-curve reading is probably
*correct* as a geometry — it just needs more matches/players than the
2/41 available here.

### Minutes-axis follow-up — run, not helpful

One remaining axis question: the distance axis is *itself* an
accumulation quantity correlated with the responses (§3), so decoupling
it — using **match minutes** (elapsed clock time at the event's start,
`minute_start/90`) as `progress(e)` — should remove one source of
axis/response collinearity by construction. The scratch run
(`/tmp/opencode/modeT_minutes_axis.py`, same 500 (tune 500) × 4 chains,
same anchor, axis range 0 – 1.0667) was run and:

| Family | R̂ (minutes axis) | R̂ (distance axis, §6) |
|---|---|---|
| `alpha_p` / `beta_p` / `f_latent` | 1.56 / 1.58 / 1.57 | 1.59 / 1.56 / 1.57 (≈) |
| `phi` (free) | 1.56 | 1.56 |
| match hyperpriors | 1.52 – 1.55 | 1.53 – 1.56 |
| **max across families** | **1.584** | **1.59** |

Anchor `phi[cum_min_sprint] = +1` held exactly in both. **Decoupling the
axis did not help: R̂ is unchanged to within 0.003.** The flat direction
is therefore *not* axis/response collinearity — it is the intrinsic
"41 player-slope × 2 match-level" under-determination of the zone
growth-curves at this data size, exactly as §3 predicted. The
distance-axis choice is kept for the canonical model; the
minutes-axis variant is discarded.

---

## 7. (Preview) How the two-mode comparison should look

Two *alternating* models, each clean in its own role:

| Mode | `y` in `y` | Anchor | Meaning of latent `f(p, e)` | Meaning of `beta_p` | Status on current data |
|---|---|---|---|---|---|
| **P — pose-only** | 12 symptom metrics (11 after the stride refactor) | `midhip_speed_mean → −1` | fatigue state as *symptom* (slower, shorter strides, etc.) | how fast player `p` degrades per 10 km | ✅ identified (R̂ 1.014 pre-refactor; 1.022 at 1000 × 4 post-refactor) |
| **T — tracking-only** | 4 zone minutes | `cum_min_sprint → +1` (via `anchor_value`) | effort/composition state as *realised workload* | how fast player `p` accumulates high-intensity minutes per 10 km | ❌ not identified (R̂ 1.59, §6) |

The two models are comparable through **cross-model alignment** (not
shared-output accuracy):

1. **Player-level slope agreement** — Spearman correlation of `beta_p^P`
   vs `beta_p^T` across the 41 players (which players "degrade fastest"
   according to symptom data vs effort data).
2. **Event-level state agreement** — rank correlation (per event) of
   `f^P(e)` vs `f^T(e)` after sign alignment (the two `f`s' axes are
   independent — the anchors define each, so align signs explicitly via
   the correlation's sign).
3. **Per-mode predictive sharpness** — PSIS-LOO / WAIC in each mode
   against *its own* response family (symptom columns in P, zone columns
   in T); a well-specified mode should beat a misspecified one.

If alignment is high, "fatigue" is a shared latent structure recoverable
from either data source; if it's low, the two data sources are measuring
different things (effort composition vs biomechanical wear) and the model
should probably be re-decomposed accordingly.

**Note on the seed-42 pilot alignment (Mode T distance-axis, non-converged):**
for reference, `beta_p` Spearman ρ = −0.43 (p ≈ 0.005), `alpha_p` ρ = +0.02,
per-player mean `f_latent` ρ = −0.05, event-level `f_latent` ρ = +0.15 —
signs incoherent, and Mode T's posterior is not converged, so **these
numbers must not be read as a finding**. Cross-model alignment is only
interpretable once Mode T is identified; the minutes-axis follow-up that
could have unblocked it failed identically (§6), so the binding
condition is more matches / players.

---

## 8. Bottom line

The failure of "symptom + accumulation in `y`" is not a bug and not a
sampling artifact. It is a structural collision: a per-player
accumulation-speed parameter (`beta_p`) and a shared loading of the same
kind of response (`phi_accum`) both try to explain *the same* per-player
variation, while the symptom columns — which are the model's healthy
responses — cannot arbitrate between them. And — contrary to the §6
growth-curve expectation — **the same collision does not go away when
accumulation is the *whole* response set** (Mode T, R̂ 1.53–1.59 at
500×4): at 2 matches the zone block simply lacks between-player
independent variance. The only configuration that has converged in
*every* run, at both 100 and 500 draws, is **12 symptom (pose)
responses only** (worst R̂ 1.014; pre-refactor count — the stride change
makes the current pose set 11 responses).

Concrete options, in order of evidence support:

1. **Canonical model = pose symptom responses (12 pre-refactor, 11 after
   the stride change)**, distance as the time axis — the verified design. Accumulation metrics (e.g.
   `cum_min_sprint`) may enter the fit only in the **known-input** slot
   (a `gamma_*` covariate, like `duration_s`, `gamma_dur`) if they need
   to inform the fit — that role is structurally sound (corollary 1 in
   §5) and has not yet been tested end-to-end. **§9 is the full recipe**
   (code locations, run, convergence gate, interpretation caveats).
2. **Keep the tracking-only mode as a *research* model, not a shipped
   one**: it is implemented and runnable (`anchor_value = +1` works),
   but under-identified at 2 matches / 41 players. It becomes viable
   when more matches accumulate — the §6 minutes-axis result and the
   §7 alignment diagnostics will then be meaningful.
3. Do **not** ship any run that failed the R̂ gate: as of writing,
   `model_data/fatigue_trace.nc` still holds a *non-converged* 13-output
   run; it must be overwritten by a converged 12-pose run before any
   handoff.

Do not mix the two roles of the same quantity in one response vector.

---

## 9. Appendix — how to add the 4 zone minutes as *known covariates* (future work)

**Status.** Structurally sound (corollary 1, §5) but **not yet tested
end-to-end**. This section is the recipe: two small code changes in
`fatigue_model.py` (Steps 1–2), then run + gate + interpretation
(Steps 3–6). Zero data work — all four zone columns already exist in the
feature table with 0 nulls across 518 events.

**Goal.** Keep the canonical 12-pose responses and put the zone minutes in
the *known-input* slot, alongside `duration_s`:

```text
y[k, e] ~ Normal( lam_k + phi_k · f(p, e)
                  + gamma_dur_k · duration(e)
                  + gamma_subtype[k, s_e]
                  + Σ_j  gamma_zone[k, j] · zone_j(e) ,   sigma_k )
```

Why this is safe where §3's designs were not: each `zone_j(e)` is a
*known* value, so the likelihood only has to estimate the small gamma
vector (K × 4) — there is no way to re-fit the per-player slope, so the
`phi_accum ⊗ beta_p` chain-split ridge of §3 cannot form. The residual
risks are (i) a near-collinear *gamma plane* (zone correlations 0.78–0.99,
§3 symmetry note) and (ii) a mild `gamma_zone ↔ beta_p` entanglement
(zones correlate 0.62–0.99 with the distance axis itself) — both are
regular parameter-space ridges that NUTS + `Normal(0,1)` priors handle,
not indeterminacies.

### Step 1 — `_to_model_inputs` (`fatigue_model.py` lines ~68–141)

1. **Line 76** — extend `keep_cols` with the zone column names present in
   the frame, so `dropna` at line 80 removes rows with missing zones
   (they exist today, but keep the invariant).
2. **After the `duration` block (lines 116–119)** — add and standardise:

   ```python
   ZONE_COLS = ("cum_min_jog", "cum_min_run", "cum_min_hsr", "cum_min_sprint")
   present = [c for c in ZONE_COLS if c in pdf.columns]
   zone = None
   if present and not (set(present) & set(feature_cols)):   # responses win; never both
       z_raw = pdf[present].to_numpy(dtype=np.float64)
       z_std = z_raw.std(axis=0); z_std[z_std == 0] = 1.0
       zone = (z_raw - z_raw.mean(axis=0)) / z_std          # (E, 4), z-scored like `duration`
   ```

3. **Return dict (from line 121)** — add
   `"zone": zone`, `"zone_names": present`, `"n_zone": len(present)`.
   Standardise identically to `duration` (z-score): this is what keeps the
   `Normal(0,1)` gamma prior in unit scale, which is what makes the
   `gamma_dur` slot identifiable.

### Step 2 — `build_fatigue_model` (`fatigue_model.py` lines ~147–282)

1. **Line 201 coords** — add `if n_zone: coords["zone"] = np.arange(n_zone)`.
2. **In the covariate block (lines 229–239)** — declare and use:

   ```python
   gamma_dur = pm.Normal("gamma_dur", mu=0.0, sigma=1.0, dims="feature")
   gamma_subtype = pm.Normal("gamma_subtype", mu=0.0, sigma=1.0, dims=("feature", "subtype"))
   covariate_effect = gamma_dur[:, None] * duration[None, :] + gamma_subtype[:, subtype_idx]
   n_zone = model_inputs.get("n_zone", 0)
   if n_zone:
       zone_input = pm.Data("zone_input", model_inputs["zone"].T, dims=("zone", "event"))
       gamma_zone = pm.Normal("gamma_zone", mu=0.0, sigma=1.0, dims=("feature", "zone"))
       covariate_effect = covariate_effect + gamma_zone @ zone_input   # (feature, event)
   ```

   `pm.Data` here mirrors the existing `match_progress` Data (line 227), so
   arviz exports it as a constant with dims for reproducibility.
3. **`mu` (line 265)** — unchanged; it already consumes
   `covariate_effect`. The `joint=True` MvNormal path gets the same fix
   for free since it reads the same `mu`.

### Step 3 — run and compare (the 12-pose canonical stays invariant)

```python
import fatigue_model as fm
POSE12 = list(fm.DEFAULT_FEATURE_COLS[:12])
fm.run_fatigue_model(
    feature_cols=POSE12,                                   # responses = 12 pose, unchanged
    draws=500, tune=500, chains=4, holdout_seed=42,
    anchor_feature="midhip_speed_mean", anchor_value=-1.0, # anchor + sign convention, unchanged
    out_dir="/tmp/opencode/pose12_plus_zone_cov",
)
```

Because the response family is the **same** in baseline vs +zone variants
(12 pose), **WAIC / elpd is directly comparable** (unlike Mode P vs T): a
lower WAIC for +zone is a genuine signal that the zone history improves
predictions. Do both (or three) runs at 500/500 with *the same
holdout_seed* — the scratch comparison harness at
`/tmp/opencode/compare_modes.py` (per-mode WAIC block) shows the pattern;
extend its `mu` reconstruction there with the `gamma_zone @ zone` term
before reading any WAIC out.

### Step 4 — pass/fail gate (copy from the canonical gate)

| Check | Pass criterion |
|---|---|
| `anchor phi[10] (midhip_speed_mean)` | held **exactly** at `−1.000000` |
| All families **including new `gamma_zone`** | max split R̂ < 1.05 |
| 4 chains | all four finish, no divergence spike > ~0.05 |
| Holdout plot | fatigue-shift figure sane, zone column present in the debug dump |

### Step 5 — interpretation caveats (write these into any report)

1. **Per-zone gammas are interchangeable within the near-collinear plane
   (§6 correlations).** Report posterior means of the *combined* effect
   `gamma_zone[k,:] · zone(e)` (e.g., mean shift in standardised symptom
   `k` per +1 zone-SD), not individual `gamma_zone[k, j]`.
2. **`gamma_zone[k, sprint]` will partially absorb `beta_p`** (zone ∥
   progress). Expect a broad `gamma_sprint` ridge correlated with
   `beta_p`. This is the expected mild version of §3's full failure —
   it is *parameter* degeneracy, not a chain-split, and the 12-pose
   response set still pins `beta_p` (unlike Mode T).
3. **Do not read "zone explains symptom k" as causal** — the zone column
   is *history at the event's start frame*, an effect of the player's
   earlier state, not a cause of the event's state.
4. **`f_latent`, `f = alpha_p + beta_p · progress` is the fatigue
   state, not the zone effect.** A report that attributes symptom
   variation to `gamma_zone` is conflating them; the two are orthogonal
   *roles* even if both are numerically similar on some columns.

### Step 6 — what NOT to do (regression guardrail)

- **Do not add the zone columns to `DEFAULT_FEATURE_COLS`** as
  responses — that is the 16-output design that fails R̂ (§4,
  1.5–1.8 at 500 draws). The response and covariate roles are mutually
  exclusive for the same column (§5, §8).
- **Do not re-declare a zone column's own `gamma_zone` slot** — the
  `feature_cols` guard in Step 1 already prevents that.
- **Do not let the zone minute appear in the time axis** — `t` stays
  `cum_total_distance_m / 10 000` (§2, §6 minutes-axis verdict).
- **Do not drop the `midhip_speed_mean = −1` anchor** to "free up"
  `phi[sprint]` — that re-bimodalises the posterior and destroys
  `beta_p` sign convention.

### Definition-of-done checklist (for the future PR)

- [ ] Steps 1–2 landed in `fatigue_model.py`, `git diff` ~40 lines
- [ ] One 12-pose-baseline and one 12-pose+zone run at 500/500 × 4
      chains, same holdout seed, both in `/tmp/opencode/` — traces +
      log + holdout plot
- [ ] Step-3 WAIC reported for both variants; Step-4 gate reported for
      the +zone variant
- [ ] `model_data/fatigue_trace.nc` (canonical) = the **12-pose baseline**
      (the currently committed artifact is a *non-converged* 13-output
      run and should be overwritten as part of this PR)
- [ ] §5 row 4 ("entire response set") updated: "refuted at this data
      size" → "refuted at this data size; covariate variant converges,
      see §9" if it passed the gate in Step 4
