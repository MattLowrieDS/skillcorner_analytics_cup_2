# Biomechanical Feature Engineering (`feature_eng.py`)

This section documents the streaming feature extraction pipeline implemented in [`feature_eng.py`](feature_eng.py), which processes the SkillCorner 25 fps 3D body pose tracking data and 10 fps match tracking data into event-level kinematic feature tables.

---

## 1. Pipeline Architecture & Design Principles

The feature engineering pipeline transforms raw multi-gigabyte broadcast computer-vision data into clean, event-level biomechanical summaries while adhering to strict operational constraints:

1. **Target-Actor Isolation:** For each event in the `opendata` dynamic events feed (restricted to off-ball runs, `event_type_id == 1`), kinematics are extracted **only for the active target player** (`target_player_id = int(row["player_id"])`). This eliminates background noise from passive bystanders (e.g., walking defenders or stationary goalkeepers).
2. **Streaming Byte-Offset Seeking:** To avoid loading entire ~3.1 GB `.jsonl` files into memory, precomputed line byte offsets (`get_line_offsets`) allow $O(1)$ random-access seeking directly to the event's start frame.
3. **Error Filtering (`p90_mae_cm`):** To avoid corrupted derivatives or noise on joint extremities, any joint observation where the estimated 90th percentile mean absolute error exceeds $20.0\text{ cm}$ (`MAX_ERROR_CM = 20.0`) is filtered to `NaN`.
4. **Centroid-Relative Coordinate Handling:** Joint vertical coordinates ($z$) represent pose geometry relative to player root/centroid, never absolute elevation above the pitch plane. Stride metrics and speeds are computed exclusively in the horizontal $(x, y)$ pitch plane.
5. **Quality Gating:** Events with insufficient joint coverage (`coverage <= 0.0` or `NaN`) are dropped before model ingestion.

---

## 2. Compiled Kinematic Features & Fatigue Rationale

The pipeline extracts **11 core kinematic features** per event. Below is the physiological, biomechanical, and modeling rationale for each feature:

### Locomotion Speed & Neuromuscular Output
* **`midhip_speed_mean` (Mean Mid-Hip Horizontal Speed, m/s):**
  * *Computation:* Finite-difference Euclidean displacement of the `midHip` joint in the $(x, y)$ plane across consecutive valid frames, divided by $\Delta t$ at 25 fps.
  * *Fatigue Rationale & Model Role:* Sustainable running speed diminishes as high-energy phosphagen stores deplete and peripheral neuromuscular fatigue accumulates. In the Bayesian model, this variable serves as the **Anchor Feature** ($\phi_{\text{anchor}} \equiv -1.0$). Fixing its loading to $-1.0$ resolves factor sign reflection and scale indeterminacy, guaranteeing that positive values of the latent variable $f_{\text{latent}}$ unambiguously represent increasing fatigue.
* **`midhip_speed_max` (Maximum Mid-Hip Horizontal Speed, m/s):**
  * *Computation:* Peak instantaneous horizontal velocity attained during the event window.
  * *Fatigue Rationale:* Reflects peak anaerobic neuromuscular capacity and fast-twitch motor unit recruitment. When players experience fatigue, their ability to reach top-end sprinting speed is impaired earlier and more severely than submaximal cruising speed.

### Gait Geometry & Step Mechanics
* **`stride_peak_separation_mean` (Mean Peak Step Separation, m):**
  * *Computation:* Frame-by-frame horizontal foot separation (`lAnkle` / `rAnkle`, with `lHeel` / `rHeel` fallback); frames where either foot $z$ exceeds knee level are excluded to reject kicks. The valid span is NaN-interpolated and Savitzky-Golay smoothed, and `scipy.signal.find_peaks` extracts separation peaks (prominence $\ge 0.07$ m, cadence-capped minimum spacing). Peaks where `midHip` speed is below $0.35\text{ m/s}$ are discarded. The feature is the mean smoothed separation at the surviving peaks — step length at maximum extension near touchdown.
  * *Zero-peak fallback:* when no peak survives (typically very low pose coverage), the maximum of the smoothed separation span is used; if no smoothed span exists, the raw per-frame maximum is used. This keeps row coverage identical to the previous stride metric.
  * *Fatigue Rationale:* Step length depends directly on hip extension power, hamstring elastic energy recoil, and propulsive ground reaction force at toe-off. As lower-limb muscular fatigue develops, athletes lose propulsive force, leading to a measurable shortening of peak step extension. Unlike a frame-average, this isolates the extension phase instead of mixing in the mid-swing passing phase.
* **`stride_max` (Maximum Raw Foot Separation, m):**
  * *Computation:* Maximum foot-to-foot horizontal separation across valid frames in the event (no smoothing or peak detection).
  * *Fatigue Rationale:* Captures the single largest observed extension, testing whether a player can achieve full mechanical separation during maximum effort. Loss of raw peak separation indicates mechanical tightening and reduced hip/knee range of motion during terminal swing.

### Step Turnover & Cadence
* **`steps_total` (Total Foot Strikes):**
  * *Computation:* Detected via peak prominence analysis on the Savitzky-Golay smoothed foot-separation time-series, gated by a minimum locomotion speed ($0.35\text{ m/s}$) to eliminate stationary fidgeting.
  * *Fatigue Rationale:* Quantifies step volume within the event. When running at a given speed, fatigued players often alter their stride-to-cadence ratio, taking more steps to cover equivalent distance.
* **`cadence_spm` (Cadence, Steps per Minute):**
  * *Computation:* Mean turnover frequency ($60 / \Delta t_{\text{step}}$) across consecutive detected foot strikes.
  * *Fatigue Rationale:* Cadence and stride length are dynamically coupled. A classical biomechanical fatigue compensation is a "shuffling" gait pattern: as muscular force per stride wanes, players elevate cadence (shorter, quicker steps) to maintain forward velocity until central fatigue causes cadence collapse.

### Joint Kinematics & Dynamic Flexibility
* **`knee_left_mean` & `knee_right_mean` (Mean Left / Right Knee Flexion Angle, degrees):**
  * *Computation:* Perspective-invariant 3D planar angle between vectors $(\text{Knee} \to \text{Hip})$ and $(\text{Knee} \to \text{Ankle})$ using 3D dot products. Converted to biomechanical flexion convention ($0^\circ = \text{straight leg}$, increasing as knee bends).
  * *Fatigue Rationale:* Quadriceps and hamstring fatigue alters knee flexion during both stance (shock absorption) and swing phase (heel pull toward buttocks). Tracking left and right knee flexion independently also captures bilateral asymmetries that emerge or worsen as fatigue accumulates—a key marker of neuromuscular degradation and injury vulnerability.
* **`knee_flexion_range` (Knee Flexion Dynamic Range, degrees):**
  * *Computation:* Difference between maximum and minimum knee flexion angles ($\max - \min$) across both limbs during the event.
  * *Fatigue Rationale:* Directly measures dynamic joint excursion. Fatigue induces joint stiffness and limits active muscle elongation, compressing the range of motion into a rigid, restricted gait pattern.

### Pelvic Control & Agility
* **`hip_orient_mean_abs` (Mean Absolute Pelvic Orientation, degrees):**
  * *Computation:* Angle of the pelvic transverse axis (`lHip` to `rHip`, using `midHip` as fallback) in the horizontal plane relative to pitch coordinates.
  * *Fatigue Rationale:* Core, gluteal, and hip stabilizer fatigue impairs pelvic stability. As trunk and pelvic control deteriorates, players exhibit greater pelvic rotation, lateral sway, and directional instability during linear runs.
* **`turning_mean_abs` (Mean Absolute Turning Velocity, deg/s):**
  * *Computation:* Time derivative of pelvic yaw angle computed via Savitzky-Golay numerical smoothing with phase unwrapping to prevent $360^\circ$ jump artifacts.
  * *Fatigue Rationale:* Changing direction requires eccentric muscular braking, adductor force, and rapid re-acceleration. Under accumulated fatigue, turning angular velocity slows significantly due to reduced lateral force absorption and diminished reactive strength.

---

## 3. Workload, Contextual & Quality Metadata

In addition to kinematic features, `feature_eng.py` extracts contextual covariates necessary for the Bayesian model:

| Metadata Field | Source / Computation | Role in Fatigue Model |
|---|---|---|
| `cum_total_distance_m` | Cumulative distance covered from 10 fps tracking up to event start frame | **Primary Workload Covariate:** Normalized ($t_i = \text{distance} / 10{,}000\text{ m}$) to drive the latent fatigue trajectory $f(t) = \alpha_p + \beta_p \cdot t$. |
| `duration_s` | Elapsed time of the event window in seconds | **Contextual Covariate:** Standardized and regressed via $\gamma_{\text{dur}}$ to prevent event duration from confounding stride counts and speeds. |
| `event_subtype` | Tactical classification from dynamic events feed (e.g. cross, run, sprint) | **Contextual Covariate:** Regressed via categorical effects $\gamma_{\text{subtype}}$ to isolate tactical movement demands from physical fatigue. |
| `minute_start` & `period` | Match timestamp and half (1 or 2) | Provides chronological alignment and match timeline verification. |
| `coverage` | Fraction of event frames with non-NaN joint detections | **Quality Filter:** Excludes occluded or unreliable tracking frames from model training. |

---

## Summary of Compiled Features

| Feature Name | Category | Units | Primary Physiological / Biomechanical Mechanism |
|---|---|---|---|
| `midhip_speed_mean` | Locomotion | $\text{m/s}$ | Neuromuscular power output; **Anchor feature** ($\phi \equiv -1.0$). |
| `midhip_speed_max` | Locomotion | $\text{m/s}$ | Peak anaerobic capacity & fast-twitch recruitment. |
| `stride_peak_separation_mean` | Gait Geometry | $\text{m}$ | Peak step extension: propulsive force & hip extension drive. |
| `stride_max` | Gait Geometry | $\text{m}$ | Raw maximum extension capability (terminal swing). |
| `steps_total` | Turnover | count | Step volume; detects gait compensation patterns. |
| `cadence_spm` | Turnover | steps/min | Step turnover frequency; detects shuffling compensation. |
| `knee_left_mean` | Joint Angles | degrees | Left leg quad/hamstring fatigue & swing phase drive. |
| `knee_right_mean` | Joint Angles | degrees | Right leg mechanics & bilateral fatigue asymmetry. |
| `knee_flexion_range` | Joint Flexibility | degrees | Active joint dynamic excursion vs. stiffness. |
| `hip_orient_mean_abs` | Core Stability | degrees | Pelvic stabilization & trunk control integrity. |
| `turning_mean_abs` | Agility | $\text{deg/s}$ | Lateral eccentric braking power & rotational agility. |
| `cum_total_distance_m` | Workload | $\text{m}$ | External physical workload driving fatigue trajectory $t$. |
| `duration_s` | Context | $\text{s}$ | Event duration covariate ($\gamma_{\text{dur}}$). |
| `event_subtype` | Context | string | Tactical movement subtype covariate ($\gamma_{\text{subtype}}$). |

---

# Hierarchical Bayesian Fatigue Model

This document provides a comprehensive technical reference for the Hierarchical Bayesian Fatigue Model implemented in [`fatigue_model.py`](fatigue_model.py) (model definition, `build_fatigue_model`) and trained via [`train_model.py`](train_model.py). The match-level hyperpriors support three pooling variants (`--match_pooling none/partial/complete`); see `plan_docs/MATCH_POOLING_COMPARISON.md`. 

The model tracks latent physical fatigue accumulation across professional football matches by synthesizing multi-dimensional 3D kinematic body-pose features and tracking workload metrics, while accounting for event context and hierarchical clustering across matches and players.

---

## Table of Contents

1. [Executive Overview & Modeling Strategy](#1-executive-overview--modeling-strategy)
2. [Model Hierarchy & Architecture (DAG)](#2-model-hierarchy--architecture-dag)
3. [Coordinates, Dimensions & Index Mappings](#3-coordinates-dimensions--index-mappings)
4. [Data Inputs & Preprocessing](#4-data-inputs--preprocessing)
5. [Mathematical Formulation & Parameter Definitions](#5-mathematical-formulation--parameter-definitions)
   - [5.1 Match-Level Hyperpriors](#51-match-level-hyperpriors)
   - [5.2 Player-Level Parameters (Partial Pooling)](#52-player-level-parameters-partial-pooling)
   - [5.3 Latent Fatigue State (`f_latent`)](#53-latent-fatigue-state-f_latent)
   - [5.4 Contextual Covariates (Duration & Subtype)](#54-contextual-covariates-duration--subtype)
   - [5.5 Factor Loadings & Identifiability Constraints (`phi`)](#55-factor-loadings--identifiability-constraints-phi)
   - [5.6 Measurement Intercepts (`lam`)](#56-measurement-intercepts-lam)
   - [5.7 Observation Likelihood (`y_obs`)](#57-observation-likelihood-y_obs)
6. [Summary Table of Model Parameters](#6-summary-table-of-model-parameters)
7. [Inference Engine & Toolchain Fallbacks](#7-inference-engine--toolchain-fallbacks)
8. [Out-of-Sample Holdout Inference & Projection](#8-out-of-sample-holdout-inference--projection)
9. [Visualisation & Interpretability](#9-visualisation--interpretability)

---

## 1. Executive Overview & Modeling Strategy

Physical fatigue in sports is a **latent construct**: it cannot be directly measured with a single sensor, but it manifests across several observable physical, kinematic, and physiological channels. 

The model addresses this challenge using a **hierarchical latent-factor model** with partial pooling:
- **Hierarchical Partial Pooling (`Event → Player → Match`):** Players have individual baseline capacities ($\alpha_p$) and rates of fatigue accumulation ($\beta_p$), which are partially pooled toward their respective match populations ($\mu_m, \nu_m$). This prevents overfitting for players with few observations while preserving individual differences.
- **Factor Loading Decomposition:** Multiple kinematic indicators (stride length, cadence, knee flexion, velocities) load onto a single unobserved 1D fatigue state ($f_{\text{latent}}$).
- **Identification Anchor:** Factor models suffer from sign reflection (flipping signs of both loadings and latent factors produces an identical likelihood) and scale indeterminacy. The model fixes this by anchoring the loading of running speed (`midhip_speed_mean`) strictly to **$-1.0$**. Because running speed diminishes as fatigue increases, a positive $\beta_p$ unambiguously corresponds to fatigue accumulation.
- **Context Normalization:** Observed kinematics vary by tactical situation (e.g. sprinting vs. walking, passing vs. crossing) and duration. Regressing on event subtype and standardized duration isolates true fatigue from tactical context.

---

## 2. Model Hierarchy & Architecture (DAG)

The directed acyclic graph below illustrates the parameter dependencies and data flow:

```mermaid
flowchart TD
    subgraph MatchLevel ["Match Level (Hyperpriors)"]
        mu_match["mu_match (Baseline Mean)"]
        sigma_match["sigma_match (Baseline Spread)"]
        nu_match["nu_match (Fatigue Rate Mean)"]
        tau_match["tau_match (Fatigue Rate Spread)"]
    end

    subgraph PlayerLevel ["Player Level (Partial Pooling)"]
        alpha_p["alpha_p (Player Baseline Intercept)"]
        beta_p["beta_p (Player Fatigue Slope)"]
    end

    subgraph EventLevel ["Event Level (Latent State & Covariates)"]
        t["match_progress (Normalized Distance)"]
        f_latent["f_latent = alpha_p + beta_p * t"]
        duration["Standardized Duration"]
        subtype["Event Subtype"]
        gamma_dur["gamma_dur (Duration Effect)"]
        gamma_sub["gamma_subtype (Subtype Effect)"]
        cov_eff["covariate_effect"]
    end

    subgraph FactorMeasurement ["Measurement Model (Feature Level)"]
        lam["lam (Feature Intercept)"]
        phi_anchor["phi_anchor = -1.0 (Fixed Anchor)"]
        phi_free["phi_free (Estimated Loadings)"]
        phi["phi (Factor Loadings)"]
        sigma["sigma (Residual Noise)"]
        mu["Expected Mean: mu = lam + phi * f_latent + cov_eff"]
        y_obs["y_obs (Standardized Kinematic Features)"]
    end

    mu_match --> alpha_p
    sigma_match --> alpha_p
    nu_match --> beta_p
    tau_match --> beta_p

    alpha_p --> f_latent
    beta_p --> f_latent
    t --> f_latent

    duration --> cov_eff
    gamma_dur --> cov_eff
    subtype --> cov_eff
    gamma_sub --> cov_eff

    f_latent --> mu
    cov_eff --> mu
    lam --> mu
    phi_anchor --> phi
    phi_free --> phi
    phi --> mu

    mu --> y_obs
    sigma --> y_obs
```

---

## 3. Coordinates, Dimensions & Index Mappings

The PyMC model defines explicit named coordinates:

| Coordinate | Dimension Size | Description |
|---|---|---|
| `event` | $N_{\text{events}}$ | Total number of discrete physical event instances modeled. |
| `feature` | $K_{\text{features}}$ (default: 12) | Number of kinematic features evaluated. |
| `match` | $M_{\text{matches}}$ | Number of distinct matches in the training set. |
| `player` | $P_{\text{players}}$ | Number of distinct players in the training set. |
| `subtype` | $S_{\text{subtypes}}$ | Number of discrete tactical event classifications (e.g. run, sprint). |

### Index Arrays for Broadcasting
- `player_idx`: Maps each event row $i \in [0, N-1]$ to its corresponding player index $p \in [0, P-1]$.
- `match_idx`: Maps each event row $i$ to its corresponding match index $m \in [0, M-1]$.
- `player_match_idx`: Maps each unique player $p$ to their specific match $m$, ensuring that player-level random effects are pooled to their own match's hyperpriors.
- `subtype_idx`: Maps each event row $i$ to its integer categorical subtype index $s \in [0, S-1]$.

---

## 4. Data Inputs & Preprocessing

Inputs are prepared via `_to_model_inputs()` from feature tables generated by [`feature_eng.py`](feature_eng.py):

### 1. Kinematic Features ($Y$)
The default feature set comprises 11 pose and movement metrics:
1. `stride_peak_separation_mean`: Mean peak step separation (m).
2. `stride_max`: Maximum raw foot separation (m).
3. `steps_total`: Total step count during the event.
4. `cadence_spm`: Step frequency / cadence (steps per minute).
5. `knee_left_mean`: Left knee flexion angle mean (degrees).
6. `knee_right_mean`: Right knee flexion angle mean (degrees).
7. `knee_flexion_range`: Range of knee flexion (degrees).
8. `hip_orient_mean_abs`: Mean absolute hip rotation/orientation angle (degrees).
9. `turning_mean_abs`: Mean absolute angular turning rate.
10. `midhip_speed_mean`: Mean running speed computed from the mid-hip joint (m/s) — **The Anchor Feature**.
11. `midhip_speed_max`: Maximum peak mid-hip running speed (m/s).

**Standardization ($z$-scoring):**
$$y_{i, k} = \frac{y^{\text{raw}}_{i, k} - \bar{y}_k}{s_k}$$
Each feature is centered to zero-mean and unit-variance. This stabilizes Hamiltonian Monte Carlo (HMC) sampling and allows standard Normal/HalfNormal priors across features.

### 2. Match Progress Covariate ($t$)
- Normalized physical workload progress derived from cumulative distance:
  $$t_i = \frac{\text{cum\_total\_distance\_m}_i}{10{,}000\text{ m}}$$
- If cumulative distance is absent, falls back to chronological progress $t_i = \frac{i}{N}$.

### 3. Event Duration Covariate ($d$)
- Standardized duration: $d_i = \frac{\text{duration\_s}_i - \bar{d}}{s_d}$.

---

## 5. Mathematical Formulation & Parameter Definitions

### 5.1 Match-Level Hyperpriors
Hierarchical distributions representing baseline fatigue and fatigue progression across matches:

$$\mu_{\text{match}}[m] \sim \text{Normal}(0.0, 1.0), \quad m = 1, \dots, M$$
$$\sigma_{\text{match}}[m] \sim \text{HalfNormal}(1.0), \quad m = 1, \dots, M$$
$$\nu_{\text{match}}[m] \sim \text{Normal}(0.0, 0.5), \quad m = 1, \dots, M$$
$$\tau_{\text{match}}[m] \sim \text{HalfNormal}(0.5), \quad m = 1, \dots, M$$

- $\mu_{\text{match}}$: Expected kickoff baseline fatigue in match $m$.
- $\sigma_{\text{match}}$: Inter-player heterogeneity in baseline fatigue within match $m$.
- $\nu_{\text{match}}$: Expected rate of fatigue accumulation across players in match $m$.
- $\tau_{\text{match}}$: Inter-player variation in fatigue accumulation rate within match $m$.

### 5.2 Player-Level Parameters (Partial Pooling)
Each player has an individual intercept and accumulation rate keyed by their match:

$$\alpha_p[p] \sim \text{Normal}\left(\mu_{\text{match}}[\text{player\_match\_idx}[p]],\, \sigma_{\text{match}}[\text{player\_match\_idx}[p]]\right)$$
$$\beta_p[p] \sim \text{Normal}\left(\nu_{\text{match}}[\text{player\_match\_idx}[p]],\, \tau_{\text{match}}[\text{player\_match\_idx}[p]]\right)$$

- $\alpha_p$: Latent baseline state of player $p$ at kickoff ($t = 0$).
- $\beta_p$: Rate of fatigue accumulation per $10\text{ km}$ of match workload. $\beta_p > 0$ indicates increasing fatigue over the course of the match.

### 5.3 Latent Fatigue State (`f_latent`)
The deterministic fatigue trajectory for event $i$ associated with player $p(i)$ at progress $t_i$:

$$f_{\text{latent}}[i] = \alpha_p[p(i)] + \beta_p[p(i)] \cdot t_i$$

Stored as a PyMC `Deterministic` variable tracked across all posterior draws.

### 5.4 Contextual Covariates (Duration & Subtype)
Kinematics vary due to event type and length rather than fatigue alone:

$$\gamma_{\text{dur}}[k] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K$$
$$\gamma_{\text{subtype}}[k, s] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K,\; s = 1, \dots, S$$

The combined contextual adjustment for feature $k$ on event $i$ is:
$$\text{covariate\_effect}_{k, i} = \gamma_{\text{dur}}[k] \cdot d_i + \gamma_{\text{subtype}}[k, \text{subtype\_idx}[i]]$$

### 5.5 Factor Loadings & Identifiability Constraints (`phi`)
The factor loading $\phi_k$ defines how strongly and in what direction feature $k$ changes with respect to latent fatigue:

- **Anchor Feature (`midhip_speed_mean`):**
  $$\phi_{\text{anchor}} \equiv -1.0 \quad (\text{constant})$$
  Anchoring fixes both the sign indeterminacy (preventing MCMC label switching) and the scale of $f_{\text{latent}}$. Since physical fatigue decreases running velocity, a $-1.0$ loading ensures positive latent values strictly mean *more fatigued*.
- **Free Factor Loadings:**
  $$\phi_{\text{free}}[j] \sim \text{Normal}(0.0, 1.0), \quad j = 1, \dots, K - 1$$
- Concatenated via PyTensor into vector $\phi \in \mathbb{R}^K$.

### 5.6 Measurement Intercepts (`lam`)
Feature baseline levels representing expected standardized feature values when fatigue and covariates are zero:

$$\lambda[k] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K$$

### 5.7 Observation Likelihood (`y_obs`)
The linear predictor for feature $k$ on event $i$ is:

$$\mu_{k, i} = \lambda_k + \phi_k \cdot f_{\text{latent}}[i] + \text{covariate\_effect}_{k, i}$$

The model supports two likelihood specifications:

#### 1. Independent Residual Noise (Default: `joint=False`)
Each feature has independent observational variance:
$$\sigma[k] \sim \text{HalfNormal}(1.0), \quad k = 1, \dots, K$$
$$y_{\text{obs}}[i, k] \sim \text{Normal}(\mu_{k, i},\, \sigma_k)$$

#### 2. Multivariate Likelihood with Covariance (Optional: `joint=True`)
Models correlated residuals across kinematic features using an LKJ prior over the Cholesky decomposition of the correlation matrix:
$$\mathbf{L}_{\Omega} \sim \text{LKJCholeskyCov}(K, \eta = 2.0, \text{sd\_dist} = \text{HalfNormal}(1.0))$$
$$\mathbf{y}_{\text{obs}}[i, :] \sim \text{MvNormal}(\boldsymbol{\mu}_i,\, \text{chol} = \mathbf{L}_{\Omega})$$

---

## 6. Summary Table of Model Parameters

| Parameter | PyMC Name | Mathematical Symbol | Shape / Dims | Prior Distribution | Role & Interpretation |
|---|---|---|---|---|---|
| Match Baseline Mean | `mu_match` | $\mu_m$ | `(match,)` | $\text{Normal}(0, 1)$ | Expected kickoff baseline fatigue in match $m$. |
| Match Baseline Std | `sigma_match` | $\sigma_m$ | `(match,)` | $\text{HalfNormal}(1)$ | Inter-player baseline spread in match $m$. |
| Match Fatigue Slope Mean | `nu_match` | $\nu_m$ | `(match,)` | $\text{Normal}(0, 0.5)$ | Expected fatigue accumulation rate in match $m$. |
| Match Fatigue Slope Std | `tau_match` | $\tau_m$ | `(match,)` | $\text{HalfNormal}(0.5)$ | Inter-player fatigue rate spread in match $m$. |
| Player Baseline Intercept | `alpha_p` | $\alpha_p$ | `(player,)` | $\text{Normal}(\mu_{m[p]}, \sigma_{m[p]})$ | Player-specific kickoff fatigue capacity. |
| Player Fatigue Slope | `beta_p` | $\beta_p$ | `(player,)` | $\text{Normal}(\nu_{m[p]}, \tau_{m[p]})$ | Player-specific fatigue rate per 10 km workload. |
| Latent Fatigue State | `f_latent` | $f_i$ | `(event,)` | Deterministic | Player fatigue level at normalized progress $t_i$. |
| Duration Effect | `gamma_dur` | $\gamma_{\text{dur}}$ | `(feature,)` | $\text{Normal}(0, 1)$ | Feature sensitivity to event duration. |
| Subtype Effect | `gamma_subtype` | $\gamma_{\text{sub}}$ | `(feature, subtype)` | $\text{Normal}(0, 1)$ | Feature adjustments for event tactical subtype. |
| Feature Intercept | `lam` | $\lambda_k$ | `(feature,)` | $\text{Normal}(0, 1)$ | Baseline feature value at zero fatigue/covariates. |
| Free Factor Loadings | `phi_free` | $\phi_{\text{free}}$ | `(feature - 1,)` | $\text{Normal}(0, 1)$ | Feature loading onto latent fatigue axis. |
| Factor Loading Vector | `phi` | $\phi_k$ | `(feature,)` | Deterministic (with $\phi_{\text{anchor}} \equiv -1.0$) | Complete factor loading vector. |
| Residual Noise Std | `sigma` | $\sigma_k$ | `(feature,)` | $\text{HalfNormal}(1)$ | Observational noise per feature (univariate). |
| Cholesky Covariance | `chol_corr` | $\mathbf{L}_{\Omega}$ | `(feature, feature)` | $\text{LKJCholeskyCov}(\eta=2.0)$ | Residual covariance structure (`joint=True`). |
| Observed Features | `y_obs` | $\mathbf{y}_i$ | `(event, feature)` | Observed Data | Standardized kinematic metrics. |

---

## 7. Inference Engine & Toolchain Fallbacks

Inference is executed via `run_inference()` using Hamiltonian Monte Carlo / No-U-Turn Sampler (NUTS):

1. **Toolchain Optimization (`nutpie` vs. PyMC Legacy NUTS):**
   - The engine checks if the native C compiler can compile PyTensor expressions (`_c_linker_usable()`).
   - If available and `nutpie` is present, it uses the high-performance Rust-based `nutpie` sampler.
   - On macOS Intel environments where Conda toolchains clash with Apple's system linker, it automatically sets `PYTENSOR_FLAGS="cxx=/usr/bin/clang++"` or gracefully drops back to pure-Python PyTensor evaluation (`pytensor.config.linker = "py"`).
2. **Dimension Reconstruction:**
   - Standard PyMC auto-conversion to ArviZ can misinterpret high-dimensional event tensors. The module manually reconstructs the xarray `InferenceData` with verified coordinates (`chain`, `draw`, `event`, `player`, `feature`, `match`).
3. **Artifact Persistence:**
   - Full traces are saved as NetCDF files to `model_data/fatigue_trace.nc` (or `fatigue_trace_joint.nc`).

---

## 8. Out-of-Sample Holdout Inference & Projection

To evaluate model generalizability and quantify the informational value of single kinematic observations, the pipeline uses a leave-one-out event validation strategy (`_compute_holdout_fatigue_factor()`):

1. **Held-out Event Isolation:** A single random event row is held out prior to model compilation.
2. **Baseline Prior Predictive ($f_{\text{baseline}}$):**
   A generic player's expected fatigue at the held-out event's timestamp $t$ is drawn using match-level hyperpriors:
   $$f_{\text{baseline}} = \alpha_{\text{base}} + \beta_{\text{base}} \cdot t, \quad \alpha_{\text{base}} \sim \text{Normal}(\bar{\mu}_m, \bar{\sigma}_m), \; \beta_{\text{base}} \sim \text{Normal}(\bar{\nu}_m, \bar{\tau}_m)$$
3. **Likelihood-Weighted Factor Projection:**
   The observed kinematics $y_{\text{obs}}$ are projected onto the posterior fatigue vector using the posterior loadings $\phi$ and intercepts $\lambda$:
   $$\Delta f_{\text{event}} = \frac{\sum_{k=1}^K \phi_k \cdot (z_k - \lambda_k)}{\sum_{k=1}^K \phi_k^2}$$
   $$f_{\text{event}} = f_{\text{baseline}} + \Delta f_{\text{event}}$$
   This represents the posterior least-squares update of fatigue given the observed kinematic evidence.

---

## 9. Visualisation & Interpretability

The script outputs `fatigue_shift_holdout.png` via `plot_fatigue_shift()`, containing three synchronized panels:

1. **Panel 1 — Fatigue Distribution Shift (KDE):**
   Compares the density of $f_{\text{baseline}}$ (neutral) against $f_{\text{event}}$ (colored by shift direction), displaying the median shift and percentage change.
2. **Panel 2 — Feature $z$-Scores & Factor Loadings $\phi$:**
   Bar plots of the observed $z$-score alongside posterior factor loading estimates $\phi_k \pm 1\sigma$.
3. **Panel 3 — Per-Feature Fatigue Contribution ($\phi \times z$):**
   Visualizes the signed product $\phi_{\text{mean}} \times z$, identifying exactly which kinematic variables argued for increased fatigue versus freshness, accompanied by parameter uncertainty error bars ($\phi_{\text{std}} \times |z|$).

For an exhaustive narrative walkthrough of the holdout visualization panels, see [`plot_explination.md`](plot_explination.md).
