# Biomechanical Feature Engineering (`feature_eng.py`)

This section documents the streaming feature extraction pipeline implemented in [`feature_eng.py`](../feature_eng.py) (with 10 fps tracking workload series from [`tracking_workload.py`](../tracking_workload.py)), which processes the SkillCorner 25 fps 3D body pose tracking data and 10 fps match tracking data into event-level kinematic feature tables.

---

## 1. Pipeline Architecture & Design Principles

The feature engineering pipeline transforms raw multi-gigabyte broadcast computer-vision data into clean, event-level biomechanical summaries while adhering to strict operational constraints:

1. **Target-Actor Isolation:** For each event in the `opendata` dynamic events feed (restricted to off-ball runs, `event_type_id == 1`), kinematics are extracted **only for the active target player** (`target_player_id = int(row["player_id"])`). This eliminates background noise from passive bystanders (e.g., walking defenders or stationary goalkeepers).
2. **Goalkeeper Exclusion & Position Normalization:** Goalkeepers (`EXCLUDED_POSITIONS = {"GK"}`) are excluded from feature extraction, and wide midfielders are merged into defensive midfield positions (`POSITION_MERGE_MAP = {"LM": "LDM", "RM": "RDM"}`).
3. **Frame-Rate Alignment & Streaming Byte-Offset Seeking:** Dynamic events live on the 10 fps tracking timeline, whereas pose `.jsonl` files are 25 fps (`POSE_PER_TRACKING = 2.5`), so event windows are converted via `round(frame * 2.5)`. To avoid loading entire ~3.1 GB `.jsonl` files into memory, precomputed line byte offsets (`get_line_offsets`, cached in `.cache/data/`) allow $O(1)$ random-access seeking directly to the event's start frame.
4. **Error Filtering (`p90_mae_cm`):** To avoid corrupted derivatives or noise on joint extremities, any joint observation where the estimated 90th percentile mean absolute error exceeds $20.0\text{ cm}$ (`MAX_ERROR_CM = 20.0`) is filtered to `NaN`.
5. **Centroid-Relative Coordinate Handling:** Joint vertical coordinates ($z$) represent pose geometry relative to player root/centroid, never absolute elevation above the pitch plane. Stride metrics and speeds are computed exclusively in the horizontal $(x, y)$ pitch plane.
6. **Quality Gating & Persistence:** Events with insufficient joint coverage (`coverage <= 0.0` or `NaN`) are dropped. Per-match feature tables are written to `.cache/features/<match_id>_fatigue_features.parquet`.

---

## 2. Compiled Kinematic Features & Fatigue Rationale

The pipeline extracts **11 pose kinematic features** (25 fps body pose) and **8 tracking-derived kinematic features** (10 fps tracking via [`tracking_workload.py`](../tracking_workload.py)) per event, for **19 response features** in the default `full` training mode. Below is the physiological, biomechanical, and modeling rationale for each feature:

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

### Tracking-Derived Kinematics (10 fps Tracking)
Derived from dense per-frame series in [`tracking_workload.py`](../tracking_workload.py) (5-frame centered NaN-aware moving-average smoothing, never bridging run boundaries or period transitions) and aggregated over `[frame_start, frame_end]`:

* **`speed_mean_mps` & `speed_max_mps` (Smoothed Tracking Speed Mean / Max, m/s):**
  * *Computation:* Mean and maximum of the smoothed 10 fps planar speed series over the event window. Serves as the provisional anchor ($\phi \equiv -1.0$) in `tracking` mode, and is negative-constrained ($\phi < 0$) in `full` mode.
* **`accel_mean_mps2` & `accel_max_mps2` (Absolute Tangential Acceleration Mean / Max, m/s²):**
  * *Computation:* Mean and maximum of $|\Delta v / \Delta t|$ from smoothed speed (outliers $|a| > 9.0\text{ m/s}^2$ masked to `NaN`). Captures explosive propulsion and braking intensity.
* **`turn_radius_mean_m` & `turn_radius_min_m` (Planar Turning Radius Mean / Min, m):**
  * *Computation:* Mean and minimum of $R = v / |\omega|$ from smoothed $(x, y)$ trajectories, gated to running speeds $v \ge 4.17\text{ m/s}$ ($15\text{ km/h}$) and $R \le 100\text{ m}$ (straight running excluded as `NaN`).
* **`turn_speed_mean_deg_s` & `turn_speed_max_deg_s` (Absolute Course-Turn Speed Mean / Max, deg/s):**
  * *Computation:* Mean and maximum of $|\omega|$ (unwrapped heading rate) at all speeds above $0.3\text{ m/s}$ (outliers $> 900\text{ deg/s}$ masked to `NaN`). Captures agility and directional changes even during low-speed turns.

*(Note: `feature_eng.py` also persists legacy window summaries `peak_accel_mps2`, `peak_decel_mps2`, `peak_speed_mps`, `min_turn_radius_xy_m`, `max_turn_radius_xy_m`, `course_turn_speed_mean_deg_s`, and `course_turn_speed_max_deg_s` in the Parquet table; `train_model.py` uses the 8 mean+max/min columns above.)*

---

## 3. Workload, Contextual & Quality Metadata

In addition to kinematic features, `feature_eng.py` extracts contextual covariates necessary for the Bayesian model:

| Metadata Field | Source / Computation | Role in Fatigue Model |
|---|---|---|
| `cum_total_distance_m` | Cumulative distance covered from 10 fps tracking up to event start frame | **Primary Workload Covariate:** Normalized ($t_i = \text{distance} / 10{,}000\text{ m}$) to drive the latent fatigue trajectory $f(t) = \alpha_p + \beta_p \cdot t$. |
| `cum_min_jog`, `cum_min_run`, `cum_min_hsr`, `cum_min_sprint` | Cumulative minutes in SkillCorner speed zones ($\le 14$, $15\text{--}19$, $20\text{--}24$, $\ge 25\text{ km/h}$) at event start frame | Persisted in Parquet for reference/analysis; **not** modelled as responses in `train_model.py` (see [`PROGRESS_VS_ACCUMULATION_METRICS.md`](../plan_docs/PROGRESS_VS_ACCUMULATION_METRICS.md)). |
| `player_position` | Player tactical position (`GK` excluded; `LM`/`RM` merged into `LDM`/`RDM`) | **Hierarchical Grouping:** Drives position-level prior offsets (`delta_alpha_pos`, `delta_beta_pos`) when `--position_effect` is `fixed` or `random` (default). |
| `team_id` | Team identifier from match metadata | Metadata for player/team grouping and diagnostics. |
| `duration_s` | Elapsed time of the event window in seconds | **Contextual Covariate:** Standardized and regressed via $\gamma_{\text{dur}}$ to prevent event duration from confounding stride counts and speeds. |
| `event_subtype` | Tactical classification from dynamic events feed (e.g. cross, run, sprint) | **Contextual Covariate:** Regressed via categorical effects $\gamma_{\text{subtype}}$ to isolate tactical movement demands from physical fatigue. |
| `minute_start` & `period` | Match timestamp and half (1 or 2) | Provides chronological alignment and match timeline verification. |
| `coverage` | Fraction of event frames with non-NaN joint detections | **Quality Filter:** Excludes occluded or unreliable tracking frames from model training. |

---

## Summary of Compiled Features

| Feature Name | Source / Mode | Category | Units | Primary Physiological / Biomechanical Mechanism |
|---|---|---|---|---|
| `midhip_speed_mean` | Pose (`pose`, `full`) | Locomotion | $\text{m/s}$ | Neuromuscular power output; **Anchor feature** in `pose`/`full` ($\phi \equiv -1.0$). |
| `midhip_speed_max` | Pose (`pose`, `full`) | Locomotion | $\text{m/s}$ | Peak anaerobic capacity & fast-twitch recruitment. |
| `stride_peak_separation_mean` | Pose (`pose`, `full`) | Gait Geometry | $\text{m}$ | Peak step extension: propulsive force & hip extension drive. |
| `stride_max` | Pose (`pose`, `full`) | Gait Geometry | $\text{m}$ | Raw maximum extension capability (terminal swing). |
| `steps_total` | Pose (`pose`, `full`) | Turnover | count | Step volume; detects gait compensation patterns. |
| `cadence_spm` | Pose (`pose`, `full`) | Turnover | steps/min | Step turnover frequency; detects shuffling compensation. |
| `knee_left_mean` | Pose (`pose`, `full`) | Joint Angles | degrees | Left leg quad/hamstring fatigue & swing phase drive. |
| `knee_right_mean` | Pose (`pose`, `full`) | Joint Angles | degrees | Right leg mechanics & bilateral fatigue asymmetry. |
| `knee_flexion_range` | Pose (`pose`, `full`) | Joint Flexibility | degrees | Active joint dynamic excursion vs. stiffness. |
| `hip_orient_mean_abs` | Pose (`pose`, `full`) | Core Stability | degrees | Pelvic stabilization & trunk control integrity. |
| `turning_mean_abs` | Pose (`pose`, `full`) | Agility | $\text{deg/s}$ | Lateral eccentric braking power & rotational agility. |
| `speed_mean_mps` | Tracking (`tracking`, `full`) | Locomotion | $\text{m/s}$ | Smoothed tracking speed; **Anchor** in `tracking` ($\phi \equiv -1.0$). |
| `speed_max_mps` | Tracking (`tracking`, `full`) | Locomotion | $\text{m/s}$ | Peak smoothed tracking speed over the event window. |
| `accel_mean_mps2` | Tracking (`tracking`, `full`) | Propulsion / Braking | $\text{m/s}^2$ | Mean absolute tangential acceleration magnitude. |
| `accel_max_mps2` | Tracking (`tracking`, `full`) | Propulsion / Braking | $\text{m/s}^2$ | Peak absolute tangential acceleration / deceleration magnitude. |
| `turn_radius_mean_m` | Tracking (`tracking`, `full`) | Agility | $\text{m}$ | Mean planar turning radius ($v \ge 4.17\text{ m/s}$, $R \le 100\text{ m}$). |
| `turn_radius_min_m` | Tracking (`tracking`, `full`) | Agility | $\text{m}$ | Tightest planar turning radius ($v \ge 4.17\text{ m/s}$). |
| `turn_speed_mean_deg_s` | Tracking (`tracking`, `full`) | Agility | $\text{deg/s}$ | Mean absolute course-turn angular velocity ($v \ge 0.3\text{ m/s}$). |
| `turn_speed_max_deg_s` | Tracking (`tracking`, `full`) | Agility | $\text{deg/s}$ | Peak absolute course-turn angular velocity ($v \ge 0.3\text{ m/s}$). |
| `cum_total_distance_m` | Tracking (Workload) | Workload | $\text{m}$ | External physical workload driving fatigue trajectory $t$. |
| `duration_s` | Event Metadata | Context | $\text{s}$ | Event duration covariate ($\gamma_{\text{dur}}$). |
| `event_subtype` | Event Metadata | Context | string | Tactical movement subtype covariate ($\gamma_{\text{subtype}}$). |
| `player_position` | Match Metadata | Context | string | Player position grouping for position-level prior offsets. |

---

# Hierarchical Bayesian Fatigue Model

This document provides a comprehensive technical reference for the Hierarchical Bayesian Fatigue Model implemented in [`fatigue_model.py`](../fatigue_model.py) (model definition, `build_fatigue_model`) and trained via [`train_model.py`](../train_model.py).

Key configurable modeling dimensions exposed via `train_model.py` CLI flags:
- **Response Feature Set (`--train_mode`):** `full` (default, 19 tracking + pose features), `pose` (11 pose features), or `tracking` (8 tracking features).
- **Match-Level Pooling (`--match_pooling`):** `complete` (default in `train_model.py`), `partial`, or `none` (default in `build_fatigue_model`); see [`MATCH_POOLING_COMPARISON.md`](../plan_docs/MATCH_POOLING_COMPARISON.md).
- **Position-Level Effects (`--position_effect`):** `random` (default in `train_model.py`, non-centred hierarchical Normal), `fixed` (`ZeroSumNormal`), or `none` (default in `build_fatigue_model`).
- **Player Parameterization (`--player_noncentered`):** centered (default) or non-centred (`mu + sigma * z`) for `alpha_p` and `beta_p`.

The model tracks latent physical fatigue accumulation across professional football matches by synthesizing multi-dimensional 3D kinematic body-pose features and tracking workload metrics, while accounting for event context and hierarchical clustering across matches, positions, and players.

---

## Table of Contents

1. [Executive Overview & Modeling Strategy](#1-executive-overview--modeling-strategy)
2. [Model Hierarchy & Architecture (DAG)](#2-model-hierarchy--architecture-dag)
3. [Coordinates, Dimensions & Index Mappings](#3-coordinates-dimensions--index-mappings)
4. [Data Inputs & Preprocessing](#4-data-inputs--preprocessing)
5. [Mathematical Formulation & Parameter Definitions](#5-mathematical-formulation--parameter-definitions)
   - [5.1 Match-Level Hyperpriors (`match_pooling`)](#51-match-level-hyperpriors-match_pooling)
   - [5.2 Position-Level Effects (`position_effect`)](#52-position-level-effects-position_effect)
   - [5.3 Player-Level Parameters (`player_noncentered`)](#53-player-level-parameters-player_noncentered)
   - [5.4 Latent Fatigue State (`f_latent`)](#54-latent-fatigue-state-f_latent)
   - [5.5 Contextual Covariates (Duration & Subtype)](#55-contextual-covariates-duration--subtype)
   - [5.6 Factor Loadings & Identifiability Constraints (`phi`)](#56-factor-loadings--identifiability-constraints-phi)
   - [5.7 Measurement Intercepts (`lam`)](#57-measurement-intercepts-lam)
   - [5.8 Observation Likelihood (`y_obs`)](#58-observation-likelihood-y_obs)
6. [Summary Table of Model Parameters](#6-summary-table-of-model-parameters)
7. [Inference Engine & Toolchain Fallbacks](#7-inference-engine--toolchain-fallbacks)
8. [Out-of-Sample Holdout Inference & Projection](#8-out-of-sample-holdout-inference--projection)
9. [Visualisation & Interpretability](#9-visualisation--interpretability)

---

## 1. Executive Overview & Modeling Strategy

Physical fatigue in sports is a **latent construct**: it cannot be directly measured with a single sensor, but it manifests across several observable physical, kinematic, and physiological channels. 

The model addresses this challenge using a **hierarchical latent-factor model** with partial pooling:
- **Hierarchical Partial Pooling (`Event → Player → Match / Position`):** Players have individual baseline capacities ($\alpha_p$) and rates of fatigue accumulation ($\beta_p$), which are partially pooled toward their match population ($\mu_m, \nu_m$) plus an optional position-level offset ($\delta_{\alpha,\text{pos}}, \delta_{\beta,\text{pos}}$). Match-level hyperpriors support `complete` (default in `train_model.py`), `partial`, or `none` pooling.
- **Factor Loading Decomposition:** Multiple kinematic indicators (stride length, cadence, knee flexion, speeds, accelerations, turning mechanics) load onto a single unobserved 1D fatigue state ($f_{\text{latent}}$).
- **Identification Anchor & Sign-Flip Guard:** Factor models suffer from sign reflection (flipping signs of both loadings and latent factors produces an identical likelihood) and scale indeterminacy. The model fixes this by anchoring the loading of running speed (`midhip_speed_mean` for `pose`/`full`, `speed_mean_mps` for `tracking`) strictly to **$-1.0$**. When `anchor_value < 0`, any other speed features in the response set (`speed_mean_mps`, `speed_max_mps`, `midhip_speed_mean`, `midhip_speed_max`) are also constrained to be strictly negative ($\phi < 0$) so non-anchor speed features cannot flip positive to outvote the anchor. Because running speed diminishes as fatigue increases, a positive $\beta_p$ unambiguously corresponds to fatigue accumulation.
- **Context Normalization:** Observed kinematics vary by tactical situation (e.g. sprinting vs. walking, passing vs. crossing) and duration. Regressing on event subtype and standardized duration isolates true fatigue from tactical context.

---

## 2. Model Hierarchy & Architecture (DAG)

The directed acyclic graph below illustrates the parameter dependencies and data flow:

```mermaid
flowchart TD
    subgraph MatchLevel ["Match Level (Hyperpriors: none / partial / complete)"]
        mu_match["mu_match (Baseline Mean)"]
        sigma_match["sigma_match (Baseline Spread)"]
        nu_match["nu_match (Fatigue Rate Mean)"]
        tau_match["tau_match (Fatigue Rate Spread)"]
    end

    subgraph PositionLevel ["Position Level (Optional: fixed / random)"]
        delta_alpha_pos["delta_alpha_pos (Position Baseline Offset)"]
        delta_beta_pos["delta_beta_pos (Position Slope Offset)"]
    end

    subgraph PlayerLevel ["Player Level (Centered or Non-Centered)"]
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
        phi_neg["phi_neg = -phi_neg_mag (Other Speeds)"]
        phi_free["phi_free (Estimated Loadings)"]
        phi["phi (Factor Loadings)"]
        sigma["sigma (Residual Noise) / chol_corr"]
        mu["Expected Mean: mu = lam + phi * f_latent + cov_eff"]
        y_obs["y_obs (Standardized Kinematic Features)"]
    end

    mu_match --> alpha_p
    sigma_match --> alpha_p
    delta_alpha_pos --> alpha_p
    nu_match --> beta_p
    tau_match --> beta_p
    delta_beta_pos --> beta_p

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
    phi_neg --> phi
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
| `feature` | $K_{\text{features}}$ | Number of kinematic features evaluated (`full`: 19, `pose`: 11, `tracking`: 8). |
| `match` | $M_{\text{matches}}$ | Number of distinct matches in the training set. |
| `player` | $P_{\text{players}}$ | Number of distinct players in the training set. |
| `subtype` | $S_{\text{subtypes}}$ | Number of discrete tactical event classifications (e.g. run, sprint). |
| `position` | $Q_{\text{positions}}$ | Distinct player positions (`position_uniques`); added when `position_effect != "none"`. |

### Index Arrays for Broadcasting
- `player_idx`: Maps each event row $i \in [0, N-1]$ to its corresponding player index $p \in [0, P-1]$.
- `match_idx`: Maps each event row $i$ to its corresponding match index $m \in [0, M-1]$.
- `player_match_idx`: Maps each unique player $p$ to their specific match $m$, ensuring that player-level random effects are pooled to their own match's hyperpriors.
- `player_pos_idx`: Maps each unique player $p$ to their position index $q \in [0, Q-1]$ (present when `player_position` is in the feature table).
- `subtype_idx`: Maps each event row $i$ to its integer categorical subtype index $s \in [0, S-1]$.

---

## 4. Data Inputs & Preprocessing

Inputs are prepared via `_to_model_inputs()` in [`train_model.py`](../train_model.py) from feature tables generated by [`feature_eng.py`](../feature_eng.py):

### 1. Kinematic Features ($Y$)
Feature sets are selected via `--train_mode` (`TRAIN_MODES` in `train_model.py`):
- **`full` (default, 19 features):** `TRACKING_FEATURE_COLS` (8) + `POSE_FEATURE_COLS` (11), anchored on `midhip_speed_mean = -1.0`.
- **`pose` (11 features):** `stride_peak_separation_mean`, `stride_max`, `steps_total`, `cadence_spm`, `knee_left_mean`, `knee_right_mean`, `knee_flexion_range`, `hip_orient_mean_abs`, `turning_mean_abs`, `midhip_speed_mean` (**anchor** `= -1.0`), `midhip_speed_max`.
- **`tracking` (8 features):** `speed_mean_mps` (**provisional anchor** `= -1.0`), `speed_max_mps`, `accel_mean_mps2`, `accel_max_mps2`, `turn_radius_mean_m`, `turn_radius_min_m`, `turn_speed_mean_deg_s`, `turn_speed_max_deg_s`.

Rows with any missing or `NaN` values across the selected `feature_cols` and required covariates (`event_subtype`, `match_id`, `player_id`, `duration_s`, plus `cum_total_distance_m` / `player_position` when present) are dropped via `_valid_rows_mask()`.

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

### 5.1 Match-Level Hyperpriors (`match_pooling`)
Every pooling mode produces `mu_match`, `sigma_match`, `nu_match`, and `tau_match` on coordinate `match` ($m = 1, \dots, M$):

#### 1. Complete Pooling (`match_pooling="complete"`, default in `train_model.py`)
One shared set of hyperparameters across all matches, broadcast to `(match,)` so downstream code works uniformly:
$$\mu_{\text{match}}[m] \equiv 0, \quad \nu_0 \sim \text{Normal}(0.0, 0.5), \quad \sigma_0 \sim \text{HalfNormal}(1.0), \quad \tau_0 \sim \text{HalfNormal}(0.5)$$
$$\nu_{\text{match}}[m] = \nu_0, \quad \sigma_{\text{match}}[m] = \sigma_0, \quad \tau_{\text{match}}[m] = \tau_0$$
($\mu_{\text{match}}$ is fixed at $0$ because a global intercept is not identifiable separately from per-feature intercepts $\lambda_k$.)

#### 2. Partial Pooling (`match_pooling="partial"`)
Non-centred pooling across matches:
- Match intercepts (when $M \ge 2$; otherwise fixed to $0$): $s_\mu \sim \text{HalfNormal}(0.5)$, $\mathbf{z}_\mu \sim \text{ZeroSumNormal}(1.0)$, $\mu_{\text{match}}[m] = s_\mu \cdot z_\mu[m]$.
- Match slopes: $\nu_0 \sim \text{Normal}(0.0, 0.5)$, $s_\nu \sim \text{HalfNormal}(0.25)$, $z_\nu[m] \sim \text{Normal}(0.0, 1.0)$, $\nu_{\text{match}}[m] = \nu_0 + s_\nu \cdot z_\nu[m]$.
- Match spreads (log-normal pooling with shared $s_{\text{log\_scale}}$): $\log\sigma_0 \sim \text{Normal}(\ln 0.67, 0.5)$, $\log\tau_0 \sim \text{Normal}(\ln 0.34, 0.5)$, $s_{\text{log\_scale}} \sim \text{HalfNormal}(0.25)$, $z_{\text{sig}}[m], z_\tau[m] \sim \text{Normal}(0.0, 1.0)$, $\sigma_{\text{match}}[m] = \exp(\log\sigma_0 + s_{\text{log\_scale}} \cdot z_{\text{sig}}[m])$, $\tau_{\text{match}}[m] = \exp(\log\tau_0 + s_{\text{log\_scale}} \cdot z_\tau[m])$.

#### 3. No Pooling (`match_pooling="none"`, default in `build_fatigue_model()`)
Independent hyperpriors per match:
$$\mu_{\text{match}}[m] \sim \text{Normal}(0.0, 1.0), \quad \sigma_{\text{match}}[m] \sim \text{HalfNormal}(1.0)$$
$$\nu_{\text{match}}[m] \sim \text{Normal}(0.0, 0.5), \quad \tau_{\text{match}}[m] \sim \text{HalfNormal}(0.5)$$

### 5.2 Position-Level Effects (`position_effect`)
Optional per-position offsets added to the player-level prior means ($\mu_{\alpha, p}, \mu_{\beta, p}$):
- **`"random"` (default in `train_model.py`):** Non-centred hierarchical Normal offsets across positions:
  $$\sigma_{\text{pos},\alpha} \sim \text{HalfNormal}(0.5), \quad \sigma_{\text{pos},\beta} \sim \text{HalfNormal}(0.25)$$
  $$z_{\text{pos},\alpha}[q],\, z_{\text{pos},\beta}[q] \sim \text{Normal}(0.0, 1.0)$$
  $$\delta_{\alpha,\text{pos}}[q] = \sigma_{\text{pos},\alpha} \cdot z_{\text{pos},\alpha}[q], \quad \delta_{\beta,\text{pos}}[q] = \sigma_{\text{pos},\beta} \cdot z_{\text{pos},\beta}[q]$$
- **`"fixed"`:** Sum-to-zero constrained offsets (when $Q \ge 2$; otherwise $0$) to break collinearity with $\mu_{\text{match}} / \nu_{\text{match}}$:
  $$\delta_{\alpha,\text{pos}} \sim \text{ZeroSumNormal}(0.5), \quad \delta_{\beta,\text{pos}} \sim \text{ZeroSumNormal}(0.25)$$
- **`"none"` (default in `build_fatigue_model()`):** No position offset ($\mu_{\alpha, p} = \mu_{\text{match}}[\text{player\_match\_idx}[p]]$, $\mu_{\beta, p} = \nu_{\text{match}}[\text{player\_match\_idx}[p]]$).

When enabled (`"fixed"` or `"random"`):
$$\mu_{\alpha, p} = \mu_{\text{match}}[\text{player\_match\_idx}[p]] + \delta_{\alpha,\text{pos}}[\text{player\_pos\_idx}[p]]$$
$$\mu_{\beta, p} = \nu_{\text{match}}[\text{player\_match\_idx}[p]] + \delta_{\beta,\text{pos}}[\text{player\_pos\_idx}[p]]$$

### 5.3 Player-Level Parameters (`player_noncentered`)
Each player has an individual intercept and accumulation rate keyed by their match (and position if enabled):
- **Centered (default, `player_noncentered=False`):**
  $$\alpha_p[p] \sim \text{Normal}\left(\mu_{\alpha, p},\, \sigma_{\text{match}}[\text{player\_match\_idx}[p]]\right)$$
  $$\beta_p[p] \sim \text{Normal}\left(\mu_{\beta, p},\, \tau_{\text{match}}[\text{player\_match\_idx}[p]]\right)$$
- **Non-Centered (`player_noncentered=True`):** Reparameterises `alpha_p` and `beta_p` as `Deterministic`s to avoid funnel geometry:
  $$z_\alpha[p],\, z_\beta[p] \sim \text{Normal}(0.0, 1.0)$$
  $$\alpha_p[p] = \mu_{\alpha, p} + \sigma_{\text{match}}[\text{player\_match\_idx}[p]] \cdot z_\alpha[p], \quad \beta_p[p] = \mu_{\beta, p} + \tau_{\text{match}}[\text{player\_match\_idx}[p]] \cdot z_\beta[p]$$

- $\alpha_p$: Latent baseline state of player $p$ at kickoff ($t = 0$).
- $\beta_p$: Rate of fatigue accumulation per $10\text{ km}$ of match workload. $\beta_p > 0$ indicates increasing fatigue over the course of the match.

### 5.4 Latent Fatigue State (`f_latent`)
The deterministic fatigue trajectory for event $i$ associated with player $p(i)$ at progress $t_i$:

$$f_{\text{latent}}[i] = \alpha_p[p(i)] + \beta_p[p(i)] \cdot t_i$$

Stored as a PyMC `Deterministic` variable tracked across all posterior draws.

### 5.5 Contextual Covariates (Duration & Subtype)
Kinematics vary due to event type and length rather than fatigue alone:

$$\gamma_{\text{dur}}[k] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K$$
$$\gamma_{\text{subtype}}[k, s] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K,\; s = 1, \dots, S$$

The combined contextual adjustment for feature $k$ on event $i$ is:
$$\text{covariate\_effect}_{k, i} = \gamma_{\text{dur}}[k] \cdot d_i + \gamma_{\text{subtype}}[k, \text{subtype\_idx}[i]]$$

### 5.6 Factor Loadings & Identifiability Constraints (`phi`)
The factor loading $\phi_k$ defines how strongly and in what direction feature $k$ changes with respect to latent fatigue:

- **Anchor Feature (`midhip_speed_mean` in `pose`/`full`; `speed_mean_mps` in `tracking`):**
  $$\phi_{\text{anchor}} \equiv -1.0 \quad (\text{constant})$$
  Anchoring fixes both sign indeterminacy (preventing MCMC label switching) and the scale of $f_{\text{latent}}$. Passing `anchor_feature=""` runs unanchored diagnostics where $\phi_k \sim \text{Normal}(0.0, 1.0)$.
- **Negative-Constrained Speed Loadings (`phi_neg_mag`):**
  When `anchor_value < 0`, any remaining speed features in `feature_cols` (`speed_mean_mps`, `speed_max_mps`, `midhip_speed_mean`, `midhip_speed_max`) are constrained strictly negative to prevent sign-flipped local modes:
  $$\phi_{\text{neg\_mag}}[r] \sim \text{HalfNormal}(1.0), \quad \phi_{\text{neg}}[r] = -\phi_{\text{neg\_mag}}[r]$$
- **Free Factor Loadings:**
  $$\phi_{\text{free}}[j] \sim \text{Normal}(0.0, 1.0)$$
- Spliced via PyTensor (`pt.set_subtensor`) into `Deterministic` vector $\phi \in \mathbb{R}^K$.

### 5.7 Measurement Intercepts (`lam`)
Feature baseline levels representing expected standardized feature values when fatigue and covariates are zero:

$$\lambda[k] \sim \text{Normal}(0.0, 1.0), \quad k = 1, \dots, K$$

### 5.8 Observation Likelihood (`y_obs`)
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

| Parameter | PyMC Name | Mathematical Symbol | Shape / Dims | Prior / Definition | Role & Interpretation |
|---|---|---|---|---|---|
| Match Baseline Mean | `mu_match` | $\mu_m$ | `(match,)` | `0` (`complete`), `s_mu*z_mu` (`partial`), `Normal(0, 1)` (`none`) | Expected kickoff baseline fatigue in match $m$. |
| Match Baseline Std | `sigma_match` | $\sigma_m$ | `(match,)` | `HalfNormal(1)` (`complete`/`none`) or log-normal (`partial`) | Inter-player baseline spread in match $m$. |
| Match Fatigue Slope Mean | `nu_match` | $\nu_m$ | `(match,)` | `Normal(0, 0.5)` (`complete`/`none`) or `nu_0 + s_nu*z_nu` (`partial`) | Expected fatigue accumulation rate in match $m$. |
| Match Fatigue Slope Std | `tau_match` | $\tau_m$ | `(match,)` | `HalfNormal(0.5)` (`complete`/`none`) or log-normal (`partial`) | Inter-player fatigue rate spread in match $m$. |
| Position Baseline Offset | `delta_alpha_pos` | $\delta_{\alpha, q}$ | `(position,)` | `ZeroSumNormal(0.5)` (`fixed`) or `sigma_pos_alpha * z_pos_alpha` (`random`) | Per-position kickoff fatigue offset. |
| Position Slope Offset | `delta_beta_pos` | $\delta_{\beta, q}$ | `(position,)` | `ZeroSumNormal(0.25)` (`fixed`) or `sigma_pos_beta * z_pos_beta` (`random`) | Per-position fatigue rate offset. |
| Player Baseline Intercept | `alpha_p` | $\alpha_p$ | `(player,)` | `Normal(mu_alpha_p, sigma_m[p])` (or `Deterministic` if non-centered) | Player-specific kickoff fatigue capacity. |
| Player Fatigue Slope | `beta_p` | $\beta_p$ | `(player,)` | `Normal(mu_beta_p, tau_m[p])` (or `Deterministic` if non-centered) | Player-specific fatigue rate per 10 km workload. |
| Latent Fatigue State | `f_latent` | $f_i$ | `(event,)` | Deterministic | Player fatigue level at normalized progress $t_i$. |
| Duration Effect | `gamma_dur` | $\gamma_{\text{dur}}$ | `(feature,)` | $\text{Normal}(0, 1)$ | Feature sensitivity to event duration. |
| Subtype Effect | `gamma_subtype` | $\gamma_{\text{sub}}$ | `(feature, subtype)` | $\text{Normal}(0, 1)$ | Feature adjustments for event tactical subtype. |
| Feature Intercept | `lam` | $\lambda_k$ | `(feature,)` | $\text{Normal}(0, 1)$ | Baseline feature value at zero fatigue/covariates. |
| Negative Speed Magnitudes | `phi_neg_mag` | $|\phi_{\text{neg}}|$ | `(n_neg_speed,)` | $\text{HalfNormal}(1)$ | Magnitude of non-anchor speed loadings (negated in `phi`). |
| Free Factor Loadings | `phi_free` | $\phi_{\text{free}}$ | `(n_free,)` | $\text{Normal}(0, 1)$ | Non-anchor, non-speed feature loadings. |
| Factor Loading Vector | `phi` | $\phi_k$ | `(feature,)` | Deterministic (with $\phi_{\text{anchor}} \equiv -1.0$) | Complete factor loading vector. |
| Residual Noise Std | `sigma` | $\sigma_k$ | `(feature,)` | $\text{HalfNormal}(1)$ | Observational noise per feature (`joint=False`). |
| Cholesky Covariance | `chol_corr` | $\mathbf{L}_{\Omega}$ | `(feature, feature)` | $\text{LKJCholeskyCov}(\eta=2.0)$ | Residual covariance structure (`joint=True`). |
| Observed Features | `y_obs` | $\mathbf{y}_i$ | `(event, feature)` | Observed Data | Standardized kinematic metrics. |

---

## 7. Inference Engine & Toolchain Fallbacks

Inference is executed via `run_inference()` in [`train_model.py`](../train_model.py) using Hamiltonian Monte Carlo / No-U-Turn Sampler (NUTS):

1. **Toolchain Optimization (`nutpie` vs. PyMC Legacy NUTS):**
   - [`utils.py`](../utils.py) (`configure_pytensor_compiler()`) runs before `pymc`/`pytensor` are imported; on Intel macOS (`darwin` + `x86_64`), it sets `PYTENSOR_FLAGS="cxx=/usr/bin/clang++"` so Conda toolchains do not clash with Apple's system linker.
   - `run_inference()` checks `_c_linker_usable()` and `nutpie` availability. If both succeed, PyMC uses `nutpie`; otherwise it hides `nutpie` and falls back to `pytensor.config.linker = "py"` with PyMC's legacy NUTS sampler.
2. **Event-Level Log-Likelihood & Return Value:**
   - `pm.sample(..., compute_convergence_checks=False)` returns an ArviZ `InferenceData` / `DataTree` object.
   - When `return_idata=True` (used by `run_fatigue_model()`), `pm.compute_log_likelihood(idata, var_names=["y_obs"])` is summed across `feature` into `log_likelihood["y_event"]` for PSIS-LOO model comparison, and `idata.attrs["sample_time_s"]` records sampling wall time.
3. **Artifact Persistence:**
   - Full `InferenceData` objects are saved as NetCDF files to `model_data/fatigue_idata{file_suffix}.nc`, where `model_file_suffix()` constructs `_{train_mode}[_joint][_{match_pooling}][_{position_effect}][_{player_noncentered}]` (omitting defaults `match_pooling="complete"`, `position_effect="random"`, `player_noncentered=False`; e.g., `model_data/fatigue_idata_full.nc`).

---

## 8. Out-of-Sample Holdout Inference & Projection

To evaluate model generalizability and quantify the informational value of single kinematic observations, the pipeline uses a leave-one-out event validation strategy (`_select_holdout_row()` in `train_model.py` and `_compute_holdout_fatigue_factor()` in [`visualize.py`](../visualize.py)):

1. **Held-out Event Isolation:** A single event row is held out prior to model compilation (uniformly at random, or filtered via `--holdout_seed`, `--holdout_player_id`, `--holdout_minute_start`, and `--holdout_minute_end`).
2. **Baseline Prior Predictive ($f_{\text{baseline}}$):**
   A generic player's expected fatigue at the held-out event's normalized distance $t$ is drawn from hyperprior parameters (seeded from an empirical trace in `model_data/fatigue_idata*.nc` when available, otherwise `mu=0, sigma=1, nu=0, tau=0.5`, plus posterior mean position offsets `delta_alpha_pos` / `delta_beta_pos` when `player_position` is present):
   $$f_{\text{baseline}} = \alpha_{\text{base}} + \beta_{\text{base}} \cdot t, \quad \alpha_{\text{base}} \sim \text{Normal}(\bar{\mu}_m + \bar{\delta}_\alpha, \bar{\sigma}_m), \; \beta_{\text{base}} \sim \text{Normal}(\bar{\nu}_m + \bar{\delta}_\beta, \bar{\tau}_m)$$
3. **Likelihood-Weighted Factor Projection:**
   The standardized held-out kinematics $y_{\text{obs}}$ are projected onto the posterior fatigue vector using the posterior loadings $\phi$ and intercepts $\lambda$:
   $$\Delta f_{\text{event}} = \frac{\sum_{k=1}^K \phi_k \cdot (y_{\text{obs}, k} - \lambda_k)}{\sum_{k=1}^K \phi_k^2}$$
   $$f_{\text{event}} = f_{\text{baseline}} + \Delta f_{\text{event}}$$
   This represents the posterior least-squares update of fatigue given the observed kinematic evidence.

---

## 9. Visualisation & Interpretability

[`visualize.py`](../visualize.py) outputs `visuals/fatigue_shift_holdout_{train_mode}.png` via `plot_fatigue_shift()`, containing three synchronized panels:

1. **Panel 1 — Fatigue Distribution Shift (KDE):**
   Compares the density of $f_{\text{baseline}}$ (neutral) against $f_{\text{event}}$ (colored by shift direction), displaying the median shift and percentage change.
2. **Panel 2 — Feature $z$-Scores & Factor Loadings $\phi$:**
   Bar plots of the observed $z$-score alongside posterior factor loading estimates $\phi_k \pm 1\sigma$.
3. **Panel 3 — Per-Feature Fatigue Contribution ($\phi \times z$):**
   Visualizes the signed product $\phi_{\text{mean}} \times z$, identifying exactly which kinematic variables argued for increased fatigue versus freshness, accompanied by parameter uncertainty error bars ($\phi_{\text{std}} \times |z|$).

Optional diagnostics from `train_model.py`:
- `--output_model_diagram`: writes `model_data/pymc_model_diagram_{train_mode}.png`.
- `--output_convergence_plot`: writes `model_data/fatigue_convergence_{train_mode}.png` via `plot_convergence_trace()`.

For an exhaustive narrative walkthrough of the holdout visualization panels, see [`plot_explination.md`](plot_explination.md).
