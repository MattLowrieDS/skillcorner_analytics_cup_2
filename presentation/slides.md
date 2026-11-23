---
marp: true
theme: dark
paginate: true
backgroundColor: #0d1117
color: #e6edf3
style: |
  section {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  h1, h2 {
    color: #58a6ff;
  }
  footer {
    color: #8b949e;
  }
---

<!-- Slide 1 -->
# Beyond Gross Displacement
### Why 3D Body Pose Data Unlocks True Player Fatigue Measurement

**SkillCorner Open Data Body Pose Research**  
*Hierarchical Bayesian Kinematic Analysis*

---

## Why a Bayesian State Space Model for Latent Fatigue?

### 1. Modeling an Unobservable Construct (Latent State Formulation)
* **Physiological fatigue cannot be directly measured** during competitive match play (no real-time lactate, EMG, or glycogen sensors).
* Fatigue is an **unobserved latent state** $f_p(t)$ that manifests indirectly through multiple downstream biomechanical emissions (knee flexion, cadence, stride length, speed).

### 2. Decoupling Dynamics from Measurement (State Space Framework)
* **Process Model (Latent Dynamics):** Formulates fatigue accumulation as a continuous, cumulative trajectory driven by physical exertion across the match.
* **Observation Model (Noisy Emissions):** Seamlessly handles **sparse, event-based broadcast data**—off-ball runs are intermittent, camera views cause occlusions, and joint estimates carry sensor noise ($p90\text{ MAE}$). The model filters observation noise without ad-hoc interpolation.

### 3. Hierarchical Bayesian Inference & Calibrated Uncertainty
* **Adaptive Shrinkage for Sample Imbalance:** Broadcast data yields highly unequal event counts (90-min starters vs. late substitutes). Hierarchical priors ($Event \to Player \to Match$) prevent overfitting on sparse runners by borrowing statistical strength across the squad.
* **Probabilistic Decision Support:** Generates full posterior distributions and credible intervals ($P(\text{Fatigue} \mid \text{Data})$), giving performance and medical staff calibrated risk bounds rather than overconfident point estimates.

---

## The Fatigue Axis: Cumulative Distance vs. Match Minutes

### The Latent Trajectory Formulation
$$f_p(e) = \alpha_p + \beta_p \cdot \left(\frac{\text{cum\_total\_distance\_m}_{p, e}}{10{,}000\text{ m}}\right)$$
* In the latent state equation, the fatigue coordinate $t$ is indexed by **cumulative mechanical workload** rather than wall-clock match minutes ($\text{minute\_start} / 90$).

### 3 Fatal Flaws of Wall-Clock Match Minutes
1. **The Substitute Fallacy:** A substitute entering at minute 75 with fresh legs ($D \approx 0\text{ km}$) would be falsely initialized at $83\%$ fatigue accumulation under a minute-based prior.
2. **Positional Workload Disparities:** Central midfielders cover $12–13\text{ km}$ ($130–140\text{ m/min}$) while central defenders cover $8.5–9.5\text{ km}$ ($90–100\text{ m/min}$). Clock time enforces identical fatigue progression across vastly different mechanical demands.
3. **Dead-Ball Lulls & Stoppages:** Modern matches feature 30–40 minutes of ball-out-of-play time (VAR reviews, injuries, fouls). Elapsed clock time ticks forward with zero muscular strain.

### Architectural Separation: Coordinate vs. Response Vector
* **Cumulative Workload as the Time Axis:** Monotonic accumulation metrics belong strictly in the **effort coordinate** ($t$), driving the latent state.
* **Instantaneous Symptoms in $y$:** The response vector $y$ is reserved for high-frequency instantaneous biomechanics (knee flexion, cadence, stride length, speed). Coupling accumulation metrics directly inside $y$ creates structural collinearity and destroys MCMC convergence.

---

## Factor Loadings ($\phi$) & The Anchor: Solving Model Identifiability

### The Measurement Equation & The Role of $\phi_k$
$$y_{k, e} \sim \mathcal{N}\left(\lambda_k + \boldsymbol{\phi_k} \cdot f_p(e) + \boldsymbol{\gamma_k}^\top X_e, \; \sigma_k\right)$$
* $\boldsymbol{\phi_k}$ maps latent fatigue $f_p(e)$ to observed biomechanics:
  * **Negative $\phi_k$ (Decline):** Shock absorption, knee flexion angle, and stride length degrade with fatigue.
  * **Positive $\phi_k$ (Compensation):** Cadence and step frequency increase to maintain forward momentum.

### Why an Anchor Variable is Mathematically Essential
Latent factor formulations suffer from two fundamental identification degeneracies:
1. **Scale Indeterminacy:** $(c \cdot f) \times (\phi / c) = \phi f$ for any $c \neq 0$. Scale must be fixed to ground variance.
2. **Sign Reflection Indeterminacy:** $(-f) \times (-\phi) = \phi f$. Without an anchor, independent MCMC chains explore opposite signs, leading to multimodal collapse and failure to converge ($\hat{R} \gg 1.01$).

### Why `midhip_speed_mean` at $\phi = -1.0$?
* **Physiological Grounding:** Fatigue unambiguously reduces sprinting capacity. Anchoring at $\phi = -1.0$ guarantees that $\beta_p > 0$ strictly represents *increasing fatigue* (1 unit $f = 1\sigma$ speed reduction).
* **Centroid Signal Stability:** `midHip` (center of mass) is the most robust 3D coordinate, avoiding the occlusion and $p90\text{ MAE}$ noise inherent to peripheral extremity joints.
* **Response vs. Coordinate Separation:** Cumulative distance ($t$) is the progress coordinate, not an emission in $y$, requiring an endogenous response anchor.

---

## Anchor Evaluation: `midhip_speed_mean` vs. `speed_mean_mps`

### 1. Empirical MCMC Convergence ($\hat{R} < 1.01$)
* **Anchor Experiment Findings:** When testing tracking candidates (`speed_mean_mps` and `speed_max_mps`), **neither anchor cleared $\hat{R} < 1.01$** across 4 chains, causing sampling instability.
* **Pose Stability:** Anchoring on `midhip_speed_mean` consistently achieves clean convergence ($\hat{R} \le 1.01$) and well-mixed posterior chains.

### 2. Tactical Decoupling vs. Contextual Confounding
* **Tracking Speed is Tactically Confounded:** A player sprint-pressing in minute 88 exhibits high `speed_mean_mps` despite biological exhaustion (producing false negative fatigue slopes $\beta_p < 0$).
* **Biomechanical Grounding:** `midhip_speed_mean` measures true physical center-of-mass kinematics, preventing game-state sprinting surges from distorting the latent fatigue axis.

### 3. Sampling Fidelity & Intra-Modal Coherence
* **25 fps vs. 10 fps Resolution:** `midhip_speed_mean` captures 2.5× higher temporal detail ($\Delta t = 40\text{ ms}$ vs. $100\text{ ms}$ smoothed window), preserving true stride-by-stride displacement dynamics.
* **Shared Coordinate Space:** Shares identical timestamping, skeletal origin, and $p90\text{ MAE}$ quality filtering with knee and stride metrics—eliminating cross-modal registration offsets between optical bounding boxes and 3D skeletons.

> **Takeaway:** `midhip_speed_mean` provides the mathematical stability and physiological purity required to anchor latent fatigue without inheriting tracking's tactical noise.

---

## Deconstructing Latent Fatigue: What $\alpha$ and $\beta$ Measure

### The Latent Trajectory Formulation
$$f_p(t) = \boldsymbol{\alpha_p} + \boldsymbol{\beta_p} \cdot t + \epsilon, \quad \text{where } t = \frac{\text{cum\_total\_distance\_m}_{p, e}}{10{,}000\text{ m}}$$

### 1. $\alpha_p$ — Baseline Initial Condition (Intercept at $t=0$)
* **Physical Meaning:** The player's baseline biological readiness before accumulating workload.
* **Clinical / Tactical Interpretation:**
  * **$\alpha_p < 0$ (Fresh):** High initial mechanical efficiency, full joint compliance, and explosive speed baseline.
  * **$\alpha_p > 0$ (Compromised):** Pre-existing fatigue entering kickoff (residual strain from fixture congestion or incomplete rehabilitation).
* **Bayesian Shrinkage:** Partially pooled toward match hyperprior $\mu_{\text{match}} \sim \mathcal{N}(0, 1)$, regularizing players with sparse early events.

### 2. $\beta_p$ — Workload Degradation Slope (Primary Quantity of Interest)
* **Physical Meaning:** The rate of biomechanical form degradation per standard $10\text{ km}$ of displacement.
* **Clinical / Tactical Interpretation:**
  * **$\beta_p > 0$ (Vulnerable):** Progressive biomechanical breakdown under load (knee flexion collapses, cadence accelerates compensatorily, shock absorption is lost).
  * **$\beta_p \approx 0$ (Resilient):** High neuromuscular fatigue resistance; maintains consistent running mechanics across the entire match.

> **Operational Value:** Separates **pre-match readiness** ($\alpha_p$) from **in-game mechanical wear** ($\beta_p$), enabling precise substitution timing and differentiated recovery protocols.

---

## The Core Dilemma: External Workload vs. Internal Strain

### Traditional 2D Tracking (10 fps)
* Measures **pitch coordinates $(x, y)$** over time: running speed, acceleration, and total distance.
* **The fundamental blind spot:** A player maintaining 18 km/h on a late-game counter-attack appears *"fresh"* to tracking metrics, even as their muscles near acute failure.
* Conflates **tactical context** (game state, defensive containment) with physical fatigue.

### 3D Body Pose Tracking (25 fps)
* Measures **29 spatial body joints in 3D $(x, y, z)$**.
* Directly observes **how** the player moves: knee flexion collapse, cadence compensation, and loss of shock absorption.
* Captures the **internal biological strain** and biomechanical efficiency degradation that precedes injury and exhaustion.

> **Key Premise:** Fatigue in elite football is not simply running less—it is the degradation of biomechanical form under load.

---

## 1. Information Dimensionality & Latent Signal

![width:1150px](assets/fig1_feature_loadings_r2.png)

### Why Tracking Data Collapses to a 1D Speed Meter
* In **Tracking-Only mode**, 4 out of 8 features (agility, turn radius, turn speed) explain **$\le 4\%$ latent variance ($R^2$)**. The model collapses into a 1-dimensional speed and acceleration governor.
* In **Pose-Only mode**, multiple orthogonal physiological subsystems load heavily:
  * **Knee Joint Flexion:** Left Knee ($R^2 = 78.0\%$), Right Knee ($R^2 = 74.2\%$), Flexion Range ($R^2 = 57.0\%$).
  * **Step & Cadence Kinematics:** Stride Length ($R^2 = 43.0\%$), Cadence ($R^2 = 37.3\%$).
* In the **Full Model**, pose features retain massive non-redundant signal (Knee Left $R^2 = 57.3\%$) alongside tracking speed.

---

## 2. The Smoking Gun: Speed-Controlled Mechanics

![width:1150px](assets/fig2_speed_controlled_mechanics.png)

### What Happens at Identical Running Speeds (4.5 – 5.5 m/s)?
* When filtering events to identical cruising speeds (16–20 km/h), **tracking speed slope is completely flat ($slope = +0.0002\text{ m/s/min}, p = 0.67$)**. Tracking diagnoses **zero fatigue**.
* At that exact same speed, **Pose reveals severe internal compensation**:
  1. **Knee Flexion Collapses:** Players lose knee compliance and shock absorption (stiff-knee impact).
  2. **Cadence Increases:** To maintain the required velocity with weakened knee drive, players compensate by taking shorter, faster shuffling strides.
* **Conclusion:** Tracking cannot detect fatigue until performance catastrophically drops. Pose detects fatigue during the compensatory phase.

---

## 3. Player Fatigue Ranking Discordance ($\rho = 0.323$)

![width:950px](assets/fig3_player_beta_discordance.png)

### Who Is Actually Fatiguing?
* The Spearman correlation of player fatigue slopes ($\beta_p$) between Tracking and Pose is only **$\rho = 0.323$**. They disagree on two-thirds of the roster!
* **The Critical False-Negative Zone (Upper-Left Quadrant):**
  * Players with negative tracking slopes ($\beta < 0$, ran faster late) but positive pose slopes ($\beta > 0$, severe biomechanical degradation).
  * Example: **Player 11897** (Tracking $\beta = -0.810$ vs. Pose $\beta = +0.212$).

---

## 4. Case Study: Player 11897 (Tactical Sprints Mask Fatigue)

![width:1150px](assets/fig4_player_case_study.png)

### Longitudinal 90-Minute Analysis
* **Tracking Diagnosis (Top Panel):** Mean event speed steadily increases across match minutes ($+0.11\text{ m/s}$ per 10 min). Tracking model assigns $\beta = -0.810$ and concludes the player got *fresher* as the game went on!
* **Pose Ground Truth (Bottom Panel):** Knee flexion angle collapses by **$> 10^\circ$** over the match, and knee dynamic range collapses by **$12^\circ$**. The player was working through acute physical exhaustion to maintain tactical sprint duties.

---

## 5. Event-Level Holdout Attribution

| Tracking-Only Holdout | Pose-Only Holdout |
|:---:|:---:|
| ![width:550px](assets/fatigue_shift_holdout_tracking.png) | ![width:550px](assets/fatigue_shift_holdout_pose.png) |

### Actionable Diagnosis for Coaching & Medical Staff
* **Tracking Holdout:** Attributes fatigue shift purely to running speed deficit. Gives no actionable recommendation.
* **Pose Holdout:** Breaks down the exact joint mechanics causing the fatigue shift:
  * Knee angle deficit vs. baseline prior (loss of quadriceps compliance).
  * Cadence acceleration vs. stride truncation (stride breakdown).
  * Informs substitution decisions and post-match recovery protocols before acute soft-tissue injury occurs.

---

## 6. Executive Evaluation Scorecard

![width:1150px](assets/fig5_model_comparison_scorecard.png)

### Summary of Modality Capabilities
1. **Dimensionality:** Tracking is 1D (Speed/Accel); Pose captures 3D multi-joint kinematic subsystems.
2. **Tactical Confounding:** Tracking is highly vulnerable; Pose is robust.
3. **External Progress Correlation:** Tracking alone yields $\rho = 0.317$; combining Tracking + Pose achieves peak correlation of **$\rho = 0.344$**.
4. **Conclusion:** Tracking data provides the workload denominator (time/distance); Pose provides the biological numerator (efficiency). Both together provide the complete picture.
