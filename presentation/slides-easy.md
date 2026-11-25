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
*A plain-language look at how we measure player fatigue*

---

## Why Use a Smart Statistical Model for Fatigue?

### 1. Fatigue Is Invisible — So We Infer It
* **You can't just measure fatigue live** during a match. There is no real-time lactate, muscle signal (EMG), or glycogen sensor running on the field.
* But fatigue *shows* itself in how a player moves: knee bending, cadence, stride length, and speed. Our model uses those clues to build a picture of fatigue a player is carrying.

### 2. Two Simple Pieces: The "How Fatigue Grows" and the "How It Shows Up"
* **How fatigue grows (the "process"):** Fatigue builds up gradually over the match as the player exerts themselves — like a thermometer slowly rising, not a light switch.
* **How it shows up (the "observations"):** Real match data is messy. Footage is only available at irregular moments, cameras lose sight of players, and joint positions carry measurement error. The model filters out that noise instead of needing awkward, hand-built data fixes.

### 3. Smart Averaging — Small Samples, Solid Answers
* **Big squads, uneven data:** 90-minute starters have thousands of data points; late substitutes have very few. The model borrows strength from the whole squad so no single player is judged on too little data alone.
* **Honest confidence ranges:** Instead of giving one confident number ("this player is 72% fatigued"), it gives a range — "fatigue is most likely between 60% and 78%" — so coaches and medical staff can act with realistic confidence, not false certainty.

---

## Measuring Fatigue in Terms of Distance Ran, Not Clock Minutes

### The Fatigue Curve, In Plain Terms
* Fatigue is tracked as a smooth curve across the match — using **total distance run so far** as the measuring stick, instead of the clock.

### Why Clock Minutes Fail
1. **The substitute trap:** A fresh sub walking on at minute 75 has barely run anything — but a clock-based model would wrongly treat them as 80%+ fatigued just because the clock says 75.
2. **Different players do different work:** A central midfielder may cover 12–13 km per match. A central defender covers only 8.5–9.5 km. The same clock minute means very different physical demands for each.
3. **Dead time is dead time:** Modern matches spend 30–40 minutes with the ball out of play (VAR reviews, injuries, fouls) — the clock keeps ticking while the player's muscles do no work.

### Two Different Jobs: Measuring Progress vs. Measuring Symptoms
* **The "progress" axis (distance):** Running distance belongs on the x-axis — it is a clean, steadily increasing measure of workload.
* **The "symptom" numbers (y):** Body movements — knee bend, cadence, stride length, speed — go on the y-axis, where they show how the body is struggling right now. Mixing the two up would confuse the model and break the math.

---

## Every Body Signal Has a Role — But One Metric Anchors the Whole Picture

### How the Measurement Equation Works (Intuitively)
* Each body metric is compared to a baseline. The model learns how strongly fatigue pushes each metric, through a "weight" called a **factor loading**:
  * **Negative weight (getting worse):** Shock absorption, knee flexion, and stride length all degrade as fatigue builds.
  * **Positive weight (compensating):** Cadence and step frequency rise — players try to keep moving by taking faster, shorter steps.

### Why We Need an “Anchor” Metric
The model has two inherent weaknesses:
1. **Scale problem:** Fatigue and its weight can trade off against each other (doubling one halves the other, and the product stays the same). So the model must be told what one unit of fatigue means.
2. **Sign problem:** Fatigue and its weight can flip together (both positive or both negative, giving the same picture). Without fixing this, the model would randomly choose opposite signs and never settle into a clear answer.

### Why `midhip_speed_mean` Specifically?
* **Physiologically sound:** Fatigue unambiguously reduces sprinting capacity. Anchoring here guarantees that a "fatiguer" player is unambiguously worse — one unit of fatigue means one step down in speed.
* **Reliable signal:** The center of the body (`midHip`) is the most stable, least noisy part of the 3D skeleton — peripheral joints (hands, toes) are often occluded by camera angles or noisy.
* **Clean separation of jobs:** Distance is the progress axis, not a symptom — so the model needs a steady "response" metric that is genuinely about how the body moves.

---

## Picking the Anchor: `midhip_speed_mean` vs. `speed_mean_mps`

### 1. Does the Model Actually Converge? ($\hat{R} < 1.01$ Really Means “The Answer Is Reliable”)
* **Tracking-speed anchors failed:** When we tried using raw tracking speed (`speed_mean_mps` and `speed_max_mps`) as the anchor, neither reached reliable convergence across multiple model runs. The answers bounced around.
* **`midhip_speed_mean` stayed rock-solid:** Clean convergence, well-mixed, stable results every time.

### 2. Tactics vs. Biology — Which One Measures Fatigue?
* **Raw tracking speed is confounded by tactics:** A player sprinting hard in a desperate minute-88 counter-attack looks "fast" even while badly fatigued. That can produce a misleading result showing the player improving late in the match.
* **Mid-hip speed measures real physical strain:** It tracks the player's true center-of-mass movement and is immune to tactical sprint bursts — it reflects what the body is actually capable of doing right now.

### 3. Fine Detail in the Measurements
* **Higher detail:** Mid-hip speed is captured 2.5× more frequently (every 40 ms vs. 100 ms), preserving the true rhythm of every stride.
* **One consistent coordinate system:** Mid-hip speed shares the same timestamps, skeleton origin, and quality filtering as knee and stride metrics — no misalignment between camera boxes and 3D body poses.

> **Takeaway:** `midhip_speed_mean` gives us both mathematical stability and biological purity — it grounds the fatigue axis without dragging tracking's tactical hype into the measurement.

---

## What the Two Numbers Mean: $\alpha$ and $\beta$

### The Curve, In Plain Terms
* Every player has a fatigue curve across the match, shaped by two numbers: a starting point and a slope.

### 1. $\alpha$ — The Starting Point (How Ready Was the Player?)
* **What it means:** How mechanically efficient, flexible, and ready the player was at the very start of accumulated workload.
* **In practical terms:**
  * **Low $\alpha$ (fresh):** Good running mechanics, full joint flexibility, explosive start.
  * **High $\alpha$ (compromised):** Arriving already fatigued — residual strain from a busy week or incomplete recovery.
* **Smart pooling:** The model gently pulls noisy/sparse players toward the squad average, so thin data doesn't produce wildly wrong numbers.

### 2. $\beta$ — The Slope (How Fast Does Fatigue Build?)
* **What it means:** How much the player's form degrades per 10 km of running.
* **In practical terms:**
  * **High $\beta$ (vulnerable):** Progressive breakdown — knee flexion collapses, cadence climbs to compensate, shock absorption is lost.
  * **Low $\beta$ (resilient):** Strong neuromuscular tolerance — consistent running form even in the final minutes.

> **Why it matters:** This separates *pre-match readiness* ($\alpha$) from *in-game mechanical wear* ($\beta$) — letting teams time substitutions and tailor recovery protocols with precision.

---

## The Core Dilemma: Running vs. How It Feels

### Traditional 2D Tracking (10 fps)
* Tracks the player's **pitch coordinates (x, y)** — running speed, acceleration, total distance.
* **The blind spot:** A player maintaining 18 km/h on a late-game counter-attack looks *"fresh"* to tracking — even as their muscles approach acute failure.
* Mixes game-situation context (tactical shape, defending) with real physical fatigue.

### 3D Body Pose Tracking (25 fps)
* Tracks **29 individual body joints in 3D (x, y, z)**.
* Lets us see **how** the player moves: knee flexion collapse, compensating cadence, loss of shock absorption.
* Captures the **internal biological strain** that precedes injury and exhaustion — before tracking would ever notice.

> **Key Premise:** Fatigue in elite football is not simply running less — it is the breakdown of biomechanical form under load.

---

## 1. How Much Information Does Each System See?

![width:1150px](assets/fig1_feature_loadings_r2.png)

### Why Tracking Collapses Into a 1D Speed Meter
* In **Tracking-Only mode**, 4 out of 8 metrics (agility, turn radius, turn speed) explain **≤ 4% of the latent fatigue signal**. The model collapses into a one-dimensional speed/acceleration dial.
* In **Pose-Only mode**, multiple distinct physiological subsystems load heavily:
  * **Knee flexion:** Left knee (78.0%), right knee (74.2%), knee flexion range (57.0%).
  * **Step & cadence mechanics:** Stride length (43.0%), cadence (37.3%).
* In the **Full Model**, pose features retain huge, non-redundant signal (left knee alone at 57.3%) alongside tracking speed.

---

## 2. The Smoking Gun: Speed-Controlled Mechanics

![width:1150px](assets/fig2_speed_controlled_mechanics.png)

### What Happens at Identical Running Speeds (4.5 – 5.5 m/s)?
* Filtering to identical cruising speeds (16–20 km/h), **the tracking speed slope is flat (+0.0002 m/s/min, p = 0.67)**. Tracking diagnoses **zero fatigue**.
* At that exact same speed, **pose reveals severe internal compensation**:
  1. **Knee flexion collapses:** Players lose knee compliance and shock absorption (stiff-knee impact).
  2. **Cadence rises:** To maintain the required speed with weakened knee drive, players take shorter, faster, shuffling strides.
* **Conclusion:** Tracking can't detect fatigue until performance catastrophically drops. Pose detects the fatigue during the compensatory phase.

---

## 3. Player Fatigue Ranking Discordance ($\rho = 0.323$)

![width:950px](assets/fig3_player_beta_discordance.png)

### Who Is Actually Fatiguing?
* The correlation of player fatigue slopes between Tracking and Pose is only **ρ = 0.323**. On two-thirds of the roster, they disagree.
* **The Critical False-Negative Zone (Upper-Left Quadrant):**
  * Players with negative tracking slopes (ran faster late) but **positive** pose slopes (severe biomechanical degradation).
  * Example: **Player 11897** — Tracking β = -0.810 (looked fresher) vs. Pose β = +0.212 (badly degrading).

---

## 4. Case Study: Player 11897 (Tactical Sprints Mask Fatigue)

![width:1150px](assets/fig4_player_case_study.png)

### Longitudinal 90-Minute Analysis
* **Tracking diagnosis (top panel):** Mean event speed steadily increases across match minutes (+0.11 m/s per 10 min). The tracking model assigns β = -0.810 and concludes the player got *fresher* as the game went on!
* **Pose ground truth (bottom panel):** Knee flexion angle collapses by **> 10°** over the match, and knee dynamic range collapses by **12°**. The player was battling acute physical exhaustion to maintain tactical sprint duties.

---

## 5. Event-Level Holdout Attribution

| Tracking-Only Holdout | Pose-Only Holdout |
|:---:|:---:|
| ![width:550px](assets/fatigue_shift_holdout_tracking.png) | ![width:550px](assets/fatigue_shift_holdout_pose.png) |

### Actionable Diagnosis for Coaching & Medical Staff
* **Tracking Holdout:** Attributes the fatigue shift purely to running-speed deficit. Gives no actionable recommendation — just "they look slower."
* **Pose Holdout:** Breaks down the exact joint mechanics causing the fatigue shift:
  * Knee angle deficit vs. baseline (loss of quadriceps compliance).
  * Cadence acceleration vs. stride truncation (stride breakdown).
  * Informs smarter substitution decisions and post-match recovery protocols — **before** an acute soft-tissue injury occurs.

---

## 6. Executive Evaluation Scorecard

![width:1150px](assets/fig5_model_comparison_scorecard.png)

### Summary of Modality Capabilities
1. **Dimensionality:** Tracking is 1D (speed/acceleration); pose captures 3D multi-joint kinematic subsystems.
2. **Tactical confounding:** Tracking is highly vulnerable; pose is robust.
3. **External progress correlation:** Tracking alone yields ρ = 0.317; combining Tracking + Pose achieves the peak correlation of **ρ = 0.344**.
4. **Conclusion:** Tracking provides the workload denominator (time/distance); pose provides the biological numerator (efficiency). Together they give the complete picture.
