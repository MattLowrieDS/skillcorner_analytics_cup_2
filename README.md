# Using Body Pose Data to Estimate Unobserved Fatigue

A hierarchical Bayesian model for fatigue prediction using biomechanical features from body pose data.

Original work for the PySport x SkillCorner Analytics Cup 2.0, USA Edition using the Football Dataset.

Presentation video: https://youtu.be/mpr3Y1Yn63A

## Introduction

There are many approaches to estimating player fatigue during a football match. Existing approaches utilize data gathered from GPS, chest, or shin guard sensors that players wear during a match or training session. This project examines whether adding metrics derived from body pose data can improve the estimates of a fatigue prediction during match play.

## Modeling Fatigue

To compare the effect of body pose metrics on predicting fatigue, I use a Bayesian model, implemented in PyMC, to estimate fatigue as a latent variable. This allows the model to uncover a measurement for fatigue from observed values since no ground-truth fatigue data is available for this dataset.

## Feature Engineering

The model is trained twice, once with tracking-only derived features, and then again with the tracking features plus body pose derived features. The body pose features are generated from the SkillCorner open body pose dataset using a separate repo I created located at: https://github.com/MattLowrieDS/skillcorner_pose_viz. The tracking features are sourced from SkillCorner's dynamic events data for each match and include:

* speed_mean_mps
* speed_max_mps
* accel_mean_mps2
* accel_max_mps2
* turn_radius_mean_m
* turn_radius_min_m
* turn_speed_mean_deg_s
* turn_speed_max_deg_s

The body pose features sourced from the `skillcorner_pose_viz` repo include:

* stride_peak_separation_mean
* stride_max
* steps_total
* cadence_spm
* knee_left_mean
* knee_right_mean
* knee_flexion_range
* hip_orient_mean_abs
* turning_mean_abs
* midhip_speed_mean
* midhip_speed_max

Events are aggregated per primary player and filtered by SkillCorner's per-joint error estimates. Although passing_option events have the lowest error, they also have the lowest speed. As a result **only off_ball_run events were used for training** because they combine the second-lowest error with the highest speed.

There are 2 scripts available that show the analysis of joint error per event and speed per event:

```bash
python scripts/joint_mae_by_event.py 
```

```bash
python scripts/speed_per_event.py
```

## How To Run The Code

```bash
git clone https://github.com/MattLowrieDS/skillcorner_analytics_cup_2.git
cd skillcorner_analytics_cup_2
```

### Install Required Packages

> [!NOTE]
> The model was only tested using the Nutpie sampler. If installing on an Intel Mac, the local Python version must be between 3.12 and 3.14, otherwise use the Conda install below. All other platforms can install Nutpie using `pip`.

> [!NOTE]
> To output mp4 animations from the `visualize.py` script, [`ffmpeg`](https://ffmpeg.org/download.html) must already be installed.

Using **pip**:

```bash
pip install -r requirements.txt
```

Using **conda**:

```bash
conda install -c conda-forge numpy polars scipy "pymc>=6.4.0" nutpie pytensor arviz xarray netcdf4 matplotlib tabulate huggingface_hub
```

### Install Git LFS

Some files in the [SkillCorner/opendata](https://github.com/SkillCorner/opendata) repository are stored using Git LFS, so installing `git-lfs` before cloning ensures those large files are downloaded correctly rather than as pointer files:

**Linux (Debian/Ubuntu)**:

```bash
sudo apt update && sudo apt install git-lfs
git lfs install
```

Using **conda**:

```bash
conda install -c conda-forge git-lfs
git lfs install
```

### Additional Repos

After cloning this repo, `cd` into the root `skillcorner_analytics_cup_2` directory and clone the dependent repos and download the Hugging Face data.

```bash
git clone https://github.com/MattLowrieDS/skillcorner_pose_viz.git
git clone https://github.com/SkillCorner/opendata.git
hf download SkillCorner/opendata-bodypose --repo-type dataset --local-dir .
cd raw
unzip 1925299.jsonl.zip
unzip 1996435.jsonl.zip 
cd ..
```

---

### Run Feature Engineering

First run feature engineering. This will cache feature data locally.

```bash
python feature_eng.py
```

---

### Model training

The default `--draws=` and `--tune=` flag values for MCMC sampling are set intentionally low for smoke testing. Run this test to make sure it can find all the required dependencies. Also note that `--chains=` defaults to `4` which is the minimum needed to ensure model convergence. PyMC runs each chain in parallel if your system has more than 4 cores, otherwise it needs to run them synchronously which can take longer to process.

```bash
python train_model.py
```

Next train the model with tracking-only features. The model will need at least `2000` draws and tuning to converge.

```bash
python train_model.py --draws=2000 --tune=2000 --train_mode=tracking
```

The training output will print a summary table of model intrinsics for all 58 players. To check model convergence, the `r_hat` mean and max should be less than or equal to `1.01` and `ess_bulk` mean should be at least greater than `400` (100 times 4 chains), but ideally should be around `8000` (2000 draws times 4 chains).

<pre><code>Summary of beta_p:
            mean         sd   eti89_lb   eti89_ub      ess_bulk     ess_tail      r_hat  mcse_mean    mcse_sd
count  58.000000  58.000000  58.000000  58.000000     58.000000    58.000000  58.000000  58.000000  58.000000
mean    0.055448   0.386172  -0.559983   0.668879   <span style="color:#00ff00">8968.988897</span>  6120.110931   <span style="color:#00ff00">1.000500</span>   0.004121   0.004466
std     0.415247   0.137771   0.517568   0.434214   1892.122606   403.709751   0.000628   0.001523   0.001894
min    -1.525000   0.185000  -2.442000  -0.689000   3558.164000  4921.118000   1.000000   0.002000   0.002000
25%    -0.104000   0.280500  -0.893500   0.461000   8125.941000  5906.233250   1.000000   0.003000   0.003000
50%     0.082500   0.339000  -0.635000   0.720000   9331.954500  6141.886500   1.000000   0.004000   0.004000
75%     0.273500   0.528500  -0.251750   0.965000  10364.763750  6431.037750   1.001000   0.005000   0.006000
max     0.976000   0.614000   0.457000   1.529000  12014.566000  6721.567000   <span style="color:#00ff00">1.002000</span>   0.009000   0.008000
</code></pre>

Next train the model with combined pose and tracking features. Check for the same convergence metrics.

```bash
python train_model.py --draws=2000 --tune=2000 --train_mode=full
```

### Evaluation

With both models trained they can be compared to see how pose features improved fatigue predictions. The script `experiments/compare_factor_loadings.py` compares the standard deviation and error range for each model. The pose+tracking (full) model should have tighter ranges of each:

```bash
python experiments/compare_factor_loadings.py --model_nc_path_1=model_data/fatigue_idata_full.nc --model_nc_path_2=model_data/fatigue_idata_tracking.nc
```

The precision and reliability script should show higher results for the full model:

```bash
python experiments/calculate_precision_and_reliability.py --model_nc_path_1=model_data/fatigue_idata_full.nc --model_nc_path_2=model_data/fatigue_idata_tracking.nc
```

Animations can also be created of fatigue predictions for a full match for both models and visually compared. Player ids and number of events per match can be viewed by running the `scripts/rosters.py` script.

```bash
./scripts/create_match_animation.sh --match_id=1996435 --player_id=18573 --mode=full
./scripts/create_match_animation.sh --match_id=1996435 --player_id=18573 --mode=tracking
```

The resulting animation plots fatigue predictions for all of the specified player's off_ball_run events. The top timeline plot shows the player's metabolic power output and cumulative distance covered for every minute of the match. 

The bottom three plots show the fatigue prediction from the trained model.

*  Left plot: shows the probability distribution of the player's fatigue during the event compared to the global baseline of all players. A KDE curve shifted to the left means the player is predicted to have less fatigue than the baseline and shifted to the right means more fatigue. The "94% HDI ratio" score quantifies how much uncertainty there is in the player's fatigue distribution. A ratio less than 1 means there is less uncertainty in the prediction, and greater than 1 means there is more uncertainty. The probability of superiority score translates fatigue into a percentage (e.g., 0.89 means "89% fatigued").

*  Middle plot: shows how the measurements for each feature during the event map to the factor loadings the model has learned for each feature. Factor loadings describe how strongly each observed variable relates to an underlying latent fatigue variable. The individual feature values are z-scored to correlate to the unitless scale of the loadings.

*  Right plot: multiplies each z-scored feature value during the event with its factor loading to measure how much influence it has on predicting fatigue. This allows for fine-grained analysis of the factors that contribute to a player's fatigue.

![fatigue prediction animation](readme_assets/fatigue_shift_holdout_animation_player18573_0_94.gif)

Non-codeblock word count: 994

---

## License

This project is licensed under the MIT License. See [LICENSE.md](LICENSE.md) for details.
