# Hierarchical Bayesian model for Fatigue Prediction Using Body Pose Data

This repository contains code for per-event biomechanical feature engineering (`feature_eng.py`) 
and a hierarchical Bayesian model for predicting fatigue as a latent variable (`fatigue_model.py`).

---

## Dependencies

The full set of Python packages required to run this codebase is declared in
[`requirements.txt`](./requirements.txt).

### Required Packages

> [!NOTE]
> The model was only tested using the Nutpie sampler. If installing on an Intel Mac, the local Python version must be between 3.12 and 3.14 to install the precompiled wheel for Nutpie, otherwise use the Conda install below.

Using **pip**:

```bash
pip install -r requirements.txt
```

Using **conda**:

```bash
conda install -c conda-forge numpy polars scipy "pymc>=6.4.0" nutpie pytensor arviz xarray netcdf4 matplotlib huggingface_hub
```

### Git LFS

Some files in the [SkillCorner/opendata](https://github.com/SkillCorner/opendata) repository are stored with Git LFS, so installing `git-lfs` before cloning ensures those large files are downloaded correctly rather than as pointer files:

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

After cloning this repo, `cd` into the root directory and clone the dependent repos and download the Hugging Face data.

```bash
cd skillcorner_analytics_cup_2
git clone https://github.com/MattLowrieDS/skillcorner_pose_viz.git
git clone https://github.com/SkillCorner/opendata.git
hf download SkillCorner/opendata-bodypose --repo-type dataset --local-dir .
cd raw
unzip 1925299.jsonl.zip
unzip 1996435.jsonl.zip 
```

---

## `feature_eng.py`

Implements Phase 1 of the fatigue pipeline: streaming extraction of per-event
biomechanical features from the 25 fps body-pose JSONL files (restricted to
`off_ball_run` events, `event_type_id == 1`).

### Command line options

**None.** The script takes no CLI arguments and runs standalone via:

```bash
python feature_eng.py
```

### Outputs

- Writes one feature Parquet file per supported match to the cache directory:

  - `.cache/features/1925299_fatigue_features.parquet`
  - `.cache/features/1996435_fatigue_features.parquet`

- Console output: per-match progress (`[*] Building fatigue features for match ...`),
  success (`[✓] Wrote ... feature rows -> ...`) or skip (`[!] No feature rows ...`)
  messages, and a final completion marker.

- It consumes (reads) the raw pose JSONL, the OpenData events CSV, workload lookup
  tables, and joint-offset caches; it does not write anything else.

---

## `train_model.py` (model defined in `fatigue_model.py`)

Implements Phase 2: hierarchical Bayesian fatigue model (PyMC) with partial
pooling event → player → match and a latent per-player fatigue trajectory.

### Command line options

Run via:

```bash
python train_model.py [options]
```

| Option | Type | Default | Description |
|---|---|---|---|
| `--holdout_seed` | int | `None` | Random seed for reproducible holdout selection (`None` = random each run). |
| `--holdout_minute_start` | float | `None` | Earliest match minute (inclusive) the holdout event may occur at. If only this is set, minute must be `>= start`. |
| `--holdout_minute_end` | float | `None` | Latest match minute (inclusive) the holdout event may occur at. If only this is set, minute must be `<= end`. If both are unset, the holdout row is chosen uniformly at random. |
| `--draws` | int | `100` | Number of posterior draws per chain. |
| `--tune` | int | `100` | Number of tuning steps per chain. |
| `--chains` | int | `4` | Number of MCMC chains. |
| `--match_pooling` | str | `none` | Pooling of match-level hyperpriors: `none` (independent per match), `partial` (shared global distribution, non-centred) or `complete` (one shared set). Non-`none` variants write `fatigue_trace_<mode>_<pooling>.nc`. |
| `--random_seed` | int | `None` | Seed for NUTS sampling. |
| `--train_mode` | str | `full` | Feature-set mode: `pose` (11 pose biomechanical features), `tracking` (8 tracking mean+max/min features), or `full` (tracking + pose, 19 features). Default: `full`. |

Note: the programmatic defaults in `run_fatigue_model()` are `draws=500`, `tune=500`, `chains=4`; the CLI defaults are `draws=100`, `tune=100`.

### Outputs

| Output | Path | Notes |
|---|---|---|
| MCMC trace (InferenceData) | `model_data/fatigue_trace<mode><joint>.nc` | e.g. `model_data/fatigue_trace.nc` (full), `model_data/fatigue_trace_pose.nc` (pose), `model_data/fatigue_trace_tracking.nc` (tracking); joint runs append `_joint` (e.g. `fatigue_trace_pose_joint.nc`). Full-mode names are unsuffixed. |
| Convergence trace plot | `visuals/fatigue_convergence<mode>.png` | e.g. `visuals/fatigue_convergence.png` (full), `visuals/fatigue_convergence_pose.png` (pose), `visuals/fatigue_convergence_tracking.png` (tracking). |
| Fatigue-shift holdout plot | `visuals/fatigue_shift_holdout<mode>.png` | e.g. `visuals/fatigue_shift_holdout.png` (full), `visuals/fatigue_shift_holdout_pose.png` (pose), `visuals/fatigue_shift_holdout_tracking.png` (tracking). |
| Console output | stdout | Prints: train mode + response-feature count, anchor used, held-out row selection (player/match/subtype/minute), training-row count, trace-write confirmation, and `beta_p` / `f_latent` posterior summaries. |

### Typical workflow

```bash
# 1. Build features (requires raw pose + OpenData files to be present)
python feature_eng.py

# 2. Fit the Bayesian fatigue model (expects .cache/features/*_fatigue_features.parquet)
python train_model.py --train_mode full
```

Mode-specific examples:

```bash
python train_model.py --train_mode pose --draws 100 --tune 100
python train_model.py --train_mode tracking --draws 100 --tune 100
python train_model.py --train_mode full --draws 100 --tune 100
```

Holdout can be constrained to a minute window, e.g.:

```bash
python train_model.py --train_mode full --holdout_minute_start 60 --holdout_minute_end 90
```

---

## `scripts/rosters.py`

Prints a per-match roster table with player ids for matches `1925299` and `1996435`.
It combines the OpenData match metadata (`*_match.json`) with off-ball-run events from the
dynamic events CSV (`event_type_id == 1`, the same filter used by `feature_eng.py`).

```bash
python scripts/rosters.py
```

### Outputs

Prints one table per match to stdout; nothing is written to disk. Columns:
`player_id`, `player_name`, `position`, `team`, `starting_minute`,
`ending_minute`, `event_count`, `total_dist_m`, `status`.

`total_dist_m` is the total metres travelled by the player over the match,
taken from the cumulative workload distance table in `tracking_workload.py`.

Requires the [`opendata/`](#additional-repos) repo to be present.
