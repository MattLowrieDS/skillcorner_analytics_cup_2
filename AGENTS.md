# SkillCorner Analytics Cup 2 — Agent Reference & Dataset Guide

Technical summary and operational guide for agents working in this repository (Hierarchical Bayesian Fatigue Model over SkillCorner 25 fps Body Pose and 10 fps Tracking data).

---

## 1. Codebase Architecture & Key Files

### Core Pipeline
- `feature_eng.py` — Streams 25 fps pose data (`raw/`) and 10 fps tracking workload (`tracking_workload.py`) for off-ball run events (`event_type_id == 1`), excludes goalkeepers (`GK`), merges `LM`/`RM` into `LDM`/`RDM`, and writes per-match Parquet feature tables to `.cache/features/<match_id>_fatigue_features.parquet`.
- `tracking_workload.py` — Streams 10 fps `opendata/` tracking to build dense per-player/per-frame lookup arrays (cumulative distance, speed-zone minutes, smoothed speed, tangential acceleration, planar turning radius, course-turn speed), cached in `.cache/data/<match_id>_workload.parquet`.
- `fatigue_model.py` — PyMC model definition (`build_fatigue_model`) for the hierarchical latent-factor fatigue model (`match_pooling`, `position_effect`, `player_noncentered`, `joint`, anchor constraints).
- `train_model.py` — CLI training/inference driver (`run_fatigue_model`, `run_inference`) supporting `--train_mode {full,pose,tracking}`, `--match_pooling {complete,partial,none}`, `--position_effect {random,fixed,none}`, `--player_noncentered`, and holdout options. Saves `InferenceData` NetCDF traces to `model_data/fatigue_idata*.nc`.
- `visualize.py` — Generates holdout fatigue-shift plots (`visuals/fatigue_shift_holdout_<mode>.png`), convergence traces, and match animations.
- `utils.py` — `configure_pytensor_compiler()` sets `PYTENSOR_FLAGS="cxx=/usr/bin/clang++"` on Intel macOS (`darwin` + `x86_64`) and **must** be called before importing `pymc` or `pytensor`.

### Supporting Directories & Tests
- `skillcorner_pose_viz/` — Reusable 25 fps pose `.jsonl` byte-offset loader (`data_loading.py`), biomechanical metrics (`metrics.py`), joint constants (`constants.py`), and animation tools (`animate.py`).
- `experiments/` — Model comparison, pooling, non-centered, anchor, and evaluation scripts (outputs under `experiments/*_output/`).
- `docs/` — Technical design & plot docs: `docs/FEATURE_MODEL_DESIGN.md` and `docs/plot_explination.md`.
- `plan_docs/` — Historical design and investigation notes.
- `tests` — Unit tests use `unittest` (e.g., `python -m unittest train_model_test tracking_workload_test visualize_test -v`, plus `skillcorner_pose_viz/metrics_test.py`).
- **Data & Output Directories:** `raw/` (3.1 GB `.jsonl` pose files), `opendata/` (10 fps tracking & dynamic events CSVs), `.cache/` (line offsets, workload parquets, feature parquets), `model_data/` (`.nc` traces), `visuals/` (PNGs/MP4s).

---

## 2. Match Files & Metadata

| Match ID | Match Details | Date | File Name | Total Frames |
|---|---|---|---|---|
| 1925299 | Brisbane Roar vs. Perth Glory | 2024-12-21 | `raw/1925299.jsonl` | 153,252 (frames 0–153,251) |
| 1996435 | Sydney FC vs. Adelaide United | 2025-02-01 | `raw/1996435.jsonl` | 144,052 (frames 0–144,051) |

*Format:* Each file is a Line-delimited JSON (`.jsonl`) file where each line represents a single broadcast video frame.

---

## 3. Frame Rate & Synchronization with Tracking Data

- Pose dataset (.jsonl) is 25 fps; standard SkillCorner tracking (`opendata/`) is 10 fps; both share the same wall-clock timeline.
- Alignment: `pose_frame = 2.5 * tracking_frame`. Exact alignment when `pose_frame % 5 == 0` (maps to an even-numbered tracking frame).
- The 2D coordinates `(x, y)` in the pose `.jsonl` files are linearly interpolated up to 25 fps from the native 10 fps tracking data.

---

## 4. Coordinate System & Physical Units

- **Units:** All spatial coordinates (`x`, `y`, `z`) are expressed in **metres**.
- **Origin `(0, 0, 0)`:** Pitch center at ground level.
- **X-axis:** Along the pitch length (long axis, typically from $-52.5\text{ m}$ to $+52.5\text{ m}$).
- **Y-axis:** Along the pitch width (short axis, typically from $-34.0\text{ m}$ to $+34.0\text{ m}$).
- **Z-axis (Vertical):**
  - **Player Joints:** Joint `z` is **not** an absolute elevation above the pitch plane. It represents vertical pose geometry relative to the player's centroid/root. Values typically range between ~ -0.1m (foot level) and ~ 1.9m (head level), but negative values can occur due to centroid-relative fitting.
  - **Ball:** Unlike the 10 fps tracking dataset (which is 2D only), `ball_data` here includes a true physical `z` coordinate representing estimated ball elevation in metres above the pitch (observed heights reach up to 13+m during high aerial balls).

---

## 5. JSON Schema & Joint Structure

- **Full record schema (field definitions) and the 29-joint taxonomy (keys, `p90_mae_cm` error table):** see `skillcorner_pose_viz/docs/schema.md` (and `skillcorner_pose_viz/docs/joint_hierarchy.md`).
- Consult `skillcorner_pose_viz/docs/schema.md` when you need exact field types, joint key names, or per-joint accuracy values; it is not needed for most tasks.

---

## 6. Quality & Coverage Statistics (Match 1925299)

- **Total Video Frames:** 153,252
- **Frames with At Least One Pose:** 106,757 (69.7% of match frames)
- **Total Player-Frame Instances:** 4,902,560
- **Player-Frames with Valid Pose:** 1,540,715 (31.4% overall coverage across all 22+ players)
- **Average Visible Players with Pose per Active Frame:** 14.4 players
- **Total Joint Observations:** 44,680,735

---

## 7. Critical Guidelines & Limitations for Agents

1. **Memory Management (Do Not Read Entire Match into Memory at Once):**
   - Each uncompressed `.jsonl` file is $\sim 3.1\text{ GB}$. Parsing all JSON records simultaneously will exhaust memory ($>10\text{ GB}$ in RAM). Use byte-offset seeking (`get_line_offsets` / `load_pose_data`).
2. **Confidence Filtering via `p90_mae_cm`:**
   - Coordinates are reported to millimetre precision in floats, but actual accuracy is bounded by `p90_mae_cm`.
   - Before computing fine-grained joint angles or velocity derivatives on extremities (e.g. ankles, wrists, toes), filter out observations where `p90_mae_cm > threshold` (e.g., discard $>20\text{ cm}$).
3. **Z-axis Elevation Caveat:**
   - Never compute player jump height or vertical distance from pitch plane using joint `z` alone, because `z` is relative to centroid geometry and uncalibrated to pitch terrain elevation.
4. **Pose vs Tracking Misalignment:**
   - 2D player tracking and 3D pose are produced by separate neural models. Slight offsets can exist between the interpolated `(x, y)` bounding-box centroid and the `midHip` joint position.
5. **Handling Undetected Frames:**
   - When `is_detected == false`, `joints` is always `null`.
   - Even when `is_detected == true`, occluded or blurred players may occasionally have `joints == null` (~1% of detected cases).
6. **PyMC / PyTensor on Intel macOS:**
   - Always call `configure_pytensor_compiler()` from `utils.py` before importing `pymc` or `pytensor`. `train_model.py` automatically falls back to pure-Python PyTensor (`py`) + legacy NUTS if `nutpie` / C compilation is unavailable.

---

## 8. Git Command Restriction

**Never run any modification git commands.** Do not execute any repo modifying `git` commands (e.g. `git add`, `git commit`, `git push`, etc.). Leave all version control operations to the user. Only the 2 read-only commands `git status` and `git diff` are allowed.

---

## 9. Package & Script Management

Use `conda` for all package management. Only fall back to using `pip` if a package is not available in conda-forge.
