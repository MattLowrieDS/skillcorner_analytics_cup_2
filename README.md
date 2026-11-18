# SkillCorner Open Data — Body Pose

3D body-pose data derived from broadcast video, released alongside the
[SkillCorner Open Data](https://github.com/SkillCorner/opendata) repository as a
joint initiative between [SkillCorner](https://skillcorner.com) and
[PySport](https://pysport.org/).

> **Initial testing release.** Two matches, published so the community can work
> with the format and tell us what is useful before we consider a wider release.
> Feedback is genuinely wanted — open an issue on the
> [opendata repo](https://github.com/SkillCorner/opendata/issues) or reply in the
> Community tab here.

## What is in here

| File | Match | Size |
|---|---|---|
| `raw/1925299.jsonl.zip` | Brisbane Roar v Perth Glory, 2024-12-21 | 595 MB |
| `raw/1996435.jsonl.zip` | Sydney FC v Adelaide United, 2025-02-01 | 614 MB |

Each archive contains one `.jsonl` file — one JSON object per video frame,
about 3.3 GB uncompressed. Both matches are from the Australian A-League
2024/2025 season (competition edition 870), and **both already have tracking,
dynamic events and phases of play published** in the opendata repo, so pose can
be joined to the rest of the data for the same games.

## Record structure

One object per frame:

```json
{
  "frame": 2438,
  "timestamp": "00:01:36.52",
  "period": 1,
  "ball_data": {"x": 0.35, "y": -22.22, "z": 7.074, "is_detected": true},
  "possession": {"player_id": null, "group": "away team"},
  "image_corners_projection": {"x_top_left": -44.26, "y_top_left": 39.0, "...": "..."},
  "player_data": [
    {
      "player_id": 809166,
      "x": -17.36,
      "y": -22.06,
      "is_detected": true,
      "joints": {
        "lAnkle": {"xyz": [-25.042, 0.86, 0.204], "p90_mae_cm": 12.39},
        "lEar":   {"xyz": [-25.016, 0.815, 1.809], "p90_mae_cm": 9.29},
        "...": "..."
      }
    }
  ]
}
```

Coordinates are in **metres**, origin at the centre of the pitch, x along the
long axis and y along the short axis — the same convention as the tracking data
in the opendata repo.

> **`z` is not a height above the pitch.** It is accurate *relative to the
> player's centroid*, but not necessarily in the pitch coordinate system, so it
> can be negative. Treat it as pose geometry rather than elevation. This will
> improve with future Body Pose enhancements.

Note that `ball_data` also carries `z`, which the 10 fps tracking files do not.

The 2D `x`/`y` positions in this file are the standard tracking positions
**interpolated** up to 25 fps, not native 25 fps measurements.

### The 29 joints

`nose`, `neck`, `lEye`, `rEye`, `lEar`, `rEar`, `lShoulder`, `rShoulder`,
`lElbow`, `rElbow`, `lWrist`, `rWrist`, `lThumb`, `rThumb`, `lPinky`, `rPinky`,
`midHip`, `lHip`, `rHip`, `lKnee`, `rKnee`, `lAnkle`, `rAnkle`, `lHeel`,
`rHeel`, `lBigToe`, `rBigToe`, `lSmallToe`, `rSmallToe`

### `p90_mae_cm`

Every joint carries its own accuracy estimate: the 90th-percentile mean absolute
error in centimetres. Typical values run **7–15 cm**, varying by joint — torso
and head landmarks are more reliable than extremities. Use it to filter: joints
with a high `p90_mae_cm` should not be trusted for fine-grained biomechanics.

This also means positions are reported to millimetre precision but are only
accurate to a handful of centimetres. Do not read more into the decimals than
the error estimate supports.

## Frame rate — read this before joining to tracking

**Pose is 25 fps. The tracking data in the opendata repo is 10 fps.** The frame
numbering differs accordingly: this file runs to frame 153,252 for a match whose
tracking file ends at frame 61,300.

Both cover the same wall-clock time, so:

```
pose_frame = 2.5 * tracking_frame
```

Every **5th pose frame** (a multiple of 5) lands exactly on an **even-numbered
tracking frame**. Those are the frames where pose and tracking align without
interpolation.

## Coverage

Pose is not available for every player in every frame — it requires the player
to be visible and resolvable in the broadcast image. For match 1925299:

| | |
|---|---|
| Frames in file | 153,252 |
| Frames with at least one pose | 106,757 (69.7%) |
| Player-frames total | 4,902,560 |
| Player-frames with pose | 1,540,715 (31.4%) |
| Average players with pose, per frame that has any | 14.4 |
| Total joint observations | 44,680,735 |

A player's `joints` field is `null` when pose could not be resolved for them in
that frame, while their `x`/`y` position may still be present. Expect gaps when
players are off-camera, occluded, or in a crowd.

## Limitations

* Body Pose is only provided for detected players.
* Position on the z-axis is accurate relatively to the player's centroid, but
  not necessarily in the pitch coordinate system. This will come with future
  Body Pose enhancements.
* XY Tracking data and Body Pose are generated separately. This can cause minor
  misalignments between the XY attributes (positions, `is_detected` flag) and
  the Body Pose joints.

## Loading

The archives are large, so download rather than stream:

```python
import json
import zipfile

from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="SkillCorner/opendata-bodypose",
    filename="raw/1925299.jsonl.zip",
    repo_type="dataset",
)

with zipfile.ZipFile(path) as z:
    with z.open("1925299.jsonl") as fh:
        for line in fh:
            frame = json.loads(line)
            for player in frame["player_data"]:
                if player["joints"]:
                    ...  # 29 joints, each with xyz and p90_mae_cm
```

Reading the whole match into memory as JSON is not advisable — process it frame
by frame, or convert the parts you need into a columnar format first.

## Derived per-player workload features

This repo also derives cumulative per-player workload metrics from the
[10 fps tracking data](https://github.com/SkillCorner/opendata) in the
opendata repo, and attaches them to each event row in the feature tables
(`.cache/features/`). Cumulative metrics are attached at the event's
**start frame**; peak acceleration/deceleration, peak smoothed speed,
turning-radius extrema and course-turn speed are computed over the **whole
event window** (`frame_start` → `frame_end`):

| Feature | Definition |
|---|---|
| `cum_total_distance_m` | cumulative distance covered (m), starting at 0 at first detection |
| `cum_min_jog` | cumulative minutes spent at **≤ 14 km/h** |
| `cum_min_run` | cumulative minutes spent at **15–19 km/h** |
| `cum_min_hsr` | cumulative minutes spent at **20–24 km/h** (high-speed running) |
| `cum_min_sprint` | cumulative minutes spent at **≥ 25 km/h** |
| `peak_accel_mps2` | peak tangential acceleration over the event window (m/s²); `nanmax` of the per-frame series |
| `peak_decel_mps2` | peak tangential deceleration over the event window (m/s²), as a positive magnitude (≥ 0); `max(0, -nanmin(...))` |
| `peak_speed_mps` | peak smoothed speed over the event window (m/s); `nanmax` of the per-frame series |
| `min_turn_radius_xy_m` | tightest turning radius over the event window (m); `nanmin` of the per-frame planar radius |
| `max_turn_radius_xy_m` | widest turning radius over the event window (m); `nanmax` of the per-frame planar radius |
| `course_turn_speed_mean_deg_s` | mean absolute angular speed of the course heading over the event window (degrees/s) |
| `course_turn_speed_max_deg_s` | max absolute angular speed of the course heading over the event window (degrees/s) |

The four speed zones are SkillCorner's standard categories and are
end-exclusive (exactly 25 km/h counts as sprinting). Each step of the
extrapolated 10 fps tracking falls into exactly one zone — stillness
(0 m/s) lands in `cum_min_jog`. Step speeds use the same quality filters as
the distance metric: no accumulation across period boundaries, steps spanning
more than 20 frames are skipped, and teleport-like steps (mean speed > 12 m/s)
are rejected.

**Acceleration derivation.** Per valid step a gap-average speed is recorded
(anti-teleport-rejected steps count as missing). The per-player speed series
is smoothed with a centered 5-frame (0.5 s) NaN-aware moving average whose
windows are clipped at run boundaries, so smoothing never bridges invalid
steps, period transitions, detection gaps or substitute baselines. Tangential
acceleration is the first difference of the smoothed speed divided by the
elapsed time (0.1 s per frame for consecutive frames). Individual frames with
|a| > 9 m/s² are treated as outliers and set to missing. Acceleration is
deliberately **not** forward-filled into the frame-indexed lookup — frames
without a valid value remain NaN. Peak deceleration is reported as a
positive magnitude clipped at zero, so `peak_decel_mps2 >= 0` always. Both
peaks are NaN when the event window contains no valid acceleration frames.

**Smoothed speed derivation.** The same smoothed speed series that feeds
acceleration (step speeds smoothed with a centered 5-frame NaN-aware moving
average, windows clipped at run boundaries) is cached per frame as `speed_mps`.
`peak_speed_mps` is the window `nanmax` of that series, in m/s. Like
acceleration it is never forward-filled — frames without a valid step remain
NaN — and it is NaN for an event window with no valid speed frames. Because
the cached series is smoothed, the peak reads slightly under the raw
instantaneous maximum; that is deliberate (robust to single-frame
interpolation artifacts in the extrapolated feed). Note the raw step speeds in
the speed gate (`cum_min_sprint` etc.) are unsmoothed, so zone minutes and
`peak_speed_mps` are not directly comparable at the margin.

**Turning-radius derivation.** Per valid step, the x and y positions are
recorded (rejected teleports are missing). Both axes are smoothed with the
same centered 5-frame NaN-aware moving average, never bridging invalid
frames/period boundaries. Per interior frame, speed `v` and heading `θ` are
derived from the smoothed positions; angular velocity `ω` from the unwrapped
heading differences; and `R = v / |ω|`. R is only computed when `v >= 4.17 m/s`
(15 km/h — the SkillCorner jogging boundary); slower frames carry no reliable
heading information and are NaN. Straight running is also NaN: frames with
`|ω|` below a small numerical floor, or `R > 100 m` (`MAX_TURN_RADIUS_XY_M`),
are treated as non-turns. Radii found at the very edges of a run (where the
smoothing window is clipped rather than full) are discarded to avoid clipped-window artifacts. `min_turn_radius_xy_m` is the tightest genuine turn in the
window; `max_turn_radius_xy_m` is the widest. If an event window contains no
valid turning frames (e.g. a walking/jogging action, or straight-line sprint),
both are NaN. The per-frame series is never forward-filled.

**Course turn speed derivation.** Both turning metrics share one smoothing
pass: per valid step, x and y positions are recorded, smoothed with the
centered 5-frame NaN-aware moving average, and per interior frame `v` and
heading `θ` come from the smoothed positions, `ω` from the unwrapped heading
differences (frames at the very edges of a run, where the smoothing window is
clipped, are discarded). The turning radius above gates on `v >= 4.17 m/s`;
**course turn speed does not gate on speed** — it is the absolute value of
`ω` in degrees/s, computed at all speeds, on the grounds that a stationary
player receiving a pass and turning into a run is a genuine turning effort.
Frames are NaN only where the heading is unreliable (`v < 0.3 m/s`), where
`|ω| > 900°/s` (interpolation-kink artifact), or in runs too short to
difference twice. Straight running legitimately reads 0.0, not NaN. Like the
acceleration and radius series it is never forward-filled.

Note that because the *extrapolated* tracking feed fills undetected frames
with interpolated positions, accelerations and turning metrics are smooth
estimates rather than direct measurements; tight turns in particular will
tend to come out wider than reality.

The per-player frame-indexed series are cached in a single consolidated
Parquet (`.cache/workload/{match_id}_workload.parquet`, one row per
player-frame) and exposed for O(1) lookup:

```python
from tracking_workload import (
    get_cum_distance,
    get_cum_speed_zone_minutes,
    get_peak_accel_decel,
    get_peak_speed_mps,
    get_turn_radius_xy_m,
    get_turn_speed_deg_s,
    get_or_build_workload_tables,
)

root_dir = "."
tables = get_or_build_workload_tables("1996435", root_dir)
dist, zones, accel, speed = tables["distance"], tables["zones"], tables["accel"], tables["speed"]
turn = tables["turn_radius_xy"]
turn_speed = tables["turn_speed_deg_s"]

get_cum_distance(dist, player_id, frame)
# -> cumulative metres at that 10 fps tracking frame

get_cum_speed_zone_minutes(zones, player_id, frame)
# -> {"jog": ..., "run": ..., "hsr": ..., "sprint": ...} minutes at that frame

get_peak_accel_decel(accel, player_id, start_frame, end_frame)
# -> (peak_accel_mps2, peak_decel_mps2) over the window, decel as positive magnitude

get_peak_speed_mps(speed, player_id, start_frame, end_frame)
# -> peak_speed_mps over the window (m/s); NaN when no valid frames

get_turn_radius_xy_m(turn, player_id, start_frame, end_frame)
# -> (min_turn_radius_xy_m, max_turn_radius_xy_m) over the window; NaN pair when no valid turn

get_turn_speed_deg_s(turn_speed, player_id, start_frame, end_frame)
# -> (course_turn_speed_mean_deg_s, course_turn_speed_max_deg_s) over the window
```

The dense acceleration, smoothed-speed, turning-radius and course-turn-speed
arrays are indexed by frame and NaN where undefined (e.g. pre-kickoff,
halftime, or artifact/off-support frames), so windowed lookups use NaN-aware
reductions. Distance and
zone-minute arrays are forward-filled and start at 0.0 before a player's
first detection (substitute baseline). A cached workload file missing
required columns (e.g. an older format) is recomputed and overwritten
automatically.

## Related data

The rest of the open dataset — broadcast tracking, dynamic events, phases of
play and season aggregates for 20 A-League matches — lives at
[github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata),
along with tutorials.

## Licence and credit

MIT, matching the opendata repository.

If you use this data we kindly ask that you credit SkillCorner, and we would
love to hear what you build — tell us on [X/Twitter](https://twitter.com/skillcorner).
