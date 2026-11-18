"""
Basic sanity unit tests for tracking_workload.py.

Run with: python3 -m unittest tracking_workload_test -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

import tracking_workload as tw

MATCH_ID = "9999999"


# ---------------------------------------------------------------------------
# Synthetic tracking fixture
# ---------------------------------------------------------------------------

def _player_pos(frame: int):
    """Resolve (x, y, present) for each synthetic player at a frame.

    Player 1001: starts frame 10, moves +1 m/frame in x (10 m/s => 36 km/h,
        sprint zone). At frame 15 jumps +3 m (30 m/s) — an anti-teleport
        rejection. Resumes +1 m/frame afterwards.
    Player 1002: starts frame 10, stationary at (50, 50).
    Player 1003: substitute, first appears frame 20, stationary at (-20, -20).
    """
    if frame < 10:
        return []
    players = []
    if frame <= 44:
        if frame <= 14:
            x = float(frame - 10)
        elif frame == 15:
            x = 4.0 + 3.0  # teleport step from frame 14 (x = 4.0)
        else:
            x = 7.0 + float(frame - 15)
        players.append({"x": x, "y": 0.0, "player_id": 1001, "is_detected": True})
        players.append({"x": 50.0, "y": 50.0, "player_id": 1002, "is_detected": True})
    if frame >= 20 and frame <= 44:
        players.append({"x": -20.0, "y": -20.0, "player_id": 1003, "is_detected": True})
    return players


def _period(frame: int):
    if 10 <= frame <= 34:
        return 1
    if 35 <= frame <= 39:
        return None  # dead play / halftime
    if 40 <= frame <= 44:
        return 2
    return None


def _frame_obj(frame: int):
    period = _period(frame)
    return {
        "frame": frame,
        "period": period,
        "ball_data": {"x": None, "y": None, "z": None, "is_detected": None},
        "possession": {"player_id": None, "group": None},
        "player_data": _player_pos(frame) if period in (1, 2) else [],
    }


def _write_synthetic_match(root_dir: Path, match_id: str = MATCH_ID, last_frame: int = 44):
    match_dir = root_dir / "opendata" / "data" / "matches" / match_id
    match_dir.mkdir(parents=True, exist_ok=True)
    path = match_dir / f"{match_id}_tracking_extrapolated.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for frame in range(last_frame + 1):
            f.write(json.dumps(_frame_obj(frame)) + "\n")
    return str(path)


class TrackingWorkloadTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.tracking_path = _write_synthetic_match(self.root)
        self.tables = tw.get_or_build_workload_tables(
            MATCH_ID,
            root_dir=str(self.root),
            cache_dir=self._tmp.name,  # absolute path; os.path.join passes it through
        )


# ---------------------------------------------------------------------------
# _zone_of
# ---------------------------------------------------------------------------

class ZoneOfTest(unittest.TestCase):
    def _kmh(self, kmh):
        return kmh / 3.6

    def test_zone_boundaries_end_exclusive(self):
        self.assertEqual(tw._zone_of(0.0), 0)
        self.assertEqual(tw._zone_of(self._kmh(14.9)), 0)
        self.assertEqual(tw._zone_of(self._kmh(15.0)), 1)  # run starts at 15
        self.assertEqual(tw._zone_of(self._kmh(19.9)), 1)
        self.assertEqual(tw._zone_of(self._kmh(20.0)), 2)  # hsr starts at 20
        self.assertEqual(tw._zone_of(self._kmh(24.9)), 2)
        self.assertEqual(tw._zone_of(self._kmh(25.0)), 3)  # sprint starts at 25
        self.assertEqual(tw._zone_of(self._kmh(40.0)), 3)

    def test_stillness_is_jog(self):
        self.assertEqual(tw._zone_of(0.0), 0)


# ---------------------------------------------------------------------------
# _turn_xy_series
# ---------------------------------------------------------------------------

def _arc_positions(R_true, v_mps, size, dropout=()):
    omega = v_mps / R_true
    theta = np.arange(size) * (omega * 0.1)
    xs = R_true * np.cos(theta)
    ys = R_true * np.sin(theta)
    return [
        (f, float(xs[f]), float(ys[f]))
        for f in range(size)
        if f not in dropout
    ]


class TurnRadiusSeriesTest(unittest.TestCase):
    def _radius(self, positions, size, **kwargs):
        radius, _ = tw._turn_xy_series(positions, size,
                                       min_speed_to_calc_turn_mps=4.17,
                                       **kwargs)
        return radius

    def test_constant_arc_recovers_radius(self):
        positions = _arc_positions(R_true=5.0, v_mps=5.0, size=120)
        out = self._radius(positions, 120)
        self.assertEqual(out.shape, (120,))
        valid = out[~np.isnan(out)]
        self.assertGreater(valid.size, 90)  # most frames should be measured
        np.testing.assert_allclose(valid, 5.0, rtol=0.05)  # 5-frame MA bias

    def test_below_speed_gate_all_nan(self):
        positions = _arc_positions(R_true=5.0, v_mps=2.0, size=120)
        out = self._radius(positions, 120)
        self.assertTrue(np.all(np.isnan(out)))

    def test_straight_line_all_nan(self):
        positions = [(f, float(f) * 0.6, 0.0) for f in range(120)]
        out = self._radius(positions, 120)
        self.assertTrue(np.all(np.isnan(out)))

    def test_radius_cap_marks_straight_nan(self):
        # 150 m radius: above MAX_TURN_RADIUS_XY_M — treated as straight.
        positions = _arc_positions(R_true=150.0, v_mps=5.0, size=120)
        out = self._radius(positions, 120)
        self.assertTrue(np.all(np.isnan(out)))

    def test_invalid_frames_break_runs(self):
        positions = _arc_positions(R_true=5.0, v_mps=5.0, size=120,
                                   dropout=(50, 51, 52))
        out = self._radius(positions, 120)
        self.assertTrue(np.isnan(out[50]))
        self.assertTrue(np.isnan(out[51]))
        self.assertTrue(np.isnan(out[52]))
        self.assertTrue(np.isnan(out[49]))
        self.assertTrue(np.isnan(out[53]))
        # Runs away from the gap still recover the radius.
        self.assertAlmostEqual(np.nanmedian(out[20:45]), 5.0, delta=0.5)

    def test_too_few_points_all_nan(self):
        radius, speed = tw._turn_xy_series([(0, 0.0, 0.0), (3, 1.0, 0.0)],
                                           size=10,
                                           min_speed_to_calc_turn_mps=4.17)
        self.assertTrue(np.all(np.isnan(radius)))
        self.assertTrue(np.all(np.isnan(speed)))

    def test_turn_speed_constant_arc(self):
        # R=5 m at 5 m/s => omega = 1 rad/s = 57.296 deg/s, constant.
        positions = _arc_positions(R_true=5.0, v_mps=5.0, size=120)
        _, speed = tw._turn_xy_series(positions, size=120,
                                      min_speed_to_calc_turn_mps=4.17)
        valid = speed[~np.isnan(speed)]
        self.assertGreater(valid.size, 90)
        np.testing.assert_allclose(valid, 180.0 / np.pi, atol=1e-9)  # 1 rad/s

    def test_turn_speed_no_jog_gate(self):
        # Speed gate must NOT apply to turn speed: a slow arc (2 m/s < 4.17)
        # still registers rotation.
        positions = _arc_positions(R_true=3.0, v_mps=2.0, size=120)
        _, speed = tw._turn_xy_series(positions, size=120,
                                      min_speed_to_calc_turn_mps=4.17)
        valid = speed[~np.isnan(speed)]
        self.assertGreater(valid.size, 90)
        # omega = 2/3 rad/s = 38.2 deg/s
        np.testing.assert_allclose(valid, 2.0 / 3.0 * 180.0 / np.pi, atol=1e-6)

    def test_turn_speed_straight_zero_not_nan(self):
        positions = [(f, float(f) * 0.6, 0.0) for f in range(120)]
        _, speed = tw._turn_xy_series(positions, size=120,
                                      min_speed_to_calc_turn_mps=4.17)
        self.assertFalse(np.any(np.isnan(speed[5:-5])))
        np.testing.assert_allclose(speed[5:-5], 0.0, atol=1e-9)

    def test_turn_speed_below_floor_nan(self):
        # Sub-0.3 m/s crawl: heading unreliable -> NaN.
        positions = _arc_positions(R_true=5.0, v_mps=0.1, size=120)
        _, speed = tw._turn_xy_series(positions, size=120,
                                      min_speed_to_calc_turn_mps=4.17)
        self.assertTrue(np.all(np.isnan(speed)))

    def test_turn_speed_artifact_cap_nan(self):
        # Absurd zig-zag (heading flips every frame): with a low cap the
        # artifact frames are dropped to NaN.
        positions = []
        for i in range(30):
            positions.append((i, i * 0.5, 0.0 if i % 2 == 0 else 2.0))
        _, speed = tw._turn_xy_series(positions, size=30,
                                      min_speed_to_calc_turn_mps=4.17,
                                      max_turn_speed_deg_s=100.0)
        self.assertTrue(np.all(np.isnan(speed[5:-5])))
        # With a generous cap the zig-zag registers instead of NaNing everything.
        _, speed2 = tw._turn_xy_series(positions, size=30,
                                       min_speed_to_calc_turn_mps=4.17,
                                       max_turn_speed_deg_s=10000.0)
        self.assertGreater(np.sum(~np.isnan(speed2[5:-5])), 0)


# ---------------------------------------------------------------------------
# _tracking_path
# ---------------------------------------------------------------------------

class TrackingPathTest(unittest.TestCase):
    def test_shape(self):
        path = tw._tracking_path("/data", "123")
        self.assertEqual(
            path,
            os.path.join(
                "/data", "opendata", "data", "matches", "123", "123_tracking_extrapolated.jsonl"
            ),
        )


# ---------------------------------------------------------------------------
# _accel_series
# ---------------------------------------------------------------------------

class AccelSeriesTest(unittest.TestCase):
    def test_constant_acceleration(self):
        # Ramp v = 0.1 m/s per frame (1 m/s^2 at 10 fps); interior => a == 1.0.
        step_list = [(f, 0.1 * f) for f in range(30)]
        out = tw._accel_series(step_list, size=30, max_accel_mps2=9.0)
        self.assertEqual(out.shape, (30,))
        interior = out[5:-5]
        np.testing.assert_allclose(interior, 1.0, atol=1e-9)

    def test_constant_speed_gives_zero_acceleration(self):
        step_list = [(f, 8.0) for f in range(10, 40)]
        out = tw._accel_series(step_list, size=40, max_accel_mps2=9.0)
        np.testing.assert_allclose(out[12:], 0.0, atol=1e-9)

    def test_nan_step_breaks_run(self):
        step_list = [(f, 5.0) for f in range(10)]
        step_list[5] = (5, float("nan"))  # anti-teleport rejection marker
        out = tw._accel_series(step_list, size=20, max_accel_mps2=9.0)
        self.assertTrue(np.isnan(out[5]))
        # First frame of the post-gap run carries no acceleration.
        self.assertTrue(np.isnan(out[6]))

    def test_outlier_cap_sets_nan(self):
        # With a tight cap even a mild ramp is flagged as an outlier.
        step_list = [(f, 0.5 * f) for f in range(20)]
        out = tw._accel_series(step_list, size=20, max_accel_mps2=1.0)
        self.assertTrue(np.isnan(out[1]))
        # With a generous cap nothing is flagged.
        out = tw._accel_series(step_list, size=20, max_accel_mps2=50.0)
        self.assertFalse(np.all(np.isnan(out[1:])))

    def test_too_few_steps_all_nan(self):
        out = tw._accel_series([(3, 1.0)], size=10, max_accel_mps2=9.0)
        self.assertTrue(np.all(np.isnan(out)))


# ---------------------------------------------------------------------------
# compute_match_workload (end-to-end on the synthetic match)
# ---------------------------------------------------------------------------

class ComputeMatchWorkloadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tracking_path = _write_synthetic_match(Path(self._tmp.name))
        self.df = tw.compute_match_workload(self.tracking_path, MATCH_ID)

    def test_schema(self):
        self.assertEqual(list(self.df.columns), list(tw.WORKLOAD_COLUMNS))

    def test_first_detection_starts_at_zero(self):
        row = self.df.filter(
            (pl.col("player_id") == 1001) & (pl.col("frame") == 10)
        )
        self.assertEqual(row["cum_total_distance_m"][0], 0.0)
        self.assertEqual(row["cum_min_sprint"][0], 0.0)

    def test_teleport_step_rejected_from_distance(self):
        # 24 steps between frame 10 and 34, one rejected as teleport.
        row = self.df.filter(
            (pl.col("player_id") == 1001) & (pl.col("frame") == 34)
        )
        self.assertAlmostEqual(row["cum_total_distance_m"][0], 23.0, places=6)

    def test_zone_minutes_accumulate_in_sprint(self):
        row = self.df.filter(
            (pl.col("player_id") == 1001) & (pl.col("frame") == 34)
        )
        self.assertAlmostEqual(row["cum_min_sprint"][0], 23 * 0.1 / 60.0, places=6)
        self.assertEqual(row["cum_min_jog"][0], 0.0)

    def test_stationary_player_distance_and_jog(self):
        row = self.df.filter(
            (pl.col("player_id") == 1002) & (pl.col("frame") == 34)
        )
        self.assertEqual(row["cum_total_distance_m"][0], 0.0)
        # 24 steps of stillness, each 0.1 s -> 0.04 min in the jog zone.
        self.assertAlmostEqual(row["cum_min_jog"][0], 24 * 0.1 / 60.0, places=6)

    def test_no_distance_bridge_across_periods(self):
        p1_end = self.df.filter(
            (pl.col("player_id") == 1001) & (pl.col("frame") == 34)
        )["cum_total_distance_m"][0]
        p2_first = self.df.filter(
            (pl.col("player_id") == 1001) & (pl.col("frame") == 40)
        )["cum_total_distance_m"][0]
        self.assertEqual(p1_end, p2_first)

    def test_substitute_baseline(self):
        path3 = self.df.filter(pl.col("player_id") == 1003)
        self.assertEqual(int(path3["frame"].min()), 20)
        row = self.df.filter(
            (pl.col("player_id") == 1003) & (pl.col("frame") == 20)
        )
        self.assertEqual(row["cum_total_distance_m"][0], 0.0)

    def test_constant_speed_zero_acceleration(self):
        rows = self.df.filter(pl.col("player_id") == 1002).drop_nans()
        np.testing.assert_allclose(rows["accel_mps2"].to_numpy(), 0.0, atol=1e-9)
        np.testing.assert_allclose(rows["speed_mps"].to_numpy(), 0.0, atol=1e-9)

    def test_smoothed_speed_cached(self):
        # Player 1001 advances +1 m/frame (10 m/s) except at the teleport
        # frame 15 (anti-teleport rejection) — NaN there, ~10 elsewhere.
        rows = self.df.filter(pl.col("player_id") == 1001)
        by_frame = dict(zip(rows["frame"].to_list(), rows["speed_mps"].to_list()))
        self.assertTrue(np.isnan(by_frame[10]))  # no step yet at first detection
        self.assertTrue(np.isnan(by_frame[15]))  # anti-teleport rejection
        self.assertAlmostEqual(by_frame[12], 10.0, places=6)
        self.assertAlmostEqual(by_frame[20], 10.0, places=6)
        self.assertAlmostEqual(by_frame[42], 10.0, places=6)  # period 2
        # Player 1003 (substitute): stationary, NaN at first detection.
        rows3 = self.df.filter(pl.col("player_id") == 1003)
        by_frame3 = dict(zip(rows3["frame"].to_list(), rows3["speed_mps"].to_list()))
        self.assertTrue(np.isnan(by_frame3[20]))
        self.assertEqual(by_frame3[25], 0.0)

    def test_accel_nan_before_first_detection(self):
        rows = self.df.filter(
            (pl.col("player_id") == 1003) & (pl.col("frame") < 21)
        )
        self.assertTrue(rows["accel_mps2"].is_nan().all())

    def test_synthetic_straight_line_players_turn_radius_nan(self):
        # 1001 runs straight (+x), 1002/1003 are stationary: no valid turns.
        rows = self.df.filter(pl.col("player_id").is_in([1001, 1002, 1003]))
        self.assertTrue(rows["turn_radius_xy_m"].is_nan().all())


# ---------------------------------------------------------------------------
# Dense lookup builders
# ---------------------------------------------------------------------------

class DenseLookupTest(unittest.TestCase):
    def _mini_df(self):
        # Player 7: detected frames 5 (dist 10, zones jog=1) and 8 (dist 30).
        # Frame 7 missing -> forward-filled.
        return pl.DataFrame(
            {
                "match_id": ["m", "m"],
                "player_id": [7, 7],
                "frame": [5, 8],
                "period": [1, 1],
                "cum_total_distance_m": [10.0, 30.0],
                "cum_min_jog": [1.0, 2.0],
                "cum_min_run": [0.0, 0.5],
                "cum_min_hsr": [0.0, 0.0],
                "cum_min_sprint": [0.0, 0.0],
                "accel_mps2": [0.5, np.nan],
                "speed_mps": [9.5, np.nan],
                "turn_radius_xy_m": [0.75, 12.0],
                "turn_speed_deg_s": [30.0, np.nan],
            }
        )

    def test_distance_lookup_baseline_and_ffill(self):
        lookup = tw._dense_distance_lookup(self._mini_df(), size=10)
        arr = lookup[7]
        self.assertTrue(np.all(arr[:5] == 0.0))  # pre-first-detection baseline
        self.assertEqual(arr[5], 10.0)
        self.assertEqual(arr[7], 10.0)  # forward-filled
        self.assertEqual(arr[8], 30.0)
        self.assertEqual(arr[9], 30.0)

    def test_zone_lookup_baseline_and_ffill(self):
        lookup = tw._dense_zone_lookup(self._mini_df(), size=10, n_zones=4)
        arr = lookup[7]
        self.assertEqual(arr.shape, (10, 4))
        self.assertTrue(np.all(arr[:5] == 0.0))
        np.testing.assert_allclose(arr[7], [1.0, 0.0, 0.0, 0.0])  # ffill
        np.testing.assert_allclose(arr[9], [2.0, 0.5, 0.0, 0.0])

    def test_accel_lookup_not_forward_filled(self):
        lookup = tw._dense_accel_lookup(self._mini_df(), size=10)
        arr = lookup[7]
        self.assertEqual(arr[5], 0.5)
        self.assertTrue(np.isnan(arr[6]))  # undetected frame stays NaN
        self.assertTrue(np.isnan(arr[8]))  # NaN stored value stays NaN

    def test_turn_radius_xy_lookup_not_forward_filled(self):
        lookup = tw._dense_turn_radius_xy_lookup(self._mini_df(), size=10)
        arr = lookup[7]
        self.assertEqual(arr[5], 0.75)
        self.assertTrue(np.isnan(arr[6]))  # undetected frame stays NaN
        self.assertEqual(arr[8], 12.0)

    def test_turn_speed_deg_s_lookup_not_forward_filled(self):
        lookup = tw._dense_turn_speed_deg_s_lookup(self._mini_df(), size=10)
        arr = lookup[7]
        self.assertEqual(arr[5], 30.0)
        self.assertTrue(np.isnan(arr[6]))  # undetected frame stays NaN
        self.assertTrue(np.isnan(arr[8]))  # NaN stored value stays NaN

    def test_speed_mps_lookup_not_forward_filled(self):
        lookup = tw._dense_speed_mps_lookup(self._mini_df(), size=10)
        arr = lookup[7]
        self.assertEqual(arr[5], 9.5)
        self.assertTrue(np.isnan(arr[6]))  # undetected frame stays NaN
        self.assertTrue(np.isnan(arr[8]))  # NaN stored value stays NaN


# ---------------------------------------------------------------------------
# Point lookup helpers
# ---------------------------------------------------------------------------

class PointLookupTest(unittest.TestCase):
    def test_get_cum_distance(self):
        lookup = {1: np.array([0.0, 5.0, 10.0])}
        self.assertTrue(np.isnan(tw.get_cum_distance(lookup, 999, 2)))
        self.assertTrue(np.isnan(tw.get_cum_distance(lookup, 1, 0)))
        self.assertEqual(tw.get_cum_distance(lookup, 1, 2), 10.0)
        self.assertEqual(tw.get_cum_distance(lookup, 1, 99), 10.0)  # clamp

    def test_get_cum_speed_zone_minutes(self):
        lookup = {1: np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]])}
        result = tw.get_cum_speed_zone_minutes(lookup, 1, 1)
        self.assertEqual(result, {"jog": 1.0, "run": 2.0, "hsr": 3.0, "sprint": 4.0})
        missing = tw.get_cum_speed_zone_minutes(lookup, 999, 1)
        self.assertTrue(all(np.isnan(v) for v in missing.values()))
        zero_frame = tw.get_cum_speed_zone_minutes(lookup, 1, 0)
        self.assertTrue(all(np.isnan(v) for v in zero_frame.values()))
        clamped = tw.get_cum_speed_zone_minutes(lookup, 1, 99)
        self.assertEqual(clamped, result)  # frame beyond array clamps to last

    def test_get_peak_accel_decel(self):
        lookup = {1: np.array([1.0, 2.0, -3.0, np.nan, 5.0])}
        peak_accel, peak_decel = tw.get_peak_accel_decel(lookup, 1, 0, 4)
        self.assertEqual(peak_accel, 5.0)
        self.assertEqual(peak_decel, 3.0)
        # Window beyond array length clamps.
        peak_accel, _ = tw.get_peak_accel_decel(lookup, 1, 0, 999)
        self.assertEqual(peak_accel, 5.0)
        # All-positive window: no deceleration -> clipped to 0.0.
        _, peak_decel = tw.get_peak_accel_decel(lookup, 1, 0, 1)
        self.assertEqual(peak_decel, 0.0)
        # Missing player / all-NaN window -> NaN pair.
        for pid, s, e in [(999, 0, 4), (1, 3, 3)]:
            pa, pd_ = tw.get_peak_accel_decel(lookup, pid, s, e)
            self.assertTrue(np.isnan(pa))
            self.assertTrue(np.isnan(pd_))

    def test_get_peak_speed_mps(self):
        lookup = {1: np.array([1.0, 9.5, 11.25, np.nan, 6.0])}
        self.assertEqual(tw.get_peak_speed_mps(lookup, 1, 0, 4), 11.25)
        # Partial NaN window still finds the peak of the valid frames.
        self.assertEqual(tw.get_peak_speed_mps(lookup, 1, 3, 4), 6.0)
        # Window beyond array length clamps.
        self.assertEqual(tw.get_peak_speed_mps(lookup, 1, 0, 999), 11.25)
        # Missing player / all-NaN window / empty window -> NaN.
        self.assertTrue(np.isnan(tw.get_peak_speed_mps(lookup, 999, 0, 4)))
        self.assertTrue(np.isnan(tw.get_peak_speed_mps(lookup, 1, 3, 3)))
        self.assertTrue(np.isnan(tw.get_peak_speed_mps(lookup, 1, 5, 2)))

    def test_get_turn_radius_xy_m(self):
        lookup = {1: np.array([np.nan, 30.0, np.nan, 3.0, 80.0])}
        lo, hi = tw.get_turn_radius_xy_m(lookup, 1, 0, 4)
        self.assertEqual(lo, 3.0)
        self.assertEqual(hi, 80.0)
        # Missing player -> NaN pair.
        lo, hi = tw.get_turn_radius_xy_m(lookup, 999, 0, 4)
        self.assertTrue(np.isnan(lo) and np.isnan(hi))
        # All-NaN window -> NaN pair (frame 0 is NaN in the fixture).
        lo, hi = tw.get_turn_radius_xy_m(lookup, 1, 0, 0)
        self.assertTrue(np.isnan(lo) and np.isnan(hi))
        # Window beyond array clamps.
        lo, hi = tw.get_turn_radius_xy_m(lookup, 1, 0, 999)
        self.assertEqual((lo, hi), (3.0, 80.0))

    def test_get_turn_speed_deg_s(self):
        lookup = {1: np.array([np.nan, 10.0, 30.0, np.nan, 20.0])}
        mean, mx = tw.get_turn_speed_deg_s(lookup, 1, 0, 4)
        self.assertAlmostEqual(mean, 20.0)
        self.assertEqual(mx, 30.0)
        # Missing player -> NaN pair.
        mean, mx = tw.get_turn_speed_deg_s(lookup, 999, 0, 4)
        self.assertTrue(np.isnan(mean) and np.isnan(mx))
        # All-NaN window -> NaN pair (frame 0 is NaN).
        mean, mx = tw.get_turn_speed_deg_s(lookup, 1, 0, 0)
        self.assertTrue(np.isnan(mean) and np.isnan(mx))
        # Window beyond array clamps.
        mean, mx = tw.get_turn_speed_deg_s(lookup, 1, 0, 999)
        self.assertAlmostEqual(mean, 20.0)
        self.assertEqual(mx, 30.0)


# ---------------------------------------------------------------------------
# get_or_build_workload_tables (caching + wrappers)
# ---------------------------------------------------------------------------

class WorkloadCacheTest(TrackingWorkloadTestCase):
    def test_build_cache_and_reload(self):
        distance = self.tables["distance"]
        zones = self.tables["zones"]
        accel = self.tables["accel"]
        speed = self.tables["speed"]
        turn_radius_xy = self.tables["turn_radius_xy"]
        turn_speed_deg_s = self.tables["turn_speed_deg_s"]
        self.assertEqual(set(distance), {1001, 1002, 1003})
        self.assertIn("turn_radius_xy", self.tables)
        self.assertIn("turn_speed_deg_s", self.tables)
        self.assertIn("speed", self.tables)
        # Straight-line player 1001: speeds are 10 m/s except at the
        # teleport frame 15 (NaN) and pre-first-detection frames.
        self.assertTrue(np.isnan(speed[1001][10]))
        self.assertTrue(np.isnan(speed[1001][15]))
        self.assertAlmostEqual(speed[1001][12], 10.0, places=6)
        self.assertAlmostEqual(speed[1001][42], 10.0, places=6)
        self.assertTrue(np.all(speed[1002][11:35] == 0.0))  # period 1
        self.assertTrue(np.all(speed[1002][41:] == 0.0))    # period 2
        self.assertTrue(np.isnan(speed[1002][40]))          # no step after period reset
        # Stationary substitute: NaN at first detection, 0.0 afterwards.
        self.assertTrue(np.isnan(speed[1003][20]))
        self.assertEqual(speed[1003][25], 0.0)
        # 33 frames side (0..44) dense arrays, indexed by frame.
        arr = distance[1001]
        self.assertEqual(arr.shape, (45,))
        self.assertEqual(arr[9], 0.0)  # before first detection
        self.assertAlmostEqual(arr[34], 23.0, places=6)
        self.assertEqual(zones[1001].shape, (45, 4))
        # Straight-line players: no measurable turn radius anywhere,
        # but the course runs straight => turn speed is 0, not NaN.
        self.assertTrue(np.all(np.isnan(turn_radius_xy[1001])))
        valid_speed = turn_speed_deg_s[1001][~np.isnan(turn_speed_deg_s[1001])]
        self.assertGreater(valid_speed.size, 0)
        np.testing.assert_allclose(valid_speed, 0.0, atol=1e-9)
        self.assertTrue(np.isnan(accel[1003][:21]).all())
        # Accel must not be forward-filled.
        self.assertTrue(np.isnan(accel[1001][6]))  # pre-first-detection frame

        # Cache file exists with the consolidated schema.
        cache_path = os.path.join(self._tmp.name, f"{MATCH_ID}_workload.parquet")
        self.assertTrue(os.path.exists(cache_path))
        cached = pl.read_parquet(cache_path)
        self.assertEqual(list(cached.columns), list(tw.WORKLOAD_COLUMNS))

        # Second call hits the cache and returns identical values.
        reloaded = tw.get_or_build_workload_tables(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        np.testing.assert_allclose(reloaded["distance"][1001], arr)

        # force_rebuild recomputes and returns the same values.
        rebuilt = tw.get_or_build_workload_tables(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name, force_rebuild=True
        )
        np.testing.assert_allclose(rebuilt["distance"][1001], arr)

    def test_legacy_format_cache_is_recomputed(self):
        # Write a legacy-style parquet without accel_mps2/speed_mps -> must be rebuilt.
        p = pl.DataFrame(
            {
                "match_id": ["m"],
                "player_id": [1],
                "frame": [0],
                "period": [1],
                "cum_total_distance_m": [0.0],
                "cum_min_jog": [0.0],
                "cum_min_run": [0.0],
                "cum_min_hsr": [0.0],
                "cum_min_sprint": [0.0],
            }
        )
        cache_path = os.path.join(self._tmp.name, f"{MATCH_ID}_workload.parquet")
        p.write_parquet(cache_path)
        tables = tw.get_or_build_workload_tables(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        self.assertIn("accel", tables)
        self.assertIn("speed", tables)
        self.assertIn("turn_radius_xy", tables)
        self.assertIn("turn_speed_deg_s", tables)
        self.assertIn(1001, tables["accel"])  # recomputed from tracking jsonl
        self.assertIn(1001, tables["speed"])
        self.assertIn(1001, tables["turn_radius_xy"])
        self.assertIn(1001, tables["turn_speed_deg_s"])

    def test_wrappers_match_unified_tables(self):
        wrapper_dist = tw.get_or_build_cumulative_distance_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        wrapper_zones = tw.get_or_build_speed_zone_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        wrapper_accel = tw.get_or_build_acceleration_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        wrapper_speed_mps = tw.get_or_build_speed_mps_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        wrapper_turn = tw.get_or_build_turn_radius_xy_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        wrapper_speed = tw.get_or_build_turn_speed_deg_s_table(
            MATCH_ID, root_dir=str(self.root), cache_dir=self._tmp.name
        )
        np.testing.assert_allclose(wrapper_dist[1001], self.tables["distance"][1001])
        np.testing.assert_allclose(wrapper_zones[1001], self.tables["zones"][1001])
        np.testing.assert_allclose(
            wrapper_accel[1001], self.tables["accel"][1001], equal_nan=True
        )
        np.testing.assert_allclose(
            wrapper_speed_mps[1001], self.tables["speed"][1001], equal_nan=True
        )
        np.testing.assert_allclose(
            wrapper_turn[1001], self.tables["turn_radius_xy"][1001], equal_nan=True
        )
        np.testing.assert_allclose(
            wrapper_speed[1001], self.tables["turn_speed_deg_s"][1001], equal_nan=True
        )


if __name__ == "__main__":
    unittest.main()
