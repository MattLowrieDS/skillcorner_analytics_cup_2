#!/usr/bin/env python3
"""Unit tests for scripts/joint_mae_per_event.py."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import joint_mae_per_event as jme  # noqa: E402


def _make_pose_record(frame: int, players: list[dict]) -> str:
    return json.dumps({"frame": frame, "player_data": players})


def _make_player(
    player_id: int,
    maes: dict[str, float | None] | None,
    is_detected: bool = True,
) -> dict:
    joints = (
        None
        if maes is None
        else {name: {"xyz": [0.0, 0.0, 1.0], "p90_mae_cm": val} for name, val in maes.items()}
    )
    return {
        "player_id": player_id,
        "x": 0.0,
        "y": 0.0,
        "is_detected": is_detected,
        "joints": joints,
    }


class TestJointMaePerEvent(unittest.TestCase):
    def test_tracking_window_to_pose_range(self) -> None:
        # Single-frame event at even tracking frame 2 -> pose_start=5, pose_num_frames=round(2.5)=2 -> [5, 6]
        self.assertEqual(list(jme.tracking_window_to_pose_range(2, 2)), [5, 6])
        # Two-frame event [2, 3] -> pose_start=5, pose_num_frames=5 -> [5, 6, 7, 8, 9]
        self.assertEqual(list(jme.tracking_window_to_pose_range(2, 3)), [5, 6, 7, 8, 9])

    def test_end_to_end_multi_match_overlaps_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            matches_dir = root / "matches"
            raw_dir.mkdir()

            # --- Match 1001 ---
            # Tracking frame 0 -> pose frames [0, 1]
            # Tracking frame 2 -> pose frames [5, 6]
            m1_dir = matches_dir / "1001"
            m1_dir.mkdir(parents=True)
            with (m1_dir / "1001_dynamic_events.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event_type", "frame_start", "frame_end", "player_id"])
                # Player 10: off_ball_run on tracking frame 0 (pose 0, 1)
                w.writerow(["off_ball_run", 0, 0, 10])
                # Duplicate same-event_type overlap on player 10, tracking frame 0 -> must NOT double-count
                w.writerow(["off_ball_run", 0, 0, 10])
                # Player 10: passing_option also on tracking frame 0 -> multi-type overlap, counted in both
                w.writerow(["passing_option", 0, 0, 10])
                # Player 20: player_possession on tracking frame 2 (pose 5, 6)
                w.writerow(["player_possession", 2, 2, 20])

            # Build 8 pose frames (0..7) for match 1001
            m1_frames = [
                # Frame 0: player 10 has joints [10.0, 20.0], bystander 99 has [999.0] (must be ignored)
                _make_pose_record(
                    0,
                    [
                        _make_player(10, {"j1": 10.0, "j2": 20.0}),
                        _make_player(99, {"j1": 999.0}),
                    ],
                ),
                # Frame 1: player 10 undetected (must be skipped)
                _make_pose_record(1, [_make_player(10, {"j1": 500.0}, is_detected=False)]),
                _make_pose_record(2, []),
                _make_pose_record(3, []),
                _make_pose_record(4, []),
                # Frame 5: player 20 has valid joint [4.0] plus a None joint
                _make_pose_record(5, [_make_player(20, {"j1": 4.0, "j2": None})]),
                # Frame 6: player 20 detected but joints=None (occluded -> must be skipped)
                _make_pose_record(6, [_make_player(20, None, is_detected=True)]),
                _make_pose_record(7, []),
            ]
            (raw_dir / "1001.jsonl").write_text("\n".join(m1_frames) + "\n")

            # --- Match 1002 ---
            # Player 30: off_ball_run on tracking frame 0 (pose 0, 1)
            m2_dir = matches_dir / "1002"
            m2_dir.mkdir(parents=True)
            with (m2_dir / "1002_dynamic_events.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event_type", "frame_start", "frame_end", "player_id"])
                w.writerow(["off_ball_run", 0, 0, 30])

            m2_frames = [
                _make_pose_record(0, [_make_player(30, {"j1": 30.0})]),
                _make_pose_record(1, [_make_player(30, {"j1": 40.0, "j2": 100.0})]),
            ]
            (raw_dir / "1002.jsonl").write_text("\n".join(m2_frames) + "\n")

            combined, per_match = jme.compute_mae_by_event(
                match_ids=["1001", "1002"],
                raw_dir=raw_dir,
                matches_dir=matches_dir,
            )

            by_combined = {r["event_type"]: r for r in combined}
            by_match = {(r["match_id"], r["event_type"]): r for r in per_match}

            # Match 1001 off_ball_run: 2 event rows (same-type overlap), [10.0, 20.0] (1 player-frame, 2 joint obs)
            r1 = by_match[("1001", "off_ball_run")]
            self.assertEqual(r1["num_events"], 2)
            self.assertEqual(r1["n_player_frames"], 1)
            self.assertEqual(r1["n_joint_obs"], 2)
            self.assertAlmostEqual(r1["sum_p90_mae_cm"], 30.0)
            self.assertAlmostEqual(r1["mean_p90_mae_cm"], 15.0)
            self.assertAlmostEqual(r1["mean_per_frame_p90_mae_cm"], 30.0)
            self.assertAlmostEqual(r1["median_p90_mae_cm"], 15.0)
            self.assertAlmostEqual(r1["max_p90_mae_cm"], 20.0)

            # Match 1001 passing_option: 1 event row, same player-frame counted in distinct event_type
            r_po = by_match[("1001", "passing_option")]
            self.assertEqual(r_po["num_events"], 1)
            self.assertEqual(r_po["n_player_frames"], 1)
            self.assertEqual(r_po["n_joint_obs"], 2)
            self.assertAlmostEqual(r_po["sum_p90_mae_cm"], 30.0)

            # Match 1001 player_possession: 1 event row, [4.0] (None joint & occluded frame 6 skipped)
            r_pp = by_match[("1001", "player_possession")]
            self.assertEqual(r_pp["num_events"], 1)
            self.assertEqual(r_pp["n_player_frames"], 1)
            self.assertEqual(r_pp["n_joint_obs"], 1)
            self.assertAlmostEqual(r_pp["sum_p90_mae_cm"], 4.0)
            self.assertAlmostEqual(r_pp["median_p90_mae_cm"], 4.0)

            # Combined off_ball_run: 3 event rows total (2 in 1001 + 1 in 1002), [10.0, 20.0, 30.0, 40.0, 100.0]
            # Exact combined median = 30.0 (NOT average of per-match medians 15 and 40 -> 27.5)
            rc = by_combined["off_ball_run"]
            self.assertEqual(rc["num_events"], 3)
            self.assertEqual(rc["n_player_frames"], 3)
            self.assertEqual(rc["n_joint_obs"], 5)
            self.assertAlmostEqual(rc["sum_p90_mae_cm"], 200.0)
            self.assertAlmostEqual(rc["mean_p90_mae_cm"], 40.0)
            self.assertAlmostEqual(rc["mean_per_frame_p90_mae_cm"], 200.0 / 3.0)
            self.assertAlmostEqual(rc["median_p90_mae_cm"], 30.0)
            self.assertAlmostEqual(rc["max_p90_mae_cm"], 100.0)

            # Verify table formatting includes num_events right of event_type, avg_per_frame_cm last,
            # and prefixes the lowest value(s) in each numeric column with "* "
            table_str = jme.format_table(combined, include_match_id=False)
            header_cols = table_str.splitlines()[0].split()
            self.assertEqual(header_cols[0], "event_type")
            self.assertEqual(header_cols[1], "num_events")
            self.assertEqual(header_cols[-1], "avg_per_frame_cm")
            # passing_option & player_possession tie for lowest num_events (1) and player_frames (1),
            # and player_possession also has lowest joint_obs (1) -> 5 occurrences of "* 1 "
            self.assertEqual(table_str.count("* 1 "), 5)
            # player_possession has the single lowest sum_cm (4.00), mean_cm (4.0000), etc.
            self.assertIn("* 4.00", table_str)
            self.assertIn("* 4.0000", table_str)

            # Verify CSV export
            out_csv = root / "out.csv"
            jme.write_csv(out_csv, combined, per_match)
            with out_csv.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), len(combined) + len(per_match))
            self.assertEqual(rows[0]["match_id"], "ALL")
            self.assertEqual(rows[0]["event_type"], "off_ball_run")
            self.assertEqual(int(rows[0]["num_events"]), 3)
            self.assertAlmostEqual(float(rows[0]["mean_per_frame_p90_mae_cm"]), 200.0 / 3.0)
            self.assertAlmostEqual(float(rows[0]["median_p90_mae_cm"]), 30.0)

    def test_frame_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = root / "bad.jsonl"
            jsonl_path.write_text(_make_pose_record(99, []) + "\n")
            with self.assertRaises(ValueError):
                jme.collect_match_mae(jsonl_path, {0: {10: {"off_ball_run"}}})


if __name__ == "__main__":
    unittest.main()
