#!/usr/bin/env python3
"""Unit tests for scripts/speed_per_event.py."""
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

import speed_per_event as spe  # noqa: E402


def _make_tracking_frame(
    frame: int,
    period: int | None,
    players: list[dict],
) -> str:
    return json.dumps({"frame": frame, "period": period, "player_data": players})


class TestSpeedPerEvent(unittest.TestCase):
    def test_end_to_end_speed_filtering_overlaps_and_combined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            matches_dir = Path(tmp)

            # --- Match 1001 ---
            m1_dir = matches_dir / "1001"
            m1_dir.mkdir(parents=True)
            with (m1_dir / "1001_dynamic_events.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event_type", "frame_start", "frame_end", "player_id"])
                # Player 10: off_ball_run at frames [1, 2]
                w.writerow(["off_ball_run", 1, 2, 10])
                # Duplicate same-event_type overlap on player 10 at frame 2 -> must NOT double-count frame 2
                w.writerow(["off_ball_run", 2, 2, 10])
                # Player 10: passing_option at frame 1 -> multi-type overlap, counted in both
                w.writerow(["passing_option", 1, 1, 10])
                # Player 20: player_possession at frame 4 (after period change -> no speed) and frame 5
                w.writerow(["player_possession", 4, 5, 20])

            # 10 fps -> dt = 0.1s per frame
            m1_frames = [
                # Frame 0: period 1 baseline
                _make_tracking_frame(
                    0,
                    1,
                    [
                        {"player_id": 10, "x": 0.0, "y": 0.0},
                        {"player_id": 20, "x": 0.0, "y": 0.0},
                        {"player_id": 99, "x": 0.0, "y": 0.0},
                    ],
                ),
                # Frame 1: player 10 moves 0.5 m -> 5.0 m/s; bystander 99 moves 1.0 m (ignored)
                _make_tracking_frame(
                    1,
                    1,
                    [
                        {"player_id": 10, "x": 0.5, "y": 0.0},
                        {"player_id": 99, "x": 1.0, "y": 0.0},
                    ],
                ),
                # Frame 2: player 10 moves 0.7 m -> 7.0 m/s
                _make_tracking_frame(2, 1, [{"player_id": 10, "x": 1.2, "y": 0.0}]),
                # Frame 3: halftime (period None) -> resets prev_state
                _make_tracking_frame(3, None, []),
                # Frame 4: period 2 starts -> first frame after reset has no prev_xy
                _make_tracking_frame(4, 2, [{"player_id": 20, "x": 10.0, "y": 0.0}]),
                # Frame 5: player 20 moves 0.3 m -> 3.0 m/s
                _make_tracking_frame(5, 2, [{"player_id": 20, "x": 10.3, "y": 0.0}]),
            ]
            (m1_dir / "1001_tracking_extrapolated.jsonl").write_text("\n".join(m1_frames) + "\n")

            # --- Match 1002 ---
            m2_dir = matches_dir / "1002"
            m2_dir.mkdir(parents=True)
            with (m2_dir / "1002_dynamic_events.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event_type", "frame_start", "frame_end", "player_id"])
                w.writerow(["off_ball_run", 1, 2, 30])

            m2_frames = [
                _make_tracking_frame(0, 1, [{"player_id": 30, "x": 0.0, "y": 0.0}]),
                # Frame 1: +0.9 m -> 9.0 m/s
                _make_tracking_frame(1, 1, [{"player_id": 30, "x": 0.9, "y": 0.0}]),
                # Frame 2: +2.0 m -> 20.0 m/s (> 12.0 m/s teleportation -> filtered out)
                _make_tracking_frame(2, 1, [{"player_id": 30, "x": 2.9, "y": 0.0}]),
            ]
            (m2_dir / "1002_tracking_extrapolated.jsonl").write_text("\n".join(m2_frames) + "\n")

            combined, per_match = spe.compute_speed_by_event(
                match_ids=["1001", "1002"],
                matches_dir=matches_dir,
            )

            by_combined = {r["event_type"]: r for r in combined}
            by_match = {(r["match_id"], r["event_type"]): r for r in per_match}

            # Match 1001 off_ball_run: 2 events, speeds [5.0, 7.0] -> mean 6.0, median 6.0
            r1 = by_match[("1001", "off_ball_run")]
            self.assertEqual(r1["num_events"], 2)
            self.assertEqual(r1["n_player_frames"], 2)
            self.assertAlmostEqual(r1["mean_speed_mps"], 6.0)
            self.assertAlmostEqual(r1["median_speed_mps"], 6.0)
            self.assertAlmostEqual(r1["mean_speed_kmh"], 21.6)

            # Match 1001 player_possession: frame 4 skipped (period transition), frame 5 -> 3.0 m/s
            r_pp = by_match[("1001", "player_possession")]
            self.assertEqual(r_pp["num_events"], 1)
            self.assertEqual(r_pp["n_player_frames"], 1)
            self.assertAlmostEqual(r_pp["mean_speed_mps"], 3.0)
            self.assertAlmostEqual(r_pp["median_speed_mps"], 3.0)

            # Match 1002 off_ball_run: frame 2 (20.0 m/s) filtered out -> [9.0]
            r2 = by_match[("1002", "off_ball_run")]
            self.assertEqual(r2["num_events"], 1)
            self.assertEqual(r2["n_player_frames"], 1)
            self.assertAlmostEqual(r2["mean_speed_mps"], 9.0)

            # Combined off_ball_run: [5.0, 7.0, 9.0] -> mean 7.0, median 7.0
            rc = by_combined["off_ball_run"]
            self.assertEqual(rc["num_events"], 3)
            self.assertEqual(rc["n_player_frames"], 3)
            self.assertAlmostEqual(rc["mean_speed_mps"], 7.0)
            self.assertAlmostEqual(rc["median_speed_mps"], 7.0)

            # Table formatting: num_events right of event_type, star on highest values
            table_str = spe.format_table(combined, include_match_id=False)
            header_cols = table_str.splitlines()[0].split()
            self.assertEqual(header_cols[:2], ["event_type", "num_events"])
            self.assertIn("* 7.000", table_str)
            self.assertIn("* 25.20", table_str)
            self.assertNotIn("* 3.000", table_str)

            # CSV export
            out_csv = matches_dir / "out.csv"
            spe.write_csv(out_csv, combined, per_match)
            with out_csv.open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), len(combined) + len(per_match))
            self.assertEqual(csv_rows[0]["match_id"], "ALL")


if __name__ == "__main__":
    unittest.main()
