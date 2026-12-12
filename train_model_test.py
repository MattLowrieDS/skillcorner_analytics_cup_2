"""
Unit tests for holdout selection logic in train_model.py.

Run with: python -m unittest train_model_test -v
"""

from __future__ import annotations

import unittest

import polars as pl

from train_model import _select_holdout_row


def _make_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": [101, 101, 101, 202, 202],
            "match_id": [1, 1, 1, 1, 1],
            "minute_start": [10.0, 50.0, 80.0, 20.0, 70.0],
            "event_subtype": ["run", "run", "run", "run", "run"],
        }
    ).with_row_index("__i__")


class TestSelectHoldoutRow(unittest.TestCase):
    def test_holdout_player_id_only(self) -> None:
        df = _make_df()
        holdout_row, train_df, _ = _select_holdout_row(
            df, holdout_seed=0, holdout_player_id=202
        )
        self.assertEqual(len(holdout_row), 1)
        self.assertEqual(holdout_row["player_id"][0], 202)
        self.assertEqual(len(train_df), len(df) - 1)
        self.assertNotIn("__i__", train_df.columns)
        # Other rows for player 202 remain in train_df.
        self.assertEqual(
            len(train_df.filter(pl.col("player_id") == 202)),
            1,
        )

    def test_holdout_player_id_composed_with_minute_range(self) -> None:
        df = _make_df()
        holdout_row, train_df, _ = _select_holdout_row(
            df,
            holdout_seed=42,
            holdout_player_id=101,
            holdout_minute_start=45.0,
            holdout_minute_end=60.0,
        )
        self.assertEqual(holdout_row["player_id"][0], 101)
        self.assertEqual(holdout_row["minute_start"][0], 50.0)
        self.assertEqual(len(train_df), len(df) - 1)

    def test_holdout_seed_reproducibility(self) -> None:
        df = _make_df()
        r1, _, p1 = _select_holdout_row(df, holdout_seed=7, holdout_player_id=101)
        r2, _, p2 = _select_holdout_row(df, holdout_seed=7, holdout_player_id=101)
        self.assertEqual(p1, p2)
        self.assertEqual(r1["__i__"][0], r2["__i__"][0])

    def test_missing_player_id_raises(self) -> None:
        df = _make_df()
        with self.assertRaises(ValueError) as ctx:
            _select_holdout_row(df, holdout_player_id=999)
        self.assertIn("player_id=999", str(ctx.exception))

    def test_empty_after_player_and_minute_filter_raises(self) -> None:
        df = _make_df()
        with self.assertRaises(ValueError) as ctx:
            _select_holdout_row(
                df,
                holdout_player_id=202,
                holdout_minute_start=80.0,
                holdout_minute_end=90.0,
            )
        self.assertIn("player_id=202", str(ctx.exception))

    def test_missing_player_id_column_raises(self) -> None:
        df = _make_df().drop("player_id")
        with self.assertRaises(ValueError) as ctx:
            _select_holdout_row(df, holdout_player_id=101)
        self.assertIn("player_id column", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
