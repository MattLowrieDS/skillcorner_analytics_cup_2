"""Unit tests for the KDE HDI ratio annotation in visualize.py.

Run with: python -m unittest visualize_test -v
"""

from __future__ import annotations

import os
import tempfile
import unittest

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from visualize import (
    _build_fatigue_shift_figure,
    _compute_holdout_fatigue_factor,
    _draw_fatigue_shift,
    _hdi_width,
    _prob_superiority,
    plot_fatigue_shift,
)


def _make_synthetic_inputs():
    rng = np.random.default_rng(123)
    n_chains, n_draws = 2, 250
    n_players = 2
    feature_cols = ["speed_mean_mps", "accel_mean_mps2"]
    n_features = len(feature_cols)

    trace = {
        "alpha_p": rng.normal(0.0, 0.5, size=(n_chains, n_draws, n_players)),
        "beta_p": rng.normal(0.0, 0.2, size=(n_chains, n_draws, n_players)),
        "phi": np.broadcast_to(
            np.array([-1.0, 0.5]), (n_chains, n_draws, n_features)
        ).copy() + rng.normal(0.0, 0.05, size=(n_chains, n_draws, n_features)),
        "lam": rng.normal(0.0, 0.1, size=(n_chains, n_draws, n_features)),
    }
    model_inputs = {
        "y_mean": np.array([3.0, 1.0]),
        "y_std": np.array([0.5, 0.25]),
    }
    holdout_row = pl.DataFrame(
        {
            "player_id": [101],
            "event_subtype": ["run"],
            "minute_start": [60.0],
            "cum_total_distance_m": [6000.0],
            "speed_mean_mps": [2.5],
            "accel_mean_mps2": [1.2],
        }
    )
    return holdout_row, model_inputs, trace, feature_cols


class TestFatigueShiftHdiRatio(unittest.TestCase):
    def test_hdi_width_matches_arviz(self) -> None:
        rng = np.random.default_rng(0)
        samples = rng.normal(0.0, 2.0, size=2000)
        lo, hi = np.asarray(az.hdi(samples, prob=0.94), dtype=np.float64)
        self.assertAlmostEqual(_hdi_width(samples, prob=0.94), float(hi - lo), places=8)
        self.assertGreater(_hdi_width(samples, prob=0.94), 0.0)

    def test_prob_superiority_matches_pairwise_formula(self) -> None:
        x = np.array([1.0, 3.0, 3.0, 5.0])
        y = np.array([2.0, 3.0, 4.0])
        expected = float(np.mean(x[:, None] > y[None, :]) + 0.5 * np.mean(x[:, None] == y[None, :]))
        self.assertAlmostEqual(_prob_superiority(x, y), expected, places=10)
        self.assertTrue(np.isnan(_prob_superiority(np.array([]), y)))

    def test_draw_fatigue_shift_displays_hdi_ratio_without_direction(self) -> None:
        holdout_row, model_inputs, trace, feature_cols = _make_synthetic_inputs()
        baseline_f, event_f = _compute_holdout_fatigue_factor(
            holdout_row, model_inputs, trace, feature_cols, train_mode="full", joint=False
        )
        expected_shift = float(np.median(event_f) - np.median(baseline_f))
        expected_ratio = _hdi_width(event_f, prob=0.94) / _hdi_width(baseline_f, prob=0.94)
        expected_prob_sup = _prob_superiority(event_f, baseline_f)

        fig, ax_kde, ax_feat, ax_cont, ax2 = _build_fatigue_shift_figure()
        try:
            _draw_fatigue_shift(
                fig, ax_kde, ax_feat, ax_cont, ax2,
                holdout_row, model_inputs, trace, feature_cols,
                train_mode="full", joint=False,
            )
            texts = [t.get_text() for t in ax_kde.texts]
            self.assertEqual(len(texts), 1)
            box_text = texts[0]
            self.assertIn(f"Median shift: {expected_shift:+.3f}", box_text)
            self.assertIn(f"94% HDI ratio: {expected_ratio:.2f}", box_text)
            self.assertIn(f"Prob. superiority: {expected_prob_sup:.2f}", box_text)
            self.assertNotIn("more fatigued", box_text)
            self.assertNotIn("less fatigued", box_text)
            self.assertNotIn("↑", box_text)
            self.assertNotIn("↓", box_text)
        finally:
            plt.close(fig)

    def test_plot_fatigue_shift_saves_png(self) -> None:
        holdout_row, model_inputs, trace, feature_cols = _make_synthetic_inputs()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "shift.png")
            plot_fatigue_shift(
                holdout_row, model_inputs, trace, feature_cols,
                out_path=out_path, train_mode="full", joint=False,
            )
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 0)


if __name__ == "__main__":
    unittest.main()
