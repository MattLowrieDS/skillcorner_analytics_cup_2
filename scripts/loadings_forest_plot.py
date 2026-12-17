"""Generate a forest plot of posterior factor loadings (phi) using ArviZ.

Loads a saved InferenceData NetCDF file from ``model_data/`` (e.g.
``model_data/fatigue_idata_full.nc``) and renders a forest plot of ``phi``
with ``arviz.plot_forest()`` for the selected feature mode.

Usage examples::

    python scripts/loadings_forest_plot.py
    python scripts/loadings_forest_plot.py --mode tracking
    python scripts/loadings_forest_plot.py --mode full --output scripts/loadings_forest_plot_full.png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import arviz as az  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import xarray as xr  # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent
DEFAULT_MODEL_DIR = _ROOT / "model_data"
DEFAULT_OUTPUT_DIR = _SCRIPT_DIR

# Mirrored from train_model.py to avoid importing PyMC/PyTensor when plotting.
TRACKING_FEATURE_COLS: List[str] = [
    "speed_mean_mps",
    "speed_max_mps",
    "accel_mean_mps2",
    "accel_max_mps2",
    "turn_radius_mean_m",
    "turn_radius_min_m",
    "turn_speed_mean_deg_s",
    "turn_speed_max_deg_s",
]

POSE_FEATURE_COLS: List[str] = [
    "stride_peak_separation_mean",
    "stride_max",
    "steps_total",
    "cadence_spm",
    "knee_left_mean",
    "knee_right_mean",
    "knee_flexion_range",
    "hip_orient_mean_abs",
    "turning_mean_abs",
    "midhip_speed_mean",
    "midhip_speed_max",
]

FULL_FEATURE_COLS: List[str] = TRACKING_FEATURE_COLS + POSE_FEATURE_COLS

MODE_FEATURES: Dict[str, List[str]] = {
    "full": FULL_FEATURE_COLS,
    "pose": POSE_FEATURE_COLS,
    "tracking": TRACKING_FEATURE_COLS,
}


def build_labeled_datatree(idata_path: Path, mode: str) -> xr.DataTree:
    """Load saved InferenceData and attach feature names to the ``feature`` coord."""
    if not idata_path.exists():
        raise FileNotFoundError(
            f"Saved InferenceData not found at {idata_path}. "
            f"Train the '{mode}' model first (e.g., `python train_model.py --train_mode {mode}`)."
        )

    dt = az.from_netcdf(str(idata_path))
    if "posterior" not in dt:
        raise KeyError(f"InferenceData at {idata_path} does not contain a 'posterior' group.")

    post_ds = dt["posterior"].to_dataset()
    if "phi" not in post_ds:
        raise KeyError(f"Posterior group in {idata_path} does not contain variable 'phi'.")

    feature_names = MODE_FEATURES[mode]
    n_features = post_ds.sizes.get("feature")
    if n_features != len(feature_names):
        raise ValueError(
            f"Feature count mismatch for mode '{mode}': expected {len(feature_names)}, "
            f"got {n_features} in {idata_path}."
        )

    labeled_post = post_ds.assign_coords(feature=feature_names)
    return xr.DataTree.from_dict({"posterior": labeled_post})


def plot_loading_forest(
    mode: str = "full",
    idata_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    combined: bool = True,
    show: bool = False,
) -> Path:
    """Create and save an ArviZ forest plot of posterior factor loadings ``phi``."""
    resolved_idata = idata_path or (DEFAULT_MODEL_DIR / f"fatigue_idata_{mode}.nc")
    resolved_output = output_path or (DEFAULT_OUTPUT_DIR / f"loadings_forest_plot_{mode}.png")

    dt_labeled = build_labeled_datatree(resolved_idata, mode)

    pc = az.plot_forest(
        dt_labeled,
        var_names=["phi"],
        combined=combined,
        labels=["feature"],
        shade_label="feature",
        backend="matplotlib",
        figure_kwargs={"figsize": (9, 8)},
    )

    labels_ax = pc.viz["plot"].sel(column="labels").item()
    for text in labels_ax.texts:
        text.set_x(-0.08)
    labels_ax.set_xticks([-0.08])
    forest_ax = pc.viz["plot"].sel(column="forest").item()
    forest_ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.75)
    forest_ax.set_xlabel("Factor loading (φ)")
    pc.add_title(f"Posterior Factor Loadings (φ) — {mode} mode")

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    pc.savefig(str(resolved_output), dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        fig = pc.viz["figure"].item()
        print('Fig size:', fig.get_size_inches())
        plt.close(fig)

    return resolved_output


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot posterior factor loadings (phi) using ArviZ plot_forest()."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=list(MODE_FEATURES.keys()),
        help="Model mode whose loadings to plot: 'full', 'pose', or 'tracking' (default: full).",
    )
    parser.add_argument(
        "--idata_path",
        type=Path,
        default=None,
        help="Optional path to saved InferenceData .nc file (default: model_data/fatigue_idata_<mode>.nc).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output image path (default: scripts/loadings_forest_plot_<mode>.png).",
    )
    parser.add_argument(
        "--per_chain",
        action="store_true",
        help="Plot separate credible intervals per chain instead of combining chains.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively in addition to saving it.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out = plot_loading_forest(
        mode=args.mode,
        idata_path=args.idata_path,
        output_path=args.output,
        combined=not args.per_chain,
        show=args.show,
    )
    print(f"Saved factor loading forest plot to {os.path.relpath(out, _ROOT)}")


if __name__ == "__main__":
    main()
