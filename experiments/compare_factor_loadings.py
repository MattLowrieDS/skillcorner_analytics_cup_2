"""
Posterior factor loadings comparison between two saved .nc model files.

Loads ``phi`` from two specified ``*.nc`` files (``--model_nc_path_1`` / ``-m1``
and ``--model_nc_path_2`` / ``-m2``) and prints a single table with all 19
features as rows and 5 summary columns per model (``mean``, ``sd``,
``CI_low``, ``CI_high``, ``error_range``), prefixed with ``M1_`` and ``M2_``.
Cells report ``"N/A"`` when a feature is not part of a model's feature set.

Usage examples::

    python experiments/compare_factor_loadings.py -m1 model_data/fatigue_idata_tracking.nc -m2 model_data/fatigue_idata_full.nc
    python experiments/compare_factor_loadings.py --model_nc_path_1 model_data/a.nc --model_nc_path_2 model_data/b.nc --tablefmt grid
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
from tabulate import tabulate

# Mirrored from train_model.py / fatigue_model.py to avoid importing PyMC/PyTensor.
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
    "tracking": TRACKING_FEATURE_COLS,
    "pose": POSE_FEATURE_COLS,
    "full": FULL_FEATURE_COLS,
}

SHAPE_TO_MODE: Dict[int, str] = {
    len(TRACKING_FEATURE_COLS): "tracking",
    len(POSE_FEATURE_COLS): "pose",
    len(FULL_FEATURE_COLS): "full",
}

TRAIN_MODE_ORDER: Tuple[str, ...] = ("tracking", "pose", "full")
STAT_NAMES: Tuple[str, ...] = ("mean", "sd", "CI_low", "CI_high", "error_range")


def load_phi(path: str) -> np.ndarray:
    """Load posterior ``phi`` samples as a 2-D array of shape ``(n_samples, n_features)``."""
    basename = os.path.basename(path)
    if "idata" in basename:
        ds = xr.open_dataset(path, group="posterior")
    else:
        ds = xr.open_dataset(path)
        if "phi" not in ds:
            ds.close()
            ds = xr.open_dataset(path, group="posterior")
    try:
        arr = np.asarray(ds["phi"], dtype=np.float64)
        return arr.reshape(-1, arr.shape[-1])
    finally:
        ds.close()


def _infer_mode_from_file(path: str, phi: Optional[np.ndarray] = None) -> Optional[str]:
    """Infer model mode from filename, falling back to phi's feature dimension."""
    stem = os.path.splitext(os.path.basename(path))[0]
    for mode in TRAIN_MODE_ORDER:
        if f"_{mode}" in stem:
            return mode
    if phi is None:
        try:
            phi = load_phi(path)
        except Exception:
            return None
    return SHAPE_TO_MODE.get(phi.shape[1])


def load_model_phi_map(path: str, label: str) -> Dict[str, np.ndarray]:
    """Load ``phi`` from ``path`` and map each feature name to its 1-D posterior samples."""
    if not os.path.exists(path):
        print(f"[!] {label} file not found: {path}", file=sys.stderr)
        sys.exit(1)

    try:
        phi = load_phi(path)
    except Exception as exc:
        print(f"[!] Failed to load phi from {label} ({path}): {exc}", file=sys.stderr)
        sys.exit(1)

    mode = _infer_mode_from_file(path, phi=phi)
    if mode is None:
        print(
            f"[!] Could not infer mode or feature dimension for {label} ({path}) "
            f"with phi shape {phi.shape}.",
            file=sys.stderr,
        )
        sys.exit(1)

    feature_cols = MODE_FEATURES[mode]
    if phi.shape[1] != len(feature_cols):
        print(
            f"[!] {label} ({os.path.basename(path)}): phi has {phi.shape[1]} features, "
            f"expected {len(feature_cols)} for mode {mode!r}.",
            file=sys.stderr,
        )
        sys.exit(1)

    return {col: phi[:, idx] for idx, col in enumerate(feature_cols)}


def compute_stats_cells(vals: np.ndarray) -> List[str]:
    """Compute formatted ``[mean, sd, CI_low, CI_high, error_range]`` for 1-D samples."""
    mean = float(vals.mean())
    sd = float(vals.std())
    lo, hi = np.percentile(vals, [3, 97])
    error_range = float(hi - lo)
    return [
        f"{mean:.3f}",
        f"{sd:.3f}",
        f"{lo:.3f}",
        f"{hi:.3f}",
        f"{error_range:.3f}",
    ]


def build_table(
    model1_map: Dict[str, np.ndarray],
    model2_map: Dict[str, np.ndarray],
) -> Tuple[List[str], List[List[str]]]:
    """Assemble table headers and rows comparing two models across all features."""
    headers = (
        ["Feature"]
        + [f"M1_{stat}" for stat in STAT_NAMES]
        + [f"M2_{stat}" for stat in STAT_NAMES]
    )
    na_cells = ["N/A"] * len(STAT_NAMES)
    rows: List[List[str]] = []

    for feat in FULL_FEATURE_COLS:
        m1_cells = compute_stats_cells(model1_map[feat]) if feat in model1_map else list(na_cells)
        m2_cells = compute_stats_cells(model2_map[feat]) if feat in model2_map else list(na_cells)
        rows.append([feat] + m1_cells + m2_cells)

    return headers, rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare posterior factor loadings (phi) between two .nc model files."
    )
    parser.add_argument(
        "-m1",
        "--model_nc_path_1",
        required=True,
        help="Path to the first .nc model file (M1).",
    )
    parser.add_argument(
        "-m2",
        "--model_nc_path_2",
        required=True,
        help="Path to the second .nc model file (M2).",
    )
    parser.add_argument(
        "--tablefmt",
        default="github",
        help="Tabulate output format (default: github).",
    )
    parser.add_argument(
        "--csv_outpath",
        default=None,
        help="Optional path to save the factor loadings table as a CSV file.",
    )
    args = parser.parse_args()

    model1_map = load_model_phi_map(args.model_nc_path_1, "M1")
    model2_map = load_model_phi_map(args.model_nc_path_2, "M2")

    headers, rows = build_table(model1_map, model2_map)
    print(f"M1: {args.model_nc_path_1}")
    print(f"M2: {args.model_nc_path_2}\n")
    print(tabulate(rows, headers=headers, tablefmt=args.tablefmt, disable_numparse=True))

    if args.csv_outpath:
        parent = os.path.dirname(args.csv_outpath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.csv_outpath, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        print(f"\n[✓] Saved CSV -> {args.csv_outpath}")


if __name__ == "__main__":
    main()
