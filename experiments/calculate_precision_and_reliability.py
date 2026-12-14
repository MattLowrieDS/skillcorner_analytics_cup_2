"""
Compare measurement precision and factor reliability between two saved ``*.nc`` models.

Loads posterior draws of ``phi`` (φ), ``sigma`` (σ), and ``f_latent`` (f)
directly via ``netCDF4.Dataset`` and prints a 2-row comparison table (Precision
and Reliability) with ``mean ± SD [94% CI]``.

Precision is inverse measurement-error variance (1/SD²) of the latent factor estimate,
so higher = sharper / lower estimation error. 

Reliability is on a 0 to 1 scale (like R²: 0 = pure noise, 1 = perfect measurement),
so higher = more of the observed score is true latent fatigue rather than noise.

Formulas (evaluated per posterior draw)::

    Precision   = Σ_k (φ_k² / σ_k²)
    Reliability = (Precision · Var(f)) / (1 + Precision · Var(f))

where:
  * φ_k = factor loading for feature k
  * σ_k = residual SD of feature k
  * f   = latent fatigue across events (f_latent)

Usage examples::

    python experiments/calculate_precision_and_reliability.py
    python experiments/calculate_precision_and_reliability.py \
        --model_nc_path_1 model_data/fatigue_idata_tracking.nc \
        --model_nc_path_2 model_data/fatigue_idata_full.nc
    python experiments/calculate_precision_and_reliability.py \
        -m1 model_data/fatigue_idata_tracking.nc \
        -m2 model_data/fatigue_idata_full.nc
"""

from __future__ import annotations

import argparse
import os
from typing import Dict

import netCDF4 as nc
import numpy as np
from tabulate import tabulate

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL1 = os.path.join(_ROOT, "model_data", "fatigue_idata_tracking.nc")
DEFAULT_MODEL2 = os.path.join(_ROOT, "model_data", "fatigue_idata_full.nc")


def compute_metrics(nc_path: str) -> Dict[str, np.ndarray]:
    """Load posterior draws via ``netCDF4`` and compute precision and reliability."""
    with nc.Dataset(nc_path, "r") as ds:
        grp = ds.groups["posterior"] if "posterior" in ds.groups else ds
        phi = np.asarray(grp.variables["phi"][:], dtype=np.float64)
        sigma = np.asarray(grp.variables["sigma"][:], dtype=np.float64)
        f_latent = np.asarray(grp.variables["f_latent"][:], dtype=np.float64)

    phi = phi.reshape(-1, phi.shape[-1])
    sigma = sigma.reshape(-1, sigma.shape[-1])
    f_latent = f_latent.reshape(-1, f_latent.shape[-1])

    precision = ((phi ** 2) / (sigma ** 2)).sum(axis=1)
    f_var = f_latent.var(axis=1)
    reliability = (precision * f_var) / (1.0 + precision * f_var)

    return {"precision": precision, "reliability": reliability}


def format_cell(vals: np.ndarray) -> str:
    """Format 1-D posterior samples as ``mean ± SD [lo, hi]`` (94% equal-tailed CI)."""
    mean = float(vals.mean())
    sd = float(vals.std())
    lo, hi = np.percentile(vals, [3, 97])
    return f"{mean:.3f} ± {sd:.3f}, 94% CI: [{lo:.3f}, {hi:.3f}]"


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare measurement precision and factor reliability of two .nc models."
    )
    parser.add_argument(
        "-m1",
        "--model_nc_path_1",
        default=DEFAULT_MODEL1,
        help="Path to the first .nc file (default: model_data/fatigue_idata_tracking.nc).",
    )
    parser.add_argument(
        "-m2",
        "--model_nc_path_2",
        default=DEFAULT_MODEL2,
        help="Path to the second .nc file (default: model_data/fatigue_idata_full.nc).",
    )
    parser.add_argument(
        "--tablefmt",
        default="github",
        help="Tabulate output format (default: github).",
    )
    args = parser.parse_args()

    m1 = compute_metrics(args.model_nc_path_1)
    m2 = compute_metrics(args.model_nc_path_2)

    headers = ["Metric", _stem(args.model_nc_path_1), _stem(args.model_nc_path_2)]
    rows = [
        ["Precision", format_cell(m1["precision"]), format_cell(m2["precision"])],
        ["Reliability", format_cell(m1["reliability"]), format_cell(m2["reliability"])],
    ]
    print(tabulate(rows, headers=headers, tablefmt=args.tablefmt))
    print(
        "\nNote: Precision is in inverse-variance units (1/Var); "
        "Reliability is on a 0–1 scale. Higher scores are better for both."
    )


if __name__ == "__main__":
    main()
