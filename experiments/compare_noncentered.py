"""Compare centred vs non-centred player-level parameterisation (partial pooling).

Reads ``model_data/fatigue_idata_<mode>_partial.nc`` (centred) and
``fatigue_idata_<mode>_partial_nc.nc`` (non-centred), produced by::

    python train_model.py --train_mode <mode> --match_pooling partial --draws D --tune T [--player_noncentered]

Prints convergence gate, PSIS-LOO comparison and alpha_p/beta_p agreement.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import compare_pooling as cp  # noqa: E402
from tabulate import tabulate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tracking", choices=["pose", "tracking", "full"])
    ap.add_argument("--pooling", default="partial", choices=["none", "partial", "complete"])
    args = ap.parse_args()

    labels = {"centred": args.pooling, "non-centred": f"{args.pooling}_nc"}
    trees, groups, attrs = {}, {}, {}
    for lab, v in labels.items():
        trees[lab], groups[lab], attrs[lab] = cp.load(args.mode, v)

    print(f"CENTRED vs NON-CENTRED player level ({args.pooling} pooling, mode={args.mode})\n")
    rows = []
    for lab in labels:
        row, _, _ = cp.convergence_row(lab, groups[lab], attrs[lab])
        rows.append(row)
    print(tabulate(rows, headers=["Variant", "Max R-hat", "Min ESS bulk", "Min ESS tail",
                                  "Divergences", "Min E-BFMI", "Time", "ESS/s", "Gate"],
                   tablefmt="github"))

    print("\nPSIS-LOO")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for lab in labels:
            print(f"\n--- {lab} ---")
            print(az.loo(trees[lab], var_name="y_event", pointwise=True))
        print("\naz.compare:")
        print(az.compare(trees, var_name="y_event"))

    for p in ("alpha_p", "beta_p"):
        a = cp.post_mean(groups["centred"], p)
        b = cp.post_mean(groups["non-centred"], p)
        print(f"Spearman {p}: {cp.spearman(a, b):+.3f}  max|diff of means|={np.abs(a - b).max():.3f}")


if __name__ == "__main__":
    main()
