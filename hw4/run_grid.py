"""Reference grid (13 B x 3 activations), used only to check the searches.

    python run_grid.py [--seeds 0 1 2] [--jobs 6]
"""
import argparse
import json

import numpy as np

from automl.data import ROOT
from automl.train import ACTIVATIONS, Objective, TrainConfig

GRID_B = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results" / "grid.json"))
    args = ap.parse_args()
    obj = Objective(TrainConfig(), n_jobs=args.jobs)
    pts = [(B, a) for a in ACTIVATIONS for B in GRID_B]
    rows = []
    for s in args.seeds:
        for r in obj.evaluate_many(pts, seed=s):
            rows.append({k: r[k] for k in ("B", "activation", "seed", "val_f1", "best_epoch",
                                           "epochs_run", "converged", "diverged", "seconds")})
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"{'B':>5} " + " ".join(f"{a:>16}" for a in ACTIVATIONS))
    for B in GRID_B:
        cells = []
        for a in ACTIVATIONS:
            v = [r["val_f1"] for r in rows if r["B"] == B and r["activation"] == a]
            cells.append(f"{np.mean(v):.4f}" + (f"+/-{np.std(v):.4f}" if len(v) > 1 else "       "))
        print(f"{B:>5} " + " ".join(f"{c:>16}" for c in cells))
    best = max(rows, key=lambda r: r["val_f1"])
    print("best grid point:", best)


if __name__ == "__main__":
    main()
