"""Retrain the chosen hyperparameters on train+validation and score the test set.
Trains for the epoch at which validation F1 peaked during tuning.

    python run_final.py --method ga|bo
    python run_final.py --B 16 --activation relu --tag manual
"""
import argparse
import json

import numpy as np

from automl.data import ROOT, load_split
from automl.plotting import train_curve
from automl.train import Objective, TrainConfig, train_final


def chosen(method):
    if method == "ga":
        b = json.load(open(ROOT / "results" / "ga.json"))["best_last"]
        return b["B"], b["activation"]
    if method == "bo":
        b = json.load(open(ROOT / "results" / "bo.json"))["best"]
        return b["B"], b["activation"]
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["ga", "bo"])
    ap.add_argument("--B", type=int)
    ap.add_argument("--activation")
    ap.add_argument("--tag")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    if args.method:
        B, act = chosen(args.method)
        tag = args.tag or args.method
    else:
        B, act, tag = args.B, args.activation, args.tag or "manual"
    cfg = TrainConfig()
    tune = Objective(cfg).result(B, act)
    epochs = max(1, tune["best_epoch"])
    split = load_split()
    runs = [train_final(B, act, epochs, split, cfg, seed=s) for s in args.seeds]
    main_run = runs[0]
    tests = [r["test_f1"] for r in runs]
    print(f"[{tag}] B={B} activation={act} epochs={epochs} (val F1 during tuning {tune['val_f1']:.4f})")
    print(f"[{tag}] test macro-F1 (seed {args.seeds[0]}): {main_run['test_f1']:.4f}")
    print(f"[{tag}] test macro-F1 over seeds {args.seeds}: {np.mean(tests):.4f} +/- {np.std(tests):.4f}")
    print(f"[{tag}] final training macro-F1: {main_run['train_f1_history'][-1]:.4f}")
    with open(ROOT / "results" / f"final_{tag}.json", "w") as f:
        json.dump(dict(B=B, activation=act, epochs=epochs, tuning_val_f1=tune["val_f1"],
                       runs=runs, test_f1_mean=float(np.mean(tests)), test_f1_std=float(np.std(tests))),
                  f, indent=1)
    train_curve(main_run, f"{tag.upper()} choice (B={B}, {act}): retrain on train+val, "
                f"test F1 = {main_run['test_f1']:.4f}", f"final_{tag}_train_f1.png")


if __name__ == "__main__":
    main()
