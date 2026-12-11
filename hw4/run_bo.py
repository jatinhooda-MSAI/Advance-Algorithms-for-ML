"""Part 2: tune (B, activation) with Bayesian optimization.

    python run_bo.py [--init 5] [--iter 25] [--space log|linear] [--seed 0] [--alpha 0.01]
"""
import argparse
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from automl.bo import run_bo, surrogate_curves
from automl.data import ROOT
from automl.plotting import ACT_COLOR, ACT_MARKER, save
from automl.train import Objective, TrainConfig


def plot_progress(probes, init_points, name):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    it = [p["iter"] for p in probes]
    for act in ACT_COLOR:
        sel = [p for p in probes if p["activation"] == act]
        ax.scatter([p["iter"] for p in sel], [p["target"] for p in sel], c=ACT_COLOR[act],
                   marker=ACT_MARKER[act], label=act, zorder=3, edgecolors="k", linewidths=.4)
    ax.plot(it, np.maximum.accumulate([p["target"] for p in probes]), color="k", lw=1.2,
            label="best so far")
    ax.axvline(init_points + .5, color="grey", ls="--", lw=1)
    ax.text(init_points + .7, ax.get_ylim()[0] + .02 * np.ptp(ax.get_ylim()), "GP-guided ->",
            fontsize=8, color="grey")
    ax.set_xlabel("BO iteration (black-box evaluation)")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Bayesian optimisation progress")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="lower right")
    return save(fig, name)


def plot_surrogate(curves, probes, grid_rows, name, y_floor=0.8):
    """Non-standard plot: GP mean +/- 2 std per activation, numbered probes and the reference grid."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, act in zip(axes, curves):
        c = curves[act]
        mu, sd = np.array(c["mean"]), np.array(c["std"])
        ax.plot(c["B"], mu, color=ACT_COLOR[act], label="GP mean")
        ax.fill_between(c["B"], mu - 2 * sd, mu + 2 * sd, color=ACT_COLOR[act], alpha=.15,
                        label="GP mean +/- 2 std")
        g = sorted((r["B"], r["val_f1"]) for r in grid_rows if r["activation"] == act)
        if g:
            ax.plot(*zip(*g), "x--", color="k", lw=.7, ms=5, label="ground-truth grid")
        for p in probes:
            if p["activation"] == act:
                y = max(p["target"], y_floor)
                ax.scatter(p["B"], y, s=70, facecolors="white", edgecolors=ACT_COLOR[act], zorder=4)
                ax.annotate(str(p["iter"]), (p["B"], y), ha="center", va="center", fontsize=6.5, zorder=5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256, 1024])
        ax.set_xticklabels([16, 64, 256, 1024])
        ax.set_title(act)
        ax.set_xlabel("mini-batch size B")
        ax.set_ylim(y_floor, 1.0)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("validation macro-F1")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"BO surrogate vs ground truth (circles = probes in order; values < {y_floor} "
                 f"drawn at {y_floor})", fontsize=10)
    return save(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=int, default=5)
    ap.add_argument("--iter", type=int, default=25)
    ap.add_argument("--space", default="log", choices=["log", "linear"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=None, help="GP noise term (package default 1e-6)")
    ap.add_argument("--tag", default="bo")
    args = ap.parse_args()

    obj = Objective(TrainConfig(), seed=0)
    log_f = open(ROOT / "results" / f"{args.tag}_log.txt", "w")
    opt, probes = run_bo(lambda B, a: obj(B, a), args.init, args.iter, args.space, args.seed,
                         args.alpha, log_file=log_f)
    best = max(probes, key=lambda p: p["target"])
    msg = (f"\nBO best: B={best['B']} activation={best['activation']} val_F1={best['target']:.4f} "
           f"(iteration {best['iter']}; raw params {opt.max['params']})\n"
           f"unique configs trained: {len({(p['B'], p['activation']) for p in probes})} of {len(probes)} probes")
    print(msg)
    log_f.write(msg + "\n")
    log_f.close()
    curves = surrogate_curves(opt, args.space)
    grid_path = ROOT / "results" / "grid.json"
    grid_rows = json.load(open(grid_path)) if grid_path.exists() else []
    with open(ROOT / "results" / f"{args.tag}.json", "w") as f:
        json.dump(dict(args=vars(args), probes=probes, best=best, surrogate=curves,
                       command=" ".join(sys.argv)), f, indent=1)
    plot_progress(probes, args.init, f"{args.tag}_progress.png")
    plot_surrogate(curves, probes, [r for r in grid_rows if r["seed"] == 0], f"{args.tag}_surrogate.png")


if __name__ == "__main__":
    main()
