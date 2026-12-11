"""BO checks B1-B3 (training-free). Prints PASS/FAIL for each; B3 is exploratory.

    python -m experiments.exp_bo_validation [--seeds 20]
"""
from __future__ import annotations

import argparse
import io
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.parameter import CategoricalParameter, FloatParameter

from automl.bo import decode_params, run_bo
from automl.data import ROOT
from automl.ga import ACT_LIST, random_search
from automl.plotting import save
from experiments.common import bowl, grid_landscape

RESULTS, VERDICTS = {}, []
N_EVAL = 30


def verdict(name, ok, detail):
    VERDICTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def quiet_bo(fn, seed, space="log", alpha=None, init=5):
    return run_bo(fn, init, N_EVAL - init, space, seed, alpha, log_file=io.StringIO(), verbose=0)


def b1_edge_cases():
    d = [decode_params({"log2_B": 4.0, "activation": "relu"}),
         decode_params({"log2_B": 10.0, "activation": "tanh"}),
         decode_params({"log2_B": 3.999, "activation": "relu"}),
         decode_params({"log2_B": 10.0001, "activation": "relu"}),
         decode_params({"B": 1024, "activation": "sigmoid"})]
    verdict("B1 bounds decode to exactly 16 and 1024 (and slight overshoot is clipped)",
            [x[0] for x in d] == [16, 1024, 16, 1024, 1024], str(d))
    o = BayesianOptimization(lambda x: 0.0, {"x": (0, 1)}, verbose=0)
    pitfall = isinstance(o.space._params_config["x"], FloatParameter)
    o2 = BayesianOptimization(lambda activation: 0.0, {"activation": ACT_LIST}, verbose=0)
    ours = isinstance(o2.space._params_config["activation"], CategoricalParameter)
    verdict("B1 our activation list is parsed as categorical (a 2-number list would silently become a float range)",
            pitfall and ours, f"(0, 1) -> {type(o.space._params_config['x']).__name__}; "
                              f"{ACT_LIST} -> {type(o2.space._params_config['activation']).__name__}")
    calls = iter([float("nan"), 0.9, float("inf")] + [0.5] * 50)
    _, pr = quiet_bo(lambda B, a: next(calls), seed=0)
    verdict("B1 NaN/inf objective values are recorded as 0 and do not break the GP",
            pr[0]["target"] == 0.0 and pr[2]["target"] == 0.0 and len(pr) == N_EVAL,
            f"first targets {[p['target'] for p in pr[:3]]}, {len(pr)} probes completed")
    land = grid_landscape()
    a = [(p["B"], p["activation"]) for p in quiet_bo(lambda B, x: land.fn(B, x), seed=3)[1]]
    b = [(p["B"], p["activation"]) for p in quiet_bo(lambda B, x: land.fn(B, x), seed=3)[1]]
    verdict("B1 same random_state -> identical probe sequence (runs are reproducible)", a == b, f"{len(a)} probes")
    try:
        quiet_bo(lambda B, x: 0.0, seed=0, init=0)
        ok = False
    except ValueError:
        ok = True
    verdict("B1 zero initial points is rejected (GP needs data)", ok, "")


def regret_curve(probes, land):
    best, out = -np.inf, []
    for p in probes:
        if p["target"] > best:
            best, arg = p["target"], (p["B"], p["activation"])
        out.append(land.regret(*arg))
    return out


def b2_efficiency(seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False)
    out = {}
    for ax, (land, noise) in zip(axes, [(grid_landscape(), 0.002), (bowl(), 0.0)]):
        curves = {"BO log space": [], "BO linear space": [], "random search": []}
        for s in range(seeds):
            rng = np.random.default_rng(20_000 + s)
            noisy = lambda B, a: land.fn(B, a) + (rng.normal(0, noise) if noise else 0.0)  # noqa: E731
            for space in ("log", "linear"):
                _, pr = quiet_bo(noisy, seed=s, space=space)
                curves[f"BO {space} space"].append(regret_curve(pr, land))
            rs = random_search(lambda pts: [noisy(B, a) for B, a in pts], N_EVAL, seed=s)
            curves["random search"].append(regret_curve([dict(B=B, activation=a, target=v) for B, a, v in rs], land))
        x = np.arange(1, N_EVAL + 1)
        for k, c in curves.items():
            c = np.array(c)
            ax.plot(x, np.median(c, 0), label=f"{k} (median)")
            ax.fill_between(x, np.percentile(c, 25, 0), np.percentile(c, 75, 0), alpha=.15)
        ax.axvline(5.5, color="grey", ls="--", lw=.8)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("evaluations (first 5 are random for BO)")
        ax.set_ylabel("regret of best-so-far")
        ax.set_title(f"{land.name}" + (f" + N(0, {noise}) noise" if noise else "") + f", {seeds} seeds", fontsize=9)
        ax.grid(alpha=.3)
        med = {k: float(np.median(np.array(c)[:, -1])) for k, c in curves.items()}
        hit = {k: float(np.mean(np.array(c)[:, -1] <= 1e-3)) for k, c in curves.items()}
        out[land.name] = dict(final_median_regret=med, within_1e3=hit,
                              curves={k: np.array(c).tolist() for k, c in curves.items()})
        verdict(f"B2 {land.name}: BO (log) is at least as good as random search after {N_EVAL} evaluations",
                med["BO log space"] <= med["random search"],
                ", ".join(f"{k}: median regret {med[k]:.4f}, within 0.001 in {hit[k]:.0%}" for k in curves))
        if land.name == "real-grid":
            verdict("B2 real-grid: log-space search beats linear-space (optimum is at the small-B end)",
                    med["BO log space"] <= med["BO linear space"],
                    f"{med['BO log space']:.4f} vs {med['BO linear space']:.4f}")
    axes[0].legend(fontsize=7)
    save(fig, "exp_bo_regret.png")
    RESULTS["B2"] = out


def b3_noise(seeds):
    land = grid_landscape()
    out = {}
    for noise in (0.002, 0.01):
        for alpha in (None, 1e-2):
            regs = []
            for s in range(seeds):
                rng = np.random.default_rng(30_000 + s)
                _, pr = quiet_bo(lambda B, a: land.fn(B, a) + rng.normal(0, noise), seed=s, alpha=alpha)
                regs.append(regret_curve(pr, land)[-1])
            out[f"noise={noise}, alpha={alpha or 1e-6}"] = float(np.median(regs))
    print("B3 (exploratory) median final regret:", json.dumps(out))
    RESULTS["B3"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    b1_edge_cases()
    b2_efficiency(args.seeds)
    b3_noise(args.seeds)
    RESULTS["verdicts"] = VERDICTS
    with open(ROOT / "results" / "exp_bo_validation.json", "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\n{sum(v[1] for v in VERDICTS)}/{len(VERDICTS)} checks passed")


if __name__ == "__main__":
    main()
