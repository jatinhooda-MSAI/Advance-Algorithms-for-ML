"""Checks O1-O6 on the objective itself (trains real networks, about 10 min).

    python -m experiments.exp_objective_checks [--jobs 6] [--only o1 o2 ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from automl.data import ROOT, load_split
from automl.plotting import ACT_COLOR, save
from automl.train import CACHE_DIR, Objective, TrainConfig

RESULTS, VERDICTS = {}, []
BASE = TrainConfig()


def verdict(name, ok, detail):
    VERDICTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def chosen():
    ga = json.load(open(ROOT / "results" / "ga.json"))["best_last"]
    bo = json.load(open(ROOT / "results" / "bo.json"))["best"]
    return (ga["B"], ga["activation"]), (bo["B"], bo["activation"])


def o1_noise(jobs):
    ga, bo = chosen()
    cfgs = list(dict.fromkeys([ga, bo, (16, "relu"), (24, "relu"), (32, "relu"), (48, "relu"),
                               (64, "relu"), (16, "tanh"), (16, "sigmoid")]))
    obj = Objective(BASE, n_jobs=jobs)
    seeds = [0, 1, 2, 3, 4]
    vals = {c: [] for c in cfgs}
    for s in seeds:
        for r in obj.evaluate_many(cfgs, seed=s):
            vals[(r["B"], r["activation"])].append(r["val_f1"])
    out = {f"B={B} {a}": dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)), values=v)
           for (B, a), v in vals.items()}
    noise = float(np.mean([np.std(v, ddof=1) for v in vals.values()]))
    pick = vals[ga]
    ttests = {f"B={B} {a}": float(stats.ttest_ind(pick, v, equal_var=False).pvalue)
              for (B, a), v in vals.items() if (B, a) != ga}
    out["_seed_std_avg"] = noise
    out["_welch_p_vs_pick"] = ttests
    relu_small = [k for k in ttests if "relu" in k]
    indist = [k for k in relu_small if ttests[k] > 0.05]
    verdict("O1 seed noise is the same size as the gaps between the best ReLU configs (a plateau, not a peak)",
            len(indist) >= 2,
            f"avg seed std {noise:.4f}; pick B={ga[0]} {ga[1]} = {np.mean(pick):.4f}+/-{np.std(pick, ddof=1):.4f}; "
            f"not significantly different (Welch p>0.05) from: {indist}")
    worse = [k for k in ("B=16 tanh", "B=16 sigmoid") if ttests.get(k, 1) < 0.05 and
             out[k]["mean"] < np.mean(pick)]
    verdict("O1 the activation choice is real: tanh and sigmoid at B=16 are significantly worse than the pick",
            len(worse) == 2, str({k: round(ttests[k], 4) for k in ("B=16 tanh", "B=16 sigmoid")}))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels = list(vals)
    for i, c in enumerate(labels):
        ax.scatter([i] * len(vals[c]), vals[c], color=ACT_COLOR[c[1]], s=18, alpha=.7)
        ax.errorbar(i + .18, np.mean(vals[c]), yerr=np.std(vals[c], ddof=1), fmt="o", color="k", ms=4, capsize=3)
    ax.set_xticks(range(len(labels)), [f"B={B}\n{a}" for B, a in labels], fontsize=7)
    ax.set_ylabel("validation macro-F1 (5 seeds)")
    ax.set_title("Seed-to-seed spread around the chosen configuration", fontsize=10)
    ax.grid(alpha=.3, axis="y")
    save(fig, "exp_obj_seed_noise.png")
    RESULTS["O1"] = out


def o2_lr(jobs):
    Bs = [16, 64, 256, 1024]
    lrs = [0.03, 0.1, 0.3]
    table = {}
    for lr in lrs:
        obj = Objective(replace(BASE, lr=lr), n_jobs=jobs)
        res = obj.evaluate_many([(B, "relu") for B in Bs])
        table[lr] = {r["B"]: dict(f1=r["val_f1"], diverged=r["diverged"], epochs=r["epochs_run"]) for r in res}
    best_B = {lr: max(Bs, key=lambda B: table[lr][B]["f1"]) for lr in lrs}
    gap = {lr: table[lr][16]["f1"] - table[lr][1024]["f1"] for lr in lrs}
    verdict("O2 larger learning rate shrinks the small-B advantage (gap F1(B=16) - F1(B=1024))",
            gap[0.03] > gap[0.1] > gap[0.3], ", ".join(f"lr={lr}: gap {gap[lr]:.4f}" for lr in lrs))
    verdict("O2 the best B does not move down as the learning rate grows",
            all(best_B[a] <= best_B[b] for a, b in zip(lrs, lrs[1:])), str(best_B))
    huge = Objective(replace(BASE, lr=50.0), n_jobs=1).result(16, "relu")
    verdict("O2 a learning rate that blows up (lr=50) is flagged as diverged, stopped at once, and scored 0",
            huge["diverged"] and huge["epochs_run"] <= 1 and huge["val_f1"] == 0.0,
            f"diverged={huge['diverged']}, val_f1={huge['val_f1']:.4f} after {huge['epochs_run']} epochs")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for lr in lrs:
        ax.plot(Bs, [table[lr][B]["f1"] for B in Bs], "o-", label=f"lr = {lr}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs, Bs)
    ax.set_xlabel("mini-batch size B (ReLU)")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Batch size and learning rate are coupled", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    save(fig, "exp_obj_lr_shift.png")
    RESULTS["O2"] = dict(table={str(k): v for k, v in table.items()}, best_B=best_B, gap=gap,
                         huge_lr=dict(diverged=huge["diverged"], val_f1=huge["val_f1"]))


def o3_shuffled(jobs):
    obj = Objective(replace(BASE, shuffle_labels=True), n_jobs=jobs)
    res = obj.evaluate_many([(16, "relu"), (128, "tanh"), (1024, "sigmoid"), (18, "relu")])
    f = {f"B={r['B']} {r['activation']}": r["val_f1"] for r in res}
    verdict("O3 shuffled labels -> validation F1 at chance (<= 0.15) for every config", max(f.values()) <= 0.15,
            str({k: round(v, 4) for k, v in f.items()}))
    RESULTS["O3"] = f


def o4_epoch_cap(jobs):
    grid = json.load(open(ROOT / "results" / "grid.json"))
    capped = [(r["B"], r["activation"]) for r in grid if not r["converged"] and r["seed"] == 0]
    ga, _ = chosen()
    pick_f1 = Objective(BASE).result(*ga)["val_f1"]
    obj = Objective(replace(BASE, max_epochs=400), n_jobs=jobs)
    res = obj.evaluate_many(capped)
    before = {(r["B"], r["activation"]): r["val_f1"] for r in grid if r["seed"] == 0}
    rows = {f"B={r['B']} {r['activation']}": dict(cap200=before[(r["B"], r["activation"])], cap400=r["val_f1"],
                                                  converged400=r["converged"]) for r in res}
    over = [k for k, v in rows.items() if v["cap400"] > pick_f1]
    verdict("O4 doubling the epoch cap does not let any budget-limited config overtake the pick",
            not over, f"pick {pick_f1:.4f}; " + ", ".join(f"{k}: {v['cap200']:.3f}->{v['cap400']:.3f}"
                                                         for k, v in rows.items()))
    RESULTS["O4"] = rows


def o5_stop_rule():
    old_rows = json.load(open(ROOT / "results" / "grid_stoprule_valonly.json"))
    new_rows = json.load(open(ROOT / "results" / "grid.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    ax = axes[0]
    for rows, ls, lab in ((old_rows, "--", "val-F1 patience only"), (new_rows, "-", "final rule")):
        for a in ("sigmoid", "tanh", "relu"):
            pts = sorted((r["B"], r["val_f1"]) for r in rows if r["activation"] == a)
            ax.plot(*zip(*pts), ls, color=ACT_COLOR[a], marker=".", label=f"{a}, {lab}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("mini-batch size B")
    ax.set_ylabel("validation macro-F1 'at convergence'")
    ax.set_title("Objective landscape under the two stopping rules", fontsize=9)
    ax.legend(fontsize=6.5)
    ax.grid(alpha=.3)
    ax = axes[1]
    old_runs = [json.load(open(f)) for f in CACHE_DIR.glob("*/B256_sigmoid_s0.json")]
    old_runs = [r for r in old_runs if r["config"].get("stop_rule", "val") == "val"]
    runs = []
    if old_runs:
        runs.append(("val-F1 patience only", old_runs[0], "--"))
    runs.append(("final rule", Objective(BASE).result(256, "sigmoid"), "-"))
    ax2 = ax.twinx()
    for lab, r, ls in runs:
        ep = np.arange(1, len(r["val_f1_history"]) + 1)
        ax.plot(ep, r["val_f1_history"], ls, color="#d62728", label=f"val F1 ({lab})")
        ax2.plot(ep, r["train_loss_history"], ls, color="grey", label=f"train loss ({lab})")
        ax.axvline(len(ep), color="#d62728", ls=ls, lw=.7)
    ax2.axhline(np.log(10), color="k", lw=.5, ls=":")
    ax2.text(1, np.log(10) * 1.01, "ln 10 = uniform guess", fontsize=7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1", color="#d62728")
    ax2.set_ylabel("training loss", color="grey")
    ax.set_title("sigmoid, B=256: stopped on the initial plateau vs trained on", fontsize=9)
    ax.legend(fontsize=7, loc="center right")
    save(fig, "exp_obj_stop_rule.png")
    old_sig = {r["B"]: r["val_f1"] for r in old_rows if r["activation"] == "sigmoid"}
    new_sig = {r["B"]: r["val_f1"] for r in new_rows if r["activation"] == "sigmoid"}
    false_conv = [B for B in old_sig if old_sig[B] < 0.1]
    verdict("O5 the first stopping rule produced false convergence at chance level; the final rule removes it",
            false_conv and all(new_sig[B] > 0.3 for B in false_conv),
            f"B with F1<0.1 under old rule: {false_conv}; same B under final rule: "
            f"{[round(new_sig[B], 3) for B in false_conv]}")
    RESULTS["O5"] = dict(old=old_sig, new=new_sig)


def o6_data():
    from sklearn.metrics import f1_score
    from automl.train import train_final
    s = load_split()
    h = lambda X: [hashlib.md5(x.tobytes()).hexdigest() for x in X]  # noqa: E731
    htr, hva, hte = h(s.X_train), h(s.X_val), h(s.X_test)
    seen = set(htr) | set(hva)
    dup_idx = [j for j, k in enumerate(hte) if k in seen]
    dup = dict(train_test=len(set(htr) & set(hte)), val_test=len(set(hva) & set(hte)),
               train_val=len(set(htr) & set(hva)), test_rows_seen_in_training=len(dup_idx))
    fin = json.load(open(ROOT / "results" / "final_ga.json"))
    run = train_final(fin["B"], fin["activation"], fin["epochs"], s, BASE, seed=0)
    pred, keep = np.array(run["test_pred"]), np.setdiff1d(np.arange(len(hte)), dup_idx)
    f_all = f1_score(s.y_test, pred, average="macro", labels=list(range(10)), zero_division=0)
    f_clean = f1_score(s.y_test[keep], pred[keep], average="macro", labels=list(range(10)), zero_division=0)
    verdict("O6 exact duplicates of training images in the test set do not inflate the test F1 (effect < 0.002)",
            abs(f_all - f_clean) < 0.002,
            f"{dup}; test F1 all {f_all:.4f} vs without the {len(dup_idx)} duplicated rows {f_clean:.4f}")
    shared_writers = len(set(s.client_train) & set(s.client_val))
    gap = fin["tuning_val_f1"] - fin["test_f1_mean"]
    verdict("O6 validation F1 is not wildly optimistic vs test F1 (|gap| < 0.02)", abs(gap) < 0.02,
            f"val {fin['tuning_val_f1']:.4f} vs test {fin['test_f1_mean']:.4f} (5 seeds); "
            f"{shared_writers}/100 writers appear in both train and validation (random split mixes writers)")
    RESULTS["O6"] = dict(duplicates=dup, duplicate_test_rows=dup_idx, test_f1_all=f_all,
                         test_f1_without_duplicates=f_clean, shared_writers=shared_writers, val_test_gap=gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    steps = dict(o5=o5_stop_rule, o6=o6_data, o3=lambda: o3_shuffled(args.jobs), o1=lambda: o1_noise(args.jobs),
                 o2=lambda: o2_lr(args.jobs), o4=lambda: o4_epoch_cap(args.jobs))
    for k, fn in steps.items():
        if args.only is None or k in args.only:
            fn()
    path = ROOT / "results" / "exp_objective_checks.json"
    old = json.load(open(path)) if path.exists() and args.only else {}
    old.update(RESULTS)
    old["verdicts"] = [v for v in old.get("verdicts", []) if args.only and
                       not any(v[0].startswith(k.upper()) for k in args.only)] + VERDICTS
    with open(path, "w") as f:
        json.dump(old, f, indent=1, default=str)
    print(f"\n{sum(v[1] for v in VERDICTS)}/{len(VERDICTS)} checks passed")


if __name__ == "__main__":
    main()
