"""GA checks T1-T5 (training-free). Prints PASS/FAIL for each.

    python -m experiments.exp_ga_validation [--seeds 100]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from automl.data import ROOT
from automl.ga import (ACT_LIST, N_BITS, GAConfig, decode, decode_B, one_point_crossover,
                      roulette_probs, roulette_select, random_search, run_ga)
from automl.plotting import save
from experiments.common import ALL_B, bowl, flat, grid_landscape

RESULTS = {}
VERDICTS = []


def verdict(name, ok, detail):
    VERDICTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def t1_roulette():
    land = grid_landscape()
    rng = np.random.default_rng(0)
    pts = [(int(rng.choice(ALL_B)), str(rng.choice(ACT_LIST))) for _ in range(12)]
    f = np.array([land.fn(B, a) for B, a in pts])
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, tr in zip(axes, ("raw", "window")):
        p = roulette_probs(f, tr)
        n = 200_000
        counts = np.bincount(roulette_select(p, n, rng), minlength=len(f))
        nz = p > 0
        chi = stats.chisquare(counts[nz], p[nz] * n)
        out[tr] = dict(fitness=f.tolist(), probs=p.tolist(), freq=(counts / n).tolist(), chi2_p=chi.pvalue,
                       pressure=float(p.max() / max(p[nz].min(), 1e-12)), zero_prob_draws=int(counts[~nz].sum()))
        reps, zero_draws = [], int(counts[~nz].sum())
        for rep in range(30):
            r2 = np.random.default_rng(100 + rep)
            c2 = np.bincount(roulette_select(p, n, r2), minlength=len(f))
            zero_draws += int(c2[~nz].sum())
            reps.append(stats.chisquare(c2[nz], p[nz] * n).pvalue)
        ks = stats.kstest(reps, "uniform").pvalue
        out[tr]["chi2_p_repeats"] = reps
        out[tr]["ks_p"] = ks
        verdict(f"T1 roulette[{tr}] frequencies match probabilities",
                ks > 0.01 and zero_draws == 0,
                f"31 x 200k spins: chi2 p-values uniform (KS p={ks:.2f}), p_max/p_min={out[tr]['pressure']:.2f}, "
                f"draws of zero-probability members={zero_draws}")
        order = np.argsort(f)
        x = np.arange(len(f))
        ax.bar(x - .2, p[order], .4, label="theoretical p_i")
        ax.bar(x + .2, (counts / n)[order], .4, label="observed share (200k spins)")
        ax.set_xticks(x, [f"{v:.3f}" for v in f[order]], rotation=60, fontsize=7)
        ax.set_xlabel("individual's fitness (validation F1)")
        ax.set_title(f"roulette with {tr} fitness: p_max/p_min = {out[tr]['pressure']:.2f}"
                     if np.isfinite(out[tr]['pressure']) else f"roulette with {tr} fitness", fontsize=9)
    axes[0].set_ylabel("selection probability")
    axes[0].legend(fontsize=7)
    save(fig, "exp_ga_roulette.png")
    RESULTS["T1"] = out


def t2_edge_cases():
    rng = np.random.default_rng(1)
    u = roulette_probs([0.9, 0.9, 0.9, 0.9])
    verdict("T2 all-equal fitness -> uniform wheel (window would divide by 0)", np.allclose(u, .25), str(u.round(3)))
    z = roulette_probs([0, 0, 0], "raw")
    verdict("T2 all-zero fitness (every net diverged) -> uniform wheel", np.allclose(z, 1 / 3), str(z.round(3)))
    n = roulette_probs([np.nan, np.inf, 0.5, 0.7])
    verdict("T2 NaN/inf fitness treated as 0", n[0] == 0 and np.isclose(n.sum(), 1), str(n.round(3)))
    one = roulette_probs([0.42])
    verdict("T2 single individual gets probability 1", np.isclose(one[0], 1), str(one))
    neg = roulette_probs([-1.0, 0.5], "raw")
    verdict("T2 negative fitness clipped to 0 in raw mode", np.allclose(neg, [0, 1]), str(neg))
    a, b = [0] * (N_BITS + 1), [1] * N_BITS + [2]
    cuts_ok = all(0 < sum(c != a_ for c, a_ in zip(one_point_crossover(a, b, rng)[0], a)) < len(a)
                  for _ in range(500))
    verdict("T2 crossover cut is never 0 or L (children are never plain copies of distinct parents)",
            cuts_ok, "500 crossovers of all-0/all-1 parents")
    same = one_point_crossover(a, a, rng)
    verdict("T2 crossover of identical parents returns the parent", same[0] == a and same[1] == a, "")
    lo, hi = decode_B([0] * N_BITS), decode_B([1] * N_BITS)
    lin = (decode_B([0] * N_BITS, "linear"), decode_B([1] * N_BITS, "linear"))
    verdict("T2 every bit string decodes inside [16,1024]; extremes hit the bounds exactly",
            (lo, hi) == (16, 1024) and lin == (16, 1024) and min(ALL_B) == 16 and max(ALL_B) == 1024,
            f"log: {lo}..{hi}, linear: {lin[0]}..{lin[1]}, {len(ALL_B)} distinct B reachable")
    acts = {decode([0] * N_BITS + [k])[1] for k in range(3)}
    verdict("T2 activation gene is an index (no invalid codes as with 2 bits for 3 values)",
            acts == set(ACT_LIST), str(sorted(acts)))
    bad = []
    for kw in (dict(pop_size=1), dict(lifespan=0), dict(p_mutation=1.5), dict(generations=-1)):
        try:
            run_ga(lambda p: [0.5] * len(p), GAConfig(**kw), log=None)
        except ValueError:
            bad.append(kw)
    verdict("T2 invalid GA settings are rejected", len(bad) == 4, str(bad))
    r = run_ga(lambda p: [0.5] * len(p), GAConfig(pop_size=2, generations=3, lifespan=1), log=None)
    verdict("T2 smallest legal population (2) runs", len(r.history) == 4, "pop=2, gens=3")
    r0 = run_ga(lambda p: [0.5] * len(p), GAConfig(pop_size=4, generations=0), log=None)
    verdict("T2 generations=0 returns the best of the initial population", r0.best_last is not None, "")
    rn = run_ga(lambda p: [float("nan")] * len(p), GAConfig(pop_size=6, generations=3), log=None)
    verdict("T2 objective that always fails (NaN) does not crash; fitness recorded as 0",
            rn.best_last["fitness"] == 0.0, "")


def t3_invariants(seeds):
    land = grid_landscape()
    viol = dict(size=0, age=0, births=0, genes=0, bounds=0)
    for s in range(seeds):
        cfg = GAConfig(seed=s, p_mutation=0.0)
        r = run_ga(land.batch(), cfg, log=None)
        genes = {ind["id"]: ind["genes"] for h in r.history for ind in h["population"]}
        for h in r.history:
            pop = h["population"]
            viol["size"] += len(pop) != cfg.pop_size
            viol["age"] += any(ind["age"] >= cfg.lifespan for ind in pop)
            viol["bounds"] += any(not 16 <= ind["B"] <= 1024 for ind in pop)
            if h["generation"] > 0:
                born = [ind for ind in pop if ind["born"] == h["generation"]]
                viol["births"] += len(born) != cfg.pop_size // cfg.lifespan
                for ind in born:
                    pa, pb = (genes[p] for p in ind["parents"])
                    ok = any(ind["genes"] == list(x[:c]) + list(y[c:])
                             for c in range(0, len(pa) + 1) for x, y in ((pa, pb), (pb, pa)))
                    viol["genes"] += not ok
    verdict(f"T3 invariants hold in {seeds} full runs (pop size, age < lifespan, "
            f"{GAConfig().pop_size // GAConfig().lifespan} births/gen, B in range, child = splice of parents)",
            sum(viol.values()) == 0, str(viol))
    RESULTS["T3"] = viol


def t4_vs_random(seeds):
    out = {}
    noise = 0.002
    c = GAConfig()
    lands = [grid_landscape(), bowl(), flat()]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    keys = ["GA last-gen pick", "GA best ever", "RS same calls", "RS same distinct"]
    boxes = []
    for land in lands:
        reg = {k: [] for k in keys}
        picks, uniq = [], []
        for s in range(seeds):
            rng = np.random.default_rng(10_000 + s)
            fn = land.batch(noise if land.name == "real-grid" else 0.0, rng)
            r = run_ga(fn, GAConfig(seed=s), log=None)
            u = len({(i["B"], i["activation"]) for h in r.history for i in h["population"]})
            uniq.append(u)
            picks.append((r.best_last["B"], r.best_last["activation"]))
            reg["GA last-gen pick"].append(land.regret(r.best_last["B"], r.best_last["activation"]))
            reg["GA best ever"].append(land.regret(r.best_ever["B"], r.best_ever["activation"]))
            for k, n in (("RS same calls", r.n_fitness_calls), ("RS same distinct", u)):
                b = max(random_search(fn, n, seed=s), key=lambda t: t[2])
                reg[k].append(land.regret(b[0], b[1]))
        out[land.name] = dict(regret=reg, picks=picks, distinct_evals=uniq, optimum=land.opt)
        if land.name == "flat":
            acts = np.bincount([ACT_LIST.index(a) for _, a in picks], minlength=3)
            p_act = stats.chisquare(acts).pvalue
            logb = np.log2([B for B, _ in picks])
            ks = stats.kstest((logb - 4) / 6, "uniform").pvalue
            verdict("T4 flat landscape: GA picks are unbiased (activation uniform, log2 B uniform)",
                    p_act > 0.01 and ks > 0.01,
                    f"activation counts {acts.tolist()} chi2 p={p_act:.2f}; log2B KS p={ks:.2f}")
            continue
        boxes.append((land.name, reg))
        med = {k: float(np.median(v)) for k, v in reg.items()}
        verdict(f"T4 {land.name}: GA search finds configs as good as random search (best-ever, equal distinct evals)",
                med["GA best ever"] <= med["RS same distinct"] + 1e-3,
                "median regret " + ", ".join(f"{k}={v:.4f}" for k, v in med.items())
                + f"; GA trains {np.mean(uniq):.0f} distinct configs for {c.pop_size + c.generations * (c.pop_size // c.lifespan)} calls")
        verdict(f"T4 {land.name}: age-based selection costs accuracy (last-gen pick worse than best ever)",
                med["GA last-gen pick"] >= med["GA best ever"],
                f"{np.mean(np.array(reg['GA last-gen pick']) > np.array(reg['GA best ever']) + 1e-12):.0%} "
                f"of runs report a worse config than one they had already found")
    for ax, (name, reg) in zip(axes, boxes):
        ax.boxplot([reg[k] for k in keys], widths=.6)
        ax.set_xticks(range(1, 5), [k.replace(" ", "\n", 1) for k in keys], fontsize=8)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("regret = F1(optimum) - F1(pick)")
        ax.set_title(f"{name}: {seeds} seeds", fontsize=9)
        ax.grid(alpha=.3, axis="y")
    save(fig, "exp_ga_vs_random.png")
    RESULTS["T4"] = out


def t5_ablations(seeds):
    land = grid_landscape()
    base = GAConfig()
    variants = {
        "default (window, pm=1/11, life=3)": base,
        "raw F1 on the wheel": replace(base, fitness_transform="raw"),
        "no mutation (pm=0)": replace(base, p_mutation=0.0),
        "lifespan 1 (generational)": replace(base, lifespan=1),
        "lifespan 6": replace(base, lifespan=6),
    }
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for name, cfg in variants.items():
        means, uniq, lost, calls, regret = [], [], [], [], []
        for s in range(seeds):
            r = run_ga(land.batch(0.002, np.random.default_rng(s)), replace(cfg, seed=s), log=None)
            means.append([np.mean([land.fn(i["B"], i["activation"]) for i in h["population"]])
                          for h in r.history])
            uniq.append([h["n_unique"] for h in r.history])
            lost.append(land.fn(r.best_ever["B"], r.best_ever["activation"]) -
                        land.fn(r.best_last["B"], r.best_last["activation"]) > 1e-9)
            calls.append(r.n_fitness_calls)
            regret.append(land.regret(r.best_last["B"], r.best_last["activation"]))
        m = np.mean(means, axis=0)
        out[name] = dict(final_mean_true_fitness=float(m[-1]), unique_last=float(np.mean(uniq, 0)[-1]),
                         best_lost_rate=float(np.mean(lost)), calls=float(np.mean(calls)),
                         median_regret=float(np.median(regret)), mean_curve=m.tolist(),
                         unique_curve=np.mean(uniq, 0).tolist())
        axes[0].plot(m, label=name)
        axes[1].plot(np.mean(uniq, 0), label=name)
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("population mean of the true F1")
    axes[0].set_title(f"selection pressure ({seeds} seeds each)", fontsize=9)
    axes[1].set_xlabel("generation")
    axes[1].set_ylabel("distinct (B, activation) in population")
    axes[1].set_title("diversity", fontsize=9)
    axes[1].legend(fontsize=7)
    save(fig, "exp_ga_ablation.png")
    d, raw, nom = (out[k] for k in ("default (window, pm=1/11, life=3)", "raw F1 on the wheel", "no mutation (pm=0)"))
    verdict("T5 window scaling climbs higher than raw F1 (raw F1 ~ uniform wheel)",
            d["final_mean_true_fitness"] > raw["final_mean_true_fitness"],
            f"final population mean {d['final_mean_true_fitness']:.4f} vs {raw['final_mean_true_fitness']:.4f}")
    verdict("T5 without mutation the population loses diversity",
            nom["unique_last"] < d["unique_last"],
            f"distinct configs in last generation {nom['unique_last']:.1f} vs {d['unique_last']:.1f}")
    l1, l3, l6 = (out[k]["best_lost_rate"] for k in ("lifespan 1 (generational)", "default (window, pm=1/11, life=3)", "lifespan 6"))
    verdict("T5 age-based selection loses the best-ever individual less often with a longer lifespan",
            l1 >= l3 >= l6, f"best lost by the final generation: life1 {l1:.0%}, life3 {l3:.0%}, life6 {l6:.0%}")
    RESULTS["T5"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    t1_roulette()
    t2_edge_cases()
    t3_invariants(min(args.seeds, 50))
    t4_vs_random(args.seeds)
    t5_ablations(min(args.seeds, 60))
    RESULTS["verdicts"] = VERDICTS
    with open(ROOT / "results" / "exp_ga_validation.json", "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\n{sum(v[1] for v in VERDICTS)}/{len(VERDICTS)} checks passed")


if __name__ == "__main__":
    main()
