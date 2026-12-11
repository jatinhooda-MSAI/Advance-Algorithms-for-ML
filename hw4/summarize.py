"""Collect the headline numbers and every PASS/FAIL verdict into results/summary.md."""
import json

from automl.data import ROOT

R = ROOT / "results"


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def main():
    lines = ["# Results summary", ""]
    grid = load("grid.json")
    if grid:
        best = max(grid, key=lambda r: r["val_f1"])
        lines += [f"* Ground-truth grid optimum: B={best['B']} {best['activation']} val F1 {best['val_f1']:.4f} "
                  f"({len(grid)} grid trainings)"]
    ga = load("ga.json")
    if ga:
        b, e = ga["best_last"], ga["best_ever"]
        lines += [f"* GA: last-generation best B={b['B']} {b['activation']} val F1 {b['fitness']:.4f}; "
                  f"best ever B={e['B']} {e['activation']} {e['fitness']:.4f}; "
                  f"{ga['n_fitness_calls']} fitness calls, {ga['n_unique']} distinct configs"]
    bo = load("bo.json")
    if bo:
        b = bo["best"]
        n_unique = len({(p["B"], p["activation"]) for p in bo["probes"]})
        lines += [f"* BO: best B={b['B']} {b['activation']} val F1 {b['target']:.4f} found at iteration "
                  f"{b['iter']} of {len(bo['probes'])}; {n_unique} distinct configs"]
    for m in ("ga", "bo"):
        f = load(f"final_{m}.json")
        if f:
            lines += [f"* Final {m.upper()} (B={f['B']} {f['activation']}, {f['epochs']} epochs on train+val): "
                      f"test F1 seed 0 = {f['runs'][0]['test_f1']:.4f}; over {len(f['runs'])} seeds "
                      f"{f['test_f1_mean']:.4f} +/- {f['test_f1_std']:.4f}"]
    lines += ["", "## Validation verdicts", ""]
    for name in ("exp_ga_validation.json", "exp_bo_validation.json", "exp_objective_checks.json"):
        d = load(name)
        if not d:
            continue
        v = d.get("verdicts", [])
        lines += [f"### {name} ({sum(x[1] for x in v)}/{len(v)} passed)", ""]
        lines += [f"* **{'PASS' if ok else 'FAIL'}** {n}: {det}" for n, ok, det in v]
        if name == "exp_bo_validation.json" and "B3" in d:
            lines += [f"* (exploratory) B3 median final regret: {d['B3']}"]
        lines += [""]
    (R / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
