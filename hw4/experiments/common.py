"""Training-free stand-in objectives with a known optimum, for testing the searches.

grid_landscape: the measured reference grid, interpolated in log2(B).
bowl: a smooth bowl in log2(B) with a known peak. flat: a constant.
"""
from __future__ import annotations

import json

import numpy as np

from automl.data import ROOT
from automl.ga import ACT_LIST, B_MAX, B_MIN, N_BITS, decode_B

ALL_B = sorted({decode_B([int(c) for c in format(k, f"0{N_BITS}b")]) for k in range(2 ** N_BITS)})


def load_grid(path=ROOT / "results" / "grid.json", seed=0):
    rows = [r for r in json.load(open(path)) if r["seed"] == seed]
    table = {}
    for a in ACT_LIST:
        pts = sorted((r["B"], r["val_f1"]) for r in rows if r["activation"] == a)
        table[a] = (np.log2([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return table


class Landscape:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name
        cand = [(B, a, fn(B, a)) for a in ACT_LIST for B in ALL_B]
        self.opt = max(cand, key=lambda c: c[2])
        self.values = sorted(c[2] for c in cand)

    def batch(self, noise=0.0, rng=None):
        rng = rng or np.random.default_rng(0)
        return lambda pts: [self.fn(B, a) + (rng.normal(0, noise) if noise else 0.0) for B, a in pts]

    def regret(self, B, a):
        return self.opt[2] - self.fn(B, a)

    def percentile(self, B, a):
        """Fraction of the search space that is strictly worse than (B, a)."""
        v = self.fn(B, a)
        return float(np.searchsorted(self.values, v, side="left") / len(self.values))


def grid_landscape():
    table = load_grid()
    return Landscape(lambda B, a: float(np.interp(np.log2(B), *table[a])), "real-grid")


def bowl(peak_B=64, peak_act="tanh"):
    def f(B, a):
        return 0.95 - 0.01 * (np.log2(B) - np.log2(peak_B)) ** 2 + (0.02 if a == peak_act else 0.0)
    return Landscape(f, f"bowl(B={peak_B},{peak_act})")


def flat():
    return Landscape(lambda B, a: 0.5, "flat")


assert ALL_B[0] == B_MIN and ALL_B[-1] == B_MAX
