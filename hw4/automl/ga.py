"""Genetic algorithm from scratch: roulette selection, one-point crossover, bit-flip mutation
and age-based survivor selection.

Chromosome: 10 bits for B (log2 scale, 0...0 = 16, 1...1 = 1024) + 1 integer activation gene.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

import numpy as np

ACT_LIST = ("relu", "sigmoid", "tanh")
N_BITS = 10
L = N_BITS + 1
B_MIN, B_MAX = 16, 1024


def decode_B(bits: Sequence[int], scale: str = "log") -> int:
    k = int("".join(str(int(b)) for b in bits), 2)
    frac = k / (2 ** N_BITS - 1)
    if scale == "log":
        B = 2 ** (np.log2(B_MIN) + frac * (np.log2(B_MAX) - np.log2(B_MIN)))
    elif scale == "linear":
        B = B_MIN + frac * (B_MAX - B_MIN)
    else:
        raise ValueError(f"unknown scale {scale!r}")
    return int(np.clip(round(float(B)), B_MIN, B_MAX))


def decode(genes: Sequence[int], scale: str = "log") -> tuple[int, str]:
    return decode_B(genes[:N_BITS], scale), ACT_LIST[int(genes[N_BITS]) % len(ACT_LIST)]


def random_genes(rng: np.random.Generator) -> list[int]:
    return [int(b) for b in rng.integers(0, 2, N_BITS)] + [int(rng.integers(len(ACT_LIST)))]


def roulette_probs(fitness: Sequence[float], transform: str = "window") -> np.ndarray:
    """raw: p_i = f_i / sum(f). window: p_i = (f_i - min f) / sum(f - min f).
    NaN counts as 0; if all weights are 0 the wheel is uniform."""
    f = np.asarray(fitness, dtype=float)
    if f.size == 0:
        raise ValueError("empty population")
    f = np.where(np.isfinite(f), f, 0.0)
    if transform == "raw":
        w = np.clip(f, 0.0, None)
    elif transform == "window":
        w = f - f.min()
    else:
        raise ValueError(f"unknown fitness transform {transform!r}")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(f.size, 1.0 / f.size)
    return w / total


def roulette_select(probs: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    edges = np.cumsum(probs)
    spins = rng.random(k) * edges[-1]
    return np.minimum(np.searchsorted(edges, spins, side="right"), len(probs) - 1)


def one_point_crossover(a: Sequence[int], b: Sequence[int], rng: np.random.Generator,
                        cut: int | None = None) -> tuple[list[int], list[int]]:
    if len(a) != len(b):
        raise ValueError("parents differ in length")
    if cut is None:
        cut = int(rng.integers(1, len(a)))
    return list(a[:cut]) + list(b[cut:]), list(b[:cut]) + list(a[cut:])


def mutate(genes: Sequence[int], p: float, rng: np.random.Generator) -> list[int]:
    g = list(genes)
    for i in range(N_BITS):
        if rng.random() < p:
            g[i] = 1 - g[i]
    if rng.random() < p:
        others = [j for j in range(len(ACT_LIST)) if j != g[N_BITS]]
        g[N_BITS] = int(rng.choice(others))
    return g


@dataclass
class GAConfig:
    pop_size: int = 12
    generations: int = 15
    lifespan: int = 3
    p_crossover: float = 0.9
    p_mutation: float = 1.0 / L
    fitness_transform: str = "window"
    scale: str = "log"
    seed: int = 0

    def validate(self):
        if self.pop_size < 2:
            raise ValueError("pop_size must be >= 2 (crossover needs two parents)")
        if self.lifespan < 1:
            raise ValueError("lifespan must be >= 1")
        if self.generations < 0:
            raise ValueError("generations must be >= 0")
        for name in ("p_crossover", "p_mutation"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass
class Individual:
    id: int
    genes: list
    born: int
    age: int
    parents: tuple = ()
    fitness: float | None = None

    def hp(self, scale):
        return decode(self.genes, scale)


@dataclass
class GAResult:
    config: dict
    history: list = field(default_factory=list)
    best_last: dict | None = None
    best_ever: dict | None = None
    n_fitness_calls: int = 0


def _snapshot(pop, gen, scale):
    rows = []
    for ind in pop:
        B, act = ind.hp(scale)
        rows.append(dict(id=ind.id, B=B, activation=act, age=ind.age, born=ind.born,
                         parents=list(ind.parents), fitness=ind.fitness, genes=list(ind.genes)))
    f = np.array([r["fitness"] for r in rows])
    return dict(generation=gen, mean=float(f.mean()), max=float(f.max()), min=float(f.min()),
                n_unique=len({(r["B"], r["activation"]) for r in rows}), population=rows)


def run_ga(fitness_fn: Callable[[list], list], cfg: GAConfig = GAConfig(),
           initial_genes: list | None = None, log: Callable[[str], None] | None = print) -> GAResult:
    """fitness_fn maps a list of (B, activation) to a list of floats.

    Every individual lives `lifespan` generations (ages start staggered), so about
    pop_size / lifespan are replaced each generation. No elitism."""
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    next_id = 0
    out = GAResult(config=asdict(cfg))

    def evaluate(inds):
        todo = [i for i in inds if i.fitness is None]
        if todo:
            vals = fitness_fn([i.hp(cfg.scale) for i in todo])
            out.n_fitness_calls += len(todo)
            for ind, v in zip(todo, vals):
                v = float(v)
                ind.fitness = v if np.isfinite(v) else 0.0

    pop = []
    for i in range(cfg.pop_size):
        if initial_genes is not None:
            genes = list(initial_genes[i % len(initial_genes)])
        else:
            genes = random_genes(rng)
        pop.append(Individual(next_id, genes, born=0, age=i % cfg.lifespan))
        next_id += 1
    evaluate(pop)
    out.history.append(_snapshot(pop, 0, cfg.scale))

    for gen in range(1, cfg.generations + 1):
        for ind in pop:
            ind.age += 1
        n_new = sum(ind.age >= cfg.lifespan for ind in pop)
        probs = roulette_probs([ind.fitness for ind in pop], cfg.fitness_transform)
        children = []
        while len(children) < n_new:
            ia, ib = roulette_select(probs, 2, rng)
            a, b = pop[ia], pop[ib]
            if rng.random() < cfg.p_crossover:
                c1, c2 = one_point_crossover(a.genes, b.genes, rng)
            else:
                c1, c2 = list(a.genes), list(b.genes)
            for c in (c1, c2):
                if len(children) < n_new:
                    children.append(Individual(next_id, mutate(c, cfg.p_mutation, rng), born=gen,
                                               age=0, parents=(a.id, b.id)))
                    next_id += 1
        pop = [ind for ind in pop if ind.age < cfg.lifespan] + children
        evaluate(children)
        snap = _snapshot(pop, gen, cfg.scale)
        out.history.append(snap)
        if log:
            best = max(snap["population"], key=lambda r: r["fitness"])
            log(f"gen {gen:3d}  mean={snap['mean']:.4f}  max={snap['max']:.4f}  "
                f"unique={snap['n_unique']:2d}  born={n_new}  best=B{best['B']}/{best['activation']}")

    out.best_last = max(out.history[-1]["population"], key=lambda r: r["fitness"])
    out.best_ever = max((r for h in out.history for r in h["population"]), key=lambda r: r["fitness"])
    return out


def random_search(fitness_fn, n: int, seed: int = 0, scale: str = "log") -> list[tuple]:
    rng = np.random.default_rng(seed)
    pts = [decode(random_genes(rng), scale) for _ in range(n)]
    vals = fitness_fn(pts)
    return [(p[0], p[1], float(v)) for p, v in zip(pts, vals)]
