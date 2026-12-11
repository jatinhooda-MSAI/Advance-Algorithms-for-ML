"""Part 1: tune (B, activation) with the genetic algorithm.

    python run_ga.py [--pop 12] [--gens 15] [--lifespan 3] [--seed 0] [--jobs 4]
"""
import argparse
import json
import sys
from dataclasses import asdict

from automl.data import ROOT
from automl.ga import GAConfig, run_ga
from automl.plotting import ga_fitness, ga_genealogy
from automl.train import Objective, TrainConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--lifespan", type=int, default=3)
    ap.add_argument("--pc", type=float, default=0.9)
    ap.add_argument("--pm", type=float, default=None, help="per-gene mutation prob (default 1/11)")
    ap.add_argument("--transform", default="window", choices=["window", "raw"])
    ap.add_argument("--scale", default="log", choices=["log", "linear"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="ga")
    args = ap.parse_args()

    cfg = GAConfig(pop_size=args.pop, generations=args.gens, lifespan=args.lifespan,
                   p_crossover=args.pc, fitness_transform=args.transform, scale=args.scale,
                   seed=args.seed, **({} if args.pm is None else {"p_mutation": args.pm}))
    obj = Objective(TrainConfig(), seed=0, n_jobs=args.jobs)
    log_path = ROOT / "results" / f"{args.tag}_log.txt"
    log_f = open(log_path, "w")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"GA config: {asdict(cfg)}")
    res = run_ga(lambda pts: [r["val_f1"] for r in obj.evaluate_many(pts)], cfg, log=log)
    n_trained = sum(not c["cached"] for c in obj.calls)
    n_unique = len({(c["B"], c["activation"]) for c in obj.calls})
    b = res.best_last
    log(f"\nbest individual in the last generation: B={b['B']} activation={b['activation']} "
        f"val_F1={b['fitness']:.4f} (id {b['id']}, born gen {b['born']}, age {b['age']})")
    e = res.best_ever
    log(f"best individual ever (for reference):  B={e['B']} activation={e['activation']} "
        f"val_F1={e['fitness']:.4f}")
    log(f"fitness evaluations: {res.n_fitness_calls} requested, {n_unique} unique configs, "
        f"{n_trained} trained now (rest from cache)")
    out = dict(config=res.config, train_config=asdict(obj.cfg), history=res.history,
               best_last=res.best_last, best_ever=res.best_ever, n_fitness_calls=res.n_fitness_calls,
               n_unique=n_unique, command=" ".join(sys.argv))
    with open(ROOT / "results" / f"{args.tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    ga_fitness(res.history, name=f"{args.tag}_fitness.png")
    ga_genealogy(res.history, name=f"{args.tag}_genealogy.png")


if __name__ == "__main__":
    main()
