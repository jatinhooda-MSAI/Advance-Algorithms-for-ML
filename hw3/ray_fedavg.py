"""Part 1.2 - FedAvg with client updates run in parallel as Ray actors (Ray Core only).

Each round: sample 4 clients, create one ClientActor per selected client (1 CPU each),
train in parallel, collect (weights, n_k), kill the actors, aggregate on the driver.

Usage:  python ray_fedavg.py --data data/Assignment3-data [--rounds 300]
Writes results/ray_results.json (curves, test accuracy, per-round actor timeline,
sequential-equivalence check and 1-CPU vs 4-CPU timing).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")          # 1 BLAS thread per process -> no CPU oversubscription
# A plain `pip install ray` has no metrics agent; without this every new worker process
# waits ~30 s retrying the agent, which makes per-round actor creation crawl.
os.environ.setdefault("RAY_enable_metrics_collection", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
import argparse, json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ray
import fl_core as F

LR, B, E = 0.1, 20, 5
CLIENTS_PER_ROUND = 4


@ray.remote(num_cpus=1, num_gpus=0)
class ClientActor:
    """One actor per selected client per round; handles that client's local training."""

    def __init__(self, client_id, data):      # Ray resolves the ObjectRef into (Xtr, ytr)
        self.k = int(client_id)
        self.X, self.y = data
        self.t_created = time.time()

    def train(self, global_params, E, B, lr, seed):
        t0 = time.time()
        p = F.client_update(global_params, self.X, self.y, E, B, lr, seed)
        return dict(k=self.k, params=p, n=len(self.y), pid=os.getpid(),
                    t_created=self.t_created, t_start=t0, t_end=time.time())


def ray_fedavg(split, data_refs, R, seed=0, test=None, eval_every=1, log_every=25, actor_cpus=1,
               progress=False):
    K = len(split)
    rng = np.random.default_rng(seed)          # same sampling stream as fl_core.run_fedavg
    params = F.init_params(seed)
    Xtr, ytr = F.pooled(split, "Xtr"), F.pooled(split, "ytr")
    Xva, yva = F.pooled(split, "Xva"), F.pooled(split, "yva")
    H = dict(round=[], train_loss=[], train_acc=[], val_loss=[], val_acc=[], timeline=[], round_time=[])
    for t in range(1, R + 1):
        r0 = time.time()
        S = rng.choice(K, size=CLIENTS_PER_ROUND, replace=False)
        actors = [ClientActor.options(num_cpus=actor_cpus).remote(k, data_refs[k])
                  for k in S]                                      # only the selected clients
        g_ref = ray.put(params)
        ref2i = {a.train.remote(g_ref, E, B, LR, F.client_seed(seed, t, k)): i
                 for i, (a, k) in enumerate(zip(actors, S))}       # all launched -> run concurrently
        outs, pending = [None] * len(S), list(ref2i)
        while pending:                                             # kill each actor as soon as it is
            done, pending = ray.wait(pending, num_returns=1)      # done, so its CPU goes to queued
            for r in done:                                         # actors (no deadlock if CPUs < 4)
                i = ref2i[r]
                outs[i] = ray.get(r)
                ray.kill(actors[i])
        # aggregate in sampling order (not completion order) -> deterministic, equals sequential
        params = F.weighted_average([o["params"] for o in outs], [o["n"] for o in outs])
        r1 = time.time()
        H["round_time"].append(r1 - r0)
        if progress:
            print(f"  round {t}/{R} took {r1 - r0:.1f}s", flush=True)
        if t <= 20 or t % 50 == 0:
            H["timeline"].append(dict(round=t, r0=r0, r1=r1, clients=[
                dict(k=o["k"], pid=o["pid"], created=o["t_created"], start=o["t_start"], end=o["t_end"])
                for o in outs]))
        if t % eval_every == 0 or t == R:
            tl, ta, _ = F.evaluate(params, Xtr, ytr)
            vl, va, _ = F.evaluate(params, Xva, yva)
            H["round"].append(t); H["train_loss"].append(tl); H["train_acc"].append(ta)
            H["val_loss"].append(vl); H["val_acc"].append(va)
        if t % log_every == 0:
            print(f"round {t:4d}  train {H['train_acc'][-1]:.4f}  val {H['val_acc'][-1]:.4f}  "
                  f"({np.mean(H['round_time'][-log_every:]):.2f}s/round)", flush=True)
    if test is not None:
        H["test_loss"], H["test_acc"], _ = F.evaluate(params, *test)
    return params, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Assignment3-data")
    ap.add_argument("--rounds", type=int, default=200)
    a = ap.parse_args()
    clients, Xte, yte = F.load_data(a.data)
    split = F.split_clients(clients)
    test = (Xte, yte)
    ncpu = min(CLIENTS_PER_ROUND, os.cpu_count() or 1)
    out = dict(cpus=ncpu, host_cpus=os.cpu_count())

    print(f"starting Ray with {ncpu} CPUs ...", flush=True)
    ray.init(num_cpus=ncpu, include_dashboard=False, log_to_driver=False)
    print("Ray started", flush=True)
    refs = [ray.put((c["Xtr"], c["ytr"])) for c in split]       # data in the object store once

    # Test R1: parallel speed-up. Same 6 rounds with actors that each request ALL ncpu CPUs
    # (so only one runs at a time = serial) vs 1 CPU per actor (4 in parallel).
    for name, ac in (("1cpu", ncpu), (f"{ncpu}cpu", 1)):
        print(f"speed test ({'serial' if ac > 1 else 'parallel'}), 6 rounds:", flush=True)
        _, Ht = ray_fedavg(split, refs, R=6, eval_every=6, log_every=6, actor_cpus=ac, progress=True)
        out[f"sec_per_round_{name}"] = float(np.mean(Ht["round_time"][1:]))
    print("sec/round serial:", out["sec_per_round_1cpu"], f" parallel ({ncpu} cpus):", out[f"sec_per_round_{ncpu}cpu"])

    # Test B: Ray result must equal the sequential implementation with the same seeds.
    pr, _ = ray_fedavg(split, refs, R=10, eval_every=10, log_every=10)
    ps, _ = F.run_fedavg(split, C=CLIENTS_PER_ROUND / len(split), E=E, B=B, lr=LR, R=10, seed=0, eval_every=10)
    out["ray_vs_sequential_max_abs_diff"] = float(max(np.max(np.abs(x - y)) for x, y in zip(pr, ps)))
    print("Ray vs sequential max |dw| after 10 rounds:", out["ray_vs_sequential_max_abs_diff"])

    # Main run
    t0 = time.time()
    print(f"main run: {a.rounds} rounds, 4 clients/round", flush=True)
    _, H = ray_fedavg(split, refs, R=a.rounds, test=test, log_every=10)
    H["total_time_s"] = time.time() - t0
    out.update(H)
    print(f"TEST ACCURACY (Ray, 4 clients/round, {a.rounds} rounds): {H['test_acc']:.4f}")
    ray.shutdown()
    os.makedirs("results", exist_ok=True)
    with open("results/ray_results.json", "w") as f:
        json.dump(out, f)
    print("saved results/ray_results.json")


if __name__ == "__main__":
    main()
