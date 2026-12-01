"""Run all sequential experiments and validation tests; results go to results/*.json.

Usage:  python run_experiments.py --data <dir with train_data.npy> --what part1|sweep|part2|tests|all
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fl_core as F

LR, B, E_MAIN, C_MAIN = 0.1, 20, 5, 0.1
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f)
    print("saved", name, flush=True)


def part1(sp, test):
    t0 = time.time()
    _, H = F.run_fedavg(sp, C=C_MAIN, E=E_MAIN, B=B, lr=LR, R=300, seed=0, eval_every=1,
                        test=test, client_eval_every=10, track_drift=True)
    H["time_s"] = time.time() - t0
    save("part1_main.json", H)


def sweep(sp, test):
    res = []
    for C in [0.02, 0.05, 0.10]:
        for E in [1, 5, 10]:
            t0 = time.time()
            _, H = F.run_fedavg(sp, C=C, E=E, B=B, lr=LR, R=200, seed=0, eval_every=10, test=test)
            res.append(dict(C=C, E=E, round=H["round"], train_acc=H["train_acc"], val_acc=H["val_acc"],
                            train_loss=H["train_loss"], val_loss=H["val_loss"], test_acc=H["test_acc"],
                            time_s=time.time() - t0))
            print(f"C={C} E={E} train={H['train_acc'][-1]:.4f} val={H['val_acc'][-1]:.4f} "
                  f"test={H['test_acc']:.4f}", flush=True)
    save("part1_sweep.json", res)


def part2(sp, test, bs=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0), out="part2_noise.json"):
    res = []
    for b in bs:
        noisy = F.perturb_clients(sp, b, seed=0)
        t0 = time.time()
        _, H = F.run_fedavg(noisy, C=C_MAIN, E=E_MAIN, B=B, lr=LR, R=200, seed=0, eval_every=5,
                            test=test, clean_split=sp)
        res.append(dict(b=b, round=H["round"], train_acc=H["train_acc"], val_acc=H["val_acc"],
                        train_loss=H["train_loss"], val_loss=H["val_loss"],
                        clean_train_acc=H["clean_train_acc"], test_acc_curve=H["test_acc_curve"],
                        test_acc=H["test_acc"], test_per_class_acc=H["test_per_class_acc"],
                        time_s=time.time() - t0))
        print(f"b={b} train(noisy)={H['train_acc'][-1]:.4f} val={H['val_acc'][-1]:.4f} "
              f"test={H['test_acc']:.4f}", flush=True)
        save(out, res)


def tests(sp, test, clients):
    T = {}
    # T1 gradient check of the hand-written backprop (float64, finite differences)
    rng = np.random.default_rng(1)
    p = F.init_params(3, dtype=np.float64)
    for w in p:
        w += rng.normal(0, 0.01, w.shape)
    X = F.preprocess(sp[0]["Xtr"][:16].astype(np.float64)); y = sp[0]["ytr"][:16]
    _, g = F.loss_and_grad(p, X, y)
    errs = []
    for j in range(4):
        for _ in range(25):
            i = tuple(rng.integers(0, s) for s in p[j].shape)
            old = p[j][i]; h = 1e-6
            p[j][i] = old + h; lp = F.loss_and_grad(p, X, y)[0]
            p[j][i] = old - h; lm = F.loss_and_grad(p, X, y)[0]
            p[j][i] = old
            num = (lp - lm) / (2 * h); ana = g[j][i]
            errs.append(abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    T["grad_check_max_rel_err"] = float(max(errs))

    # T2 FedSGD equivalence: C=1, E=1, full batch  ==  centralized full-batch GD on pooled data
    sp64 = [dict(Xtr=c["Xtr"].astype(np.float64), ytr=c["ytr"], Xva=c["Xva"], yva=c["yva"]) for c in sp]
    pf = F.init_params(0, dtype=np.float64); pc = [w.copy() for w in pf]
    Xall = F.preprocess(F.pooled(sp64, "Xtr")); yall = F.pooled(sp64, "ytr")
    diffs = []
    for t in range(1, 4):
        locs = [F.client_update(pf, c["Xtr"], c["ytr"], 1, 0, LR, 0) for c in sp64]
        pf = F.weighted_average(locs, [len(c["ytr"]) for c in sp64])
        _, g = F.loss_and_grad(pc, Xall, yall)
        pc = [w - LR * gw for w, gw in zip(pc, g)]
        diffs.append(float(max(np.max(np.abs(a - b_)) for a, b_ in zip(pf, pc))))
    T["fedsgd_vs_centralized_max_abs_diff_per_round"] = diffs
    # ...and with uniform (unweighted) averaging the equivalence should BREAK
    locs = [F.client_update(F.init_params(0, np.float64), c["Xtr"], c["ytr"], 1, 0, LR, 0) for c in sp64]
    pu = F.weighted_average(locs, [1] * len(sp64))
    pc1 = F.init_params(0, np.float64); _, g = F.loss_and_grad(pc1, Xall, yall)
    pc1 = [w - LR * gw for w, gw in zip(pc1, g)]
    T["uniform_avg_vs_centralized_max_abs_diff"] = float(max(np.max(np.abs(a - b_)) for a, b_ in zip(pu, pc1)))

    # T3 aggregation sanity: averaging identical models returns the model; equal n_k => equal weights
    p0 = F.init_params(5)
    T["avg_identical_models_max_diff"] = float(max(np.max(np.abs(a - b_)) for a, b_ in
                                               zip(F.weighted_average([p0, p0, p0], [3, 10, 200]), p0)))
    qa, qb = F.init_params(6), F.init_params(7)
    T["equal_weights_vs_uniform_max_diff"] = float(max(np.max(np.abs(a - b_)) for a, b_ in
                                                   zip(F.weighted_average([qa, qb], [50, 50]),
                                                       F.weighted_average([qa, qb], [1, 1]))))

    # T4 determinism and b=0 identity
    pa, _ = F.run_fedavg(sp, 0.1, 2, B, LR, 5, seed=11, eval_every=5)
    pb, _ = F.run_fedavg(sp, 0.1, 2, B, LR, 5, seed=11, eval_every=5)
    pz, _ = F.run_fedavg(F.perturb_clients(sp, 0.0), 0.1, 2, B, LR, 5, seed=11, eval_every=5)
    T["same_seed_identical"] = bool(all(np.array_equal(a, b_) for a, b_ in zip(pa, pb)))
    T["b0_identical_to_noiseless"] = bool(all(np.array_equal(a, b_) for a, b_ in zip(pa, pz)))

    # T5 Laplace noise statistics vs theory (mean 0, var 2b^2, P(|eps|>b)=e^-1)
    stats = []
    for b in [0.1, 0.5, 1.0]:
        nz = F.perturb_clients(sp, b, seed=0)
        eps = np.concatenate([(n["Xtr"] - c["Xtr"]).ravel() for n, c in zip(nz, sp)]).astype(np.float64)
        stats.append(dict(b=b, n=int(eps.size), mean=float(eps.mean()), var=float(eps.var()),
                          var_theory=2 * b * b, tail=float(np.mean(np.abs(eps) > b)),
                          tail_theory=float(np.exp(-1)), median_abs=float(np.median(np.abs(eps))),
                          median_abs_theory=float(b * np.log(2))))
    T["laplace_stats"] = stats

    # T6 C edge cases
    T["num_selected"] = {"C=0.005": F.num_selected(0.005, 100), "C=0.02": F.num_selected(0.02, 100),
                         "C=0.1": F.num_selected(0.1, 100), "C=1.0": F.num_selected(1.0, 100)}
    try:
        F.num_selected(0.0, 100); T["C0_raises"] = False
    except ValueError:
        T["C0_raises"] = True

    # T7 test-set isolation: exact duplicate images between test and train
    trh = {x.tobytes() for c in sp for x in np.concatenate([c["Xtr"], c["Xva"]])}
    T["test_images_also_in_train"] = int(sum(x.tobytes() in trh for x in test[0]))
    T["n_test"] = int(len(test[1]))
    # local data not shared: every client's train+val partition its own data exactly
    T["split_partition_ok"] = bool(all(len(c["ytr"]) + len(c["yva"]) == len(y_) and len(c["yva"]) >= 1
                                       for c, (_, y_) in zip(sp, clients)))

    # T8 IID reshuffle vs natural non-IID split (same client sizes)
    rng = np.random.default_rng(0)
    Xp, yp = F.pooled(sp, "Xtr"), F.pooled(sp, "ytr"); perm = rng.permutation(len(yp))
    Xp, yp = Xp[perm], yp[perm]; iid = []; s = 0
    for c in sp:
        n = len(c["ytr"]); iid.append(dict(Xtr=Xp[s:s + n], ytr=yp[s:s + n], Xva=c["Xva"], yva=c["yva"])); s += n
    _, Hn = F.run_fedavg(sp, C_MAIN, E_MAIN, B, LR, 150, seed=0, eval_every=10, test=test)
    _, Hi = F.run_fedavg(iid, C_MAIN, E_MAIN, B, LR, 150, seed=0, eval_every=10, test=test)
    T["iid_vs_noniid"] = dict(round=Hn["round"], noniid_val=Hn["val_acc"], iid_val=Hi["val_acc"],
                              noniid_test=Hn["test_acc"], iid_test=Hi["test_acc"])

    # T9 sample-weighted vs uniform aggregation on the real (unbalanced) clients
    _, Hu = F.run_fedavg(sp, C_MAIN, E_MAIN, B, LR, 150, seed=0, eval_every=10, test=test, weighting="uniform")
    T["weighting"] = dict(round=Hn["round"], samples_val=Hn["val_acc"], uniform_val=Hu["val_acc"],
                          samples_test=Hn["test_acc"], uniform_test=Hu["test_acc"])

    # T10 shuffled labels: nothing learnable -> val/test at most the majority-class rate
    shuf = []
    for c in sp:
        shuf.append(dict(Xtr=c["Xtr"], ytr=rng.permutation(F.pooled(sp, "ytr"))[:len(c["ytr"])],
                         Xva=c["Xva"], yva=c["yva"]))
    _, Hs = F.run_fedavg(shuf, C_MAIN, E_MAIN, B, LR, 100, seed=0, eval_every=10, test=test)
    T["shuffled_labels"] = dict(train_acc=Hs["train_acc"][-1], val_acc=Hs["val_acc"][-1], test_acc=Hs["test_acc"],
                                majority_rate_test=float(np.bincount(test[1]).max() / len(test[1])),
                                chance=1 / 62)

    # T11 client drift vs local epochs
    dr = {}
    for E in [1, 5, 20]:
        _, Hd = F.run_fedavg(sp, C_MAIN, E, B, LR, 60, seed=0, eval_every=60, track_drift=True)
        dr[str(E)] = dict(mean_drift_per_round=[float(np.mean(d)) for d in Hd["drift"]], val_acc=Hd["val_acc"][-1])
    T["drift_vs_E"] = dr
    save("tests.json", T)
    for k, v in T.items():
        if not isinstance(v, dict) or k in ("num_selected",):
            print(k, v if not isinstance(v, list) or len(v) < 6 else v[:3], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--what", default="all")
    ap.add_argument("--bs", default="")
    ap.add_argument("--out", default="part2_noise.json")
    a = ap.parse_args()
    clients, Xte, yte = F.load_data(a.data)
    sp = F.split_clients(clients)
    test = (Xte, yte)
    for w in (["part1", "sweep", "part2", "tests"] if a.what == "all" else a.what.split(",")):
        t0 = time.time()
        {"part1": lambda: part1(sp, test), "sweep": lambda: sweep(sp, test),
         "part2": lambda: part2(sp, test, *([[float(x) for x in a.bs.split(",")], a.out] if a.bs else [])), "tests": lambda: tests(sp, test, clients)}[w]()
        print(f"== {w} done in {time.time() - t0:.0f}s", flush=True)
