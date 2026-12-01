"""Make every figure in the report from results/*.json (+ the raw data for the data plots).
Usage: python make_plots.py --data data/Assignment3-data
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fl_core as F

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
CHARS = [str(i) for i in range(10)] + [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]
C1, C2, C3, GR = "#2a6f97", "#d1495b", "#edae49", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def J(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def load_p2():
    """Merge the Part 2 result files (the noise sweep ran in two workers), one entry per b."""
    out = {}
    for n in ("part2_noise.json", "part2_noise_hi.json"):
        for p in (J(n) or []):
            out.setdefault(p["b"], p)
    return [out[b] for b in sorted(out)] or None


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name)); plt.close(fig); print("figure", name)


def data_plots(data_dir):
    clients, Xte, yte = F.load_data(data_dir)
    y = np.concatenate([c[1] for c in clients])
    cnt = np.bincount(y, minlength=62)
    fig = plt.figure(figsize=(10, 6.2))
    ax = fig.add_axes([0.06, 0.62, 0.62, 0.33])
    cols = [C1] * 10 + [C2] * 26 + [C3] * 26
    ax.bar(range(62), cnt, color=cols)
    ax.set_xticks(range(62)); ax.set_xticklabels(CHARS, fontsize=6)
    ax.set_title(f"All 100 clients: {len(y):,} images, 62 classes (blue digits, red upper, yellow lower)")
    ax.set_ylabel("images")
    ax2 = fig.add_axes([0.75, 0.62, 0.23, 0.33])
    ns = [len(c[1]) for c in clients]
    ax2.hist(ns, bins=20, color=GR); ax2.set_title("Images per client"); ax2.set_xlabel("n_k")
    pick = [int(np.argmin(ns)), 1, 10, 50, int(np.argmax(ns))]
    for j, k in enumerate(pick):
        a = fig.add_axes([0.06 + j * 0.19, 0.08, 0.16, 0.38])
        ck = np.bincount(clients[k][1], minlength=62)
        a.bar(range(62), ck, color=cols, width=1.0)
        a.set_title(f"client {k}: n={ns[k]}, {np.count_nonzero(ck)} classes", fontsize=8)
        a.set_xticks([0, 10, 36, 61]); a.set_xticklabels(["0", "A", "a", "z"], fontsize=7)
    save(fig, "fig_data_distribution.png")
    # example images
    fig, axs = plt.subplots(2, 10, figsize=(9, 2.1))
    X0, y0 = clients[0]
    for i, a in enumerate(axs.ravel()):
        a.imshow(X0[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1); a.set_title(CHARS[y0[i]], fontsize=8); a.axis("off")
    save(fig, "fig_examples.png")
    return clients, Xte, yte


def curves(ax_l, ax_a, H, label="", test=None):
    r = H["round"]
    ax_l.plot(r, H["train_loss"], color=C1, label="train"); ax_l.plot(r, H["val_loss"], color=C2, label="validation")
    ax_a.plot(r, H["train_acc"], color=C1, label="train"); ax_a.plot(r, H["val_acc"], color=C2, label="validation")
    if test is not None:
        ax_a.axhline(test, color=GR, ls="--", lw=1, label=f"test (final) = {test:.3f}")
    ax_l.set_xlabel("communication round"); ax_a.set_xlabel("communication round")
    ax_l.set_ylabel("cross-entropy loss"); ax_a.set_ylabel("accuracy")
    ax_l.set_title(f"Loss {label}"); ax_a.set_title(f"Accuracy {label}")
    ax_l.legend(frameon=False); ax_a.legend(frameon=False)


def part1_plots():
    H = J("part1_main.json")
    if H:
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
        curves(a, b, H, "(FedAvg, C=0.1, E=5, B=20, lr=0.1)", H.get("test_acc"))
        save(fig, "fig_p1_curves.png")
        # non-standard 1: per-client validation accuracy over rounds
        M = np.array(H["client_val_acc"]).T          # clients x checkpoints
        order = np.argsort(M[:, -1])
        part = np.zeros(100)
        for S in H["selected"]:
            part[S] += 1
        fig = plt.figure(figsize=(10, 4.2))
        ax = fig.add_axes([0.06, 0.12, 0.66, 0.8])
        im = ax.imshow(M[order], aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
                       extent=[H["client_round"][0] - 5, H["client_round"][-1] + 5, 100, 0])
        ax.set_xlabel("communication round"); ax.set_ylabel("client (sorted by final val acc)")
        ax.set_title("Per-client validation accuracy of the global model")
        fig.colorbar(im, ax=ax, fraction=0.04)
        ax2 = fig.add_axes([0.8, 0.12, 0.17, 0.8])
        ax2.scatter(part, M[:, -1], s=10, color=C1)
        ax2.set_xlabel("# rounds client was sampled"); ax2.set_ylabel("final val acc")
        cc = np.corrcoef(part, M[:, -1])[0, 1]
        ax2.set_title(f"participation vs acc (r={cc:.2f})", fontsize=8)
        save(fig, "fig_p1_client_heatmap.png")
        # non-standard 2: client drift per round
        D = np.array(H["drift"])
        fig, ax = plt.subplots(figsize=(10, 2.8))
        r = np.arange(1, len(D) + 1)
        ax.fill_between(r, D.min(1), D.max(1), color=C1, alpha=0.25, label="min-max over the 10 clients")
        ax.plot(r, D.mean(1), color=C1, label="mean")
        ax.set_xlabel("communication round"); ax.set_ylabel("||w_k - w_global||")
        ax.set_title("Client drift: distance of each local model from the global model it started from (E=5)")
        ax.legend(frameon=False)
        save(fig, "fig_p1_drift.png")
    S = J("part1_sweep.json")
    if S:
        Cs, Es = sorted({s["C"] for s in S}), sorted({s["E"] for s in S})
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
        sty = {1: ":", 5: "-", 10: "--"}; col = {0.02: C3, 0.05: C2, 0.1: C1}
        for s in S:
            axs[0].plot(s["round"], s["val_acc"], ls=sty[s["E"]], color=col[s["C"]], label=f"C={s['C']}, E={s['E']}")
        axs[0].set_xlabel("communication round"); axs[0].set_ylabel("validation accuracy")
        axs[0].legend(frameon=False, fontsize=6, ncol=3); axs[0].set_title("Validation accuracy, all (C, E)")
        for ax, key, ttl in [(axs[1], "train_acc", "Final train acc"), (axs[2], "val_acc", "Final val acc")]:
            G = np.array([[next(s for s in S if s["C"] == c and s["E"] == e)[key][-1] for e in Es] for c in Cs])
            im = ax.imshow(G, cmap="viridis", vmin=G.min() - 0.02, vmax=G.max())
            for i in range(len(Cs)):
                for j in range(len(Es)):
                    ax.text(j, i, f"{G[i, j]:.3f}", ha="center", va="center", color="k" if G[i, j] > (G.min() + G.max()) / 2 else "w", fontsize=8)
            ax.set_xticks(range(len(Es))); ax.set_xticklabels([f"E={e}" for e in Es])
            ax.set_yticks(range(len(Cs))); ax.set_yticklabels([f"C={c}" for c in Cs]); ax.set_title(ttl + " (200 rounds)")
        save(fig, "fig_p1_sweep.png")


def tests_plots():
    T = J("tests.json")
    if not T:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
    t = T["iid_vs_noniid"]
    axs[0].plot(t["round"], t["noniid_val"], color=C1, label=f"natural non-IID (test {t['noniid_test']:.3f})")
    axs[0].plot(t["round"], t["iid_val"], color=C2, label=f"IID reshuffle (test {t['iid_test']:.3f})")
    axs[0].set_title("T8: non-IID vs IID client data"); axs[0].legend(frameon=False, fontsize=7)
    w = T["weighting"]
    axs[1].plot(w["round"], w["samples_val"], color=C1, label=f"n_k-weighted (test {w['samples_test']:.3f})")
    axs[1].plot(w["round"], w["uniform_val"], color=C3, label=f"uniform (test {w['uniform_test']:.3f})")
    axs[1].set_title("T9: aggregation weights"); axs[1].legend(frameon=False, fontsize=7)
    for E, c in zip(["1", "5", "20"], [C3, C1, C2]):
        d = T["drift_vs_E"][E]
        axs[2].plot(range(1, len(d["mean_drift_per_round"]) + 1), d["mean_drift_per_round"], color=c,
                    label=f"E={E} (val {d['val_acc']:.3f} @60)")
    axs[2].set_title("T11: client drift vs local epochs"); axs[2].set_ylabel("mean ||w_k - w||")
    axs[2].legend(frameon=False, fontsize=7)
    for a in axs[:2]:
        a.set_ylabel("validation accuracy")
    for a in axs:
        a.set_xlabel("communication round")
    save(fig, "fig_tests.png")


def ray_plots():
    R = J("ray_results.json")
    if not R:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    curves(a, b, R, "(Ray, 4 actors/round)", R.get("test_acc"))
    save(fig, "fig_ray_curves.png")
    # non-standard: Gantt chart of the 4 actors in each of the first rounds
    tl = [x for x in R["timeline"] if x["round"] <= 8]
    t0 = tl[0]["r0"]
    fig, ax = plt.subplots(figsize=(10, 3.0))
    sp, tr = [], []
    for x in tl:
        ax.axvspan(x["r0"] - t0, x["r1"] - t0, color=GR, alpha=0.08 if x["round"] % 2 else 0.18)
        ax.text((x["r0"] + x["r1"]) / 2 - t0, 4.05, f"round {x['round']}", ha="center", fontsize=7)
        for j, c in enumerate(x["clients"]):
            ax.barh(j, c["created"] - x["r0"], left=x["r0"] - t0, color=C3, height=0.6)
            ax.barh(j, c["start"] - c["created"], left=c["created"] - t0, color=GR, height=0.6)
            ax.barh(j, max(c["end"] - c["start"], 0.004), left=c["start"] - t0, color=C1, height=0.6)
            sp.append(c["created"] - x["r0"]); tr.append(c["end"] - c["start"])
    ax.set_yticks(range(4)); ax.set_yticklabels([f"actor {j + 1}" for j in range(4)])
    ax.set_ylim(-0.6, 4.4)
    ax.set_xlabel("seconds since round 1 started")
    ax.set_title(f"Ray actors per round: yellow = process start-up (median {1000 * np.median(sp):.0f} ms), "
                 f"gray = waiting, blue = local training (median {1000 * np.median(tr):.0f} ms)", fontsize=8.5)
    save(fig, "fig_ray_timeline.png")


def part2_plots(clients):
    P = load_p2()
    if not P:
        return
    bs = [p["b"] for p in P]
    main = next((p for p in P if abs(p["b"] - 0.3) < 1e-9), P[len(P) // 2])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].plot(main["round"], main["train_acc"], color=C1, label="train (perturbed data)")
    axs[0].plot(main["round"], main["val_acc"], color=C2, label="validation (perturbed data)")
    axs[0].plot(main["round"], main["test_acc_curve"], color=GR, ls="--", label=f"test (clean), final {main['test_acc']:.3f}")
    axs[0].set_title(f"Perturbed training, b = {main['b']}"); axs[0].set_xlabel("communication round")
    axs[0].set_ylabel("accuracy"); axs[0].legend(frameon=False)
    cmap = plt.get_cmap("viridis")
    for i, p in enumerate(P):
        axs[1].plot(p["round"], p["val_acc"], color=cmap(i / (len(P) - 1)), label=f"b={p['b']}")
    axs[1].set_title("Validation accuracy for every noise scale"); axs[1].set_xlabel("communication round")
    axs[1].legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "fig_p2_curves.png")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(bs, [p["train_acc"][-1] for p in P], "o-", color=C1, label="final training accuracy (on perturbed train data)")
    ax.plot(bs, [p["clean_train_acc"][-1] for p in P], "s--", color=C3, label="same model on clean train data")
    ax.plot(bs, [p["test_acc"] for p in P], "^-", color=C2, label="test accuracy (clean held-out data)")
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xticks(bs); ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("Laplace noise scale b (symlog axis; b = 0 is the noiseless baseline)")
    ax.set_ylabel("accuracy"); ax.set_title("Accuracy vs noise scale (FedAvg C=0.1, E=5, 200 rounds)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_p2_acc_vs_b.png")
    # non-standard: per-class test accuracy vs b, plus what the images look like
    M = np.array([p["test_per_class_acc"] for p in P]).T
    fig = plt.figure(figsize=(10, 5.8))
    ax = fig.add_axes([0.05, 0.08, 0.6, 0.85])
    order = np.argsort(-np.nan_to_num(M[:, 0]))
    im = ax.imshow(M[order], aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(62)); ax.set_yticklabels([CHARS[i] for i in order], fontsize=5)
    ax.set_xticks(range(len(bs))); ax.set_xticklabels([str(b) for b in bs]); ax.set_xlabel("noise scale b")
    ax.set_title("Per-class test accuracy vs noise (classes sorted by noiseless accuracy)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    X0 = clients[0][0][0]
    rng = np.random.default_rng(0)
    for i, b in enumerate(bs):
        a = fig.add_axes([0.72 + (i % 2) * 0.13, 0.78 - (i // 2) * 0.175, 0.11, 0.15])
        a.imshow(X0.reshape(28, 28) + (rng.laplace(0, b, (28, 28)) if b > 0 else 0), cmap="gray", vmin=0, vmax=1)
        a.set_title(f"b={b}", fontsize=7); a.axis("off")
    save(fig, "fig_p2_per_class.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Assignment3-data")
    a = ap.parse_args()
    clients, _, _ = data_plots(a.data)
    part1_plots(); tests_plots(); ray_plots(); part2_plots(clients)
