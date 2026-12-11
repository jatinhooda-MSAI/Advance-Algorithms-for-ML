"""Plot helpers shared by the run scripts and experiments."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .data import ROOT

matplotlib.use("Agg")

FIG_DIR = ROOT / "figures"
ACT_COLOR = {"relu": "#1f77b4", "sigmoid": "#d62728", "tanh": "#2ca02c"}
ACT_MARKER = {"relu": "o", "sigmoid": "s", "tanh": "^"}


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def ga_fitness(history, name="ga_fitness.png", title="GA: population fitness per generation"):
    g = [h["generation"] for h in history]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(g, [h["max"] for h in history], "o-", label="highest fitness", color="#1f77b4")
    ax.plot(g, [h["mean"] for h in history], "s-", label="average fitness", color="#ff7f0e")
    best_ever = np.maximum.accumulate([h["max"] for h in history])
    ax.plot(g, best_ever, ":", color="grey", label="best ever seen (not kept: no elitism)")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness = validation macro-F1")
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend(loc="lower right", fontsize=8)
    return save(fig, name)


def ga_genealogy(history, name="ga_genealogy.png", f_floor=0.85):
    """Non-standard plot: each individual's lifetime and its parent -> child links."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    pos = {}
    for h in history:
        for r in h["population"]:
            pos.setdefault(r["id"], []).append((h["generation"], r["B"]))
    for h in history:
        for r in h["population"]:
            if r["born"] == h["generation"] and r["parents"]:
                for pid in set(r["parents"]):
                    prev = [p for p in pos.get(pid, []) if p[0] == h["generation"] - 1]
                    if prev:
                        ax.plot([prev[0][0], h["generation"]], [prev[0][1], r["B"]], color="grey",
                                lw=.5, alpha=.35, zorder=1)
    for pid, pts in pos.items():
        if len(pts) > 1:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color="black", lw=1.2, alpha=.5, zorder=2)
    vmax = max(r["fitness"] for h in history for r in h["population"])
    for act in ACT_MARKER:
        rows = [(h["generation"], r) for h in history for r in h["population"] if r["activation"] == act]
        if not rows:
            continue
        sc = ax.scatter([x for x, _ in rows], [r["B"] for _, r in rows],
                        c=[max(r["fitness"], f_floor) for _, r in rows], cmap="viridis",
                        vmin=f_floor, vmax=vmax, marker=ACT_MARKER[act], s=46,
                        edgecolors="k", linewidths=.4, zorder=3)
    ax.set_yscale("log", base=2)
    ax.set_yticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_yticklabels([16, 32, 64, 128, 256, 512, 1024])
    ax.set_xlabel("generation")
    ax.set_ylabel("mini-batch size B")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(f"fitness (values below {f_floor} shown at {f_floor})")
    handles = [Line2D([], [], marker=m, ls="", color="w", markeredgecolor="k", markersize=7, label=a)
               for a, m in ACT_MARKER.items()]
    handles += [Line2D([], [], color="black", alpha=.5, label="one individual's lifetime"),
                Line2D([], [], color="grey", alpha=.5, label="parent -> child")]
    ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5)
    ax.set_title("GA genealogy: who lived, for how long, and whom they produced")
    return save(fig, name)


def train_curve(hist, title, name):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ep = np.arange(1, len(hist["train_f1_history"]) + 1)
    ax.plot(ep, hist["train_f1_history"], "-", color="#1f77b4", label="training macro-F1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("macro-F1 on train+validation")
    ax2 = ax.twinx()
    ax2.plot(ep, hist["train_loss_history"], "--", color="#ff7f0e", label="training loss")
    ax2.set_ylabel("cross-entropy loss")
    ax2.set_yscale("log")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    return save(fig, name)
