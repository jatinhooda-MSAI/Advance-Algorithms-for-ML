"""Model, training loop and the cached black-box objective shared by the GA and BO."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .data import N_CLASSES, ROOT, Split, load_split

ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
B_MIN, B_MAX = 16, 1024
CACHE_DIR = ROOT / "results" / "cache"
UNIFORM_LOSS = math.log(N_CLASSES)
# A blown-up net can have a finite loss, so NaN alone does not catch divergence.
DIVERGED_LOSS = 3 * UNIFORM_LOSS


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple[int, ...] = (256, 128)
    lr: float = 0.1
    momentum: float = 0.0
    max_epochs: int = 200
    patience: int = 10
    min_delta: float = 1e-3
    stop_rule: str = "val+loss"
    loss_rel_tol: float = 0.05
    loss_abs_tol: float = 0.01
    chance_guard: bool = True
    shuffle_labels: bool = False
    train_frac: float = 1.0

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


def check_hparams(B, activation) -> tuple[int, str]:
    if isinstance(B, (float, np.floating)):
        if not math.isfinite(B):
            raise ValueError(f"batch size must be finite, got {B}")
        B = int(round(B))
    B = int(B)
    if not B_MIN <= B <= B_MAX:
        raise ValueError(f"batch size {B} outside [{B_MIN}, {B_MAX}]")
    activation = str(activation).lower()
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; expected one of {list(ACTIVATIONS)}")
    return B, activation


def build_model(activation: str, hidden=(256, 128), n_in=784, n_out=N_CLASSES) -> nn.Module:
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), ACTIVATIONS[activation]()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


@torch.no_grad()
def macro_f1(model: nn.Module, X: torch.Tensor, y: np.ndarray) -> float:
    model.eval()
    pred = model(X).argmax(1).numpy()
    model.train()
    return float(f1_score(y, pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0))


def _epoch(model, opt, loss_fn, X, y, B, gen) -> tuple[float, int, bool]:
    n = len(X)
    perm = torch.randperm(n, generator=gen)
    total, steps = 0.0, 0
    for i in range(0, n, B):
        idx = perm[i:i + B]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(X[idx]), y[idx])
        if not torch.isfinite(loss):
            return float("nan"), steps, True
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
        steps += 1
    return total / n, steps, False


def _converged(cfg: TrainConfig, since_best: int, hist_loss: list) -> bool:
    if since_best < cfg.patience:
        return False
    if cfg.chance_guard and min(hist_loss) > 0.9 * UNIFORM_LOSS:
        return False
    if cfg.stop_rule == "val":
        return True
    if cfg.stop_rule != "val+loss":
        raise ValueError(f"unknown stop_rule {cfg.stop_rule!r}")
    if len(hist_loss) <= cfg.patience:
        return False
    drop = hist_loss[-cfg.patience - 1] - hist_loss[-1]
    return drop < max(cfg.loss_rel_tol * hist_loss[-1], cfg.loss_abs_tol)


def train_and_score(B: int, activation: str, split: Split, cfg: TrainConfig = TrainConfig(),
                    seed: int = 0) -> dict:
    """Train on the 80% split until converged; return the best validation macro-F1."""
    B, activation = check_hparams(B, activation)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)

    X_tr, y_tr = split.X_train, split.y_train
    if cfg.train_frac < 1.0:
        keep = rng.permutation(len(X_tr))[: max(B_MAX, int(cfg.train_frac * len(X_tr)))]
        X_tr, y_tr = X_tr[keep], y_tr[keep]
    if cfg.shuffle_labels:
        y_tr = rng.permutation(y_tr)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv = torch.from_numpy(split.X_val)

    model = build_model(activation, cfg.hidden)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    loss_fn = nn.CrossEntropyLoss()

    best, best_epoch = -1.0, 0
    ref, since_best, steps = -1.0, 0, 0
    hist_f1, hist_loss = [], []
    diverged, stopped_by_rule, t0 = False, False, time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        loss, s, diverged = _epoch(model, opt, loss_fn, Xt, yt, min(B, len(Xt)), gen)
        steps += s
        if diverged or loss > DIVERGED_LOSS:
            diverged = True
            break
        f1 = macro_f1(model, Xv, split.y_val)
        hist_loss.append(loss)
        hist_f1.append(f1)
        if f1 > best:
            best, best_epoch = f1, epoch
        if f1 > ref + cfg.min_delta:
            ref, since_best = f1, 0
        else:
            since_best += 1
        if _converged(cfg, since_best, hist_loss):
            stopped_by_rule = True
            break
    return dict(B=B, activation=activation, seed=seed, val_f1=max(best, 0.0), best_epoch=best_epoch,
                epochs_run=len(hist_f1), steps=steps, seconds=round(time.time() - t0, 2),
                diverged=diverged, converged=stopped_by_rule,
                val_f1_history=hist_f1, train_loss_history=hist_loss, config=asdict(cfg))


def _cache_path(cfg: TrainConfig, B: int, activation: str, seed: int) -> Path:
    return CACHE_DIR / cfg.key() / f"B{B}_{activation}_s{seed}.json"


def _atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


_WORKER_SPLIT: Split | None = None


def _worker_init():
    global _WORKER_SPLIT
    torch.set_num_threads(1)
    _WORKER_SPLIT = load_split()


def _worker_eval(args):
    B, act, cfg, seed = args
    res = train_and_score(B, act, _WORKER_SPLIT, cfg, seed)
    _atomic_write(_cache_path(cfg, B, act, seed), res)
    return res


@dataclass
class Objective:
    """The black box: cached on disk, optionally parallel, and logs every call."""
    cfg: TrainConfig = TrainConfig()
    seed: int = 0
    n_jobs: int = 1
    use_cache: bool = True
    calls: list = field(default_factory=list)
    _split: Split | None = None

    @property
    def split(self) -> Split:
        if self._split is None:
            self._split = load_split()
        return self._split

    def result(self, B, activation, seed=None) -> dict:
        return self.evaluate_many([(B, activation)], seed)[0]

    def __call__(self, B, activation, seed=None) -> float:
        return self.result(B, activation, seed)["val_f1"]

    def evaluate_many(self, points, seed=None) -> list[dict]:
        seed = self.seed if seed is None else seed
        pts = [check_hparams(B, a) for B, a in points]
        out: dict[tuple, dict] = {}
        todo = []
        for p in dict.fromkeys(pts):
            path = _cache_path(self.cfg, *p, seed)
            if self.use_cache and path.exists():
                out[p] = json.loads(path.read_text())
                out[p]["cached"] = True
            else:
                todo.append(p)
        if self.n_jobs > 1 and len(todo) > 1:
            with ProcessPoolExecutor(min(self.n_jobs, len(todo)), mp_context=get_context("spawn"),
                                     initializer=_worker_init) as ex:
                for p, res in zip(todo, ex.map(_worker_eval, [(*p, self.cfg, seed) for p in todo])):
                    out[p] = res
        else:
            for p in todo:
                out[p] = train_and_score(*p, self.split, self.cfg, seed)
                if self.use_cache:
                    _atomic_write(_cache_path(self.cfg, *p, seed), out[p])
        for p in todo:
            out[p]["cached"] = False
        results = [out[p] for p in pts]
        for r in results:
            self.calls.append(dict(B=r["B"], activation=r["activation"], seed=seed,
                                   val_f1=r["val_f1"], cached=r["cached"]))
        return results


def train_final(B: int, activation: str, epochs: int, split: Split,
                cfg: TrainConfig = TrainConfig(), seed: int = 0) -> dict:
    """Retrain on train+validation for a fixed number of epochs and score the test set."""
    B, activation = check_hparams(B, activation)
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.concatenate([split.X_train, split.X_val]))
    y_np = np.concatenate([split.y_train, split.y_val])
    y = torch.from_numpy(y_np)
    Xte = torch.from_numpy(split.X_test)
    model = build_model(activation, cfg.hidden)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    loss_fn = nn.CrossEntropyLoss()
    train_f1, train_loss = [], []
    for _ in range(epochs):
        loss, _, diverged = _epoch(model, opt, loss_fn, X, y, min(B, len(X)), gen)
        if diverged or loss > DIVERGED_LOSS:
            diverged = True
            break
        train_loss.append(loss)
        train_f1.append(macro_f1(model, X, y_np))
    test_f1 = macro_f1(model, Xte, split.y_test)
    with torch.no_grad():
        model.eval()
        test_pred = model(Xte).argmax(1).numpy().tolist()
    return dict(B=B, activation=activation, epochs=epochs, seed=seed, train_f1_history=train_f1,
                train_loss_history=train_loss, test_f1=test_f1, diverged=diverged, test_pred=test_pred)
