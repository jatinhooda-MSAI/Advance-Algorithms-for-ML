"""Bayesian optimization of (B, activation) with the bayesian-optimization package.

Search space: log2_B in [4, 10] (B = round(2 ** log2_B)) and a categorical activation.
"""
from __future__ import annotations

import contextlib
import io
import math
import re
import sys
import warnings
from typing import Callable

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.parameter import CategoricalParameter

from .ga import ACT_LIST

B_MIN, B_MAX = 16, 1024
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def pbounds_for(space: str) -> dict:
    if space == "log":
        return {"log2_B": (math.log2(B_MIN), math.log2(B_MAX)), "activation": ACT_LIST}
    if space == "linear":
        return {"B": (B_MIN, B_MAX, int), "activation": ACT_LIST}
    raise ValueError(f"unknown space {space!r}")


def decode_params(params: dict) -> tuple[int, str]:
    B = 2.0 ** float(params["log2_B"]) if "log2_B" in params else float(params["B"])
    return int(np.clip(round(B), B_MIN, B_MAX)), str(params["activation"])


class _Tee(io.TextIOBase):
    """Writes to the terminal as-is and to the log file without colour codes."""
    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, s):
        self.terminal.write(s)
        self.file.write(_ANSI.sub("", s))
        return len(s)

    def flush(self):
        self.terminal.flush()
        self.file.flush()


@contextlib.contextmanager
def _quiet_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Non-float parameters are experimental")
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        yield


def run_bo(f: Callable[[int, str], float], init_points: int = 5, n_iter: int = 25,
           space: str = "log", seed: int = 0, alpha: float | None = None,
           log_file=None, verbose: int = 2) -> tuple[BayesianOptimization, list[dict]]:
    """Maximize f(B, activation). Returns the optimizer and the probes in order."""
    if init_points < 1:
        raise ValueError("need at least one random initial point to fit the GP")
    probes = []

    def black_box(**params):
        B, act = decode_params(params)
        v = float(f(B, act))
        if not np.isfinite(v):
            v = 0.0
        probes.append(dict(iter=len(probes) + 1, B=B, activation=act, target=v,
                           raw={k: (float(x) if isinstance(x, (int, float, np.floating)) else x)
                                for k, x in params.items()}))
        return v

    with _quiet_warnings():
        opt = BayesianOptimization(f=black_box, pbounds=pbounds_for(space), random_state=seed,
                                   verbose=verbose, allow_duplicate_points=True)
    assert isinstance(opt.space._params_config["activation"], CategoricalParameter)
    if alpha is not None:
        opt.set_gp_params(alpha=alpha)
    stream = _Tee(sys.stdout, log_file) if log_file is not None else sys.stdout
    with contextlib.redirect_stdout(stream), _quiet_warnings():
        opt.maximize(init_points=init_points, n_iter=n_iter)
    return opt, probes


def surrogate_curves(opt: BayesianOptimization, space: str = "log", n: int = 121) -> dict:
    """GP posterior mean and std along B for each activation."""
    xs = np.linspace(math.log2(B_MIN), math.log2(B_MAX), n)
    curves = {}
    for act in ACT_LIST:
        if space == "log":
            params = [{"log2_B": float(x), "activation": act} for x in xs]
        else:
            params = [{"B": int(round(2 ** x)), "activation": act} for x in xs]
        with _quiet_warnings():
            mu, sd = opt.predict(params, return_std=True, fit_gp=False)
        curves[act] = dict(B=(2 ** xs).tolist(), mean=np.asarray(mu).tolist(), std=np.asarray(sd).tolist())
    return curves
