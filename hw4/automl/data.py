"""Load the Federated EMNIST data, keep digits 0-9, and make the stratified 80/20 split.

The zip ships train_data.npy (one dict per writer) and test_data.npy with all 62 classes
and a white background, so we keep labels 0-9 and invert the images.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "Assignment3-data"
N_CLASSES = 10
SPLIT_SEED = 0


@dataclass
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    client_train: np.ndarray
    client_val: np.ndarray


def _flatten_clients(arr) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, cs = [], [], []
    for cid, client in enumerate(arr):
        x = np.asarray(client["images"], dtype=np.float32)
        y = np.asarray(client["labels"]).astype(np.int64)
        if len(x) != len(y):
            raise ValueError(f"client {cid}: {len(x)} images but {len(y)} labels")
        xs.append(x)
        ys.append(y)
        cs.append(np.full(len(y), cid))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cs)


def _clean(X: np.ndarray, y: np.ndarray, c: np.ndarray, invert: bool):
    keep = (y >= 0) & (y < N_CLASSES)
    X, y, c = X[keep], y[keep], c[keep]
    if not np.isfinite(X).all():
        raise ValueError("non-finite pixel values in data")
    if X.min() < 0 or X.max() > 1:
        raise ValueError(f"pixels outside [0,1]: {X.min()}..{X.max()}")
    if invert:
        X = 1.0 - X
    return X.reshape(len(X), -1).astype(np.float32), y, c


def load_split(data_dir: Path = DATA_DIR, val_frac: float = 0.2, invert: bool = True,
               seed: int = SPLIT_SEED) -> Split:
    train = np.load(Path(data_dir) / "train_data.npy", allow_pickle=True)
    test = np.load(Path(data_dir) / "test_data.npy", allow_pickle=True)
    Xtr, ytr, ctr = _clean(*_flatten_clients(train), invert=invert)
    Xte, yte, _ = _clean(*_flatten_clients(test), invert=invert)
    X_train, X_val, y_train, y_val, c_train, c_val = train_test_split(
        Xtr, ytr, ctr, test_size=val_frac, stratify=ytr, random_state=seed)
    return Split(X_train, y_train, X_val, y_val, Xte, yte, c_train, c_val)


if __name__ == "__main__":
    s = load_split()
    for name in ("train", "val", "test"):
        X, y = getattr(s, f"X_{name}"), getattr(s, f"y_{name}")
        print(f"{name:5s} X={X.shape} classes={np.bincount(y, minlength=10).tolist()}")
