"""Core FedAvg + Laplace-perturbation implementation (NumPy only).

Model: 2-layer fully connected network, 784 -> 128 (ReLU) -> 62, softmax cross-entropy.
Everything here is deterministic given the seeds, so the sequential and Ray versions
can be compared weight-for-weight.
"""
import numpy as np

D_IN, D_HID, N_CLASS = 784, 128, 62


# ----------------------------------------------------------------------------- data
def load_data(data_dir):
    """Return list of (X, y) per client and the held-out test set. X is (n, 784) in [0, 1]."""
    tr = np.load(f"{data_dir}/train_data.npy", allow_pickle=True)
    te = np.load(f"{data_dir}/test_data.npy", allow_pickle=True)
    clients = []
    for i in range(len(tr)):
        X = np.asarray(tr[i]["images"], dtype=np.float32).reshape(-1, D_IN)
        y = np.asarray(tr[i]["labels"], dtype=np.int64)
        clients.append((X, y))
    Xte = np.asarray(te[0]["images"], dtype=np.float32).reshape(-1, D_IN)
    yte = np.asarray(te[0]["labels"], dtype=np.int64)
    return clients, Xte, yte


def split_clients(clients, frac=0.8, seed=0):
    """Split each client's local data 80/20 into train/validation (stratification is not
    possible: many classes have 1 sample per client). Every client keeps >=1 train and
    >=1 validation sample."""
    out = []
    for k, (X, y) in enumerate(clients):
        rng = np.random.default_rng(seed * 1000 + k)
        idx = rng.permutation(len(y))
        ntr = int(round(frac * len(y)))
        ntr = min(max(ntr, 1), len(y) - 1)
        out.append(dict(Xtr=X[idx[:ntr]], ytr=y[idx[:ntr]],
                        Xva=X[idx[ntr:]], yva=y[idx[ntr:]]))
    return out


def preprocess(X):
    """Model input: invert so ink=1 and background=0 (pure post-processing of the pixels)."""
    return 1.0 - X


def perturb_clients(split, b, seed=0):
    """Laplace mechanism on the raw pixels: X' = X + eps, eps_ij ~ Lap(0, b).
    Noise is drawn ONCE per image (a single private release of the local dataset);
    each client uses its own RNG stream. Applied to all local data (train and val).
    The held-out test set is never perturbed."""
    if b < 0:
        raise ValueError("noise scale b must be >= 0")
    out = []
    for k, c in enumerate(split):
        if b == 0:
            out.append(dict(c))
            continue
        rng = np.random.default_rng(10_007 * (seed + 1) + k)
        out.append(dict(
            Xtr=(c["Xtr"] + rng.laplace(0.0, b, c["Xtr"].shape)).astype(np.float32),
            ytr=c["ytr"],
            Xva=(c["Xva"] + rng.laplace(0.0, b, c["Xva"].shape)).astype(np.float32),
            yva=c["yva"]))
    return out


# ---------------------------------------------------------------------------- model
def init_params(seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2.0 / D_IN), (D_IN, D_HID)).astype(dtype)
    b1 = np.zeros(D_HID, dtype)
    W2 = rng.normal(0, np.sqrt(1.0 / D_HID), (D_HID, N_CLASS)).astype(dtype)
    b2 = np.zeros(N_CLASS, dtype)
    return [W1, b1, W2, b2]


def forward(params, X):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    h = np.maximum(z1, 0)
    return z1, h, h @ W2 + b2


def loss_and_grad(params, X, y):
    """Mean softmax cross-entropy and its gradient (manual backprop, log-sum-exp stable)."""
    W1, b1, W2, b2 = params
    z1, h, logits = forward(params, X)
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    s = e.sum(axis=1, keepdims=True)
    n = len(y)
    r = np.arange(n)
    loss = float(np.mean(m[:, 0] + np.log(s[:, 0]) - logits[r, y]))
    d = e / s
    d[r, y] -= 1.0
    d /= n
    gW2 = h.T @ d
    gb2 = d.sum(axis=0)
    dz1 = (d @ W2.T) * (z1 > 0)
    gW1 = X.T @ dz1
    gb1 = dz1.sum(axis=0)
    return loss, [gW1, gb1, gW2, gb2]


def predict_logits(params, X, chunk=8192):
    return np.concatenate([forward(params, X[i:i + chunk])[2] for i in range(0, len(X), chunk)])


def evaluate(params, X, y):
    """Return (mean cross-entropy, accuracy, predictions)."""
    logits = predict_logits(params, preprocess(X))
    m = logits.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    loss = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = logits.argmax(axis=1)
    return loss, float(np.mean(pred == y)), pred


# --------------------------------------------------------------------------- FedAvg
def client_update(params, X, y, E, B, lr, seed):
    """E epochs of minibatch SGD starting from a COPY of the global weights.
    B <= 0 or B >= n means full-batch gradient descent. Last partial batch is kept."""
    p = [w.copy() for w in params]
    rng = np.random.default_rng(seed)
    Xp = preprocess(X)
    n = len(y)
    bs = n if (B is None or B <= 0 or B >= n) else B
    for _ in range(E):
        idx = rng.permutation(n) if bs < n else np.arange(n)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]
            _, g = loss_and_grad(p, Xp[bi], y[bi])
            for w, gw in zip(p, g):
                w -= lr * gw
    return p


def num_selected(C, K):
    """Clients per round: max(1, round(C*K)). C must be in (0, 1]."""
    if not (0 < C <= 1):
        raise ValueError(f"client fraction C must be in (0, 1], got {C}")
    return max(1, int(round(C * K)))


def weighted_average(param_list, weights):
    """FedAvg aggregation: sum_k (n_k / sum n) * w_k (accumulated in float64)."""
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("aggregation weights must be non-negative with positive sum")
    w = w / w.sum()
    out = []
    for j in range(len(param_list[0])):
        acc = np.zeros_like(param_list[0][j], dtype=np.float64)
        for wk, p in zip(w, param_list):
            acc += wk * p[j]
        out.append(acc.astype(param_list[0][j].dtype))
    return out


def client_seed(seed, t, k):
    return seed * 1_000_003 + t * 1000 + int(k)


def flat(params):
    return np.concatenate([p.ravel() for p in params])


def pooled(split, key):
    return np.concatenate([c[key] for c in split])


def run_fedavg(split, C, E, B, lr, R, seed=0, eval_every=1, test=None, clean_split=None,
               client_eval_every=0, track_drift=False, weighting="samples", verbose=False):
    """Sequential FedAvg. Returns final params and a history dict.

    Aggregated train/val metrics = global model evaluated on the union of all 100
    clients' train (val) splits, i.e. client metrics weighted by sample count."""
    K = len(split)
    m = num_selected(C, K)
    rng = np.random.default_rng(seed)
    params = init_params(seed)
    Xtr, ytr = pooled(split, "Xtr"), pooled(split, "ytr")
    Xva, yva = pooled(split, "Xva"), pooled(split, "yva")
    H = dict(round=[], train_loss=[], train_acc=[], val_loss=[], val_acc=[],
             selected=[], drift=[], client_round=[], client_val_acc=[],
             clean_train_acc=[], test_acc_curve=[])
    for t in range(1, R + 1):
        S = rng.choice(K, size=m, replace=False)
        locs = [client_update(params, split[k]["Xtr"], split[k]["ytr"], E, B, lr,
                              client_seed(seed, t, k)) for k in S]
        ns = [len(split[k]["ytr"]) for k in S] if weighting == "samples" else [1] * len(S)
        if track_drift:
            g = flat(params)
            H["drift"].append([float(np.linalg.norm(flat(p) - g)) for p in locs])
        params = weighted_average(locs, ns)
        H["selected"].append([int(k) for k in S])
        if t % eval_every == 0 or t == R:
            tl, ta, _ = evaluate(params, Xtr, ytr)
            vl, va, _ = evaluate(params, Xva, yva)
            H["round"].append(t); H["train_loss"].append(tl); H["train_acc"].append(ta)
            H["val_loss"].append(vl); H["val_acc"].append(va)
            if clean_split is not None:
                H["clean_train_acc"].append(evaluate(params, pooled(clean_split, "Xtr"),
                                                     pooled(clean_split, "ytr"))[1])
            if test is not None:
                H["test_acc_curve"].append(evaluate(params, *test)[1])
            if verbose:
                print(f"round {t:4d}  train {ta:.4f}  val {va:.4f}", flush=True)
        if client_eval_every and t % client_eval_every == 0:
            H["client_round"].append(t)
            H["client_val_acc"].append([evaluate(params, c["Xva"], c["yva"])[1] for c in split])
    if test is not None:
        tl, ta, pred = evaluate(params, *test)
        H["test_loss"], H["test_acc"] = tl, ta
        H["test_per_class_acc"] = [float(np.mean(pred[test[1] == c] == c)) if np.any(test[1] == c)
                                   else float("nan") for c in range(N_CLASS)]
    return params, H
