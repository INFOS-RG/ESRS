"""Item encoder g: shallow autoencoder 135 -> 256 -> 128 -> 256 -> 135.

Two backends share one architecture and one training recipe:
  * PyTorch, used when torch is installed;
  * NumPy, used otherwise.  It uses the same layer sizes, PyTorch's default
    Linear initialization, Adam (lr 1e-3, betas 0.9/0.999), batch size 64,
    MSE loss, a 90/10 item-level split and early stopping with patience 20.
    Its random draws differ from torch's, so its embeddings are not bit-identical
    to the PyTorch ones; the backend in use is recorded in BACKEND and in every
    results file.
"""
from __future__ import annotations
import math
import numpy as np
from sklearn.model_selection import train_test_split

from .config import (
    SEED, D_EMB, TF_DIM, AE_HIDDEN, AE_LR, AE_BATCH, AE_EPOCHS,
    AE_PATIENCE, AE_VAL_SPLIT, CAT_SIZES,
)
from .data import _minmax_within        # reuse the exact category-wise normalizer

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAVE_TORCH = True
except ImportError:                      # pragma: no cover - depends on the environment
    torch = None
    HAVE_TORCH = False

BACKEND = "torch" if HAVE_TORCH else "numpy"


# ---------------------------------------------------------------------------
# Feature matrix X (135-dim)
# ---------------------------------------------------------------------------
def build_item_features(items, tf_dim=TF_DIM):
    """Columns: 0-2 category one-hot, 3 normalized price, 4-6 normalized
    cf / rm / ee (within category), 7-134 hashed term frequencies of title+description."""
    cats = list(CAT_SIZES.keys())
    cat_of = [it["cat"] for it in items]

    # category-normalized price
    prices = np.array([it["price"] for it in items], dtype=float)
    pmin, pmax = prices.min(), prices.max()
    price_n = (prices - pmin) / (pmax - pmin + 1e-9)

    # category-normalized sustainability
    cf = np.array([it["raw_cf"] for it in items])
    rm = np.array([it["raw_rm"] for it in items])
    ee = np.array([it["raw_ee"] for it in items], dtype=float)
    cf_n = 1.0 - _minmax_within(cf, cat_of)
    rm_n = _minmax_within(rm, cat_of)
    ee_n = _minmax_within(ee, cat_of)

    # term-frequency block
    vocab = {}
    for it in items:
        for w in (it["title"] + " " + (it.get("description") or "")).lower().split():
            vocab.setdefault(w, len(vocab))

    N = len(items)
    in_dim = 3 + 1 + 3 + tf_dim
    X = np.zeros((N, in_dim), dtype=np.float32)
    for i, it in enumerate(items):
        X[i, cats.index(it["cat"])] = 1.0
        X[i, 3] = price_n[i]
        X[i, 4], X[i, 5], X[i, 6] = cf_n[i], rm_n[i], ee_n[i]
        for w in (it["title"] + " " + (it.get("description") or "")).lower().split():
            X[i, 7 + (vocab[w] % tf_dim)] += 1.0

    # unit-normalize the TF block
    tf = X[:, 7:]
    norms = np.linalg.norm(tf, axis=1, keepdims=True) + 1e-9
    X[:, 7:] = tf / norms
    return X


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def train_encoder(X, d=D_EMB, seed=SEED, verbose=True, device=None):
    """Train the autoencoder on X and return the code-layer embeddings (n, d).

    `seed` controls initialization, shuffling and the validation split.  The encoder is trained separately for every seed, so callers pass the run seed.
    """
    if HAVE_TORCH:
        return _train_torch(X, d, seed, verbose, device)
    return _train_numpy(X, d, seed, verbose)


# ---------------------------------------------------------------------------
# PyTorch backend
# ---------------------------------------------------------------------------
if HAVE_TORCH:
    class AutoEncoder(nn.Module):
        def __init__(self, in_dim, hidden=AE_HIDDEN, code=D_EMB):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, code),                    # linear code layer
            )
            self.dec = nn.Sequential(
                nn.Linear(code, hidden), nn.ReLU(),
                nn.Linear(hidden, in_dim), nn.Sigmoid(),    # symmetric decoder
            )

        def forward(self, x):
            z = self.enc(x)
            return self.dec(z), z


def _train_torch(X, d, seed, verbose, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    Xtr, Xva = train_test_split(X, test_size=AE_VAL_SPLIT, random_state=seed)
    tr = DataLoader(TensorDataset(torch.from_numpy(Xtr)),
                    batch_size=AE_BATCH, shuffle=True)
    va = torch.from_numpy(Xva).to(device)

    model = AutoEncoder(X.shape[1], AE_HIDDEN, d).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=AE_LR)
    loss_fn = nn.MSELoss()

    best_loss = math.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad = 0
    ep = -1
    for ep in range(AE_EPOCHS):
        model.train()
        for (xb,) in tr:
            xb = xb.to(device)
            opt.zero_grad()
            xr, _ = model(xb)
            loss = loss_fn(xr, xb)
            loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            xr, _ = model(va)
            vloss = loss_fn(xr, va).item()
        if vloss < best_loss - 1e-5:
            best_loss, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= AE_PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, Z = model(torch.from_numpy(X).to(device))
    if verbose:
        print(f"[encoder/torch] val MSE = {best_loss:.5f}  (stopped at epoch {ep+1})")
    return Z.cpu().numpy()


# ---------------------------------------------------------------------------
# NumPy backend (same architecture, initialization and optimizer as above)
# ---------------------------------------------------------------------------
def _relu(x):
    return np.maximum(x, 0.0)


def _forward_train(P, x):
    """Return (reconstruction, cache) for a batch x."""
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    h1 = x @ W1 + b1; a1 = _relu(h1)
    z = a1 @ W2 + b2
    h3 = z @ W3 + b3; a3 = _relu(h3)
    o = a3 @ W4 + b4
    xr = 1.0 / (1.0 + np.exp(-o))
    return xr, (x, h1, a1, z, h3, a3, xr)


def _grads(P, x):
    """Gradients of the batch MSE loss (mean over batch x features)."""
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    xr, (x, h1, a1, z, h3, a3, _) = _forward_train(P, x)
    diff = xr - x
    loss = float(np.mean(diff * diff))
    do = (2.0 / diff.size) * diff * xr * (1.0 - xr)          # d loss / d logits
    gW4 = a3.T @ do; gb4 = do.sum(0)
    dh3 = (do @ W4.T) * (h3 > 0)
    gW3 = z.T @ dh3; gb3 = dh3.sum(0)
    dz = dh3 @ W3.T
    gW2 = a1.T @ dz; gb2 = dz.sum(0)
    dh1 = (dz @ W2.T) * (h1 > 0)
    gW1 = x.T @ dh1; gb1 = dh1.sum(0)
    return [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4], loss


def _recon_loss(P, x):
    xr, _ = _forward_train(P, x)
    return float(np.mean((xr - x) ** 2))


def _encode(P, X):
    W1, b1, W2, b2 = P[:4]
    return (_relu(X @ W1 + b1) @ W2 + b2).astype(np.float32)


def _train_numpy(X, d, seed, verbose):
    X = np.asarray(X, dtype=np.float32)
    n_in, h = X.shape[1], AE_HIDDEN
    rng = np.random.default_rng(seed)
    Xtr, Xva = train_test_split(X, test_size=AE_VAL_SPLIT, random_state=seed)

    def linear(fan_in, fan_out):
        bound = 1.0 / np.sqrt(fan_in)               # PyTorch nn.Linear default
        return (rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float32),
                rng.uniform(-bound, bound, fan_out).astype(np.float32))

    P = [*linear(n_in, h), *linear(h, d), *linear(d, h), *linear(h, n_in)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    beta1, beta2, eps, lr = 0.9, 0.999, 1e-8, AE_LR

    best, best_P, bad, step, ep = math.inf, [p.copy() for p in P], 0, 0, -1
    for ep in range(AE_EPOCHS):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), AE_BATCH):
            grads, _ = _grads(P, Xtr[perm[s:s + AE_BATCH]])
            step += 1
            for k, g in enumerate(grads):
                m[k] = beta1 * m[k] + (1 - beta1) * g
                v[k] = beta2 * v[k] + (1 - beta2) * g * g
                m_hat = m[k] / (1 - beta1 ** step)
                v_hat = v[k] / (1 - beta2 ** step)
                P[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)
        vloss = _recon_loss(P, Xva)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_P = [p.copy() for p in P]
        else:
            bad += 1
            if bad >= AE_PATIENCE:
                break

    Z = _encode(best_P, X)
    if verbose:
        print(f"[encoder/numpy] val MSE = {best:.5f}  (stopped at epoch {ep+1})")
    return Z
