"""Detection network: fusion vs non-fusion from EDS31.

FNN 31 -> h1 -> h2 -> 1 (ReLU, dropout 0.2 / 0.1), AdamW (weight decay 1e-4), BCE loss, batch 256,
at most 40 epochs, early stopping with patience 6 on the validation loss. Inputs are standardised with
training statistics only. Model selection (paper protocol): every setting of the grid
{h = (128, 64), (64, 32)} x {lr = 1e-3, 3e-4} is trained on each of 3 inner folds; the setting with the
highest mean inner AUROC is refitted on all training records for the median best inner epoch.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

GRID = [dict(h=h, lr=lr) for h, lr in itertools.product([(128, 64), (64, 32)], [1e-3, 3e-4])]
SEED, MAX_EPOCHS, PATIENCE, BATCH = 42, 40, 6, 256


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def standardise(train: np.ndarray, *others: np.ndarray):
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd, [((a - mu) / sd).astype(np.float32) for a in (train, *others)]


def build(n_in: int, h: tuple[int, int]) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, h[0]), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h[0], h[1]),
                         nn.ReLU(), nn.Dropout(0.1), nn.Linear(h[1], 1))


def train(xa, ya, xv, yv, p, *, epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED, device=None):
    """Train one FNN. With validation data, returns the best-validation-loss weights and that epoch."""
    device = device or default_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build(xa.shape[1], p["h"]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=p["lr"], weight_decay=1e-4)
    lf = nn.BCEWithLogitsLoss()
    Xa = torch.tensor(xa, device=device)
    Ya = torch.tensor(ya, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    best, best_epoch, wait, state = np.inf, epochs, 0, None
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.tensor(rng.permutation(len(xa)), device=device)
        for s in range(0, len(xa), BATCH):
            ib = perm[s:s + BATCH]
            if len(ib) < 2:
                continue
            opt.zero_grad()
            lf(m(Xa[ib]).squeeze(1), Ya[ib]).backward()
            opt.step()
        if xv is None:
            continue
        m.eval()
        with torch.no_grad():
            vl = float(lf(m(torch.tensor(xv, device=device)).squeeze(1),
                          torch.tensor(yv, dtype=torch.float32, device=device)))
        if vl < best:
            best, best_epoch, wait, state = vl, ep, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if state is not None:
        m.load_state_dict(state)
    return m, best_epoch


@torch.no_grad()
def score(m: nn.Module, x: np.ndarray, device=None, batch: int = 65536) -> np.ndarray:
    device = device or next(m.parameters()).device
    m.eval()
    out = [torch.sigmoid(m(torch.tensor(x[s:s + batch], device=device)).squeeze(1)).cpu().numpy()
           for s in range(0, len(x), batch)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class Detector:
    """Trained detection model: settings, standardisation and weights."""

    def __init__(self, n_features=31, hidden=(128, 64), lr=1e-3, epochs=MAX_EPOCHS, mu=None, sd=None,
                 state=None, selection=None, feature_columns=None):
        self.n_features, self.hidden, self.lr, self.epochs = n_features, tuple(hidden), lr, epochs
        self.mu, self.sd, self.selection = mu, sd, selection or []
        self.feature_columns = feature_columns
        self.model = None
        if state is not None:
            self.model = build(n_features, self.hidden)
            self.model.load_state_dict(state)

    @classmethod
    def fit(cls, X, y, inner_folds, *, grid=GRID, seed=SEED, device=None, log=print, feature_columns=None):
        """Nested selection on inner_folds [(train_idx, validation_idx), ...], then refit on all of X."""
        device = device or default_device()
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(np.float32)
        results = []
        for p in grid:
            aucs, eps = [], []
            for a, b in inner_folds:
                _, _, (xa, xb) = standardise(X[a], X[b])
                m, e = train(xa, y[a], xb, y[b], p, seed=seed, device=device)
                aucs.append(roc_auc_score(y[b], score(m, xb, device)))
                eps.append(e)
            results.append(dict(hidden=list(p["h"]), lr=p["lr"], inner_auroc=float(np.mean(aucs)),
                                best_epochs=eps, refit_epochs=int(np.median(eps))))
            log(f"  h={p['h']} lr={p['lr']:.0e}: mean inner AUROC {np.mean(aucs):.4f}, epochs {eps}")
        best = max(results, key=lambda r: r["inner_auroc"])
        epochs = max(best["refit_epochs"], 1)
        mu, sd, (xa,) = standardise(X)
        m, _ = train(xa, y, None, None, dict(h=tuple(best["hidden"]), lr=best["lr"]), epochs=epochs,
                     seed=seed, device=device)
        det = cls(X.shape[1], best["hidden"], best["lr"], epochs, mu, sd, None, results, feature_columns)
        det.model = m.cpu()
        return det

    def predict_proba(self, X, device=None) -> np.ndarray:
        device = device or default_device()
        x = ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd).astype(np.float32)
        return score(self.model.to(device), x, device)

    def save(self, path):
        torch.save(dict(kind="detector", n_features=self.n_features, hidden=self.hidden, lr=self.lr,
                        epochs=self.epochs, mu=self.mu, sd=self.sd, state=self.model.state_dict(),
                        selection=self.selection, feature_columns=self.feature_columns), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("kind") != "detector":
            raise ValueError(f"{path} is not a detector file")
        return cls(d["n_features"], d["hidden"], d["lr"], d["epochs"], d["mu"], d["sd"], d["state"],
                   d["selection"], d.get("feature_columns"))
