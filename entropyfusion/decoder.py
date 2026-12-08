"""Closed-set Decoder: partner genes and breakpoint of a fusion sequence from EDS31.

Architecture (paper Decoder): 31 -> 384 -> 192 -> 128 (BatchNorm, ReLU, dropout 0.4 / 0.3), with three
heads: 5' gene and 3' gene (softmax over the union of the training genes) and relative breakpoint.
Loss 0.5 (CE_5' + CE_3') + 0.5 MSE. Adam; lr chosen in {1e-4, 1e-3, 1e-2} by the mean selection loss on
3 inner folds; at most 80 epochs, patience 10, batch 256; refit on all training positives for the median
best inner epoch; seed 42. Inputs standardised with training statistics. Trained on positives only.

The Decoder can only name genes seen in training (closed set); for genes absent from training see
entropyfusion.reference. In the selection loss, validation genes outside the training vocabulary are
masked from the cross-entropy terms (they stay misses in every metric).
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LEARNING_RATES = (1e-4, 1e-3, 1e-2)
SEED, MAX_EPOCHS, PATIENCE, BATCH = 42, 80, 10, 256


class PaperDecoder(nn.Module):
    def __init__(self, n_genes):
        super().__init__()
        if not isinstance(n_genes, int) or n_genes < 1:
            raise ValueError('Nonempty training vocabulary required')
        self.backbone = nn.Sequential(
            nn.Linear(31, 384), nn.BatchNorm1d(384), nn.ReLU(), nn.Dropout(.4),
            nn.Linear(384, 192), nn.BatchNorm1d(192), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(192, 128), nn.ReLU())
        self.head_gene1 = nn.Linear(128, n_genes)
        self.head_gene2 = nn.Linear(128, n_genes)
        self.head_bp = nn.Linear(128, 1)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 31:
            raise ValueError('Decoder accepts EDS31 only')
        h = self.backbone(x)
        return self.head_gene1(h), self.head_gene2(h), self.head_bp(h).squeeze(1)


def vocabulary(gene1, gene2):
    if len(gene1) != len(gene2) or not len(gene1) or any(not isinstance(g, str) or not g for g in [*gene1, *gene2]):
        raise ValueError('Paired nonempty training labels required')
    return sorted(set(gene1) | set(gene2))


def encode_targets(genes, vocab):
    by = {g: i for i, g in enumerate(vocab)}
    return np.array([by.get(g, -1) for g in genes], dtype=np.int64)


def batches(n, batch_size, order=None):
    if n < 2 or batch_size < 2:
        raise ValueError('BatchNorm training requires at least two records')
    order = np.arange(n) if order is None else np.asarray(order)
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError('Complete permutation required')
    starts = list(range(0, n, batch_size))
    if n % batch_size == 1 and len(starts) > 1:
        starts.pop()
    return [order[start:starts[j + 1] if j + 1 < len(starts) else n] for j, start in enumerate(starts)]


def masked_components(logits1, logits2, pred_bp, targets1, targets2, target_bp):
    """Loss with unknown-gene targets (-1) masked from the cross-entropy terms."""
    if not len(target_bp):
        raise ValueError('Empty loss population')
    eligible1, eligible2 = targets1 >= 0, targets2 >= 0
    ce1 = F.cross_entropy(logits1[eligible1], targets1[eligible1]) if bool(eligible1.any()) else None
    ce2 = F.cross_entropy(logits2[eligible2], targets2[eligible2]) if bool(eligible2.any()) else None
    mse = F.mse_loss(pred_bp, target_bp)
    selection = .5 * mse
    if ce1 is not None:
        selection = selection + .5 * ce1
    if ce2 is not None:
        selection = selection + .5 * ce2
    return selection, ce1, ce2, mse, int(eligible1.sum()), int(eligible2.sum())


def select_lr(inner_records, learning_rates):
    choices = []
    for lr in learning_rates:
        records = [r for r in inner_records if r['learning_rate'] == lr]
        if len(records) != 3:
            raise ValueError('Exactly 3 inner records per learning rate required')
        if all(r['status'] == 'complete' and np.isfinite(r['best_loss']) for r in records):
            choices.append((float(np.mean([r['best_loss'] for r in records])), lr))
    if not choices:
        raise ValueError('No learning rate completed all inner folds')
    return min(choices)[1]


def refit_epochs(records, lr):
    chosen = [r for r in records if r['learning_rate'] == lr]
    if len(chosen) != 3 or not all(r['status'] == 'complete' for r in chosen):
        raise ValueError('Completed inner records required')
    return int(np.median([r['best_epoch'] for r in chosen]))


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _evaluate(model, x, targets, device, batch=8192):
    model.eval()
    t1, t2, bp = (torch.as_tensor(t, device=device) for t in targets)
    outs = [model(torch.as_tensor(x[s:s + batch], device=device)) for s in range(0, len(x), batch)]
    l1, l2, pb = (torch.cat([o[i] for o in outs]) for i in range(3))
    return float(masked_components(l1, l2, pb, t1, t2, bp)[0])


def fit(x, targets, n_genes, lr, seed, *, device, max_epochs, patience, batch_size, validation=None):
    """Train one Decoder. targets = (gene1 idx, gene2 idx, relative breakpoint); -1 = unknown gene.

    With validation=(x_val, targets_val): early stopping on the validation selection loss; the weights of the
    best epoch are returned. Without validation: exactly max_epochs epochs.
    Returns (model, record) with record keys status, learning_rate, best_loss, best_epoch, history.
    """
    _seed(seed)
    model = PaperDecoder(int(n_genes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    T = [torch.as_tensor(t, device=device) for t in targets]
    rng = np.random.default_rng(seed)
    history, best, best_epoch, state, wait = [], np.inf, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for ib in batches(len(X), batch_size, rng.permutation(len(X))):
            ib = torch.as_tensor(ib, device=device)
            l1, l2, pb = model(X[ib])
            loss = masked_components(l1, l2, pb, T[0][ib], T[1][ib], T[2][ib])[0]
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite training loss at epoch {epoch} (lr={lr})')
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ib)
            seen += len(ib)
        h = dict(epoch=epoch, train_loss=total / seen)
        if validation is not None:
            vl = _evaluate(model, np.asarray(validation[0], dtype=np.float32), validation[1], device)
            if not np.isfinite(vl):
                raise FloatingPointError(f'non-finite validation loss at epoch {epoch} (lr={lr})')
            h['validation_loss'] = vl
            if vl < best:
                best, best_epoch, wait = vl, epoch, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
        history.append(h)
        if validation is not None and wait >= patience:
            break
    if state is not None:
        model.load_state_dict(state)
    if validation is None:
        best, best_epoch = history[-1]['train_loss'], len(history)
    return model, dict(status='complete', learning_rate=lr, best_loss=float(best), best_epoch=int(best_epoch),
                       epochs_run=len(history), history=history)


@torch.no_grad()
def infer(model, x, device, k=5, batch=8192):
    """Top-k gene indices for both roles and the relative breakpoint."""
    model.eval()
    g1, g2, bp = [], [], []
    for s in range(0, len(x), batch):
        l1, l2, pb = model(torch.as_tensor(np.asarray(x[s:s + batch], dtype=np.float32), device=device))
        kk = min(k, l1.shape[1])
        g1.append(torch.topk(l1, kk, dim=1).indices.cpu().numpy())
        g2.append(torch.topk(l2, kk, dim=1).indices.cpu().numpy())
        bp.append(pb.cpu().numpy())
    return dict(gene1=np.concatenate(g1), gene2=np.concatenate(g2), bp=np.concatenate(bp))


def _scale(train_x, *others):
    mu, sd = train_x.mean(0), train_x.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd, [((a - mu) / sd).astype(np.float32) for a in (train_x, *others)]


class Decoder:
    """Trained closed-set Decoder: vocabulary, standardisation, weights and training-median breakpoint."""

    def __init__(self, vocab, mu, sd, lr, epochs, state=None, train_median_bp=0.5, selection=None):
        self.vocab, self.mu, self.sd, self.lr, self.epochs = list(vocab), mu, sd, lr, epochs
        self.train_median_bp, self.selection = float(train_median_bp), selection or []
        self.model = None
        if state is not None:
            self.model = PaperDecoder(len(self.vocab))
            self.model.load_state_dict(state)

    @classmethod
    def fit(cls, X, gene1, gene2, rel_bp, inner_folds, *, learning_rates=LEARNING_RATES, seed=SEED,
            device=None, log=print):
        """X: EDS31 of fusion positives; gene1/gene2: 5'/3' partner names; rel_bp = junction / length."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, dtype=np.float64)
        g1, g2 = np.asarray(gene1, dtype=object), np.asarray(gene2, dtype=object)
        bp = np.asarray(rel_bp, dtype=np.float32)

        def tg(ids, voc):
            return encode_targets(g1[ids], voc), encode_targets(g2[ids], voc), bp[ids]

        inner = []
        for i, (a, b) in enumerate(inner_folds):
            voc = vocabulary(list(g1[a]), list(g2[a]))
            _, _, (xa, xb) = _scale(X[a], X[b])
            for lr in learning_rates:
                try:
                    _, rec = fit(xa, tg(a, voc), len(voc), lr, seed, device=device, max_epochs=MAX_EPOCHS,
                                 patience=PATIENCE, batch_size=BATCH, validation=(xb, tg(b, voc)))
                except FloatingPointError as e:
                    rec = dict(status='failed', learning_rate=lr, best_loss=float('nan'), best_epoch=0, error=str(e))
                rec = {k: v for k, v in rec.items() if k != 'history'}
                rec['inner'] = i
                inner.append(rec)
                log(f"  inner {i} lr={lr:.0e}: {rec['status']}, best epoch {rec.get('best_epoch')}, "
                    f"selection loss {rec.get('best_loss'):.4f}")
        lr = select_lr(inner, learning_rates)
        epochs = max(1, refit_epochs(inner, lr))
        all_ids = np.arange(len(X))
        voc = vocabulary(list(g1), list(g2))
        mu, sd, (xa,) = _scale(X)
        model, _ = fit(xa, tg(all_ids, voc), len(voc), lr, seed, device=device, max_epochs=epochs,
                       patience=PATIENCE, batch_size=BATCH, validation=None)
        dec = cls(voc, mu, sd, lr, epochs, None, float(np.median(bp)), inner)
        dec.model = model.cpu()
        return dec

    def predict(self, X, k=5, device=None):
        """Top-k 5' and 3' gene names and the relative breakpoint (clipped to [0, 1])."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        x = ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd).astype(np.float32)
        pr = infer(self.model.to(device), x, device, k=k)
        names = np.asarray(self.vocab, dtype=object)
        return dict(gene1=names[pr['gene1']], gene2=names[pr['gene2']], bp=np.clip(pr['bp'], 0.0, 1.0),
                    bp_raw=pr['bp'])

    @staticmethod
    def frequency_baseline(gene1, gene2):
        """Most frequent training gene per role (reference point for the closed-set accuracy)."""
        c1, c2 = Counter(gene1), Counter(gene2)
        return (sorted(c1.items(), key=lambda kv: (-kv[1], kv[0]))[0][0],
                sorted(c2.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])

    def save(self, path):
        torch.save(dict(kind="decoder", vocab=self.vocab, mu=self.mu, sd=self.sd, lr=self.lr, epochs=self.epochs,
                        state=self.model.state_dict(), train_median_bp=self.train_median_bp,
                        selection=self.selection), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("kind") != "decoder":
            raise ValueError(f"{path} is not a decoder file")
        return cls(d["vocab"], d["mu"], d["sd"], d["lr"], d["epochs"], d["state"], d["train_median_bp"],
                   d["selection"])
