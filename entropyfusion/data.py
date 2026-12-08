"""Input tables and inner folds."""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .eds import FEATURE_NAMES, eds_matrix

_NON_ACGT = re.compile(r"[^ACGT]")


def read_sequences(path, sequence_col: str = "sequence", id_col: str = "id") -> pd.DataFrame:
    """FASTA (.fa/.fasta/.fna[.gz]) or CSV/TSV table. Returns a DataFrame with `id` and `sequence` (upper case)
    plus every other column of the table (label, gene1, gene2, junction_point, ...)."""
    path = Path(path)
    name = path.name.lower().removesuffix(".gz")
    if name.endswith((".fa", ".fasta", ".fna")):
        opener = gzip.open if path.suffix == ".gz" else open
        ids, seqs, cur = [], [], []
        with opener(path, "rt") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if ids:
                        seqs.append("".join(cur))
                    ids.append(line[1:].split()[0])
                    cur = []
                elif line:
                    cur.append(line)
        if ids:
            seqs.append("".join(cur))
        return pd.DataFrame(dict(id=ids, sequence=[s.upper() for s in seqs]))
    sep = "," if name.endswith(".csv") else "\t"
    df = pd.read_csv(path, sep=sep, dtype={sequence_col: str}, compression="infer")
    if sequence_col not in df.columns:
        raise ValueError(f"{path}: column '{sequence_col}' not found (use --sequence-col)")
    if sequence_col != "sequence":
        df = df.rename(columns={sequence_col: "sequence"})
    if id_col in df.columns and id_col != "id":
        df = df.rename(columns={id_col: "id"})
    if "id" not in df.columns:
        df.insert(0, "id", [f"seq{i}" for i in range(len(df))])
    df["sequence"] = df["sequence"].fillna("").astype(str).str.upper()
    return df


def valid_mask(df: pd.DataFrame) -> np.ndarray:
    """True for non-empty sequences made only of A, C, G, T (EDS31 is not defined otherwise)."""
    return np.array([bool(s) and _NON_ACGT.search(s) is None for s in df["sequence"]], dtype=bool)


def features_for(df: pd.DataFrame, features=None, n_jobs: int = 1) -> np.ndarray:
    """EDS31 for every row, read from a .npy/.tsv written by fusion-extract-eds or computed now.
    Rows whose sequence is not pure ACGT get NaN."""
    if features is None:
        ok = valid_mask(df)
        X = np.full((len(df), 31), np.nan)
        if ok.any():
            X[ok] = eds_matrix(df.sequence[ok].tolist(), n_jobs=n_jobs)
        return X
    features = Path(features)
    if features.suffix == ".npy":
        X = np.load(features)
    else:
        X = pd.read_csv(features, sep="," if features.suffix == ".csv" else "\t")[list(FEATURE_NAMES)].to_numpy()
    if X.shape != (len(df), 31):
        raise ValueError(f"{features}: expected shape ({len(df)}, 31), found {X.shape}")
    return X.astype(np.float64)


def drop_invalid(df: pd.DataFrame, X: np.ndarray, log=print):
    """Remove rows without EDS31 (non-ACGT or empty sequences) before training."""
    ok = np.isfinite(X).all(1)
    if not ok.all():
        log(f"skipping {int((~ok).sum())} sequence(s) with symbols other than A, C, G, T")
    return df[ok].reset_index(drop=True), X[ok]


def inner_folds(n: int, *, labels=None, groups=None, k: int = 3, seed: int = 42):
    """k (train, validation) splits of range(n).

    groups: records sharing a group (e.g. a gene, a gene pair, a gene community) stay on the same side,
    as in the gene-disjoint protocol; otherwise the split is random, stratified by labels if given.
    """
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=np.int64)
    if groups is not None:
        g = pd.Series(np.asarray(groups)).astype(str)
        uniq = np.array(sorted(g.unique()))
        assign = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % k))
        fold[:] = g.map(assign).to_numpy()
    elif labels is not None:
        y = np.asarray(labels)
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            fold[idx] = np.arange(len(idx)) % k
    else:
        fold[rng.permutation(n)] = np.arange(n) % k
    out = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(k)]
    if any(len(a) < 2 or len(b) < 2 for a, b in out):
        raise ValueError("too few records or groups for the inner folds")
    return out
