"""EDS31: the 31 entropy-derived descriptors of a DNA sequence.

Columns, in this order (FEATURE_NAMES):
  shannon, renyi2                                   entropy of the base composition (bits)
  MIF_tau{1..5}, rMIF_{A,C,G,T}_tau{1..5}           lagged mutual information and its per-base
                                                    resolution (rMI); MIF_tau = sum of the four rMIF
  gc_content                                        G+C fraction
  unique_{3,4,5}mer_ratio_r1000                     k-mer richness on at most 1000 sampled positions

Primary estimator (used for every result of the paper): plug-in joint frequencies (alpha = 0);
both marginals are derived from the lag-tau joint table. The "sensitivity" estimator adds
alpha = 0.5 to every joint cell. Input must be ACGT only (case-insensitive); nothing is deleted.
"""
from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BASES = "ACGT"
SCHEMA_VERSION = "eds31_v1"
ESTIMATORS = {"primary": ("empirical_joint_shannon_v1", 0.0),
              "sensitivity": ("joint_add_alpha_row_resolved_v1", 0.5)}
FAMILIES = {
    "entropy": ("shannon", "renyi2"),
    "mi": tuple(f"MIF_tau{lag}" for lag in range(1, 6)),
    "rmi": tuple(f"rMIF_{base}_tau{lag}" for lag in range(1, 6) for base in BASES),
    "gc": ("gc_content",),
    "rarefied_kmer": tuple(f"unique_{k}mer_ratio_r1000" for k in (3, 4, 5)),
}
FEATURE_NAMES = ("shannon", "renyi2") + tuple(
    name for lag in range(1, 6)
    for name in (f"MIF_tau{lag}", *(f"rMIF_{base}_tau{lag}" for base in BASES))
) + FAMILIES["gc"] + FAMILIES["rarefied_kmer"]


def strict_dna(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    sequence = sequence.upper()
    if set(sequence) - set(BASES):
        raise ValueError("EDS31 requires ACGT DNA; symbols are never deleted or U-converted")
    return sequence


def information_from_counts(counts, *, alpha: float = 0.5) -> tuple[float, tuple[float, ...]]:
    """MI and per-base resolved MI (bits) from a 4x4 lag contingency table in A,C,G,T order.

    alpha is added to each joint cell; both marginals are derived from that joint.
    No observations gives zero by convention. Returns (mi_bits, resolved_bits).
    """
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    matrix = [[int(c) for c in row] for row in counts]
    n = sum(sum(row) for row in matrix)
    if n == 0:
        return 0.0, (0.0,) * 4
    denominator = n + 16 * alpha
    joint = [[(c + alpha) / denominator for c in row] for row in matrix]
    px = [math.fsum(row) for row in joint]
    py = [math.fsum(joint[i][j] for i in range(4)) for j in range(4)]
    resolved = tuple(math.fsum(
        p * (math.log2(p) - math.log2(px[i]) - math.log2(py[j]))
        for j, p in enumerate(row) if p > 0
    ) for i, row in enumerate(joint))
    return math.fsum(resolved), resolved


def extract_eds(sequence: str, *, estimator: str = "primary") -> dict[str, float]:
    """Return the 31 EDS columns of one sequence (reference implementation).

    Empty/no-pair/no-kmer cases return zero by numerical convention. Rarefaction samples at most
    1000 positions without replacement, resetting numpy default_rng(42) per sequence and k.
    """
    if estimator not in ESTIMATORS:
        raise ValueError("estimator must be primary or sensitivity")
    sequence = strict_dna(sequence)
    n = len(sequence)
    frequencies = [value / n for value in Counter(sequence).values()] if n else []
    values = {"shannon": -math.fsum(p * math.log2(p) for p in frequencies) if n else 0.0,
              "renyi2": -math.log2(math.fsum(p * p for p in frequencies)) if n else 0.0}
    codes = np.frombuffer(sequence.translate(str.maketrans("ACGT", "0123")).encode("ascii"),
                          dtype=np.uint8).astype(np.int64) - ord("0")
    alpha = ESTIMATORS[estimator][1]
    for lag in range(1, 6):
        counts = (np.bincount(codes[:-lag] * 4 + codes[lag:], minlength=16).reshape(4, 4)
                  if n > lag else np.zeros((4, 4), dtype=np.int64))
        mi, resolved = information_from_counts(counts, alpha=alpha)
        values[f"MIF_tau{lag}"] = mi
        values.update({f"rMIF_{base}_tau{lag}": value for base, value in zip(BASES, resolved)})
    values["gc_content"] = (sequence.count("G") + sequence.count("C")) / n if n else 0.0
    for k in (3, 4, 5):
        positions = max(0, n - k + 1)
        chosen = (np.random.default_rng(42).choice(positions, size=1000, replace=False)
                  if positions > 1000 else range(positions))
        sampled = min(1000, positions)
        values[f"unique_{k}mer_ratio_r1000"] = (
            len({sequence[int(i):int(i) + k] for i in chosen}) / sampled if sampled else 0.0)
    return values


def eds_vector(sequence: str, estimator: str = "primary") -> list[float]:
    f = extract_eds(sequence, estimator=estimator)
    return [f[name] for name in FEATURE_NAMES]


def _batch(args):
    seqs, estimator = args
    return [eds_vector(s, estimator) for s in seqs]


def eds_matrix(sequences, *, estimator: str = "primary", n_jobs: int = 1, chunk: int = 2000) -> np.ndarray:
    """EDS31 of many sequences -> (n, 31) float64, in input order."""
    sequences = list(sequences)
    parts = [(sequences[i:i + chunk], estimator) for i in range(0, len(sequences), chunk)]
    if n_jobs == 1 or len(parts) <= 1:
        rows = [r for p in parts for r in _batch(p)]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = [r for out in ex.map(_batch, parts) for r in out]
    return np.asarray(rows, dtype=np.float64).reshape(len(sequences), 31)


# ----------------------------------------------------------------------------- fixed-length windows
ENC = np.full(256, 255, dtype=np.uint8)
ENC[list(b"ACGT")] = np.arange(4, dtype=np.uint8)
ENC[list(b"acgt")] = np.arange(4, dtype=np.uint8)


def encode(sequence: str) -> np.ndarray:
    """ACGT string -> uint8 codes 0..3 (255 for any other symbol)."""
    return ENC[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]


def eds_windows(x: np.ndarray) -> np.ndarray:
    """Vectorised EDS31 (primary estimator) of equal-length windows.

    x: (m, w) uint8 codes 0..3 with w - k + 1 <= 1000 (no rarefaction needed, e.g. w = 240).
    Returns (m, 31) float64 in FEATURE_NAMES order, equal to extract_eds up to rounding (~1e-15).
    """
    m, n = x.shape
    if n - 2 > 1000:
        raise ValueError("eds_windows is exact only for windows of at most 1002 nt")
    out = np.zeros((m, 31))
    rows = np.arange(m)[:, None]
    cnt = np.zeros((m, 4))
    for b in range(4):
        cnt[:, b] = (x == b).sum(1)
    p = cnt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = -np.where(p > 0, p * np.log2(p), 0.0).sum(1)
    out[:, 1] = -np.log2((p * p).sum(1))
    col = 2
    for lag in range(1, 6):
        code = x[:, :-lag].astype(np.int64) * 4 + x[:, lag:]
        flat = (code + rows * 16).ravel()
        c = np.bincount(flat, minlength=16 * m).reshape(m, 4, 4).astype(np.float64)
        j = c / c.sum((1, 2), keepdims=True)
        px, py = j.sum(2, keepdims=True), j.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(j > 0, j * (np.log2(j) - np.log2(px) - np.log2(py)), 0.0)
        r = term.sum(2)
        out[:, col] = r.sum(1)
        out[:, col + 1:col + 5] = r
        col += 5
    out[:, col] = ((x == 1) | (x == 2)).sum(1) / n
    col += 1
    for k in (3, 4, 5):
        pos = n - k + 1
        km = np.zeros((m, pos), dtype=np.int64)
        for t in range(k):
            km = km * 4 + x[:, t:t + pos]
        km.sort(1)
        out[:, col] = (1 + (np.diff(km, axis=1) != 0).sum(1)) / pos
        col += 1
    return out
