from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from math import log2
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

try:
    import xxhash
    HAVE_XX = True
except Exception:
    HAVE_XX = False

try:
    from joblib import Parallel, delayed
    HAVE_JB = True
except Exception:
    HAVE_JB = False


# =============================
# Constants and basic utilities
# =============================

_VALID = set("ACGT")
_RC = str.maketrans("ACGT", "TGCA")

_MAP2 = np.full(256, -1, dtype=np.int8)
for i, ch in enumerate(b"ACGT"):
    _MAP2[ch] = i

_RC2 = np.array([3, 2, 1, 0], dtype=np.uint8)  # A<->T, C<->G


def clean_seq(seq: str, keep_N: bool = False) -> str:
    s = str(seq).upper()
    if keep_N:
        return "".join(ch for ch in s if ch in _VALID or ch == "N")
    return "".join(ch for ch in s if ch in _VALID)


def safe_log2(x: float) -> float:
    return log2(x) if x > 0 else 0.0


def revcomp(s: str) -> str:
    return s.translate(_RC)[::-1]


def canonical_kmer(kmer: str) -> str:
    rc = revcomp(kmer)
    return kmer if kmer <= rc else rc


# =============================
# Primitive sequence features
# =============================

def shannon_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0

    c = Counter(seq)
    H = 0.0
    for cnt in c.values():
        p = cnt / n
        if p > 0:
            H -= p * log2(p)
    return H


def renyi_entropy(seq: str, alpha: float = 2) -> float:
    n = len(seq)
    if n == 0 or alpha == 1:
        return 0.0

    c = Counter(seq)
    ps = np.array([cnt / n for cnt in c.values()], dtype=float)
    s = np.sum(ps ** alpha)
    return (1.0 / (1.0 - alpha)) * safe_log2(s)


def _pairs_xy(seq: str, tau: int, drop_N: bool = True):
    n = len(seq) - tau
    if n <= 0:
        return []

    out = []
    for i in range(n):
        x, y = seq[i], seq[i + tau]
        if drop_N and (x not in _VALID or y not in _VALID):
            continue
        out.append((x, y))
    return out


def mutual_information(
    seq: str,
    tau: int,
    drop_N: bool = True,
    alpha: float = 0.5,
    mm_correction: bool = True
) -> float:
    """
    MI with add-alpha smoothing and optional Miller-Madow bias correction.
    Alphabet fixed to A,C,G,T for stability when drop_N=True.
    """
    pairs = _pairs_xy(seq, tau, drop_N=drop_N)
    n = len(pairs)
    if n == 0:
        return 0.0

    bases = "ACGT"

    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * (4 * 4)
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    mi = 0.0
    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            mi += p_xy * safe_log2(p_xy / (p_x * p_y))

    if mm_correction:
        bias = ((4 - 1) * (4 - 1)) / (2 * n * math.log(2))
        mi = mi - bias

    return max(0.0, mi)


def resolved_mutual_information(
    seq: str,
    tau: int,
    drop_N: bool = True,
    alpha: float = 0.5
) -> dict[str, float]:
    """
    Base-resolved MI with add-alpha smoothing.
    """
    pairs = _pairs_xy(seq, tau, drop_N=drop_N)
    n = len(pairs)
    out = {b: 0.0 for b in "ACGT"}
    if n == 0:
        return out

    bases = "ACGT"
    pair_counts = Counter(pairs)
    x_counts = Counter([p[0] for p in pairs])
    y_counts = Counter([p[1] for p in pairs])

    n_xy = n + alpha * (4 * 4)
    n_x = n + alpha * 4
    n_y = n + alpha * 4

    for x in bases:
        for y in bases:
            c_xy = pair_counts.get((x, y), 0)
            p_xy = (c_xy + alpha) / n_xy
            p_x = (x_counts.get(x, 0) + alpha) / n_x
            p_y = (y_counts.get(y, 0) + alpha) / n_y
            out[x] += p_xy * safe_log2(p_xy / (p_x * p_y))

    return out


def gc_content(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / n


def unique_kmer_ratio(seq: str, k: int = 3, drop_N: bool = True) -> float:
    s = seq if not drop_N else "".join(ch for ch in seq if ch in _VALID)
    n = len(s)
    if n < k or k <= 0:
        return 0.0

    kmers = [s[i:i + k] for i in range(n - k + 1)]
    return len(set(kmers)) / len(kmers) if kmers else 0.0


def unique_kmer_ratio_rarefied(
    seq: str,
    k: int = 3,
    m: int = 1000,
    drop_N: bool = True,
    seed: int = 42
) -> float:
    """
    Length-robust variant: sample at most m k-mer positions and compute unique ratio on the sample.
    """
    s = seq if not drop_N else "".join(ch for ch in seq if ch in _VALID)
    n = len(s)
    if n < k or k <= 0:
        return 0.0

    tot = n - k + 1
    if tot <= 0:
        return 0.0

    if tot <= m:
        kmers = [s[i:i + k] for i in range(tot)]
        return len(set(kmers)) / len(kmers) if kmers else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.choice(tot, size=m, replace=False)
    kmers = [s[i:i + k] for i in idx]
    return len(set(kmers)) / len(kmers) if kmers else 0.0


def compression_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    import zlib
    comp = len(zlib.compress(seq.encode("utf-8")))
    return comp / max(1, len(seq))


# =============================
# Turbo MinHash for long k-mers
# =============================

def _seq_to_2bit_view(seq: str) -> np.ndarray:
    a = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    v = _MAP2[a]
    return v.astype(np.int8)


def _rolling_2bit_kmers_canonical(v2: np.ndarray, k: int) -> np.ndarray:
    """
    Return uint64 array: min(forward, reverse-complement) for each consecutive k-mer.
    Supports k <= 32 because of 64-bit packing.
    """
    n = v2.size
    if n < k:
        return np.empty(0, dtype=np.uint64)

    if k > 32:
        raise ValueError("MinHash 2-bit rolling implementation supports k <= 32")

    mask = (1 << (2 * k)) - 1
    out = np.empty(n - k + 1, dtype=np.uint64)

    fwd = 0
    rev = 0

    for i in range(k):
        b = int(v2[i])
        fwd = ((fwd << 2) | b) & mask
        rb = int(_RC2[b])
        rev = (rev >> 2) | (rb << (2 * (k - 1)))

    out[0] = min(fwd, rev)

    for i in range(k, n):
        b = int(v2[i])
        fwd = ((fwd << 2) | b) & mask
        rb = int(_RC2[b])
        rev = (rev >> 2) | (rb << (2 * (k - 1)))
        out[i - k + 1] = min(fwd, rev)

    return out


def _minimizers_uint64(kmers_u64: np.ndarray, window_w: int) -> np.ndarray:
    if kmers_u64.size == 0 or window_w <= 1:
        return kmers_u64

    n = kmers_u64.size
    w = min(window_w, n)

    mins = []
    cur_min = kmers_u64[:w].min()
    mins.append(cur_min)

    for i in range(1, n - w + 1):
        m = kmers_u64[i:i + w].min()
        if m != mins[-1]:
            mins.append(m)

    return np.unique(np.asarray(mins, dtype=np.uint64))


def minhash_signature(
    seq: str,
    k: int = 31,
    n_hash: int = 256,
    drop_N: bool = True,
    *,
    sketch_stride: int = 3,
    sketch_window: int = 10
) -> np.ndarray:
    """
    Fast MinHash signature for canonical k-mers:
    - 2-bit rolling encoding
    - reverse-complement canonicalization
    - stride sub-sampling
    - minimizers to reduce hashed k-mers

    Returns a float32 vector in [0, 1] with length n_hash.
    """
    s = seq if not drop_N else "".join(ch for ch in seq if ch in _VALID)
    if len(s) < k:
        return np.zeros(n_hash, dtype=np.float32)

    v2 = _seq_to_2bit_view(s)
    km_all = _rolling_2bit_kmers_canonical(v2, k=k)
    if km_all.size == 0:
        return np.zeros(n_hash, dtype=np.float32)

    if sketch_stride > 1:
        km_all = km_all[::sketch_stride]

    if sketch_window and sketch_window > 1:
        km_all = _minimizers_uint64(km_all, sketch_window)

    if km_all.size == 0:
        return np.zeros(n_hash, dtype=np.float32)

    mins = np.full(n_hash, (1 << 64) - 1, dtype=np.uint64)

    for i in range(n_hash):
        seed = (1469598103934665603 ^ (i * 1099511628211)) & ((1 << 64) - 1)

        if HAVE_XX:
            mixed = np.empty_like(km_all, dtype=np.uint64)
            for j, val in enumerate(km_all):
                mixed[j] = xxhash.xxh64_intdigest(int(val).to_bytes(8, "little"), seed=seed)
        else:
            mixed = (km_all ^ np.uint64(seed)) * np.uint64(11400714819323198485)

        mins[i] = mixed.min()

    return (mins.astype(np.float64) / float(1 << 64)).astype(np.float32)


# =============================
# Flexible feature wrapper
# =============================

def extract_features(
    seq: str,
    tau_list=(1, 2, 3, 4, 5),
    k_list=(3,),
    *,
    keep_N: bool = False,
    include_entropies: bool = True,
    include_mi: bool = True,
    include_rmi: bool = True,
    include_gc: bool = True,
    include_kmer: bool = True,
    include_compression: bool = False,
    include_seq_len: bool = True,
    include_sketch: bool = False,
    k_sketch: int = 31,
    n_hash: int = 256,
    sketch_stride: int = 3,
    sketch_window: int = 10
) -> dict[str, float]:
    s = clean_seq(seq, keep_N=keep_N)
    feats: dict[str, float] = {}

    if include_seq_len:
        feats["seq_len"] = len(s)

    if include_entropies:
        feats["shannon"] = shannon_entropy(s)
        feats["renyi2"] = renyi_entropy(s, alpha=2)

    if include_mi or include_rmi:
        for tau in tau_list:
            if include_mi:
                feats[f"MIF_tau{tau}"] = mutual_information(s, tau=tau, drop_N=not keep_N)
            if include_rmi:
                rmi = resolved_mutual_information(s, tau=tau, drop_N=not keep_N)
                for b in "ACGT":
                    feats[f"rMIF_{b}_tau{tau}"] = rmi[b]

    if include_gc:
        feats["gc_content"] = gc_content(s)

    if include_kmer and k_list:
        for k in k_list:
            feats[f"unique_{k}mer_ratio"] = unique_kmer_ratio(s, k=int(k), drop_N=not keep_N)
            feats[f"unique_{k}mer_ratio_r1000"] = unique_kmer_ratio_rarefied(
                s,
                k=int(k),
                m=1000,
                drop_N=not keep_N,
                seed=42,
            )

    if include_compression:
        feats["compression_ratio"] = compression_ratio(s)

    if include_sketch:
        sig = minhash_signature(
            s,
            k=int(k_sketch),
            n_hash=int(n_hash),
            drop_N=not keep_N,
            sketch_stride=int(sketch_stride),
            sketch_window=int(sketch_window),
        )
        for i, v in enumerate(sig):
            feats[f"sketch{k_sketch}_h{i:03d}"] = float(v)

    return feats


# =============================
# FASTA reader
# =============================

def _split_fasta_header(header: str) -> tuple[str, str]:
    header = str(header).strip()
    if not header:
        return "unnamed_sequence", ""

    parts = header.split(maxsplit=1)
    seq_id = parts[0]
    description = parts[1] if len(parts) > 1 else ""
    return seq_id, description


def read_fasta_as_dataframe(
    fasta_path: str | Path,
    *,
    sequence_col: str = "sequence",
    seq_id_col: str = "seq_id"
) -> pd.DataFrame:
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    rows = []
    header = None
    seq_chunks = []

    with fasta_path.open() as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    sequence = "".join(seq_chunks)
                    seq_id, description = _split_fasta_header(header)
                    rows.append(
                        {
                            seq_id_col: seq_id,
                            "description": description,
                            "fasta_header": header,
                            sequence_col: sequence,
                        }
                    )
                header = line[1:].strip()
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(
                        f"Invalid FASTA format in {fasta_path}: sequence line before first header at line {line_no}"
                    )
                seq_chunks.append(line)

    if header is not None:
        sequence = "".join(seq_chunks)
        seq_id, description = _split_fasta_header(header)
        rows.append(
            {
                seq_id_col: seq_id,
                "description": description,
                "fasta_header": header,
                sequence_col: sequence,
            }
        )

    if not rows:
        raise ValueError(f"No FASTA records found in {fasta_path}")

    return pd.DataFrame(rows)


# =============================
# DataFrame-based extraction
# =============================

def _extract_one_sequence_job(
    seq: str,
    config: dict,
    min_len: Optional[int]
) -> Optional[dict]:
    s_clean = clean_seq(seq, keep_N=bool(config.get("keep_N", False)))
    if min_len is not None and len(s_clean) < min_len:
        return None

    feats = extract_features(s_clean, **config)
    feats["sequence_clean"] = s_clean
    return feats


def extract_features_from_dataframe(
    df: pd.DataFrame,
    *,
    sequence_col: str = "sequence",
    label_col: str = "label",
    label_value: Optional[int] = None,
    keep_original_columns: bool = True,
    preserve_raw_sequence: bool = True,
    tau_list=(1, 2, 3, 4, 5),
    k_list=(3,),
    keep_N: bool = False,
    include_entropies: bool = True,
    include_mi: bool = True,
    include_rmi: bool = True,
    include_gc: bool = True,
    include_kmer: bool = True,
    include_compression: bool = False,
    include_seq_len: bool = True,
    include_sketch: bool = False,
    k_sketch: int = 31,
    n_hash: int = 256,
    sketch_stride: int = 3,
    sketch_window: int = 10,
    min_len: Optional[int] = None,
    n_jobs: int = 1,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Compute features from a DataFrame that contains at least a sequence column.

    Supports:
    - full training CSVs with sequence,label,gene1,gene2,junction_point
    - partial CSVs with sequence and optionally label
    - FASTA-derived DataFrames with only seq_id/sequence

    Notes:
    - this function computes ALL requested features
    - feature selection for training is NOT done here
    """
    if sequence_col not in df.columns:
        raise ValueError(f"Missing required sequence column '{sequence_col}'")

    work_df = df.copy()

    if label_value is not None and label_col not in work_df.columns:
        work_df[label_col] = int(label_value)

    config = dict(
        tau_list=tau_list,
        k_list=k_list,
        keep_N=keep_N,
        include_entropies=include_entropies,
        include_mi=include_mi,
        include_rmi=include_rmi,
        include_gc=include_gc,
        include_kmer=include_kmer,
        include_compression=include_compression,
        include_seq_len=include_seq_len,
        include_sketch=include_sketch,
        k_sketch=k_sketch,
        n_hash=n_hash,
        sketch_stride=sketch_stride,
        sketch_window=sketch_window,
    )

    seqs = work_df[sequence_col].astype(str).tolist()

    iterator = seqs
    if show_progress and tqdm is not None:
        iterator = tqdm(seqs, desc="Extracting features")

    if HAVE_JB and n_jobs != 1:
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_extract_one_sequence_job)(s, config, min_len) for s in iterator
        )
    else:
        rows = [_extract_one_sequence_job(s, config, min_len) for s in iterator]

    mask_valid = np.array([r is not None for r in rows], dtype=bool)
    valid_rows = [r for r in rows if r is not None]

    if len(valid_rows) == 0:
        raise ValueError(
            "No valid sequences remained after cleaning and min_len filtering."
        )

    feat_df = pd.DataFrame(valid_rows)
    base_df = work_df.loc[mask_valid].reset_index(drop=True)

    if preserve_raw_sequence:
        if "sequence_raw" not in base_df.columns:
            base_df["sequence_raw"] = base_df[sequence_col].astype(str)

    base_df["sequence"] = feat_df["sequence_clean"].astype(str)
    feat_df = feat_df.drop(columns=["sequence_clean"], errors="ignore")

    if sequence_col != "sequence" and sequence_col in base_df.columns:
        # keep original column too, but standardized clean sequence is always in "sequence"
        pass

    if keep_original_columns:
        out_df = pd.concat([base_df, feat_df], axis=1)
    else:
        core_cols = []
        if "seq_id" in base_df.columns:
            core_cols.append("seq_id")
        if label_col in base_df.columns:
            core_cols.append(label_col)
        core_cols.append("sequence")
        out_df = pd.concat([base_df[core_cols].copy(), feat_df], axis=1)

    return out_df


# =============================
# File-based extraction
# =============================

def _infer_input_format(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".fa", ".fasta", ".fna"}:
        return "fasta"
    if suffix in {".csv"}:
        return "csv"
    raise ValueError(
        f"Could not infer input format from extension '{suffix}'. "
        "Use input_format='csv' or input_format='fasta'."
    )


def build_feature_metadata(
    *,
    input_path: str | Path,
    input_format: str,
    out_path: Optional[str | Path],
    n_input_rows: int,
    n_output_rows: int,
    columns_in: list[str],
    columns_out: list[str],
    sequence_col: str,
    label_col: str,
    label_value: Optional[int],
    tau_list,
    k_list,
    keep_N: bool,
    include_entropies: bool,
    include_mi: bool,
    include_rmi: bool,
    include_gc: bool,
    include_kmer: bool,
    include_compression: bool,
    include_seq_len: bool,
    include_sketch: bool,
    k_sketch: int,
    n_hash: int,
    sketch_stride: int,
    sketch_window: int,
    min_len: Optional[int],
    n_jobs: int,
) -> dict:
    return {
        "input_path": str(input_path),
        "input_format": input_format,
        "out_path": str(out_path) if out_path is not None else None,
        "n_input_rows": int(n_input_rows),
        "n_output_rows": int(n_output_rows),
        "columns_in": columns_in,
        "columns_out": columns_out,
        "sequence_col": sequence_col,
        "label_col": label_col,
        "label_value": int(label_value) if label_value is not None else None,
        "tau_list": list(map(int, tau_list)),
        "k_list": list(map(int, k_list)) if k_list else [],
        "keep_N": bool(keep_N),
        "include": {
            "entropies": bool(include_entropies),
            "mi": bool(include_mi),
            "rmi": bool(include_rmi),
            "gc": bool(include_gc),
            "kmer": bool(include_kmer),
            "compression": bool(include_compression),
            "seq_len": bool(include_seq_len),
            "sketch": bool(include_sketch),
        },
        "sketch": {
            "k": int(k_sketch),
            "n_hash": int(n_hash),
            "stride": int(sketch_stride),
            "window": int(sketch_window),
        } if include_sketch else None,
        "min_len": int(min_len) if min_len is not None else None,
        "xxhash": bool(HAVE_XX),
        "parallel": bool(HAVE_JB and n_jobs != 1),
    }


def save_table(df: pd.DataFrame, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = out_path.suffix.lower()
    if suffix in {".csv", ""}:
        df.to_csv(out_path, index=False)
    elif suffix == ".tsv":
        df.to_csv(out_path, index=False, sep="\t")
    elif suffix == ".json":
        df.to_json(out_path, orient="records", indent=2)
    else:
        raise ValueError("Unsupported output format. Use .csv, .tsv or .json")

    return out_path


def save_metadata(meta: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(meta, f, indent=2)
    return out_path


def extract_features_from_file(
    input_path: str | Path,
    out_path: Optional[str | Path] = None,
    *,
    input_format: str = "auto",
    sequence_col: str = "sequence",
    label_col: str = "label",
    label_value: Optional[int] = None,
    tau_list=(1, 2, 3, 4, 5),
    k_list=(3,),
    keep_N: bool = False,
    include_entropies: bool = True,
    include_mi: bool = True,
    include_rmi: bool = True,
    include_gc: bool = True,
    include_kmer: bool = True,
    include_compression: bool = False,
    include_seq_len: bool = True,
    include_sketch: bool = False,
    k_sketch: int = 31,
    n_hash: int = 256,
    sketch_stride: int = 3,
    sketch_window: int = 10,
    min_len: Optional[int] = None,
    n_jobs: int = 1,
    show_progress: bool = True,
) -> pd.DataFrame:
    if input_format == "auto":
        input_format = _infer_input_format(input_path)

    if input_format == "csv":
        df = pd.read_csv(input_path)
    elif input_format == "fasta":
        df = read_fasta_as_dataframe(input_path, sequence_col=sequence_col)
    else:
        raise ValueError("input_format must be 'auto', 'csv', or 'fasta'")

    df_out = extract_features_from_dataframe(
        df,
        sequence_col=sequence_col,
        label_col=label_col,
        label_value=label_value,
        tau_list=tau_list,
        k_list=k_list,
        keep_N=keep_N,
        include_entropies=include_entropies,
        include_mi=include_mi,
        include_rmi=include_rmi,
        include_gc=include_gc,
        include_kmer=include_kmer,
        include_compression=include_compression,
        include_seq_len=include_seq_len,
        include_sketch=include_sketch,
        k_sketch=k_sketch,
        n_hash=n_hash,
        sketch_stride=sketch_stride,
        sketch_window=sketch_window,
        min_len=min_len,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )

    if out_path is not None:
        save_table(df_out, out_path)

        meta = build_feature_metadata(
            input_path=input_path,
            input_format=input_format,
            out_path=out_path,
            n_input_rows=len(df),
            n_output_rows=len(df_out),
            columns_in=list(df.columns),
            columns_out=list(df_out.columns),
            sequence_col=sequence_col,
            label_col=label_col,
            label_value=label_value,
            tau_list=tau_list,
            k_list=k_list,
            keep_N=keep_N,
            include_entropies=include_entropies,
            include_mi=include_mi,
            include_rmi=include_rmi,
            include_gc=include_gc,
            include_kmer=include_kmer,
            include_compression=include_compression,
            include_seq_len=include_seq_len,
            include_sketch=include_sketch,
            k_sketch=k_sketch,
            n_hash=n_hash,
            sketch_stride=sketch_stride,
            sketch_window=sketch_window,
            min_len=min_len,
            n_jobs=n_jobs,
        )

        out_path = Path(out_path)
        if out_path.suffix:
            meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
        else:
            meta_path = out_path.with_suffix(".meta.json")

        save_metadata(meta, meta_path)

    return df_out


# =============================
# CLI
# =============================

def _parse_int_list(text: str) -> tuple[int, ...]:
    values = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            values.append(int(x))
    return tuple(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract DNA sequence features from a CSV or FASTA file. "
            "This script computes all requested features and preserves original metadata columns when present."
        )
    )

    parser.add_argument("--input", required=True, help="Input file (.csv, .fa, .fasta, .fna)")
    parser.add_argument("--output", required=True, help="Output file (.csv, .tsv, .json)")
    parser.add_argument(
        "--input-format",
        default="auto",
        choices=["auto", "csv", "fasta"],
        help="Input format. Default: auto",
    )

    parser.add_argument("--sequence-col", default="sequence", help="Sequence column name for CSV input")
    parser.add_argument("--label-col", default="label", help="Label column name")
    parser.add_argument(
        "--label-value",
        type=int,
        default=None,
        help=(
            "Optional fixed label to assign to all rows when the input does not already contain a label column. "
            "Useful for sequence-only CSVs or FASTA inputs."
        ),
    )

    parser.add_argument("--tau-list", default="1,2,3,4,5")
    parser.add_argument("--k-list", default="3")
    parser.add_argument("--keep-N", action="store_true")

    parser.add_argument("--include-entropies", action="store_true")
    parser.add_argument("--include-mi", action="store_true")
    parser.add_argument("--include-rmi", action="store_true")
    parser.add_argument("--include-gc", action="store_true")
    parser.add_argument("--include-kmer", action="store_true")
    parser.add_argument("--include-compression", action="store_true")
    parser.add_argument("--include-seq-len", action="store_true")
    parser.add_argument("--include-sketch", action="store_true")

    parser.add_argument("--k-sketch", type=int, default=31)
    parser.add_argument("--n-hash", type=int, default=256)
    parser.add_argument("--sketch-stride", type=int, default=3)
    parser.add_argument("--sketch-window", type=int, default=10)

    parser.add_argument("--min-len", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # default behavior aligned with your notebook:
    # if the user does not explicitly set anything, use the v3 configuration
    user_flags = {
        "include_entropies": args.include_entropies,
        "include_mi": args.include_mi,
        "include_rmi": args.include_rmi,
        "include_gc": args.include_gc,
        "include_kmer": args.include_kmer,
        "include_compression": args.include_compression,
        "include_seq_len": args.include_seq_len,
        "include_sketch": args.include_sketch,
    }

    if not any(user_flags.values()):
        include_entropies = True
        include_mi = True
        include_rmi = True
        include_gc = True
        include_kmer = True
        include_compression = False
        include_seq_len = True
        include_sketch = False
    else:
        include_entropies = args.include_entropies
        include_mi = args.include_mi
        include_rmi = args.include_rmi
        include_gc = args.include_gc
        include_kmer = args.include_kmer
        include_compression = args.include_compression
        include_seq_len = args.include_seq_len
        include_sketch = args.include_sketch

    df_out = extract_features_from_file(
        input_path=args.input,
        out_path=args.output,
        input_format=args.input_format,
        sequence_col=args.sequence_col,
        label_col=args.label_col,
        label_value=args.label_value,
        tau_list=_parse_int_list(args.tau_list),
        k_list=_parse_int_list(args.k_list),
        keep_N=args.keep_N,
        include_entropies=include_entropies,
        include_mi=include_mi,
        include_rmi=include_rmi,
        include_gc=include_gc,
        include_kmer=include_kmer,
        include_compression=include_compression,
        include_seq_len=include_seq_len,
        include_sketch=include_sketch,
        k_sketch=args.k_sketch,
        n_hash=args.n_hash,
        sketch_stride=args.sketch_stride,
        sketch_window=args.sketch_window,
        min_len=args.min_len,
        n_jobs=args.n_jobs,
        show_progress=True,
    )

    print(f"Feature extraction completed. Output shape: {df_out.shape}")
    print(f"Saved feature table to: {args.output}")


if __name__ == "__main__":
    main()