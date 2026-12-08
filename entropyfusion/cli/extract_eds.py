"""Compute EDS31 for every sequence of a FASTA file or a table.

    fusion-extract-eds --input sequences.csv --out features.tsv [--n-jobs 8]

Writes a table with `id`, the other input columns except the sequence, and the 31 EDS columns, and the
31-column matrix as .npy next to it (to pass to the other tools with --features).
Sequences with symbols other than A, C, G, T get empty features.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from entropyfusion.cli.common import add_input_args
from entropyfusion.data import features_for, read_sequences
from entropyfusion.eds import FEATURE_NAMES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fusion-extract-eds", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    ap.add_argument("--out", required=True, help="output table (.tsv or .csv)")
    a = ap.parse_args(argv)
    df = read_sequences(a.input, a.sequence_col, a.id_col)
    t0 = time.time()
    X = features_for(df, None, a.n_jobs)
    out = pd.concat([df.drop(columns=["sequence"]).reset_index(drop=True),
                     pd.DataFrame(X, columns=FEATURE_NAMES)], axis=1)
    out.to_csv(a.out, sep="," if a.out.endswith(".csv") else "\t", index=False)
    np.save(Path(a.out).with_suffix(".npy"), X)
    bad = int((~np.isfinite(X).all(1)).sum())
    print(f"{len(df)} sequences -> {a.out} ({time.time() - t0:.1f}s)"
          + (f"; {bad} with non-ACGT symbols left empty" if bad else ""))


if __name__ == "__main__":
    main()
