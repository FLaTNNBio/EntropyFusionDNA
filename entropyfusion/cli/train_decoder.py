"""Train the closed-set Decoder (partner genes + breakpoint) on fusion positives.

    fusion-train-decoder --input train.csv --out models/decoder.pt [--group-col community]

The input needs a sequence, `gene1` (5' partner), `gene2` (3' partner) and `junction_point` (length of the 5'
part, in nt). If a `label` column is present, only rows with label 1 are used. The learning rate is chosen on
3 inner folds (grouped by --group-col if given, otherwise random); the model is refitted on all positives and
stores the training-median relative breakpoint. A .selection.json file is written next to the model.
"""
import argparse
import json
from pathlib import Path

from entropyfusion.cli.common import add_device_arg, add_input_args, device
from entropyfusion.data import drop_invalid, features_for, inner_folds, read_sequences
from entropyfusion.decoder import SEED, Decoder


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fusion-train-decoder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    ap.add_argument("--out", required=True, help="model file (.pt)")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col", help="column whose values are kept together in the inner folds")
    ap.add_argument("--seed", type=int, default=SEED)
    add_device_arg(ap)
    a = ap.parse_args(argv)
    df = read_sequences(a.input, a.sequence_col, a.id_col)
    X = features_for(df, a.features, a.n_jobs)
    if a.label_col in df.columns:
        keep = df[a.label_col].astype(int).to_numpy() == 1
        df, X = df[keep].reset_index(drop=True), X[keep]
    df, X = drop_invalid(df, X)
    rel = df["junction_point"].astype(float).to_numpy() / df["sequence"].str.len().to_numpy()
    folds = inner_folds(len(df), groups=df[a.group_col] if a.group_col else None, seed=a.seed)
    print(f"{len(df)} fusion positives, {len(set(df.gene1) | set(df.gene2))} genes")
    dec = Decoder.fit(X, df.gene1.astype(str).tolist(), df.gene2.astype(str).tolist(), rel, folds,
                      seed=a.seed, device=device(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    dec.save(a.out)
    Path(a.out).with_suffix(".selection.json").write_text(json.dumps(dec.selection, indent=2))
    print(f"selected lr={dec.lr:.0e}, refit {dec.epochs} epochs, {len(dec.vocab)} genes, "
          f"training-median breakpoint {dec.train_median_bp:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
