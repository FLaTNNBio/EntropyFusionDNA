"""Train the Detection network (fusion vs non-fusion) on EDS31.

    fusion-train-detector --input train.csv --out models/detector.pt [--group-col community]

The input needs a sequence and a `label` (1 = fusion, 0 = control). Model selection uses 3 inner folds of the
training table, grouped by --group-col if given (e.g. a gene, gene-pair or gene-community column, so that the
validation genes are unseen) and otherwise random and stratified by label. The chosen setting is refitted on
the whole table. A .selection.json file with the inner-fold results is written next to the model.
"""
import argparse
import json
from pathlib import Path

from entropyfusion.cli.common import add_device_arg, add_input_args, device
from entropyfusion.data import drop_invalid, features_for, inner_folds, read_sequences
from entropyfusion.detection import SEED, Detector, default_device


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fusion-train-detector", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    ap.add_argument("--out", required=True, help="model file (.pt)")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col", help="column whose values are kept together in the inner folds")
    ap.add_argument("--seed", type=int, default=SEED)
    add_device_arg(ap)
    a = ap.parse_args(argv)
    df = read_sequences(a.input, a.sequence_col, a.id_col)
    df, X = drop_invalid(df, features_for(df, a.features, a.n_jobs))
    y = df[a.label_col].astype(int).to_numpy()
    folds = inner_folds(len(df), labels=y, groups=df[a.group_col] if a.group_col else None, seed=a.seed)
    print(f"{len(df)} records ({int(y.sum())} fusions), device {device(a) or default_device()}")
    det = Detector.fit(X, y, folds, seed=a.seed, device=device(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    det.save(a.out)
    Path(a.out).with_suffix(".selection.json").write_text(json.dumps(det.selection, indent=2))
    print(f"selected hidden={det.hidden} lr={det.lr:.0e}, refit {det.epochs} epochs -> {a.out}")


if __name__ == "__main__":
    main()
