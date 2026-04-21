from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def class_counts(y) -> dict:
    values, counts = np.unique(y, return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def validate_label_column(df: pd.DataFrame, label_col: str) -> None:
    if label_col not in df.columns:
        raise ValueError(f"Missing label column '{label_col}'")

    if df[label_col].isna().any():
        raise ValueError(
            f"Label column '{label_col}' contains missing values. "
            "Clean them first or remove those rows before balancing."
        )

    n_classes = df[label_col].nunique()
    if n_classes < 2:
        raise ValueError("Balancing requires at least two classes.")


def undersample_dataset(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    strategy: str = "minority",
    target_count: Optional[int] = None,
    seed: int = 42,
    shuffle: bool = True,
) -> pd.DataFrame:
    """
    Undersample each class independently while preserving all columns.

    strategy:
      - 'minority': all classes are reduced to the size of the minority class
      - 'fixed': all classes are reduced to target_count
    """
    validate_label_column(df, label_col)

    rng = np.random.default_rng(seed)
    counts = df[label_col].value_counts(dropna=False).to_dict()

    if strategy == "minority":
        per_class_target = min(counts.values())
    elif strategy == "fixed":
        if target_count is None:
            raise ValueError("strategy='fixed' requires target_count")
        if target_count <= 0:
            raise ValueError("target_count must be a positive integer")
        per_class_target = int(target_count)
    else:
        raise ValueError("strategy must be 'minority' or 'fixed'")

    parts = []
    for cls, n_cls in counts.items():
        df_cls = df[df[label_col] == cls].copy()

        if n_cls < per_class_target:
            raise ValueError(
                f"Class {cls!r} has only {n_cls} rows, which is smaller than target_count={per_class_target}. "
                "Use strategy='minority' or a smaller fixed target."
            )

        if n_cls == per_class_target:
            sampled = df_cls
        else:
            idx = rng.choice(df_cls.index.to_numpy(), size=per_class_target, replace=False)
            sampled = df_cls.loc[idx]

        parts.append(sampled)

    out = pd.concat(parts, axis=0)

    if shuffle:
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    return out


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Balance a labeled dataset by random undersampling. "
            "All original columns are preserved."
        )
    )

    parser.add_argument("--input", required=True, help="Input dataset (.csv, .tsv, .json)")
    parser.add_argument("--output", required=True, help="Output balanced dataset (.csv, .tsv, .json)")
    parser.add_argument("--label-col", default="label", help="Label column name. Default: label")

    parser.add_argument(
        "--strategy",
        choices=["minority", "fixed"],
        default="minority",
        help=(
            "Undersampling strategy. "
            "'minority' reduces all classes to the minority count. "
            "'fixed' reduces all classes to --target-count."
        ),
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Required only when --strategy fixed.",
    )

    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Do not shuffle the balanced rows after sampling.",
    )

    return parser


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".json":
        return pd.read_json(path)

    raise ValueError("Unsupported input format. Use .csv, .tsv or .json")


def main() -> None:
    args = build_parser().parse_args()

    df = read_table(args.input)
    before_counts = class_counts(df[args.label_col].values)

    df_bal = undersample_dataset(
        df,
        label_col=args.label_col,
        strategy=args.strategy,
        target_count=args.target_count,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )

    after_counts = class_counts(df_bal[args.label_col].values)

    save_table(df_bal, args.output)

    out_path = Path(args.output)
    if out_path.suffix:
        meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    else:
        meta_path = out_path.with_suffix(".meta.json")

    meta = {
        "input_path": str(Path(args.input).resolve()),
        "output_path": str(out_path.resolve()),
        "label_col": args.label_col,
        "strategy": args.strategy,
        "target_count": args.target_count,
        "seed": args.seed,
        "shuffle": not args.no_shuffle,
        "n_rows_before": int(len(df)),
        "n_rows_after": int(len(df_bal)),
        "class_counts_before": before_counts,
        "class_counts_after": after_counts,
        "columns": list(df.columns),
    }
    save_metadata(meta, meta_path)

    print("=== DATASET BALANCED BY UNDERSAMPLING ===")
    print(f"Input   : {args.input}")
    print(f"Output  : {args.output}")
    print(f"Label   : {args.label_col}")
    print(f"Strategy: {args.strategy}")
    print(f"Rows    : {len(df)} -> {len(df_bal)}")
    print(f"Before  : {before_counts}")
    print(f"After   : {after_counts}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()