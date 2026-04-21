from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from features_selection import extract_features_from_file
from balance_dataset import undersample_dataset


# =========================================================
# CONFIG
# =========================================================

PIPELINE_A_SCRIPT = "pipeline_fusion_classification.py"
PIPELINE_AB_SCRIPT = "train_pipeline_classification_detection.py"


# =========================================================
# HELPERS
# =========================================================

def save_json(obj: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(obj, f, indent=2)
    return out_path


def parse_int_list(text: str) -> tuple[int, ...]:
    vals = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    return tuple(vals)


def script_path_near_this_file(script_name: str) -> Path:
    return Path(__file__).resolve().with_name(script_name)


def ensure_script_exists(script_name: str) -> Path:
    path = script_path_near_this_file(script_name)
    if not path.exists():
        raise FileNotFoundError(f"Required sibling script not found: {path}")
    return path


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
        raise ValueError("Unsupported output format. Use .csv, .tsv, or .json")
    return out_path


def validate_required_columns(df: pd.DataFrame, required_cols: list[str], context: str) -> None:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context}: missing required columns: {missing}")


def validate_input_for_pipeline(
    *,
    df: pd.DataFrame,
    pipeline: str,
    input_type: str,
    sequence_col: str,
    label_col: str,
) -> None:
    if input_type in {"csv", "fasta"}:
        required = [sequence_col, label_col]
        if pipeline == "ab":
            required += ["gene1", "gene2", "junction_point"]
        validate_required_columns(df, required, f"input_type={input_type}, pipeline={pipeline}")

    elif input_type == "features":
        required = [label_col]
        if pipeline == "ab":
            required += ["gene1", "gene2", "junction_point"]
        validate_required_columns(df, required, f"input_type=features, pipeline={pipeline}")

    else:
        raise ValueError(f"Unsupported input_type: {input_type}")


# =========================================================
# FASTA PARSING + MERGE
# =========================================================

def parse_fasta_to_dataframe(fasta_path: str | Path) -> pd.DataFrame:
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    rows = []
    current_header = None
    current_seq = []

    with fasta_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if current_header is not None:
                    header = current_header
                    seq = "".join(current_seq)
                    seq_id = header.split()[0]
                    rows.append(
                        {
                            "seq_id": seq_id,
                            "fasta_header": header,
                            "sequence": seq,
                        }
                    )

                current_header = line[1:].strip()
                current_seq = []
            else:
                current_seq.append(line)

    if current_header is not None:
        header = current_header
        seq = "".join(current_seq)
        seq_id = header.split()[0]
        rows.append(
            {
                "seq_id": seq_id,
                "fasta_header": header,
                "sequence": seq,
            }
        )

    if not rows:
        raise ValueError(f"No sequences found in FASTA: {fasta_path}")

    return pd.DataFrame(rows)


def build_raw_csv_from_fasta_and_metadata(
    *,
    fasta_path: str | Path,
    metadata_csv: str | Path,
    metadata_id_col: str,
    artifact_root: str | Path,
) -> Path:
    artifact_root = Path(artifact_root)
    inter_dir = artifact_root / "intermediates"
    inter_dir.mkdir(parents=True, exist_ok=True)

    fasta_df = parse_fasta_to_dataframe(fasta_path)

    metadata_csv = Path(metadata_csv)
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    meta_df = pd.read_csv(metadata_csv)

    if metadata_id_col not in meta_df.columns:
        raise ValueError(
            f"Metadata CSV must contain the id column '{metadata_id_col}' for FASTA merge"
        )

    if meta_df[metadata_id_col].duplicated().any():
        dup_count = int(meta_df[metadata_id_col].duplicated().sum())
        raise ValueError(
            f"Metadata CSV contains duplicated values in '{metadata_id_col}' ({dup_count} duplicates)"
        )

    fasta_df["seq_id"] = fasta_df["seq_id"].astype(str)
    meta_df[metadata_id_col] = meta_df[metadata_id_col].astype(str)

    merged = fasta_df.merge(
        meta_df,
        left_on="seq_id",
        right_on=metadata_id_col,
        how="left",
        validate="one_to_one",
    )

    missing_meta = merged[metadata_id_col].isna().sum()
    if missing_meta > 0:
        missing_ids = merged.loc[merged[metadata_id_col].isna(), "seq_id"].tolist()[:10]
        raise ValueError(
            f"{missing_meta} FASTA sequences could not be matched to metadata using "
            f"FASTA seq_id -> metadata column '{metadata_id_col}'. "
            f"First unmatched ids: {missing_ids}"
        )

    out_csv = inter_dir / "train_raw_from_fasta.csv"
    save_table(merged, out_csv)
    return out_csv


# =========================================================
# PREP INPUT FEATURES
# =========================================================

def prepare_features_csv(
    *,
    input_path: str | Path,
    input_type: str,
    artifact_root: str | Path,
    sequence_col: str,
    label_col: str,
    metadata_csv: Optional[str | Path],
    metadata_id_col: str,
    pipeline: str,
    tau_list: tuple[int, ...],
    k_list: tuple[int, ...],
    keep_N: bool,
    include_compression: bool,
    include_sketch: bool,
    k_sketch: int,
    n_hash: int,
    sketch_stride: int,
    sketch_window: int,
    min_len: Optional[int],
    n_jobs: int,
    no_progress: bool,
) -> Path:
    artifact_root = Path(artifact_root)
    inter_dir = artifact_root / "intermediates"
    inter_dir.mkdir(parents=True, exist_ok=True)

    prepared_features_csv = inter_dir / "train_features.csv"

    if input_type == "features":
        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Features CSV not found: {src}")

        df_feat = pd.read_csv(src)
        validate_input_for_pipeline(
            df=df_feat,
            pipeline=pipeline,
            input_type="features",
            sequence_col=sequence_col,
            label_col=label_col,
        )
        shutil.copy2(src, prepared_features_csv)
        return prepared_features_csv

    if input_type == "csv":
        raw_csv = Path(input_path)
        if not raw_csv.exists():
            raise FileNotFoundError(f"Input CSV not found: {raw_csv}")

        df_raw = pd.read_csv(raw_csv)
        validate_input_for_pipeline(
            df=df_raw,
            pipeline=pipeline,
            input_type="csv",
            sequence_col=sequence_col,
            label_col=label_col,
        )

    elif input_type == "fasta":
        if metadata_csv is None:
            raise ValueError("--metadata-csv is required when --input-type fasta")

        raw_csv = build_raw_csv_from_fasta_and_metadata(
            fasta_path=input_path,
            metadata_csv=metadata_csv,
            metadata_id_col=metadata_id_col,
            artifact_root=artifact_root,
        )

        df_raw = pd.read_csv(raw_csv)
        validate_input_for_pipeline(
            df=df_raw,
            pipeline=pipeline,
            input_type="fasta",
            sequence_col=sequence_col,
            label_col=label_col,
        )

    else:
        raise ValueError("input_type must be one of: csv, features, fasta")

    df_feat = extract_features_from_file(
        input_path=raw_csv,
        out_path=None,
        input_format="csv",
        sequence_col=sequence_col,
        label_col=label_col,
        label_value=None,
        tau_list=tau_list,
        k_list=k_list,
        keep_N=keep_N,
        include_entropies=True,
        include_mi=True,
        include_rmi=True,
        include_gc=True,
        include_kmer=True,
        include_compression=include_compression,
        include_seq_len=True,
        include_sketch=include_sketch,
        k_sketch=k_sketch,
        n_hash=n_hash,
        sketch_stride=sketch_stride,
        sketch_window=sketch_window,
        min_len=min_len,
        n_jobs=n_jobs,
        show_progress=not no_progress,
    )

    save_table(df_feat, prepared_features_csv)
    return prepared_features_csv


def maybe_balance_features_csv(
    *,
    features_csv: str | Path,
    balance: bool,
    balance_strategy: str,
    balance_target_count: Optional[int],
    label_col: str,
    seed: int,
    artifact_root: str | Path,
) -> Path:
    features_csv = Path(features_csv)

    if not balance:
        return features_csv

    df = pd.read_csv(features_csv)
    df_bal = undersample_dataset(
        df,
        label_col=label_col,
        strategy=balance_strategy,
        target_count=balance_target_count,
        seed=seed,
        shuffle=True,
    )

    out_path = Path(artifact_root) / "intermediates" / "train_features_balanced.csv"
    save_table(df_bal, out_path)
    return out_path


# =========================================================
# SUBPROCESS LAUNCHERS
# =========================================================

def run_pipeline_a_training(
    *,
    features_csv: str | Path,
    artifact_root: str | Path,
    label_col: str,
    seed: int,
    test_size: float,
    val_size: float,
    a_n_neighbors: int,
    a_p: int,
    a_weights: str,
    a_n_jobs: int,
    target_recall_low: float,
    a_n_boot: int,
    a_boot_seed: int,
    a_no_bootstrap: bool,
) -> None:
    script = ensure_script_exists(PIPELINE_A_SCRIPT)

    cmd = [
        sys.executable,
        str(script),
        "--features-csv", str(features_csv),
        "--artifact-dir", str(Path(artifact_root) / "pipeline_a"),
        "--label-col", str(label_col),
        "--seed", str(seed),
        "--test-size", str(test_size),
        "--val-size", str(val_size),
        "--target-recall", str(target_recall_low),
        "--n-neighbors", str(a_n_neighbors),
        "--p", str(a_p),
        "--weights", str(a_weights),
        "--n-jobs", str(a_n_jobs),
        "--n-boot", str(a_n_boot),
        "--boot-seed", str(a_boot_seed),
    ]

    if a_no_bootstrap:
        cmd.append("--no-bootstrap")

    print("\n=== RUNNING PIPELINE A TRAINING ===")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def run_pipeline_ab_training(
    *,
    features_csv: str | Path,
    artifact_root: str | Path,
    label_col: str,
    seed: int,
    device: str,
    test_size: float,
    val_size: float,
    a_n_neighbors: int,
    a_p: int,
    a_weights: str,
    a_n_jobs: int,
    target_recall_low: float,
    a_n_boot: int,
    a_boot_seed: int,
    a_no_bootstrap: bool,
    epochs_b: int,
    patience_b: int,
    batch_size: int,
    w_gene: float,
    w_bp: float,
    hidden_grid: str,
    dropout_grid: str,
    lr_grid: str,
    topk_list: str,
    b_n_boot: int,
    b_boot_seed: int,
) -> None:
    script = ensure_script_exists(PIPELINE_AB_SCRIPT)

    cmd = [
        sys.executable,
        str(script),
        "--features-csv", str(features_csv),
        "--artifact-root", str(artifact_root),
        "--label-col", str(label_col),
        "--seed", str(seed),
        "--device", str(device),
        "--test-size", str(test_size),
        "--val-size", str(val_size),
        "--a-n-neighbors", str(a_n_neighbors),
        "--a-p", str(a_p),
        "--a-weights", str(a_weights),
        "--a-n-jobs", str(a_n_jobs),
        "--target-recall-low", str(target_recall_low),
        "--a-n-boot", str(a_n_boot),
        "--a-boot-seed", str(a_boot_seed),
        "--epochs-b", str(epochs_b),
        "--patience-b", str(patience_b),
        "--batch-size", str(batch_size),
        "--w-gene", str(w_gene),
        "--w-bp", str(w_bp),
        "--hidden-grid", str(hidden_grid),
        "--dropout-grid", str(dropout_grid),
        "--lr-grid", str(lr_grid),
        "--topk-list", str(topk_list),
        "--b-n-boot", str(b_n_boot),
        "--b-boot-seed", str(b_boot_seed),
    ]

    if a_no_bootstrap:
        cmd.append("--a-no-bootstrap")

    print("\n=== RUNNING PIPELINE A+B TRAINING ===")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


# =========================================================
# CLI
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Main training orchestrator. "
            "It can prepare training data from raw CSV, FASTA+metadata, or precomputed features; "
            "optionally balance the dataset; then run Pipeline A training or full A+B training."
        )
    )

    # input / output
    parser.add_argument("--input", required=True, help="Input file: raw CSV, features CSV, or FASTA")
    parser.add_argument(
        "--input-type",
        choices=["csv", "features", "fasta"],
        required=True,
        help=(
            "'csv' = raw dataset; "
            "'features' = already extracted features CSV; "
            "'fasta' = FASTA file + metadata CSV"
        ),
    )
    parser.add_argument("--artifact-root", required=True, help="Output root directory")

    # mode
    parser.add_argument(
        "--pipeline",
        choices=["a", "ab"],
        required=True,
        help="Train only Pipeline A or full A+B",
    )

    # common dataset columns
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--label-col", default="label")

    # FASTA + metadata support
    parser.add_argument(
        "--metadata-csv",
        default=None,
        help="Required when --input-type fasta. Metadata CSV matching FASTA sequences.",
    )
    parser.add_argument(
        "--metadata-id-col",
        default="seq_id",
        help="Column in metadata CSV used to match FASTA sequence ids. Default: seq_id",
    )

    # feature extraction
    parser.add_argument("--tau-list", default="1,2,3,4,5")
    parser.add_argument("--k-list", default="3,4,5")
    parser.add_argument("--keep-N", action="store_true")
    parser.add_argument("--include-compression", action="store_true")
    parser.add_argument("--include-sketch", action="store_true")
    parser.add_argument("--k-sketch", type=int, default=31)
    parser.add_argument("--n-hash", type=int, default=128)
    parser.add_argument("--sketch-stride", type=int, default=3)
    parser.add_argument("--sketch-window", type=int, default=10)
    parser.add_argument("--min-len", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")

    # balancing
    parser.add_argument("--balance", action="store_true", help="Apply undersampling before training")
    parser.add_argument(
        "--balance-strategy",
        choices=["minority", "fixed"],
        default="minority",
        help="Undersampling strategy",
    )
    parser.add_argument(
        "--balance-target-count",
        type=int,
        default=None,
        help="Used only when --balance-strategy fixed",
    )

    # common train params
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    # Pipeline A
    parser.add_argument("--a-n-neighbors", type=int, default=5)
    parser.add_argument("--a-p", type=int, default=1)
    parser.add_argument("--a-weights", type=str, default="distance", choices=["uniform", "distance"])
    parser.add_argument("--a-n-jobs", type=int, default=-1)
    parser.add_argument("--target-recall-low", type=float, default=0.90)
    parser.add_argument("--a-n-boot", type=int, default=500)
    parser.add_argument("--a-boot-seed", type=int, default=123)
    parser.add_argument("--a-no-bootstrap", action="store_true")

    # Pipeline B / AB
    parser.add_argument("--epochs-b", type=int, default=80)
    parser.add_argument("--patience-b", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--w-gene", type=float, default=1.0)
    parser.add_argument("--w-bp", type=float, default=0.5)
    parser.add_argument("--hidden-grid", default="128,64,64;256,128,128;384,192,128")
    parser.add_argument("--dropout-grid", default="0.4,0.3;0.2,0.1")
    parser.add_argument("--lr-grid", default="1e-3")
    parser.add_argument("--topk-list", default="1,3,5")
    parser.add_argument("--b-n-boot", type=int, default=500)
    parser.add_argument("--b-boot-seed", type=int, default=123)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    artifact_root = Path(args.artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)

    tau_list = parse_int_list(args.tau_list)
    k_list = parse_int_list(args.k_list)

    print("=== PREPARING TRAINING INPUT ===")
    print(f"Input         : {args.input}")
    print(f"Input type    : {args.input_type}")
    print(f"Pipeline      : {args.pipeline}")
    print(f"Artifact root : {artifact_root}")

    if args.input_type == "fasta":
        print(f"Metadata CSV  : {args.metadata_csv}")
        print(f"Metadata ID   : {args.metadata_id_col}")

    prepared_features_csv = prepare_features_csv(
        input_path=args.input,
        input_type=args.input_type,
        artifact_root=artifact_root,
        sequence_col=args.sequence_col,
        label_col=args.label_col,
        metadata_csv=args.metadata_csv,
        metadata_id_col=args.metadata_id_col,
        pipeline=args.pipeline,
        tau_list=tau_list,
        k_list=k_list,
        keep_N=args.keep_N,
        include_compression=args.include_compression,
        include_sketch=args.include_sketch,
        k_sketch=args.k_sketch,
        n_hash=args.n_hash,
        sketch_stride=args.sketch_stride,
        sketch_window=args.sketch_window,
        min_len=args.min_len,
        n_jobs=args.n_jobs,
        no_progress=args.no_progress,
    )

    print(f"Prepared features CSV: {prepared_features_csv}")

    final_features_csv = maybe_balance_features_csv(
        features_csv=prepared_features_csv,
        balance=args.balance,
        balance_strategy=args.balance_strategy,
        balance_target_count=args.balance_target_count,
        label_col=args.label_col,
        seed=args.seed,
        artifact_root=artifact_root,
    )

    print(f"Training features CSV: {final_features_csv}")

    preprocessing_summary = {
        "input": str(Path(args.input).resolve()),
        "input_type": args.input_type,
        "metadata_csv": str(Path(args.metadata_csv).resolve()) if args.metadata_csv is not None else None,
        "metadata_id_col": args.metadata_id_col if args.input_type == "fasta" else None,
        "pipeline": args.pipeline,
        "prepared_features_csv": str(Path(prepared_features_csv).resolve()),
        "final_features_csv": str(Path(final_features_csv).resolve()),
        "balance": bool(args.balance),
        "balance_strategy": args.balance_strategy if args.balance else None,
        "balance_target_count": args.balance_target_count if args.balance else None,
        "seed": int(args.seed),
        "tau_list": list(tau_list),
        "k_list": list(k_list),
        "keep_N": bool(args.keep_N),
        "include_entropies": True,
        "include_mi": True,
        "include_rmi": True,
        "include_gc": True,
        "include_kmer": True,
        "include_compression": bool(args.include_compression),
        "include_seq_len": True,
        "include_sketch": bool(args.include_sketch),
        "k_sketch": int(args.k_sketch),
        "n_hash": int(args.n_hash),
        "sketch_stride": int(args.sketch_stride),
        "sketch_window": int(args.sketch_window),
        "min_len": args.min_len,
        "feature_config": {
            "tau_list": list(tau_list),
            "k_list": list(k_list),
            "keep_N": bool(args.keep_N),
            "include_entropies": True,
            "include_mi": True,
            "include_rmi": True,
            "include_gc": True,
            "include_kmer": True,
            "include_compression": bool(args.include_compression),
            "include_seq_len": True,
            "include_sketch": bool(args.include_sketch),
            "k_sketch": int(args.k_sketch),
            "n_hash": int(args.n_hash),
            "sketch_stride": int(args.sketch_stride),
            "sketch_window": int(args.sketch_window),
            "min_len": args.min_len,
        },
    }
    save_json(preprocessing_summary, artifact_root / "preprocessing_summary.json")

    if args.pipeline == "a":
        run_pipeline_a_training(
            features_csv=final_features_csv,
            artifact_root=artifact_root,
            label_col=args.label_col,
            seed=args.seed,
            test_size=args.test_size,
            val_size=args.val_size,
            a_n_neighbors=args.a_n_neighbors,
            a_p=args.a_p,
            a_weights=args.a_weights,
            a_n_jobs=args.a_n_jobs,
            target_recall_low=args.target_recall_low,
            a_n_boot=args.a_n_boot,
            a_boot_seed=args.a_boot_seed,
            a_no_bootstrap=args.a_no_bootstrap,
        )
    elif args.pipeline == "ab":
        run_pipeline_ab_training(
            features_csv=final_features_csv,
            artifact_root=artifact_root,
            label_col=args.label_col,
            seed=args.seed,
            device=args.device,
            test_size=args.test_size,
            val_size=args.val_size,
            a_n_neighbors=args.a_n_neighbors,
            a_p=args.a_p,
            a_weights=args.a_weights,
            a_n_jobs=args.a_n_jobs,
            target_recall_low=args.target_recall_low,
            a_n_boot=args.a_n_boot,
            a_boot_seed=args.a_boot_seed,
            a_no_bootstrap=args.a_no_bootstrap,
            epochs_b=args.epochs_b,
            patience_b=args.patience_b,
            batch_size=args.batch_size,
            w_gene=args.w_gene,
            w_bp=args.w_bp,
            hidden_grid=args.hidden_grid,
            dropout_grid=args.dropout_grid,
            lr_grid=args.lr_grid,
            topk_list=args.topk_list,
            b_n_boot=args.b_n_boot,
            b_boot_seed=args.b_boot_seed,
        )
    else:
        raise ValueError(f"Unsupported pipeline mode: {args.pipeline}")

    print("\nDone.")
    print(f"Artifacts written to: {artifact_root}")


if __name__ == "__main__":
    main()
