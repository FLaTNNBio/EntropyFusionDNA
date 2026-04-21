from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from feature_config import (
    add_feature_config_arguments,
    load_feature_config,
    resolve_feature_config_from_args,
)
from features_selection import extract_features_from_file


# =========================================================
# IO HELPERS
# =========================================================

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


def save_json(obj: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(obj, f, indent=2)
    return out_path

def infer_output_path(input_fasta: str | Path, pipeline_mode: str) -> Path:
    input_fasta = Path(input_fasta)
    stem = input_fasta.stem
    return input_fasta.with_name(f"{stem}_predictions_{pipeline_mode}.csv")


# =========================================================
# THRESHOLD HELPERS
# =========================================================

def resolve_a_threshold(artifact, threshold_name: str, threshold_value: Optional[float]) -> tuple[str, float]:
    if threshold_value is not None:
        return "custom", float(threshold_value)

    threshold_name = str(threshold_name).lower()
    if threshold_name == "default":
        return "default", float(artifact.threshold_default)
    if threshold_name == "high":
        return "high", float(artifact.threshold_high)
    if threshold_name == "low":
        return "low", float(artifact.threshold_low)

    raise ValueError("threshold_name must be one of: default, high, low")


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def build_feature_dataframe_from_fasta(
    fasta_path: str | Path,
    *,
    tau_list: tuple[int, ...] = (1, 2, 3, 4, 5),
    k_list: tuple[int, ...] = (3, 4, 5),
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
    n_hash: int = 128,
    sketch_stride: int = 3,
    sketch_window: int = 10,
    min_len: Optional[int] = None,
    n_jobs: int = 1,
    show_progress: bool = True,
) -> pd.DataFrame:
    df_feat = extract_features_from_file(
        input_path=fasta_path,
        out_path=None,
        input_format="fasta",
        sequence_col="sequence",
        label_col="label",
        label_value=None,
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
    return df_feat


# =========================================================
# MAIN PREDICTION LOGIC
# =========================================================

def run_pipeline_a_only(
    df_feat: pd.DataFrame,
    *,
    pipeline_a_artifact_dir: str | Path,
) -> tuple[pd.DataFrame, dict]:
    from pipeline_fusion_classification import load_pipeline_a_artifact, predict_pipeline_a

    artifact_a = load_pipeline_a_artifact(pipeline_a_artifact_dir)
    df_pred = predict_pipeline_a(df_feat, artifact_a)

    meta = {
        "pipeline_mode": "a",
        "pipeline_a_artifact_dir": str(Path(pipeline_a_artifact_dir).resolve()),
        "n_input_sequences": int(len(df_feat)),
        "threshold_default": float(artifact_a.threshold_default),
        "threshold_high": float(artifact_a.threshold_high),
        "threshold_low": float(artifact_a.threshold_low),
    }
    return df_pred, meta


def run_pipeline_b_only(
    df_feat: pd.DataFrame,
    *,
    pipeline_b_artifact_dir: str | Path,
    topk: int,
    device: str,
) -> tuple[pd.DataFrame, dict]:
    from train_pipeline_classification_detection import load_pipeline_b_artifact, predict_pipeline_b

    artifact_b = load_pipeline_b_artifact(pipeline_b_artifact_dir, device=device)
    df_pred = predict_pipeline_b(
        df_feat,
        artifact_b,
        topk=topk,
        device=device,
    )

    meta = {
        "pipeline_mode": "b",
        "pipeline_b_artifact_dir": str(Path(pipeline_b_artifact_dir).resolve()),
        "n_input_sequences": int(len(df_feat)),
        "topk": int(topk),
        "n_genes": int(artifact_b.n_genes),
    }
    return df_pred, meta


def run_pipeline_ab(
    df_feat: pd.DataFrame,
    *,
    pipeline_a_artifact_dir: str | Path,
    pipeline_b_artifact_dir: str | Path,
    topk: int,
    device: str,
    threshold_name: str,
    threshold_value: Optional[float],
) -> tuple[pd.DataFrame, dict]:
    from pipeline_fusion_classification import load_pipeline_a_artifact, predict_pipeline_a
    from train_pipeline_classification_detection import load_pipeline_b_artifact, predict_pipeline_b

    artifact_a = load_pipeline_a_artifact(pipeline_a_artifact_dir)
    artifact_b = load_pipeline_b_artifact(pipeline_b_artifact_dir, device=device)

    df_a = predict_pipeline_a(df_feat, artifact_a)

    resolved_threshold_name, resolved_threshold = resolve_a_threshold(
        artifact_a,
        threshold_name=threshold_name,
        threshold_value=threshold_value,
    )

    df_ab = predict_pipeline_b(
        df_a,
        artifact_b,
        topk=topk,
        device=device,
        pipeline_a_scores=df_a["pipeline_a_proba"].values,
        threshold=resolved_threshold,
    )

    n_called = int(df_ab["pipeline_ab_called"].fillna(0).astype(int).sum()) if "pipeline_ab_called" in df_ab.columns else 0

    meta = {
        "pipeline_mode": "ab",
        "pipeline_a_artifact_dir": str(Path(pipeline_a_artifact_dir).resolve()),
        "pipeline_b_artifact_dir": str(Path(pipeline_b_artifact_dir).resolve()),
        "n_input_sequences": int(len(df_feat)),
        "n_called_by_ab_gate": n_called,
        "topk": int(topk),
        "threshold_name": resolved_threshold_name,
        "threshold_value": float(resolved_threshold),
        "pipeline_a_threshold_default": float(artifact_a.threshold_default),
        "pipeline_a_threshold_high": float(artifact_a.threshold_high),
        "pipeline_a_threshold_low": float(artifact_a.threshold_low),
        "pipeline_b_n_genes": int(artifact_b.n_genes),
    }
    return df_ab, meta


# =========================================================
# CLI
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run prediction from a FASTA file using Pipeline A, Pipeline B, or combined A+B."
        )
    )

    # input / output
    parser.add_argument("--input-fasta", required=True, help="Input FASTA file")
    parser.add_argument(
        "--output",
        default=None,
        help="Output predictions file (.csv, .tsv, .json). Default: inferred from FASTA name",
    )
    parser.add_argument(
        "--features-out",
        default=None,
        help="Optional path to save the extracted feature table",
    )
    parser.add_argument(
        "--metadata-out",
        default=None,
        help="Optional path to save prediction metadata JSON",
    )

    # pipeline selection
    parser.add_argument(
        "--pipeline",
        choices=["a", "b", "ab"],
        required=True,
        help="Which pipeline to run",
    )

    # artifacts
    parser.add_argument(
        "--pipeline-a-artifact-dir",
        default=None,
        help="Artifact directory for Pipeline A",
    )
    parser.add_argument(
        "--pipeline-b-artifact-dir",
        default=None,
        help="Artifact directory for Pipeline B",
    )

    # A+B behavior
    parser.add_argument(
        "--a-threshold",
        choices=["default", "high", "low"],
        default="low",
        help="Which Pipeline A threshold to use when pipeline=ab. Default: low",
    )
    parser.add_argument(
        "--a-threshold-value",
        type=float,
        default=None,
        help="Custom numeric threshold for A+B gating. Overrides --a-threshold if provided",
    )

    # B behavior
    parser.add_argument("--topk", type=int, default=5, help="Top-k partners to report for Pipeline B")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])

    # feature extraction settings
    add_feature_config_arguments(parser)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()

    input_fasta = Path(args.input_fasta)
    if not input_fasta.exists():
        raise FileNotFoundError(f"Input FASTA not found: {input_fasta}")

    pipeline_mode = args.pipeline

    if pipeline_mode in {"a", "ab"} and not args.pipeline_a_artifact_dir:
        raise ValueError("--pipeline-a-artifact-dir is required when pipeline is 'a' or 'ab'")

    if pipeline_mode in {"b", "ab"} and not args.pipeline_b_artifact_dir:
        raise ValueError("--pipeline-b-artifact-dir is required when pipeline is 'b' or 'ab'")

    output_path = Path(args.output) if args.output is not None else infer_output_path(input_fasta, pipeline_mode)

    training_feature_config, feature_config_source = load_feature_config(
        feature_config_root=args.feature_config_root,
        pipeline_a_artifact_dir=args.pipeline_a_artifact_dir,
        pipeline_b_artifact_dir=args.pipeline_b_artifact_dir,
    )
    feature_config = resolve_feature_config_from_args(
        args,
        training_config=training_feature_config,
    )

    print("=== FEATURE EXTRACTION ===")
    print(f"Input FASTA: {input_fasta}")
    print(f"Pipeline   : {pipeline_mode}")
    if feature_config_source is not None:
        print(f"Config src : {feature_config_source}")

    df_feat = build_feature_dataframe_from_fasta(
        input_fasta,
        tau_list=tuple(feature_config["tau_list"]),
        k_list=tuple(feature_config["k_list"]),
        keep_N=feature_config["keep_N"],
        include_entropies=feature_config["include_entropies"],
        include_mi=feature_config["include_mi"],
        include_rmi=feature_config["include_rmi"],
        include_gc=feature_config["include_gc"],
        include_kmer=feature_config["include_kmer"],
        include_compression=feature_config["include_compression"],
        include_seq_len=feature_config["include_seq_len"],
        include_sketch=feature_config["include_sketch"],
        k_sketch=feature_config["k_sketch"],
        n_hash=feature_config["n_hash"],
        sketch_stride=feature_config["sketch_stride"],
        sketch_window=feature_config["sketch_window"],
        min_len=feature_config["min_len"],
        n_jobs=args.n_jobs,
        show_progress=not args.no_progress,
    )

    print(f"Extracted feature rows: {len(df_feat)}")

    if args.features_out is not None:
        features_out_path = save_table(df_feat, args.features_out)
        print(f"Saved features to: {features_out_path}")

    print("\n=== PREDICTION ===")
    if pipeline_mode == "a":
        df_pred, meta = run_pipeline_a_only(
            df_feat,
            pipeline_a_artifact_dir=args.pipeline_a_artifact_dir,
        )
    elif pipeline_mode == "b":
        df_pred, meta = run_pipeline_b_only(
            df_feat,
            pipeline_b_artifact_dir=args.pipeline_b_artifact_dir,
            topk=args.topk,
            device=args.device,
        )
    elif pipeline_mode == "ab":
        df_pred, meta = run_pipeline_ab(
            df_feat,
            pipeline_a_artifact_dir=args.pipeline_a_artifact_dir,
            pipeline_b_artifact_dir=args.pipeline_b_artifact_dir,
            topk=args.topk,
            device=args.device,
            threshold_name=args.a_threshold,
            threshold_value=args.a_threshold_value,
        )
    else:
        raise ValueError(f"Unsupported pipeline mode: {pipeline_mode}")

    meta["feature_config"] = feature_config
    meta["feature_config_source"] = str(feature_config_source.resolve()) if feature_config_source is not None else None

    save_table(df_pred, output_path)
    print(f"Saved predictions to: {output_path}")

    if args.metadata_out is not None:
        metadata_path = save_json(meta, args.metadata_out)
        print(f"Saved metadata to: {metadata_path}")

    print("\n=== SUMMARY ===")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
