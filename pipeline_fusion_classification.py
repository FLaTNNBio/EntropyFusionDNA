from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# =========================================================
# HELPERS
# =========================================================

def best_threshold_f1(y_true, p_prob, grid=None):
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)

    best_t, best_f1v = 0.5, -1.0
    for t in grid:
        y_pred = (p_prob >= t).astype(int)
        f1v = f1_score(y_true, y_pred, zero_division=0)
        if f1v > best_f1v:
            best_f1v = float(f1v)
            best_t = float(t)

    return best_t, best_f1v


def threshold_for_recall(y_true, p_prob, target_recall=0.90, grid=None):
    """
    Highest threshold whose recall is >= target_recall.
    If none exists, fallback to 0.5.
    """
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)

    ok = []
    for t in grid:
        y_pred = (p_prob >= t).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        if rec >= target_recall:
            ok.append((t, rec))

    if not ok:
        rec05 = recall_score(y_true, (p_prob >= 0.5).astype(int), zero_division=0)
        return 0.5, float(rec05)

    ok.sort(key=lambda x: x[0])
    t_best, rec_best = ok[-1]
    return float(t_best), float(rec_best)


def bin_metrics(y_true, p_prob, thr=0.5):
    y_pred = (p_prob >= thr).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, p_prob)),
        "AUPRC": float(average_precision_score(y_true, p_prob)),
        "ACC": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "PREC": float(precision_score(y_true, y_pred, zero_division=0)),
        "REC": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def bootstrap_binary_metrics(y_true, y_score, thresh, n_boot=500, seed=123):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = len(y_true)

    auc_vals, ap_vals = [], []
    acc_vals, f1_vals = [], []
    prec_vals, rec_vals = [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        s_b = y_score[idx]

        if len(np.unique(y_b)) < 2:
            continue

        yhat_b = (s_b >= thresh).astype(int)

        auc_vals.append(roc_auc_score(y_b, s_b))
        ap_vals.append(average_precision_score(y_b, s_b))
        acc_vals.append(accuracy_score(y_b, yhat_b))
        f1_vals.append(f1_score(y_b, yhat_b, zero_division=0))
        prec_vals.append(precision_score(y_b, yhat_b, zero_division=0))
        rec_vals.append(recall_score(y_b, yhat_b, zero_division=0))

    def ci(arr):
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            return (float("nan"), float("nan"))
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "AUROC_CI": ci(auc_vals),
        "AUPRC_CI": ci(ap_vals),
        "ACC_CI": ci(acc_vals),
        "F1_CI": ci(f1_vals),
        "PREC_CI": ci(prec_vals),
        "REC_CI": ci(rec_vals),
    }


def fmt_ci(x, ci):
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def class_counts(y):
    vals, cnts = np.unique(y, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


# =========================================================
# FEATURE SELECTION
# =========================================================

def select_pipeline_a_features(df: pd.DataFrame, label_col: str = "label") -> list[str]:
    """
    Select numeric features for Pipeline A, excluding metadata/leaky columns and
    removing raw unique_* ratios while keeping only *_r1000 versions.
    """
    leaky = {
        label_col,
        "sequence",
        "sequence_raw",
        "seq_id",
        "description",
        "fasta_header",
        "gene1",
        "gene2",
        "gene1_id",
        "gene2_id",
        "junction_point",
        "seq_len",
        "bp_frac",
        "bp_bin",
        "rel_bp",
        "orig_idx",
    }

    feat_cols = [
        c for c in df.columns
        if is_numeric_dtype(df[c]) and c not in leaky
    ]

    feat_cols = [
        c for c in feat_cols
        if not (c.startswith("unique_") and not c.endswith("_r1000"))
    ]

    if not feat_cols:
        raise ValueError("No usable feature columns found for Pipeline A.")

    return feat_cols


# =========================================================
# ARTIFACT
# =========================================================

@dataclass
class PipelineAArtifact:
    model: Any
    scaler: StandardScaler
    feature_cols: list[str]
    label_col: str
    threshold_default: float
    threshold_high: float
    threshold_low: float
    knn_params: dict
    seed: int
    target_recall: float
    metadata: dict


# =========================================================
# SAVE / LOAD
# =========================================================

def save_pipeline_a_artifact(
    artifact_dir: str | Path,
    artifact: PipelineAArtifact,
    metrics_df: Optional[pd.DataFrame] = None,
    metrics_pretty_df: Optional[pd.DataFrame] = None,
    test_predictions_df: Optional[pd.DataFrame] = None,
    classification_report_text: Optional[str] = None,
) -> Path:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact.model, artifact_dir / "model.joblib")
    joblib.dump(artifact.scaler, artifact_dir / "scaler.joblib")

    metadata = {
        "feature_cols": artifact.feature_cols,
        "label_col": artifact.label_col,
        "threshold_default": float(artifact.threshold_default),
        "threshold_high": float(artifact.threshold_high),
        "threshold_low": float(artifact.threshold_low),
        "knn_params": artifact.knn_params,
        "seed": int(artifact.seed),
        "target_recall": float(artifact.target_recall),
        "metadata": artifact.metadata,
    }

    with open(artifact_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    if metrics_df is not None:
        metrics_df.to_csv(artifact_dir / "metrics_summary.csv", index=False)

    if metrics_pretty_df is not None:
        metrics_pretty_df.to_csv(artifact_dir / "metrics_pretty.csv", index=False)

    if test_predictions_df is not None:
        test_predictions_df.to_csv(artifact_dir / "test_predictions.csv", index=False)

    if classification_report_text is not None:
        (artifact_dir / "classification_report_thr_high.txt").write_text(classification_report_text)

    return artifact_dir


def load_pipeline_a_artifact(artifact_dir: str | Path) -> PipelineAArtifact:
    artifact_dir = Path(artifact_dir)

    model = joblib.load(artifact_dir / "model.joblib")
    scaler = joblib.load(artifact_dir / "scaler.joblib")

    with open(artifact_dir / "metadata.json") as f:
        meta = json.load(f)

    return PipelineAArtifact(
        model=model,
        scaler=scaler,
        feature_cols=list(meta["feature_cols"]),
        label_col=meta["label_col"],
        threshold_default=float(meta.get("threshold_default", 0.5)),
        threshold_high=float(meta["threshold_high"]),
        threshold_low=float(meta["threshold_low"]),
        knn_params=dict(meta["knn_params"]),
        seed=int(meta["seed"]),
        target_recall=float(meta.get("target_recall", 0.90)),
        metadata=dict(meta.get("metadata", {})),
    )


# =========================================================
# TRAIN
# =========================================================

def train_pipeline_a(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    seed: int = 42,
    knn_params: Optional[dict] = None,
    test_size: float = 0.20,
    val_size: float = 0.15,
    target_recall: float = 0.90,
    n_boot: int = 500,
    boot_seed: int = 123,
    compute_bootstrap_ci: bool = True,
) -> dict:
    """
    Train Pipeline A without any dataset balancing.
    The input DataFrame must already contain the final training rows.
    """
    if label_col not in df.columns:
        raise ValueError(f"Missing required label column '{label_col}'")

    df_model = df.copy()

    if knn_params is None:
        knn_params = {
            "n_neighbors": 5,
            "p": 1,
            "weights": "distance",
            "n_jobs": -1,
        }

    feat_cols = select_pipeline_a_features(df_model, label_col=label_col)

    X = df_model[feat_cols].values.astype(np.float32)
    y = df_model[label_col].values.astype(int)

    if len(np.unique(y)) < 2:
        raise ValueError("Pipeline A training requires both classes in the label column.")

    X_trval, X_te, y_trval, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_trval,
        y_trval,
        test_size=val_size,
        stratify=y_trval,
        random_state=seed,
    )

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    model = KNeighborsClassifier(**knn_params)
    model.fit(X_tr_s, y_tr)

    p_tr = model.predict_proba(X_tr_s)[:, 1]
    p_va = model.predict_proba(X_va_s)[:, 1]
    p_te = model.predict_proba(X_te_s)[:, 1]

    thr_high, best_f1_val = best_threshold_f1(y_va, p_va)
    thr_low, recall_val = threshold_for_recall(y_va, p_va, target_recall=target_recall)

    m_test_high = bin_metrics(y_te, p_te, thr=thr_high)
    m_test_low = bin_metrics(y_te, p_te, thr=thr_low)

    if compute_bootstrap_ci:
        ci_high = bootstrap_binary_metrics(
            y_te, p_te, thresh=thr_high, n_boot=n_boot, seed=boot_seed
        )
        ci_low = bootstrap_binary_metrics(
            y_te, p_te, thresh=thr_low, n_boot=n_boot, seed=boot_seed
        )
    else:
        nan_ci = (float("nan"), float("nan"))
        ci_high = {
            "AUROC_CI": nan_ci,
            "AUPRC_CI": nan_ci,
            "ACC_CI": nan_ci,
            "F1_CI": nan_ci,
            "PREC_CI": nan_ci,
            "REC_CI": nan_ci,
        }
        ci_low = {
            "AUROC_CI": nan_ci,
            "AUPRC_CI": nan_ci,
            "ACC_CI": nan_ci,
            "F1_CI": nan_ci,
            "PREC_CI": nan_ci,
            "REC_CI": nan_ci,
        }

    metrics_df = pd.DataFrame([
        {
            "threshold": "thr_high",
            "thr_value": thr_high,
            "AUROC": m_test_high["AUROC"],
            "AUROC_CI": ci_high["AUROC_CI"],
            "AUPRC": m_test_high["AUPRC"],
            "AUPRC_CI": ci_high["AUPRC_CI"],
            "ACC": m_test_high["ACC"],
            "ACC_CI": ci_high["ACC_CI"],
            "F1": m_test_high["F1"],
            "F1_CI": ci_high["F1_CI"],
            "PREC": m_test_high["PREC"],
            "PREC_CI": ci_high["PREC_CI"],
            "REC": m_test_high["REC"],
            "REC_CI": ci_high["REC_CI"],
        },
        {
            "threshold": "thr_low",
            "thr_value": thr_low,
            "AUROC": m_test_low["AUROC"],
            "AUROC_CI": ci_low["AUROC_CI"],
            "AUPRC": m_test_low["AUPRC"],
            "AUPRC_CI": ci_low["AUPRC_CI"],
            "ACC": m_test_low["ACC"],
            "ACC_CI": ci_low["ACC_CI"],
            "F1": m_test_low["F1"],
            "F1_CI": ci_low["F1_CI"],
            "PREC": m_test_low["PREC"],
            "PREC_CI": ci_low["PREC_CI"],
            "REC": m_test_low["REC"],
            "REC_CI": ci_low["REC_CI"],
        },
    ])

    metrics_pretty_df = pd.DataFrame({
        "Metric": ["AUROC", "AUPRC", "Accuracy", "F1-score", "Precision", "Recall"],
        "thr_high": [
            fmt_ci(m_test_high["AUROC"], ci_high["AUROC_CI"]),
            fmt_ci(m_test_high["AUPRC"], ci_high["AUPRC_CI"]),
            fmt_ci(m_test_high["ACC"], ci_high["ACC_CI"]),
            fmt_ci(m_test_high["F1"], ci_high["F1_CI"]),
            fmt_ci(m_test_high["PREC"], ci_high["PREC_CI"]),
            fmt_ci(m_test_high["REC"], ci_high["REC_CI"]),
        ],
        "thr_low": [
            fmt_ci(m_test_low["AUROC"], ci_low["AUROC_CI"]),
            fmt_ci(m_test_low["AUPRC"], ci_low["AUPRC_CI"]),
            fmt_ci(m_test_low["ACC"], ci_low["ACC_CI"]),
            fmt_ci(m_test_low["F1"], ci_low["F1_CI"]),
            fmt_ci(m_test_low["PREC"], ci_low["PREC_CI"]),
            fmt_ci(m_test_low["REC"], ci_low["REC_CI"]),
        ],
    })

    report_text = classification_report(
        y_te,
        (p_te >= thr_high).astype(int),
        digits=3,
        zero_division=0,
    )

    test_predictions_df = pd.DataFrame({
        "y_true": y_te,
        "pipeline_a_proba": p_te,
        "pipeline_a_pred_default": (p_te >= 0.5).astype(int),
        "pipeline_a_pred_high": (p_te >= thr_high).astype(int),
        "pipeline_a_pred_low": (p_te >= thr_low).astype(int),
    })

    artifact = PipelineAArtifact(
        model=model,
        scaler=scaler,
        feature_cols=feat_cols,
        label_col=label_col,
        threshold_default=0.5,
        threshold_high=thr_high,
        threshold_low=thr_low,
        knn_params=knn_params,
        seed=seed,
        target_recall=target_recall,
        metadata={
            "test_size": float(test_size),
            "val_size": float(val_size),
            "n_boot": int(n_boot),
            "boot_seed": int(boot_seed),
            "class_counts_full": class_counts(y),
            "class_counts_train": class_counts(y_tr),
            "class_counts_val": class_counts(y_va),
            "class_counts_test": class_counts(y_te),
            "best_f1_val": float(best_f1_val),
            "recall_val_at_thr_low": float(recall_val),
            "n_features": int(len(feat_cols)),
        },
    )

    return {
        "artifact": artifact,
        "metrics_df": metrics_df,
        "metrics_pretty_df": metrics_pretty_df,
        "classification_report_thr_high": report_text,
        "test_predictions_df": test_predictions_df,
        "feature_cols": feat_cols,
    }


# =========================================================
# PREDICT
# =========================================================

def predict_pipeline_a(
    df: pd.DataFrame,
    artifact: PipelineAArtifact,
) -> pd.DataFrame:
    missing = [c for c in artifact.feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "Input dataframe is missing required Pipeline A features: "
            + ", ".join(missing)
        )

    X = df[artifact.feature_cols].values.astype(np.float32)
    Xs = artifact.scaler.transform(X)
    proba = artifact.model.predict_proba(Xs)[:, 1]

    out = df.copy()
    out["pipeline_a_proba"] = proba
    out["pipeline_a_pred_default"] = (proba >= artifact.threshold_default).astype(int)
    out["pipeline_a_pred_high"] = (proba >= artifact.threshold_high).astype(int)
    out["pipeline_a_pred_low"] = (proba >= artifact.threshold_low).astype(int)
    return out


# =========================================================
# MAIN
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train Pipeline A (KNN) on a feature CSV. "
            "This script does NOT perform dataset balancing."
        )
    )

    parser.add_argument(
        "--features-csv",
        required=True,
        help="CSV containing extracted features and the label column.",
    )
    parser.add_argument(
        "--artifact-dir",
        required=True,
        help="Output directory where Pipeline A artifacts will be saved.",
    )
    parser.add_argument(
        "--label-col",
        default="label",
        help="Name of the binary label column. Default: label",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--target-recall", type=float, default=0.90)

    parser.add_argument("--n-neighbors", type=int, default=5)
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--weights", type=str, default="distance", choices=["uniform", "distance"])
    parser.add_argument("--n-jobs", type=int, default=-1)

    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--boot-seed", type=int, default=123)
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Disable bootstrap confidence intervals.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    df = pd.read_csv(args.features_csv)

    if args.label_col not in df.columns:
        raise ValueError(
            f"Missing label column '{args.label_col}' in {args.features_csv}"
        )

    knn_params = {
        "n_neighbors": args.n_neighbors,
        "p": args.p,
        "weights": args.weights,
        "n_jobs": args.n_jobs,
    }

    result = train_pipeline_a(
        df,
        label_col=args.label_col,
        seed=args.seed,
        knn_params=knn_params,
        test_size=args.test_size,
        val_size=args.val_size,
        target_recall=args.target_recall,
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
        compute_bootstrap_ci=not args.no_bootstrap,
    )

    save_pipeline_a_artifact(
        artifact_dir=args.artifact_dir,
        artifact=result["artifact"],
        metrics_df=result["metrics_df"],
        metrics_pretty_df=result["metrics_pretty_df"],
        test_predictions_df=result["test_predictions_df"],
        classification_report_text=result["classification_report_thr_high"],
    )

    print("\n================ PIPELINE A TRAINED ================")
    print(f"Input CSV       : {args.features_csv}")
    print(f"Artifact dir    : {args.artifact_dir}")
    print(f"Label column    : {args.label_col}")
    print(f"Selected features: {len(result['feature_cols'])}")
    print(f"thr_high        : {result['artifact'].threshold_high:.3f}")
    print(f"thr_low         : {result['artifact'].threshold_low:.3f}")
    print("\nMetrics summary:")
    print(result["metrics_df"].to_string(index=False))
    print("\nClassification report (thr_high):")
    print(result["classification_report_thr_high"])


if __name__ == "__main__":
    main()