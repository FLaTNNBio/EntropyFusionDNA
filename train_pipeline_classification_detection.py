from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# REPRODUCIBILITY / DEVICE
# =========================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


# =========================================================
# GENERIC HELPERS
# =========================================================

def class_counts(y) -> dict:
    vals, cnts = np.unique(y, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def save_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)
    return path


def safe_concat(list_of_arrs):
    if len(list_of_arrs) == 0:
        return None
    return np.concatenate(list_of_arrs)


def parse_int_list(text: str) -> list[int]:
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    return out


def parse_float_list(text: str) -> list[float]:
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            out.append(float(x))
    return out


def parse_triplet_grid(text: str) -> list[tuple[int, int, int]]:
    """
    Example:
    "128,64,64;256,128,128;384,192,128"
    """
    out = []
    for block in str(text).split(";"):
        block = block.strip()
        if not block:
            continue
        vals = [int(x.strip()) for x in block.split(",")]
        if len(vals) != 3:
            raise ValueError(f"Hidden grid block '{block}' must have exactly 3 integers")
        out.append((vals[0], vals[1], vals[2]))
    return out


def parse_pair_grid(text: str) -> list[tuple[float, float]]:
    """
    Example:
    "0.4,0.3;0.2,0.1"
    """
    out = []
    for block in str(text).split(";"):
        block = block.strip()
        if not block:
            continue
        vals = [float(x.strip()) for x in block.split(",")]
        if len(vals) != 2:
            raise ValueError(f"Dropout grid block '{block}' must have exactly 2 floats")
        out.append((vals[0], vals[1]))
    return out


# =========================================================
# FEATURE SELECTION
# =========================================================

def select_model_features(df: pd.DataFrame, label_col: str = "label") -> list[str]:
    """
    Select numeric feature columns for both Pipeline A and B,
    excluding metadata / leaky columns, and dropping raw unique_* ratios
    while keeping rarefied *_r1000 ones.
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
        raise ValueError("No usable feature columns found after filtering")

    return feat_cols


# =========================================================
# DATA VALIDATION / PREP
# =========================================================

def load_training_dataframe(features_csv: str | Path, label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(features_csv).reset_index(drop=True)

    required = [label_col, "gene1", "gene2", "junction_point"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}' in {features_csv}")

    if "seq_len" not in df.columns:
        if "sequence" not in df.columns:
            raise ValueError(
                "seq_len is missing and sequence is missing, so I cannot compute relative breakpoint"
            )
        df["seq_len"] = df["sequence"].astype(str).str.len()

    df["rel_bp"] = (
        df["junction_point"].astype(float) / df["seq_len"].astype(float)
    ).clip(0.0, 1.0)

    if df[label_col].isna().any():
        raise ValueError(f"Column '{label_col}' contains missing values")

    if df[label_col].nunique() < 2:
        raise ValueError("Pipeline A requires both classes in the label column")

    return df


def build_master_splits(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    seed: int = 42,
    test_size: float = 0.20,
    val_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a single master split on the full dataset.
    Pipeline A uses it directly.
    Pipeline B uses only the fused rows that belong to the same master split.
    """
    idx_all = np.arange(len(df))
    y = df[label_col].values.astype(int)

    idx_trval, idx_te = train_test_split(
        idx_all,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    y_trval = y[idx_trval]
    idx_tr, idx_val = train_test_split(
        idx_trval,
        test_size=val_size,
        stratify=y_trval,
        random_state=seed,
    )

    return idx_tr, idx_val, idx_te


# =========================================================
# PIPELINE A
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
            return [float("nan"), float("nan")]
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "AUROC_CI": ci(auc_vals),
        "AUPRC_CI": ci(ap_vals),
        "ACC_CI": ci(acc_vals),
        "F1_CI": ci(f1_vals),
        "PREC_CI": ci(prec_vals),
        "REC_CI": ci(rec_vals),
    }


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


def save_pipeline_a_artifact(
    artifact_dir: str | Path,
    artifact: PipelineAArtifact,
    metrics_df: Optional[pd.DataFrame] = None,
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
    save_json(metadata, artifact_dir / "metadata.json")

    if metrics_df is not None:
        metrics_df.to_csv(artifact_dir / "metrics_summary.csv", index=False)

    if classification_report_text is not None:
        (artifact_dir / "classification_report_thr_high.txt").write_text(classification_report_text)

    return artifact_dir


def train_pipeline_a(
    df: pd.DataFrame,
    feat_cols: list[str],
    idx_tr: np.ndarray,
    idx_val: np.ndarray,
    idx_te: np.ndarray,
    *,
    label_col: str = "label",
    knn_params: Optional[dict] = None,
    target_recall: float = 0.90,
    n_boot: int = 500,
    boot_seed: int = 123,
    compute_bootstrap_ci: bool = True,
    seed: int = 42,
) -> dict:
    if knn_params is None:
        knn_params = {
            "n_neighbors": 5,
            "p": 1,
            "weights": "distance",
            "n_jobs": -1,
        }

    X = df[feat_cols].values.astype(np.float32)
    y = df[label_col].values.astype(int)

    X_tr, X_val, X_te = X[idx_tr], X[idx_val], X[idx_te]
    y_tr, y_val, y_te = y[idx_tr], y[idx_val], y[idx_te]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)

    model = KNeighborsClassifier(**knn_params)
    model.fit(X_tr_s, y_tr)

    p_val = model.predict_proba(X_val_s)[:, 1]
    thr_high, best_f1_val = best_threshold_f1(y_val, p_val)
    thr_low, recall_val = threshold_for_recall(y_val, p_val, target_recall=target_recall)

    p_te = model.predict_proba(X_te_s)[:, 1]
    m_high = bin_metrics(y_te, p_te, thr=thr_high)
    m_low = bin_metrics(y_te, p_te, thr=thr_low)

    if compute_bootstrap_ci:
        ci_high = bootstrap_binary_metrics(y_te, p_te, thresh=thr_high, n_boot=n_boot, seed=boot_seed)
        ci_low = bootstrap_binary_metrics(y_te, p_te, thresh=thr_low, n_boot=n_boot, seed=boot_seed)
    else:
        nan_ci = [float("nan"), float("nan")]
        ci_high = {k: nan_ci for k in ["AUROC_CI", "AUPRC_CI", "ACC_CI", "F1_CI", "PREC_CI", "REC_CI"]}
        ci_low = {k: nan_ci for k in ["AUROC_CI", "AUPRC_CI", "ACC_CI", "F1_CI", "PREC_CI", "REC_CI"]}

    metrics_df = pd.DataFrame([
        {
            "threshold": "thr_high",
            "thr_value": thr_high,
            **m_high,
            **ci_high,
        },
        {
            "threshold": "thr_low",
            "thr_value": thr_low,
            **m_low,
            **ci_low,
        },
    ])

    report_text = classification_report(
        y_te,
        (p_te >= thr_high).astype(int),
        digits=3,
        zero_division=0,
    )

    p_all = model.predict_proba(scaler.transform(X))[:, 1]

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
            "class_counts_train": class_counts(y_tr),
            "class_counts_val": class_counts(y_val),
            "class_counts_test": class_counts(y_te),
            "best_f1_val": float(best_f1_val),
            "recall_val_at_thr_low": float(recall_val),
            "n_features": int(len(feat_cols)),
            "idx_train": idx_tr.tolist(),
            "idx_val": idx_val.tolist(),
            "idx_test": idx_te.tolist(),
        },
    )

    return {
        "artifact": artifact,
        "metrics_df": metrics_df,
        "classification_report_thr_high": report_text,
        "p_all": p_all,
        "y_test": y_te,
        "p_test": p_te,
    }


# =========================================================
# PIPELINE B
# =========================================================

@dataclass
class PipelineBArtifact:
    model: nn.Module
    scaler: StandardScaler
    feature_cols: list[str]
    gene2id: dict[str, int]
    id2gene: dict[int, str]
    n_genes: int
    input_dim: int
    best_config: dict
    metadata: dict


def make_dataset_b(Xs, g1s, g2s, bps, idxs):
    return TensorDataset(
        torch.tensor(Xs, dtype=torch.float32),
        torch.tensor(g1s, dtype=torch.long),
        torch.tensor(g2s, dtype=torch.long),
        torch.tensor(bps, dtype=torch.float32),
        torch.tensor(idxs, dtype=torch.long),
    )


def batch_topk_hits(logits, targets, k):
    k_eff = min(k, logits.shape[1])
    topk_idx = torch.topk(logits, k=k_eff, dim=1).indices
    hits = (topk_idx == targets.unsqueeze(1)).any(dim=1)
    return hits.detach().cpu().numpy().astype(np.float32)


def bootstrap_mean(arr, n_boot=500, seed=123):
    arr = np.asarray(arr, dtype=np.float32)
    rng = np.random.default_rng(seed)
    n = len(arr)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(arr[idx].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_mae_mse(y_true, y_pred, n_boot=500, seed=123):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    mae_vals, mse_vals = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diff = y_pred[idx] - y_true[idx]
        mae_vals.append(np.mean(np.abs(diff)))
        mse_vals.append(np.mean(diff ** 2))
    mae_lo, mae_hi = np.percentile(mae_vals, [2.5, 97.5])
    mse_lo, mse_hi = np.percentile(mse_vals, [2.5, 97.5])
    return [float(mae_lo), float(mae_hi)], [float(mse_lo), float(mse_hi)]


class GeneBPNet(nn.Module):
    def __init__(self, input_dim, n_genes, h1=384, h2=192, h3=128, drop1=0.4, drop2=0.3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(drop1),

            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(drop2),

            nn.Linear(h2, h3),
            nn.ReLU(),
        )
        self.head_gene1 = nn.Linear(h3, n_genes)
        self.head_gene2 = nn.Linear(h3, n_genes)
        self.head_bp = nn.Linear(h3, 1)

    def forward(self, x):
        h = self.backbone(x)
        logit_g1 = self.head_gene1(h)
        logit_g2 = self.head_gene2(h)
        pred_bp = self.head_bp(h).squeeze(1)
        return logit_g1, logit_g2, pred_bp


def prepare_pipeline_b_data(
    df: pd.DataFrame,
    feat_cols: list[str],
    idx_tr: np.ndarray,
    idx_val: np.ndarray,
    idx_te: np.ndarray,
    *,
    label_col: str = "label",
    batch_size: int = 256,
) -> dict:
    fused_mask = (df[label_col].values.astype(int) == 1)

    idx_tr_b = idx_tr[fused_mask[idx_tr]]
    idx_val_b = idx_val[fused_mask[idx_val]]
    idx_te_b = idx_te[fused_mask[idx_te]]

    if len(idx_tr_b) == 0 or len(idx_val_b) == 0 or len(idx_te_b) == 0:
        raise ValueError(
            "At least one of the Pipeline B splits is empty. "
            "This usually means there are too few fused samples."
        )

    df_fused_all = df.loc[fused_mask].copy()

    all_genes = sorted(set(df_fused_all["gene1"]).union(df_fused_all["gene2"]))
    gene2id = {g: i for i, g in enumerate(all_genes)}
    id2gene = {i: g for g, i in gene2id.items()}
    n_genes = len(all_genes)

    df_b = df.copy()
    df_b["gene1_id"] = df_b["gene1"].map(gene2id)
    df_b["gene2_id"] = df_b["gene2"].map(gene2id)

    def build_split(indices: np.ndarray):
        X = df_b.loc[indices, feat_cols].values.astype(np.float32)
        g1 = df_b.loc[indices, "gene1_id"].values.astype(int)
        g2 = df_b.loc[indices, "gene2_id"].values.astype(int)
        bp = df_b.loc[indices, "rel_bp"].values.astype(np.float32)
        idxs = indices.astype(int)
        return X, g1, g2, bp, idxs

    X_tr, g1_tr, g2_tr, bp_tr, idxs_tr = build_split(idx_tr_b)
    X_val, g1_val, g2_val, bp_val, idxs_val = build_split(idx_val_b)
    X_te, g1_te, g2_te, bp_te, idxs_te = build_split(idx_te_b)

    scaler_b = StandardScaler().fit(X_tr)
    X_tr_s = scaler_b.transform(X_tr).astype(np.float32)
    X_val_s = scaler_b.transform(X_val).astype(np.float32)
    X_te_s = scaler_b.transform(X_te).astype(np.float32)

    train_loader = DataLoader(
        make_dataset_b(X_tr_s, g1_tr, g2_tr, bp_tr, idxs_tr),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        make_dataset_b(X_val_s, g1_val, g2_val, bp_val, idxs_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        make_dataset_b(X_te_s, g1_te, g2_te, bp_te, idxs_te),
        batch_size=batch_size,
        shuffle=False,
    )

    return {
        "scaler": scaler_b,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "n_genes": n_genes,
        "gene2id": gene2id,
        "id2gene": id2gene,
        "idx_train_b": idx_tr_b,
        "idx_val_b": idx_val_b,
        "idx_test_b": idx_te_b,
        "input_dim": len(feat_cols),
        "g1_test": g1_te,
        "g2_test": g2_te,
        "bp_test": bp_te,
    }


def train_one_config_b(
    config: dict,
    *,
    input_dim: int,
    n_genes: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    patience: int,
    w_gene: float,
    w_bp: float,
    topk_list: list[int],
    seed: int,
    verbose: bool = False,
):
    set_seed(seed)

    model = GeneBPNet(
        input_dim=input_dim,
        n_genes=n_genes,
        h1=config["h1"],
        h2=config["h2"],
        h3=config["h3"],
        drop1=config["drop1"],
        drop2=config["drop2"],
    ).to(device)

    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=config["lr"])

    best_val_loss = np.inf
    best_state = None
    best_epoch = None
    no_imp = 0
    best_snapshot = None

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0

        for xb, yb_g1, yb_g2, yb_bp, _ in train_loader:
            xb = xb.to(device)
            yb_g1 = yb_g1.to(device)
            yb_g2 = yb_g2.to(device)
            yb_bp = yb_bp.to(device)

            opt.zero_grad()
            logit_g1, logit_g2, pred_bp = model(xb)

            loss_gene = (ce(logit_g1, yb_g1) + ce(logit_g2, yb_g2)) / 2.0
            loss_bp = mse(pred_bp, yb_bp)
            loss = w_gene * loss_gene + w_bp * loss_bp

            loss.backward()
            opt.step()

            bs = xb.size(0)
            tr_loss_sum += loss.item() * bs
            tr_n += bs

        tr_loss = tr_loss_sum / max(1, tr_n)

        model.eval()
        va_loss_sum, va_n = 0.0, 0
        g1_correct = {k: 0 for k in topk_list}
        g2_correct = {k: 0 for k in topk_list}
        n_gene = 0
        bp_abs_sum = 0.0
        bp_sq_sum = 0.0
        bp_n = 0

        with torch.no_grad():
            for xb, yb_g1, yb_g2, yb_bp, _ in val_loader:
                xb = xb.to(device)
                yb_g1 = yb_g1.to(device)
                yb_g2 = yb_g2.to(device)
                yb_bp = yb_bp.to(device)

                logit_g1, logit_g2, pred_bp = model(xb)

                loss_gene = (ce(logit_g1, yb_g1) + ce(logit_g2, yb_g2)) / 2.0
                loss_bp = mse(pred_bp, yb_bp)
                loss = w_gene * loss_gene + w_bp * loss_bp

                bs = xb.size(0)
                va_loss_sum += loss.item() * bs
                va_n += bs
                n_gene += bs

                for k in topk_list:
                    k_eff = min(k, logit_g1.shape[1])
                    g1_correct[k] += int(
                        (torch.topk(logit_g1, k=k_eff, dim=1).indices == yb_g1.unsqueeze(1))
                        .any(dim=1).sum().item()
                    )
                    g2_correct[k] += int(
                        (torch.topk(logit_g2, k=k_eff, dim=1).indices == yb_g2.unsqueeze(1))
                        .any(dim=1).sum().item()
                    )

                diff = pred_bp - yb_bp
                bp_abs_sum += torch.abs(diff).sum().item()
                bp_sq_sum += (diff ** 2).sum().item()
                bp_n += bs

        va_loss = va_loss_sum / max(1, va_n)
        val_metrics = {
            "val_loss": va_loss,
            "g1_top1": g1_correct.get(1, 0) / max(1, n_gene),
            "g1_top3": g1_correct.get(3, 0) / max(1, n_gene),
            "g1_top5": g1_correct.get(5, 0) / max(1, n_gene),
            "g2_top1": g2_correct.get(1, 0) / max(1, n_gene),
            "g2_top3": g2_correct.get(3, 0) / max(1, n_gene),
            "g2_top5": g2_correct.get(5, 0) / max(1, n_gene),
            "bp_mae": bp_abs_sum / max(1, bp_n),
            "bp_mse": bp_sq_sum / max(1, bp_n),
        }

        if verbose:
            print(
                f"[ep {ep:03d}] tr_loss={tr_loss:.4f} | "
                f"val_loss={va_loss:.4f} | "
                f"g1@5={val_metrics['g1_top5']:.3f} | "
                f"g2@5={val_metrics['g2_top5']:.3f} | "
                f"bp_MAE={val_metrics['bp_mae']:.3f}"
            )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_snapshot = val_metrics.copy()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    row = {
        **config,
        "best_epoch": best_epoch,
        **best_snapshot,
    }
    return model, row


def evaluate_pipeline_b(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    topk_list: list[int],
    p_all_a: Optional[np.ndarray] = None,
    thr_low: Optional[float] = None,
    thr_high: Optional[float] = None,
):
    model.eval()

    oracle_g1 = {k: [] for k in topk_list}
    oracle_g2 = {k: [] for k in topk_list}
    oracle_bp_true, oracle_bp_pred = [], []

    comboL_g1 = {k: [] for k in topk_list}
    comboL_g2 = {k: [] for k in topk_list}
    comboL_bp_true, comboL_bp_pred = [], []

    comboH_g1 = {k: [] for k in topk_list}
    comboH_g2 = {k: [] for k in topk_list}
    comboH_bp_true, comboH_bp_pred = [], []

    use_combo = (p_all_a is not None) and (thr_low is not None) and (thr_high is not None)

    with torch.no_grad():
        for xb, yb_g1, yb_g2, yb_bp, idx_batch in loader:
            xb = xb.to(device)
            yb_g1 = yb_g1.to(device)
            yb_g2 = yb_g2.to(device)
            yb_bp = yb_bp.to(device)

            logit_g1, logit_g2, pred_bp = model(xb)

            for k in topk_list:
                oracle_g1[k].append(batch_topk_hits(logit_g1, yb_g1, k))
                oracle_g2[k].append(batch_topk_hits(logit_g2, yb_g2, k))

            oracle_bp_true.append(yb_bp.cpu().numpy())
            oracle_bp_pred.append(pred_bp.cpu().numpy())

            if use_combo:
                orig_idx = idx_batch.cpu().numpy()
                p_batch = p_all_a[orig_idx]

                maskL_np = (p_batch >= thr_low)
                if maskL_np.any():
                    m = torch.tensor(maskL_np, dtype=torch.bool, device=device)
                    for k in topk_list:
                        comboL_g1[k].append(batch_topk_hits(logit_g1[m], yb_g1[m], k))
                        comboL_g2[k].append(batch_topk_hits(logit_g2[m], yb_g2[m], k))
                    comboL_bp_true.append(yb_bp[m].cpu().numpy())
                    comboL_bp_pred.append(pred_bp[m].cpu().numpy())

                maskH_np = (p_batch >= thr_high)
                if maskH_np.any():
                    m = torch.tensor(maskH_np, dtype=torch.bool, device=device)
                    for k in topk_list:
                        comboH_g1[k].append(batch_topk_hits(logit_g1[m], yb_g1[m], k))
                        comboH_g2[k].append(batch_topk_hits(logit_g2[m], yb_g2[m], k))
                    comboH_bp_true.append(yb_bp[m].cpu().numpy())
                    comboH_bp_pred.append(pred_bp[m].cpu().numpy())

    oracle = {
        "g1": {k: np.concatenate(oracle_g1[k]) for k in topk_list},
        "g2": {k: np.concatenate(oracle_g2[k]) for k in topk_list},
        "bp_true": np.concatenate(oracle_bp_true),
        "bp_pred": np.concatenate(oracle_bp_pred),
    }

    comboL = {
        "g1": {k: safe_concat(comboL_g1[k]) for k in topk_list},
        "g2": {k: safe_concat(comboL_g2[k]) for k in topk_list},
        "bp_true": safe_concat(comboL_bp_true),
        "bp_pred": safe_concat(comboL_bp_pred),
    }

    comboH = {
        "g1": {k: safe_concat(comboH_g1[k]) for k in topk_list},
        "g2": {k: safe_concat(comboH_g2[k]) for k in topk_list},
        "bp_true": safe_concat(comboH_bp_true),
        "bp_pred": safe_concat(comboH_bp_pred),
    }

    return oracle, comboL, comboH


def summarize_pipeline_b_result(
    name: str,
    result: dict,
    *,
    topk_list: list[int],
    n_boot: int = 500,
    boot_seed: int = 123,
) -> Optional[dict]:
    if result["bp_true"] is None or result["bp_pred"] is None:
        return None

    summary = {
        "setting": name,
        "n_samples": int(len(result["bp_true"])),
    }

    for k in topk_list:
        g1_arr = result["g1"][k]
        g2_arr = result["g2"][k]

        summary[f"gene1_top{k}_acc"] = float(g1_arr.mean())
        summary[f"gene1_top{k}_ci"] = bootstrap_mean(g1_arr, n_boot=n_boot, seed=boot_seed)

        summary[f"gene2_top{k}_acc"] = float(g2_arr.mean())
        summary[f"gene2_top{k}_ci"] = bootstrap_mean(g2_arr, n_boot=n_boot, seed=boot_seed)

    mae = float(np.mean(np.abs(result["bp_pred"] - result["bp_true"])))
    mse = float(np.mean((result["bp_pred"] - result["bp_true"]) ** 2))
    mae_ci, mse_ci = bootstrap_mae_mse(result["bp_true"], result["bp_pred"], n_boot=n_boot, seed=boot_seed)

    summary["bp_mae"] = mae
    summary["bp_mae_ci"] = mae_ci
    summary["bp_mse"] = mse
    summary["bp_mse_ci"] = mse_ci

    return summary


def save_pipeline_b_artifact(
    artifact_dir: str | Path,
    *,
    model: nn.Module,
    scaler: StandardScaler,
    feature_cols: list[str],
    gene2id: dict,
    id2gene: dict,
    best_config: dict,
    split_metadata: dict,
    tuning_df: pd.DataFrame,
    eval_summary: dict,
    training_params: Optional[dict] = None,
) -> Path:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), artifact_dir / "model_state.pt")
    joblib.dump(scaler, artifact_dir / "scaler.joblib")
    tuning_df.to_csv(artifact_dir / "tuning_results.csv", index=False)

    meta = {
        "feature_cols": feature_cols,
        "gene2id": {str(k): int(v) for k, v in gene2id.items()},
        "id2gene": {str(int(k)): str(v) for k, v in id2gene.items()},
        "n_genes": int(len(gene2id)),
        "input_dim": int(len(feature_cols)),
        "best_config": {
            "h1": int(best_config["h1"]),
            "h2": int(best_config["h2"]),
            "h3": int(best_config["h3"]),
            "drop1": float(best_config["drop1"]),
            "drop2": float(best_config["drop2"]),
            "lr": float(best_config["lr"]),
            "best_epoch": int(best_config["best_epoch"]),
            "val_loss": float(best_config["val_loss"]),
            "g1_top1": float(best_config["g1_top1"]),
            "g1_top3": float(best_config["g1_top3"]),
            "g1_top5": float(best_config["g1_top5"]),
            "g2_top1": float(best_config["g2_top1"]),
            "g2_top3": float(best_config["g2_top3"]),
            "g2_top5": float(best_config["g2_top5"]),
            "bp_mae": float(best_config["bp_mae"]),
            "bp_mse": float(best_config["bp_mse"]),
        },
        "split_metadata": split_metadata,
        "eval_summary": eval_summary,
        "training_params": training_params or {},
    }
    save_json(meta, artifact_dir / "metadata.json")
    return artifact_dir


def load_pipeline_b_artifact(
    artifact_dir: str | Path,
    device: str | torch.device = "cpu",
) -> PipelineBArtifact:
    artifact_dir = Path(artifact_dir)

    if isinstance(device, str):
        if device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

    meta = json.loads((artifact_dir / "metadata.json").read_text())

    feature_cols = list(meta["feature_cols"])
    n_genes = int(meta["n_genes"])
    input_dim = int(meta["input_dim"])
    best_cfg = dict(meta["best_config"])

    model = GeneBPNet(
        input_dim=input_dim,
        n_genes=n_genes,
        h1=int(best_cfg["h1"]),
        h2=int(best_cfg["h2"]),
        h3=int(best_cfg["h3"]),
        drop1=float(best_cfg["drop1"]),
        drop2=float(best_cfg["drop2"]),
    ).to(device)

    state = torch.load(artifact_dir / "model_state.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    scaler = joblib.load(artifact_dir / "scaler.joblib")

    gene2id = {str(k): int(v) for k, v in meta["gene2id"].items()}
    id2gene = {int(k): str(v) for k, v in meta["id2gene"].items()}

    return PipelineBArtifact(
        model=model,
        scaler=scaler,
        feature_cols=feature_cols,
        gene2id=gene2id,
        id2gene=id2gene,
        n_genes=n_genes,
        input_dim=input_dim,
        best_config=best_cfg,
        metadata=meta,
    )


def predict_pipeline_b(
    df: pd.DataFrame,
    artifact: PipelineBArtifact,
    *,
    topk: int = 5,
    device: str | torch.device = "cpu",
    pipeline_a_scores: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    seq_len_col: str = "seq_len",
) -> pd.DataFrame:
    """
    Predict gene1/gene2 top-k and relative breakpoint using a trained Pipeline B artifact.

    Optional gating:
      - if pipeline_a_scores and threshold are provided,
        predictions are only considered valid where score >= threshold.
    """
    if isinstance(device, str):
        if device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

    missing = [c for c in artifact.feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "Input dataframe is missing required Pipeline B features: "
            + ", ".join(missing)
        )

    X = df[artifact.feature_cols].values.astype(np.float32)
    Xs = artifact.scaler.transform(X).astype(np.float32)

    xb = torch.tensor(Xs, dtype=torch.float32, device=device)
    artifact.model.to(device)
    artifact.model.eval()

    with torch.no_grad():
        logit_g1, logit_g2, pred_bp = artifact.model(xb)

        prob_g1 = torch.softmax(logit_g1, dim=1).detach().cpu().numpy()
        prob_g2 = torch.softmax(logit_g2, dim=1).detach().cpu().numpy()
        pred_bp = pred_bp.detach().cpu().numpy().astype(np.float32)

    rel_bp = np.clip(pred_bp, 0.0, 1.0)
    k_eff = min(int(topk), artifact.n_genes)

    topk_idx_g1 = np.argsort(-prob_g1, axis=1)[:, :k_eff]
    topk_idx_g2 = np.argsort(-prob_g2, axis=1)[:, :k_eff]

    out = df.copy()
    out["pipeline_b_rel_bp_pred"] = rel_bp

    if seq_len_col in out.columns:
        out["pipeline_b_abs_bp_pred"] = rel_bp * out[seq_len_col].astype(float)

    for rank in range(k_eff):
        out[f"pipeline_b_gene1_top{rank+1}"] = [
            artifact.id2gene[int(i)] for i in topk_idx_g1[:, rank]
        ]
        out[f"pipeline_b_gene1_top{rank+1}_proba"] = prob_g1[
            np.arange(len(out)), topk_idx_g1[:, rank]
        ]

        out[f"pipeline_b_gene2_top{rank+1}"] = [
            artifact.id2gene[int(i)] for i in topk_idx_g2[:, rank]
        ]
        out[f"pipeline_b_gene2_top{rank+1}_proba"] = prob_g2[
            np.arange(len(out)), topk_idx_g2[:, rank]
        ]

    if pipeline_a_scores is not None and threshold is not None:
        pipeline_a_scores = np.asarray(pipeline_a_scores, dtype=float)
        if len(pipeline_a_scores) != len(out):
            raise ValueError(
                f"pipeline_a_scores length mismatch: got {len(pipeline_a_scores)}, expected {len(out)}"
            )

        called_mask = pipeline_a_scores >= float(threshold)
        out["pipeline_ab_called"] = called_mask.astype(int)

        b_cols = [c for c in out.columns if c.startswith("pipeline_b_")]
        out.loc[~called_mask, b_cols] = np.nan

    return out


# =========================================================
# MAIN
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the full A+B workflow: Pipeline A (KNN) and Pipeline B (GeneBPNet with validation-based grid search). "
            "This script assumes the input CSV already contains extracted features plus label/gene1/gene2/junction_point."
        )
    )

    parser.add_argument("--features-csv", required=True, help="Input features CSV")
    parser.add_argument("--artifact-root", required=True, help="Output directory root")

    parser.add_argument("--label-col", default="label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.15)

    # Pipeline A
    parser.add_argument("--a-n-neighbors", type=int, default=5)
    parser.add_argument("--a-p", type=int, default=1)
    parser.add_argument("--a-weights", type=str, default="distance", choices=["uniform", "distance"])
    parser.add_argument("--a-n-jobs", type=int, default=-1)
    parser.add_argument("--target-recall-low", type=float, default=0.90)
    parser.add_argument("--a-n-boot", type=int, default=500)
    parser.add_argument("--a-boot-seed", type=int, default=123)
    parser.add_argument("--a-no-bootstrap", action="store_true")

    # Pipeline B
    parser.add_argument("--epochs-b", type=int, default=80)
    parser.add_argument("--patience-b", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--w-gene", type=float, default=1.0)
    parser.add_argument("--w-bp", type=float, default=0.5)

    parser.add_argument(
        "--hidden-grid",
        default="128,64,64;256,128,128;384,192,128",
        help="Semicolon-separated hidden triplets, e.g. '128,64,64;256,128,128;384,192,128'",
    )
    parser.add_argument(
        "--dropout-grid",
        default="0.4,0.3;0.2,0.1",
        help="Semicolon-separated dropout pairs, e.g. '0.4,0.3;0.2,0.1'",
    )
    parser.add_argument(
        "--lr-grid",
        default="1e-3",
        help="Comma-separated learning rates, e.g. '1e-3,3e-4'",
    )
    parser.add_argument(
        "--topk-list",
        default="1,3,5",
        help="Comma-separated top-k values for evaluation",
    )
    parser.add_argument("--b-n-boot", type=int, default=500)
    parser.add_argument("--b-boot-seed", type=int, default=123)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print("Device:", device)

    artifact_root = Path(args.artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)

    df = load_training_dataframe(args.features_csv, label_col=args.label_col)
    feat_cols = select_model_features(df, label_col=args.label_col)

    print("df shape:", df.shape)
    print("Num feature input:", len(feat_cols))

    # ---------------- MASTER SPLITS ----------------
    idx_tr, idx_val, idx_te = build_master_splits(
        df,
        label_col=args.label_col,
        seed=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
    )

    print("\n=== MASTER SPLITS ===")
    print("Train:", len(idx_tr), "| Val:", len(idx_val), "| Test:", len(idx_te))
    print("Train counts:", class_counts(df.loc[idx_tr, args.label_col].values))
    print("Val counts  :", class_counts(df.loc[idx_val, args.label_col].values))
    print("Test counts :", class_counts(df.loc[idx_te, args.label_col].values))

    # ---------------- PIPELINE A ----------------
    print("\n================ PIPELINE A (KNN) ================")

    knn_params = {
        "n_neighbors": args.a_n_neighbors,
        "p": args.a_p,
        "weights": args.a_weights,
        "n_jobs": args.a_n_jobs,
    }

    res_a = train_pipeline_a(
        df,
        feat_cols,
        idx_tr,
        idx_val,
        idx_te,
        label_col=args.label_col,
        knn_params=knn_params,
        target_recall=args.target_recall_low,
        n_boot=args.a_n_boot,
        boot_seed=args.a_boot_seed,
        compute_bootstrap_ci=not args.a_no_bootstrap,
        seed=args.seed,
    )

    save_pipeline_a_artifact(
        artifact_root / "pipeline_a",
        res_a["artifact"],
        metrics_df=res_a["metrics_df"],
        classification_report_text=res_a["classification_report_thr_high"],
    )

    print(f"thr_high = {res_a['artifact'].threshold_high:.3f}")
    print(f"thr_low  = {res_a['artifact'].threshold_low:.3f}")
    print("\nPipeline A metrics:")
    print(res_a["metrics_df"].to_string(index=False))

    p_all_a = res_a["p_all"]

    # ---------------- PIPELINE B ----------------
    print("\n================ PIPELINE B (GeneBPNet) ================")

    topk_list = parse_int_list(args.topk_list)
    hidden_grid = parse_triplet_grid(args.hidden_grid)
    dropout_grid = parse_pair_grid(args.dropout_grid)
    lr_grid = parse_float_list(args.lr_grid)

    data_b = prepare_pipeline_b_data(
        df,
        feat_cols,
        idx_tr,
        idx_val,
        idx_te,
        label_col=args.label_col,
        batch_size=args.batch_size,
    )

    print(
        "Pipeline B fused splits | "
        f"Train: {len(data_b['idx_train_b'])} | "
        f"Val: {len(data_b['idx_val_b'])} | "
        f"Test: {len(data_b['idx_test_b'])} | "
        f"n_genes: {data_b['n_genes']}"
    )

    grid = []
    for (h1, h2, h3), (d1, d2), lr in itertools.product(hidden_grid, dropout_grid, lr_grid):
        grid.append({
            "h1": h1,
            "h2": h2,
            "h3": h3,
            "drop1": d1,
            "drop2": d2,
            "lr": lr,
        })

    print(f"\nValidation-based tuning for B | n_configs = {len(grid)}")

    tuning_rows = []
    best_model_b = None
    best_cfg = None
    best_val_loss = np.inf

    for i, cfg in enumerate(grid, start=1):
        t0 = time.time()
        model_tmp, row = train_one_config_b(
            cfg,
            input_dim=data_b["input_dim"],
            n_genes=data_b["n_genes"],
            train_loader=data_b["train_loader"],
            val_loader=data_b["val_loader"],
            device=device,
            epochs=args.epochs_b,
            patience=args.patience_b,
            w_gene=args.w_gene,
            w_bp=args.w_bp,
            topk_list=topk_list,
            seed=args.seed,
            verbose=False,
        )
        dt = time.time() - t0

        row["elapsed_sec"] = float(dt)
        tuning_rows.append(row)

        print(
            f"[{i:02d}/{len(grid)}] "
            f"h=({cfg['h1']},{cfg['h2']},{cfg['h3']}) | "
            f"drop=({cfg['drop1']},{cfg['drop2']}) | "
            f"lr={cfg['lr']} | "
            f"val_loss={row['val_loss']:.4f} | "
            f"g1@5={row['g1_top5']:.3f} | "
            f"g2@5={row['g2_top5']:.3f} | "
            f"bp_MAE={row['bp_mae']:.3f} | "
            f"{dt:.1f}s"
        )

        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            best_model_b = model_tmp
            best_cfg = row.copy()

    if best_model_b is None or best_cfg is None:
        raise RuntimeError("Pipeline B tuning failed: no valid model/config was selected")

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["val_loss", "g2_top5", "g1_top5"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    print("\nBest B config:")
    print(best_cfg)

    # ---------------- EVALUATION B ----------------
    oracle, comboL, comboH = evaluate_pipeline_b(
        best_model_b,
        data_b["test_loader"],
        device=device,
        topk_list=topk_list,
        p_all_a=p_all_a,
        thr_low=res_a["artifact"].threshold_low,
        thr_high=res_a["artifact"].threshold_high,
    )

    oracle_summary = summarize_pipeline_b_result(
        "oracle",
        oracle,
        topk_list=topk_list,
        n_boot=args.b_n_boot,
        boot_seed=args.b_boot_seed,
    )
    comboL_summary = summarize_pipeline_b_result(
        "combined_called",
        comboL,
        topk_list=topk_list,
        n_boot=args.b_n_boot,
        boot_seed=args.b_boot_seed,
    )
    comboH_summary = summarize_pipeline_b_result(
        "combined_high",
        comboH,
        topk_list=topk_list,
        n_boot=args.b_n_boot,
        boot_seed=args.b_boot_seed,
    )

    print("\n=== PIPELINE B TEST SUMMARY ===")
    print("ORACLE:")
    print(json.dumps(oracle_summary, indent=2))

    if comboL_summary is not None:
        print("\nCOMBINED CALLED:")
        print(json.dumps(comboL_summary, indent=2))
    else:
        print("\nCOMBINED CALLED: no test fused samples passed thr_low")

    if comboH_summary is not None:
        print("\nCOMBINED HIGH:")
        print(json.dumps(comboH_summary, indent=2))
    else:
        print("\nCOMBINED HIGH: no test fused samples passed thr_high")

    eval_summary = {
        "oracle": oracle_summary,
        "combined_called": comboL_summary,
        "combined_high": comboH_summary,
    }

    split_metadata = {
        "idx_train_master": idx_tr.tolist(),
        "idx_val_master": idx_val.tolist(),
        "idx_test_master": idx_te.tolist(),
        "idx_train_b": data_b["idx_train_b"].tolist(),
        "idx_val_b": data_b["idx_val_b"].tolist(),
        "idx_test_b": data_b["idx_test_b"].tolist(),
    }

    save_pipeline_b_artifact(
        artifact_root / "pipeline_b",
        model=best_model_b,
        scaler=data_b["scaler"],
        feature_cols=feat_cols,
        gene2id=data_b["gene2id"],
        id2gene=data_b["id2gene"],
        best_config=best_cfg,
        split_metadata=split_metadata,
        tuning_df=tuning_df,
        eval_summary=eval_summary,
        training_params={
            "epochs_b": args.epochs_b,
            "patience_b": args.patience_b,
            "batch_size": args.batch_size,
            "w_gene": args.w_gene,
            "w_bp": args.w_bp,
            "topk_list": topk_list,
            "seed": args.seed,
            "device": str(device),
        },
    )

    # ---------------- GLOBAL SUMMARY ----------------
    global_summary = {
        "input_csv": str(Path(args.features_csv).resolve()),
        "artifact_root": str(artifact_root.resolve()),
        "seed": int(args.seed),
        "device": str(device),
        "n_rows": int(len(df)),
        "n_features": int(len(feat_cols)),
        "pipeline_a": {
            "knn_params": knn_params,
            "threshold_high": float(res_a["artifact"].threshold_high),
            "threshold_low": float(res_a["artifact"].threshold_low),
        },
        "pipeline_b": {
            "topk_list": topk_list,
            "best_config": {
                "h1": int(best_cfg["h1"]),
                "h2": int(best_cfg["h2"]),
                "h3": int(best_cfg["h3"]),
                "drop1": float(best_cfg["drop1"]),
                "drop2": float(best_cfg["drop2"]),
                "lr": float(best_cfg["lr"]),
                "best_epoch": int(best_cfg["best_epoch"]),
                "val_loss": float(best_cfg["val_loss"]),
            },
            "n_genes": int(data_b["n_genes"]),
        },
    }
    save_json(global_summary, artifact_root / "training_summary.json")

    print("\nDone.")
    print(f"A artifact: {artifact_root / 'pipeline_a'}")
    print(f"B artifact: {artifact_root / 'pipeline_b'}")
    print(f"Summary   : {artifact_root / 'training_summary.json'}")


if __name__ == "__main__":
    main()