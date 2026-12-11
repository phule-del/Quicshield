"""
Metrics Engine — src/evaluation/metrics_engine.py

Computes a comprehensive set of classification metrics for the QuicShield
two-tier pipeline. Produces structured output suitable for CSV export,
LaTeX table generation, and academic paper reporting.

Metrics computed:
  Tier-1 XGBoost  : macro/per-class F1, Precision, Recall, ROC-AUC (OVR),
                    PR-AUC (OVR), MCC, Cohen's Kappa, per-class thresholds,
                    FPR@Recall=0.90, latency (ms/conn)
  Tier-2 BGMM     : anomaly score distribution stats, ROC-AUC (binary),
                    threshold sensitivity
  Fused pipeline  : fused confidence distribution, decision distribution,
                    end-to-end F1/precision/recall at configured thresholds
  Calibration     : Expected Calibration Error (ECE), reliability diagram data
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import LabelBinarizer, LabelEncoder, label_binarize

logger = logging.getLogger(__name__)

LABEL_CLASSES = ["benign", "suspicious", "malicious"]
# XGBoost LabelEncoder sorts alphabetically:
#   0=benign, 1=malicious, 2=suspicious
XGB_CLASS_ORDER = ["benign", "malicious", "suspicious"]


def _encode_labels(y: np.ndarray) -> np.ndarray:
    """Encode string labels using alphabetically sorted LabelEncoder (matches XGBoost)."""
    le = LabelEncoder()
    le.fit(XGB_CLASS_ORDER)
    if y.dtype == object or (len(y) > 0 and isinstance(y[0], str)):
        return le.transform(y)
    return y.astype(int)


def _decode_labels(y_enc: np.ndarray) -> np.ndarray:
    """Decode integer labels to LABEL_CLASSES order strings."""
    le = LabelEncoder()
    le.fit(XGB_CLASS_ORDER)
    return le.inverse_transform(y_enc)


def compute_tier1_metrics(
    y_true_str: np.ndarray,
    y_pred_enc: np.ndarray,
    y_proba: np.ndarray,
    latency_ms: float,
    fixed_recall: float = 0.90,
    prefix: str = "",
) -> dict[str, Any]:
    """
    Full Tier-1 XGBoost evaluation metrics.

    Parameters
    ----------
    y_true_str  : Ground-truth string labels (benign/suspicious/malicious).
    y_pred_enc  : Predicted integer class indices (XGBoost encoding).
    y_proba     : Probability matrix (n_samples, 3) — XGBoost ordering.
    latency_ms  : Measured inference latency in ms/connection.
    fixed_recall: Recall operating point for FPR computation.
    prefix      : Optional string prefix for all metric keys.

    Returns
    -------
    dict of metric_name → value (float or int).
    """
    y_true_enc = _encode_labels(y_true_str)
    n_classes = len(XGB_CLASS_ORDER)
    classes = list(range(n_classes))

    p = prefix

    metrics: dict[str, Any] = {}

    # ── Basic classification metrics ─────────────────────────────────────────
    metrics[f"{p}accuracy"] = float(accuracy_score(y_true_enc, y_pred_enc))
    metrics[f"{p}f1_macro"] = float(f1_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}f1_weighted"] = float(f1_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0))
    metrics[f"{p}precision_macro"] = float(precision_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}recall_macro"] = float(recall_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}mcc"] = float(matthews_corrcoef(y_true_enc, y_pred_enc))
    try:
        metrics[f"{p}cohen_kappa"] = float(cohen_kappa_score(y_true_enc, y_pred_enc))
    except Exception:
        metrics[f"{p}cohen_kappa"] = float("nan")

    # ── Per-class F1 / Precision / Recall ────────────────────────────────────
    f1_pc = f1_score(y_true_enc, y_pred_enc, average=None, zero_division=0, labels=classes)
    pr_pc = precision_score(y_true_enc, y_pred_enc, average=None, zero_division=0, labels=classes)
    re_pc = recall_score(y_true_enc, y_pred_enc, average=None, zero_division=0, labels=classes)
    for i, cls in enumerate(XGB_CLASS_ORDER):
        metrics[f"{p}f1_{cls}"] = float(f1_pc[i]) if i < len(f1_pc) else 0.0
        metrics[f"{p}precision_{cls}"] = float(pr_pc[i]) if i < len(pr_pc) else 0.0
        metrics[f"{p}recall_{cls}"] = float(re_pc[i]) if i < len(re_pc) else 0.0

    # ── ROC-AUC and PR-AUC (OVR, macro) ─────────────────────────────────────
    try:
        y_bin = label_binarize(y_true_enc, classes=classes)
        if y_proba.shape[1] == n_classes and y_bin.shape[1] == n_classes:
            metrics[f"{p}roc_auc_macro"] = float(
                roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
            )
            metrics[f"{p}pr_auc_macro"] = float(average_precision_score(y_bin, y_proba, average="macro"))
            for i, cls in enumerate(XGB_CLASS_ORDER):
                metrics[f"{p}roc_auc_{cls}"] = float(roc_auc_score(y_bin[:, i], y_proba[:, i]))
                metrics[f"{p}pr_auc_{cls}"] = float(average_precision_score(y_bin[:, i], y_proba[:, i]))
        else:
            metrics[f"{p}roc_auc_macro"] = float("nan")
            metrics[f"{p}pr_auc_macro"] = float("nan")
    except Exception as exc:
        logger.warning("ROC/PR-AUC computation failed: %s", exc)
        metrics[f"{p}roc_auc_macro"] = float("nan")
        metrics[f"{p}pr_auc_macro"] = float("nan")

    # ── FPR @ fixed recall (binary: malicious vs rest) ────────────────────────
    try:
        mal_idx = XGB_CLASS_ORDER.index("malicious")
        y_binary = (y_true_enc == mal_idx).astype(int)
        if len(np.unique(y_binary)) > 1:
            mal_proba = y_proba[:, mal_idx]
            fpr_arr, tpr_arr, _ = roc_curve(y_binary, mal_proba)
            mask = tpr_arr >= fixed_recall
            metrics[f"{p}fpr_at_recall_{int(fixed_recall*100)}"] = float(fpr_arr[mask][0]) if mask.any() else float("nan")
        else:
            metrics[f"{p}fpr_at_recall_{int(fixed_recall*100)}"] = float("nan")
    except Exception as exc:
        logger.warning("FPR@Recall computation failed: %s", exc)
        metrics[f"{p}fpr_at_recall_{int(fixed_recall*100)}"] = float("nan")

    # ── Log-loss (calibration quality) ───────────────────────────────────────
    try:
        metrics[f"{p}log_loss"] = float(log_loss(y_true_enc, y_proba, labels=classes))
    except Exception:
        metrics[f"{p}log_loss"] = float("nan")

    # ── Latency ──────────────────────────────────────────────────────────────
    metrics[f"{p}latency_ms_per_conn"] = round(latency_ms, 4)

    return metrics


def compute_calibration_metrics(
    y_true_enc: np.ndarray,
    y_proba: np.ndarray,
    class_index: int = 1,  # malicious in XGB ordering
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) and reliability diagram data.

    Parameters
    ----------
    y_true_enc  : Encoded ground truth labels.
    y_proba     : Probability matrix (n_samples, n_classes).
    class_index : Class to evaluate calibration for (default = malicious).
    n_bins      : Number of calibration bins.

    Returns
    -------
    dict with 'ece', 'fraction_of_positives', 'mean_predicted_value' arrays.
    """
    y_binary = (y_true_enc == class_index).astype(int)
    prob_pos = y_proba[:, class_index]

    try:
        fraction_of_pos, mean_pred_val = calibration_curve(
            y_binary, prob_pos, n_bins=n_bins, strategy="uniform"
        )
        # ECE = weighted mean |fraction_of_positives - mean_predicted_value|
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n = len(y_binary)
        for j in range(n_bins):
            mask = (prob_pos >= bin_edges[j]) & (prob_pos < bin_edges[j + 1])
            if mask.sum() == 0:
                continue
            acc_bin = y_binary[mask].mean()
            conf_bin = prob_pos[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    except Exception as exc:
        logger.warning("Calibration computation failed: %s", exc)
        fraction_of_pos = np.array([])
        mean_pred_val = np.array([])
        ece = float("nan")

    return {
        "ece": float(ece),
        "fraction_of_positives": fraction_of_pos.tolist(),
        "mean_predicted_value": mean_pred_val.tolist(),
    }


def compute_fused_metrics(
    y_true_str: np.ndarray,
    fused_confidence: np.ndarray,
    decisions: list[str],
    suspicious_threshold: float,
    malicious_threshold: float,
    prefix: str = "fused_",
) -> dict[str, Any]:
    """
    Metrics for the full Beta-Binomial fused pipeline output.

    Parameters
    ----------
    y_true_str          : Ground-truth string labels.
    fused_confidence    : Array of fused confidence scores in [0, 1].
    decisions           : Decision strings (Benign/Suspicious/Malicious).
    suspicious_threshold: Configured suspicious threshold.
    malicious_threshold : Configured malicious threshold.
    prefix              : Key prefix for output dict.

    Returns
    -------
    dict of metric_name → value.
    """
    p = prefix
    metrics: dict[str, Any] = {}

    # Map decisions to encoded predictions (using LABEL_CLASSES semantics)
    decision_to_enc = {"Benign": 0, "Suspicious": 2, "Malicious": 1}  # XGB encoding
    y_pred_enc = np.array([decision_to_enc.get(d, 0) for d in decisions])
    y_true_enc = _encode_labels(y_true_str)

    metrics[f"{p}accuracy"] = float(accuracy_score(y_true_enc, y_pred_enc))
    metrics[f"{p}f1_macro"] = float(f1_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}precision_macro"] = float(precision_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}recall_macro"] = float(recall_score(y_true_enc, y_pred_enc, average="macro", zero_division=0))
    metrics[f"{p}mcc"] = float(matthews_corrcoef(y_true_enc, y_pred_enc))

    # Confidence score statistics
    metrics[f"{p}confidence_mean"] = float(np.mean(fused_confidence))
    metrics[f"{p}confidence_std"] = float(np.std(fused_confidence))
    metrics[f"{p}confidence_p25"] = float(np.percentile(fused_confidence, 25))
    metrics[f"{p}confidence_p75"] = float(np.percentile(fused_confidence, 75))

    # Decision distribution
    dec_counts = {d: decisions.count(d) for d in ["Benign", "Suspicious", "Malicious"]}
    n_total = len(decisions)
    for dec, cnt in dec_counts.items():
        metrics[f"{p}pct_{dec.lower()}"] = round(100 * cnt / max(n_total, 1), 2)

    # Threshold parameters
    metrics[f"{p}suspicious_threshold"] = suspicious_threshold
    metrics[f"{p}malicious_threshold"] = malicious_threshold

    return metrics


def compute_tier2_metrics(
    y_true_str: np.ndarray,
    anomaly_scores: np.ndarray,
    prefix: str = "tier2_",
) -> dict[str, Any]:
    """
    Tier-2 BGMM anomaly score metrics.

    Parameters
    ----------
    y_true_str    : Ground-truth string labels.
    anomaly_scores: BGMM anomaly scores in [0, 1].
    prefix        : Key prefix for output dict.

    Returns
    -------
    dict of metric_name → value.
    """
    p = prefix
    metrics: dict[str, Any] = {}

    # Binary: malicious = 1, rest = 0
    y_binary = (y_true_str == "malicious").astype(int)

    metrics[f"{p}anomaly_score_mean"] = float(np.mean(anomaly_scores))
    metrics[f"{p}anomaly_score_std"] = float(np.std(anomaly_scores))
    metrics[f"{p}anomaly_score_p90"] = float(np.percentile(anomaly_scores, 90))

    try:
        if len(np.unique(y_binary)) > 1:
            metrics[f"{p}roc_auc"] = float(roc_auc_score(y_binary, anomaly_scores))
            metrics[f"{p}pr_auc"] = float(average_precision_score(y_binary, anomaly_scores))
        else:
            metrics[f"{p}roc_auc"] = float("nan")
            metrics[f"{p}pr_auc"] = float("nan")
    except Exception:
        metrics[f"{p}roc_auc"] = float("nan")
        metrics[f"{p}pr_auc"] = float("nan")

    # Mean anomaly score per class (discriminative ability)
    for cls in LABEL_CLASSES:
        mask = y_true_str == cls
        if mask.sum() > 0:
            metrics[f"{p}mean_score_{cls}"] = float(np.mean(anomaly_scores[mask]))
        else:
            metrics[f"{p}mean_score_{cls}"] = float("nan")

    return metrics


def threshold_sensitivity_analysis(
    y_true_str: np.ndarray,
    fused_confidence: np.ndarray,
    threshold_pairs: list[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """
    Sweep (suspicious_threshold, malicious_threshold) pairs and compute
    precision, recall, F1 for the malicious detection task.

    Returns a DataFrame with one row per threshold pair.
    """
    if threshold_pairs is None:
        threshold_pairs = [
            (t_s, t_m)
            for t_s in np.arange(0.30, 0.50, 0.03)
            for t_m in np.arange(0.45, 0.65, 0.03)
            if t_s < t_m
        ]

    y_binary = (y_true_str == "malicious").astype(int)
    rows = []

    for t_s, t_m in threshold_pairs:
        y_pred = (fused_confidence >= t_s).astype(int)
        tp = int(((y_pred == 1) & (y_binary == 1)).sum())
        fp = int(((y_pred == 1) & (y_binary == 0)).sum())
        fn = int(((y_pred == 0) & (y_binary == 1)).sum())
        tn = int(((y_pred == 0) & (y_binary == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rows.append({
            "suspicious_threshold": round(t_s, 3),
            "malicious_threshold": round(t_m, 3),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })

    return pd.DataFrame(rows)


def measure_latency(
    model_callable,
    X: pd.DataFrame,
    n_warmup: int = 50,
    n_repeats: int = 5,
) -> dict[str, float]:
    """
    Measure inference latency with warmup and multiple repeats.

    Parameters
    ----------
    model_callable : Callable that accepts X and returns predictions.
    X              : Feature DataFrame.
    n_warmup       : Number of warmup calls (discarded).
    n_repeats      : Number of timing repeats.

    Returns
    -------
    dict with mean_ms, std_ms, min_ms, max_ms, throughput_conns_per_sec.
    """
    X_warm = X.iloc[:min(n_warmup, len(X))]
    for _ in range(3):
        _ = model_callable(X_warm)

    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = model_callable(X)
        times.append((time.perf_counter() - t0) * 1000 / len(X))

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "throughput_conns_per_sec": float(1000.0 / max(np.mean(times), 1e-6)),
    }


def build_summary_table(all_results: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Assemble a clean summary DataFrame from a list of metric dicts.
    One row per experiment variant. NaN-fills missing keys.
    """
    df = pd.DataFrame(all_results)
    # Round all float columns
    float_cols = df.select_dtypes(include=[float]).columns
    df[float_cols] = df[float_cols].round(4)
    return df
