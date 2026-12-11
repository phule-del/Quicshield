"""
Ablation Study Runner — src/ablation/run_ablation.py

Trains and evaluates Models A/B/C/D on the same fixed train/val/test split.
Writes ablation_metrics.csv and individual model artifacts.

Models:
  A — fingerprint features only
  B — behavior features only
  C — fingerprint + behavior
  D — full pipeline (all three groups)

Each variant trains its own Tier-1 XGBoost and Tier-2 BGMM using the
same feature subset pulled from feature_registry.py — never manual lists.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize

# Add src to path for absolute imports when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from features.feature_registry import get_feature_names
from models.tier1_xgboost import Tier1XGBoost, LABEL_CLASSES
from models.tier2_bgmm import Tier2BGMM
from models.beta_binomial_fusion import BetaBinomialFusion
from models.decision_policy import DecisionPolicy

logger = logging.getLogger(__name__)

# ── Variant definitions (mirrors config.yaml but used directly for clarity) ──
VARIANTS: dict[str, list[str]] = {
    "A": ["fingerprint"],
    "B": ["behavior"],
    "C": ["fingerprint", "behavior"],
    "D": ["fingerprint", "behavior", "network_context"],
}


def load_and_split_data(
    config: dict[str, Any],
    feature_df: pd.DataFrame,
    labels: np.ndarray,
) -> dict[str, Any]:
    """
    Create the fixed stratified train/val/test split and persist indices.
    Returns a dict with X_train, X_val, X_test, y_train, y_val, y_test.
    The split is loaded from split_indices.json if it already exists,
    guaranteeing identical splits across all ablation runs.
    """
    paths = config["paths"]
    seed = config.get("random_seed", 42)
    tier1_cfg = config.get("tier1", {})
    train_r = tier1_cfg.get("train_ratio", 0.60)
    val_r = tier1_cfg.get("val_ratio", 0.20)

    split_path = Path(paths["split_indices"])

    if split_path.exists():
        logger.info("Loading existing split indices from %s", split_path)
        with open(split_path) as fh:
            indices = json.load(fh)
        train_idx = indices["train"]
        val_idx = indices["val"]
        test_idx = indices["test"]
    else:
        logger.info("Creating new stratified split (seed=%d)", seed)
        n = len(feature_df)
        all_idx = np.arange(n)

        # Encode labels if needed
        le = LabelEncoder()
        y_enc = le.fit_transform(labels)

        # Split off test set first
        train_val_idx, test_idx_arr = train_test_split(
            all_idx, test_size=1 - train_r - val_r, random_state=seed, stratify=y_enc
        )
        val_size_adj = val_r / (train_r + val_r)
        train_idx_arr, val_idx_arr = train_test_split(
            train_val_idx,
            test_size=val_size_adj,
            random_state=seed,
            stratify=y_enc[train_val_idx],
        )
        train_idx = train_idx_arr.tolist()
        val_idx = val_idx_arr.tolist()
        test_idx = test_idx_arr.tolist()

        split_path.parent.mkdir(parents=True, exist_ok=True)
        with open(split_path, "w") as fh:
            json.dump({"train": train_idx, "val": val_idx, "test": test_idx}, fh)
        logger.info("Split saved: train=%d, val=%d, test=%d", len(train_idx), len(val_idx), len(test_idx))

    return {
        "X_train": feature_df.iloc[train_idx],
        "X_val": feature_df.iloc[val_idx],
        "X_test": feature_df.iloc[test_idx],
        "y_train": labels[train_idx],
        "y_val": labels[val_idx],
        "y_test": labels[test_idx],
    }


def _get_variant_features(
    variant: str,
    full_feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select features for a given variant from the full feature DataFrame.
    Uses feature_registry.py exclusively — no manual column lists.
    """
    groups = VARIANTS[variant]
    selected_cols = []
    for group in groups:
        cols = get_feature_names(group)
        available = [c for c in cols if c in full_feature_df.columns]
        selected_cols.extend(available)

    # Deduplicate while preserving order
    seen = set()
    unique_cols = []
    for c in selected_cols:
        if c not in seen:
            unique_cols.append(c)
            seen.add(c)

    logger.debug("Variant %s: %d features selected", variant, len(unique_cols))
    return full_feature_df[unique_cols]


def _encode_labels(labels: np.ndarray) -> np.ndarray:
    """Encode string labels to integer indices."""
    le = LabelEncoder()
    le.fit(LABEL_CLASSES)
    if labels.dtype == object or (len(labels) > 0 and isinstance(labels[0], str)):
        return le.transform(labels)
    return labels.astype(int)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    variant_name: str,
    latency_ms: float,
    fixed_recall: float = 0.90,
) -> dict[str, Any]:
    """
    Compute all ablation metrics for one variant.
    Matches exactly the metric list specified in §7c.
    """
    classes = list(range(len(LABEL_CLASSES)))

    # Per-class and macro F1, Precision, Recall
    metrics: dict[str, Any] = {
        "variant": variant_name,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "latency_ms_per_conn": round(latency_ms, 4),
    }

    # Per-class F1
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0, labels=classes)
    for i, cls in enumerate(LABEL_CLASSES):
        metrics[f"f1_{cls}"] = float(f1_per_class[i]) if i < len(f1_per_class) else 0.0

    # ROC-AUC and PR-AUC (multi-class OVR)
    try:
        y_bin = label_binarize(y_true, classes=classes)
        if y_proba.shape[1] == len(classes):
            metrics["roc_auc_macro"] = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
            metrics["pr_auc_macro"] = float(average_precision_score(y_bin, y_proba, average="macro"))
            for i, cls in enumerate(LABEL_CLASSES):
                metrics[f"roc_auc_{cls}"] = float(roc_auc_score(y_bin[:, i], y_proba[:, i]))
                metrics[f"pr_auc_{cls}"] = float(average_precision_score(y_bin[:, i], y_proba[:, i]))
        else:
            metrics["roc_auc_macro"] = float("nan")
            metrics["pr_auc_macro"] = float("nan")
    except Exception as exc:
        logger.warning("ROC-AUC computation failed: %s", exc)
        metrics["roc_auc_macro"] = float("nan")
        metrics["pr_auc_macro"] = float("nan")

    # FPR @ fixed recall = 0.90 (binary: malicious vs rest)
    try:
        y_binary = (y_true == LABEL_CLASSES.index("malicious")).astype(int)
        if len(np.unique(y_binary)) > 1:
            mal_proba = y_proba[:, LABEL_CLASSES.index("malicious")]
            metrics["fpr_at_recall_90"] = _fpr_at_fixed_recall(y_binary, mal_proba, fixed_recall)
        else:
            metrics["fpr_at_recall_90"] = float("nan")
    except Exception:
        metrics["fpr_at_recall_90"] = float("nan")

    return metrics


def _fpr_at_fixed_recall(y_true_binary: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    """Find FPR at the threshold where recall ≥ target_recall."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true_binary, scores)
    # Find where TPR (recall) >= target
    mask = tpr >= target_recall
    if not mask.any():
        return float("nan")
    return float(fpr[mask][0])


def run_ablation(
    config: dict[str, Any],
    full_feature_df: pd.DataFrame,
    labels: np.ndarray,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Run the full ablation study: train+evaluate Models A, B, C, D.

    Parameters
    ----------
    config         : Master config dict
    full_feature_df: DataFrame with ALL features (the registry filters per variant)
    labels         : Label array aligned with full_feature_df
    output_dir     : Where to save models and metrics (defaults to config paths)

    Returns
    -------
    DataFrame with ablation metrics, one row per variant.
    """
    paths = config["paths"]
    seed = config.get("random_seed", 42)
    fixed_recall = config.get("ablation", {}).get("fixed_recall_threshold", 0.90)

    if output_dir is None:
        output_dir = Path(paths["reports_tables"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Encode labels
    y_encoded = _encode_labels(labels)

    # Fixed split
    split_data = load_and_split_data(config, full_feature_df, y_encoded)

    all_metrics: list[dict[str, Any]] = []
    # Store (y_test, y_pred, y_proba, feature_names, trained_model) per variant
    variant_artifacts: dict[str, dict] = {}

    for variant_name in ["A", "B", "C", "D"]:
        logger.info("=" * 60)
        logger.info("Running ablation variant %s", variant_name)
        logger.info("=" * 60)

        # Get variant-specific features for each split
        X_train_v = _get_variant_features(variant_name, split_data["X_train"])
        X_val_v = _get_variant_features(variant_name, split_data["X_val"])
        X_test_v = _get_variant_features(variant_name, split_data["X_test"])
        y_train = split_data["y_train"]
        y_val = split_data["y_val"]
        y_test = split_data["y_test"]

        # Handle NaN (median imputation)
        X_train_v = _impute_df(X_train_v, fit=True)
        X_val_v = _impute_df(X_val_v)
        X_test_v = _impute_df(X_test_v)

        # ── Tier 1 Training ───────────────────────────────────────────────
        tier1 = Tier1XGBoost(config)
        train_result = tier1.train(X_train_v, y_train, X_val_v, y_val)
        logger.info("Variant %s Tier-1 best CV F1: %.4f", variant_name, train_result["best_cv_f1"])

        # Evaluate
        y_proba = tier1.predict_proba(X_test_v)
        y_pred = np.argmax(y_proba, axis=1)
        latency_ms = tier1.measure_latency(X_test_v)

        # Tier-1-only metrics
        metrics = _compute_metrics(y_test, y_pred, y_proba, variant_name, latency_ms, fixed_recall)
        metrics["tier1_cv_f1"] = train_result["best_cv_f1"]

        # ── Tier 2 (BGMM) — for variant D ────────────────────────────────
        if variant_name == "D":
            try:
                bgmm = Tier2BGMM(config, org_id="ablation")
                # Use behavior+context features for BGMM
                beh_ctx_cols = get_feature_names("behavior") + get_feature_names("network_context")
                beh_ctx_cols = [c for c in beh_ctx_cols if c in X_train_v.columns]

                if beh_ctx_cols:
                    bgmm.fit(X_train_v[beh_ctx_cols])
                    t2_scores = bgmm.score_anomaly(X_test_v[beh_ctx_cols])
                else:
                    t2_scores = np.zeros(len(X_test_v))

                # Fuse Tier-1 + Tier-2
                fusion = BetaBinomialFusion(config)
                fused_scores = fusion.fuse_batch(y_proba, t2_scores)

                # Fused decision
                policy = DecisionPolicy(config)
                fused_decisions_str = policy.decide_batch(fused_scores)
                y_pred_fused = np.array([LABEL_CLASSES.index(d.lower()) for d in fused_decisions_str])

                # Metrics for Tier-1+Tier-2 fused
                fused_metrics = _compute_metrics(
                    y_test, y_pred_fused, y_proba, f"{variant_name}_fused",
                    latency_ms, fixed_recall,
                )
                fused_metrics["note"] = "Tier1+Tier2 fused"
                all_metrics.append(fused_metrics)

                metrics["tier2_applied"] = True
            except Exception as exc:
                logger.warning("BGMM training failed for variant D: %s", exc)
                metrics["tier2_applied"] = False

        all_metrics.append(metrics)
        variant_artifacts[variant_name] = {
            "y_test": y_test,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "feature_names": list(X_test_v.columns),
            "model": tier1,
        }

        # Save model
        model_dir = Path(paths.get("models_dir", "data/processed/models"))
        tier1.save(
            model_dir / f"tier1_variant_{variant_name}.json",
            calibrated_path=model_dir / f"tier1_variant_{variant_name}_calibrated.pkl",
        )

    # Save metrics CSV
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = output_dir / "ablation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("Ablation metrics saved to %s", metrics_path)

    return metrics_df, variant_artifacts


# ── Median imputation helper ────────────────────────────────────────────────
_impute_medians: dict[str, float] = {}


def _impute_df(df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    """Impute NaN values with column medians. fit=True refits the medians."""
    global _impute_medians
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            if fit:
                _impute_medians[col] = float(df[col].median())
            median = _impute_medians.get(col, 0.0)
            df[col] = df[col].fillna(median if not np.isnan(median) else 0.0)
    return df
