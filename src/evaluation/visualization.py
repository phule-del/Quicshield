"""
Visualization Engine — src/evaluation/visualization.py

Generates all publication-quality figures (300 DPI PNG) for the
QuicShield experimental evaluation section.

Figure inventory:
  Fig 01 — Grouped bar: F1 macro + ROC-AUC by variant (A/B/C/D)
  Fig 02 — ROC curve overlay (malicious vs rest, all variants)
  Fig 03 — Precision-Recall curve overlay (malicious, all variants)
  Fig 04 — Normalized confusion matrix grid (2×2, A/B/C/D)
  Fig 05 — XGBoost feature importance (gain) — 4-panel grid
  Fig 06 — Latency vs F1 scatter (accuracy-speed tradeoff)
  Fig 07 — BGMM anomaly score distribution (KDE, 3-class overlay)
  Fig 08 — Calibration reliability diagram (Tier-1, malicious class)
  Fig 09 — Confidence score distribution histogram (fused pipeline)
  Fig 10 — Threshold sensitivity heatmap (F1 vs susp/mal thresholds)
  Fig 11 — Per-class ROC AUC comparison (3-class, bar chart)
  Fig 12 — Feature correlation heatmap (numerical features, top-20)

All figures use a consistent, publication-grade style:
  - Dark background with white grid ("dark_background" mpl style)
  - Colorblind-safe palette (ColorBrewer)
  - 300 DPI, tight layout, descriptive filenames
  - Axes labels font size 13, titles 14, annotations 10
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Shared style constants ────────────────────────────────────────────────────
DPI = 300
STYLE = "seaborn-v0_8-whitegrid"   # seaborn-whitegrid alias for mpl ≥ 3.6

# ColorBrewer-derived, colorblind-safe palette
PALETTE = {
    "benign":     "#2196F3",   # blue
    "suspicious": "#FF9800",   # amber
    "malicious":  "#F44336",   # red
    "A":          "#4C72B0",
    "B":          "#DD8452",
    "C":          "#55A868",
    "D":          "#C44E52",
    "D_fused":    "#8172B2",
    "accent":     "#9C27B0",
    "neutral":    "#607D8B",
}

VARIANT_LABELS = {
    "A": "Model A (Fingerprint)",
    "B": "Model B (Behavior)",
    "C": "Model C (FP + BEH)",
    "D": "Model D (Full, T1)",
    "D_fused": "Model D (Fused)",
}

XGB_CLASS_ORDER = ["benign", "malicious", "suspicious"]
LABEL_CLASSES = ["benign", "suspicious", "malicious"]


def _setup_style():
    """Apply consistent style and font settings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.style.use(STYLE)
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass   # use default

    # Try importing a clean font
    try:
        from matplotlib import font_manager
        font_manager.fontManager.addfont.__doc__  # probe
    except Exception:
        pass

    return plt


def _save(fig, path: Path, tight: bool = True) -> None:
    """Save figure at DPI=300 and close it."""
    if tight:
        fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Saved figure: %s", path)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 01 — Grouped bar: F1 macro + ROC-AUC by variant
# ══════════════════════════════════════════════════════════════════════════════

def fig01_grouped_bar_f1_auc(
    metrics_df: pd.DataFrame,
    figures_dir: Path,
    variants: list[str] | None = None,
) -> None:
    """Grouped bar chart — F1 macro and ROC-AUC macro for each variant."""
    plt = _setup_style()
    variants = variants or ["A", "B", "C", "D"]
    df = metrics_df[metrics_df["variant"].isin(variants)].set_index("variant").reindex(variants)

    x = np.arange(len(variants))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    colors = [PALETTE.get(v, PALETTE["neutral"]) for v in variants]
    bars1 = ax.bar(x - width / 2, df["f1_macro"].fillna(0), width,
                   label="F1 Macro", color=colors, alpha=0.90, edgecolor="white", linewidth=0.6)
    bars2 = ax.bar(x + width / 2, df["roc_auc_macro"].fillna(0), width,
                   label="ROC-AUC Macro", color=colors, alpha=0.50,
                   edgecolor="black", linewidth=0.8, hatch="///")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        if not (isinstance(h, float) and np.isnan(h)) and h > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Model Variant", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("QuicShield Ablation Study\nF1 Macro and ROC-AUC by Feature Group", fontsize=14, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], fontsize=10)
    ax.set_ylim(0, 1.13)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig01_grouped_bar_f1_auc.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 02 — ROC curve overlay
# ══════════════════════════════════════════════════════════════════════════════

def fig02_roc_curve_overlay(
    variant_artifacts: dict[str, dict],
    figures_dir: Path,
) -> None:
    """ROC curve overlay — malicious-vs-rest for all variants."""
    from sklearn.metrics import roc_curve, roc_auc_score

    plt = _setup_style()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Chance level (AUC=0.500)", alpha=0.6)

    mal_idx_xgb = XGB_CLASS_ORDER.index("malicious")

    for variant in ["A", "B", "C", "D"]:
        arts = variant_artifacts.get(variant)
        if arts is None:
            continue
        try:
            y_true_enc = arts["y_true_enc"]
            y_proba = arts["y_proba"]
            y_binary = (y_true_enc == mal_idx_xgb).astype(int)
            if len(np.unique(y_binary)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_binary, y_proba[:, mal_idx_xgb])
            auc_val = np.trapz(tpr, fpr)
            ax.plot(fpr, tpr, color=PALETTE[variant], lw=2.5,
                    label=f"{VARIANT_LABELS[variant]} (AUC={auc_val:.3f})")
        except Exception as exc:
            logger.warning("ROC fig02 failed for %s: %s", variant, exc)

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=13)
    ax.set_title("ROC Curve — Malicious Traffic Detection\nAll Model Variants", fontsize=14, pad=12)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig02_roc_curve_overlay.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 03 — Precision-Recall curve overlay
# ══════════════════════════════════════════════════════════════════════════════

def fig03_pr_curve_overlay(
    variant_artifacts: dict[str, dict],
    figures_dir: Path,
) -> None:
    """Precision-Recall curve overlay — malicious class, all variants."""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    plt = _setup_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    mal_idx_xgb = XGB_CLASS_ORDER.index("malicious")

    for variant in ["A", "B", "C", "D"]:
        arts = variant_artifacts.get(variant)
        if arts is None:
            continue
        try:
            y_true_enc = arts["y_true_enc"]
            y_proba = arts["y_proba"]
            y_binary = (y_true_enc == mal_idx_xgb).astype(int)
            if len(np.unique(y_binary)) < 2:
                continue
            precision, recall, _ = precision_recall_curve(y_binary, y_proba[:, mal_idx_xgb])
            pr_auc = average_precision_score(y_binary, y_proba[:, mal_idx_xgb])
            ax.plot(recall, precision, color=PALETTE[variant], lw=2.5,
                    label=f"{VARIANT_LABELS[variant]} (AP={pr_auc:.3f})")
        except Exception as exc:
            logger.warning("PR fig03 failed for %s: %s", variant, exc)

    # Baseline: random classifier
    mal_frac = 0.10  # approx malicious fraction
    ax.axhline(mal_frac, linestyle="--", color="gray", lw=1.2,
               label=f"No-skill baseline ({mal_frac:.2f})", alpha=0.7)

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curve — Malicious Class\nAll Model Variants", fontsize=14, pad=12)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0.0, 1.05])
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig03_pr_curve_overlay.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 04 — Normalized confusion matrix grid
# ══════════════════════════════════════════════════════════════════════════════

def fig04_confusion_matrix_grid(
    variant_artifacts: dict[str, dict],
    figures_dir: Path,
) -> None:
    """2×2 grid of normalized confusion matrices (A, B, C, D)."""
    from sklearn.metrics import confusion_matrix as sk_cm

    try:
        import seaborn as sns
    except ImportError:
        sns = None

    plt = _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    display_labels = XGB_CLASS_ORDER  # alphabetical: benign, malicious, suspicious

    for i, variant in enumerate(["A", "B", "C", "D"]):
        ax = axes[i]
        arts = variant_artifacts.get(variant)
        if arts is None:
            ax.set_visible(False)
            continue
        try:
            cm = sk_cm(arts["y_true_enc"], arts["y_pred_enc"],
                       labels=list(range(len(XGB_CLASS_ORDER))))
            cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
            if sns is not None:
                sns.heatmap(
                    cm_norm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=display_labels, yticklabels=display_labels,
                    ax=ax, vmin=0, vmax=1, cbar=(i == 3),
                    linewidths=0.5, linecolor="lightgray",
                    annot_kws={"size": 11, "weight": "bold"},
                )
            else:
                im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
                for r in range(cm_norm.shape[0]):
                    for c in range(cm_norm.shape[1]):
                        ax.text(c, r, f"{cm_norm[r, c]:.2f}", ha="center", va="center", fontsize=10)
                ax.set_xticks(range(len(display_labels)))
                ax.set_xticklabels(display_labels)
                ax.set_yticks(range(len(display_labels)))
                ax.set_yticklabels(display_labels)

            ax.set_title(f"{VARIANT_LABELS[variant]}", fontsize=11, pad=8)
            ax.set_ylabel("True Label", fontsize=10)
            ax.set_xlabel("Predicted Label", fontsize=10)
        except Exception as exc:
            logger.warning("CM fig04 failed for %s: %s", variant, exc)
            ax.set_visible(False)

    fig.suptitle("Normalized Confusion Matrices — All Model Variants\n"
                 "(Row-normalized: each cell = fraction of true class predicted as column class)",
                 fontsize=13, y=1.01)

    _save(fig, figures_dir / "fig04_confusion_matrix_grid.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 05 — Feature importance (XGBoost gain) — 4-panel
# ══════════════════════════════════════════════════════════════════════════════

def fig05_feature_importance_grid(
    variant_artifacts: dict[str, dict],
    figures_dir: Path,
    top_n: int = 15,
) -> None:
    """4-panel feature importance (XGBoost gain), one panel per variant."""
    plt = _setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(22, 8))

    for i, variant in enumerate(["A", "B", "C", "D"]):
        ax = axes[i]
        arts = variant_artifacts.get(variant)
        if arts is None:
            ax.text(0.5, 0.5, "Unavailable", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="gray")
            ax.set_title(f"Model {variant}")
            continue
        try:
            model = arts["model"]
            feature_names = arts["feature_names"]
            raw_model = model.model
            booster = raw_model.get_booster()
            imp = booster.get_score(importance_type="gain")

            # Map feature names
            scores = np.array([
                imp.get(f"f{j}", imp.get(fn, 0.0))
                for j, fn in enumerate(feature_names)
            ], dtype=float)

            if scores.max() > 0:
                scores = scores / scores.max()

            top_idx = np.argsort(scores)[::-1][:top_n]
            top_names = [feature_names[j] if j < len(feature_names) else f"f{j}" for j in top_idx]
            top_vals = scores[top_idx]

            bars = ax.barh(
                range(len(top_idx)),
                top_vals[::-1],
                color=PALETTE.get(variant, PALETTE["neutral"]),
                alpha=0.88, edgecolor="white", linewidth=0.4,
            )
            ax.set_yticks(range(len(top_idx)))
            ax.set_yticklabels(top_names[::-1], fontsize=7.5)
            ax.set_xlabel("Normalised Gain", fontsize=9)
            ax.set_title(f"Model {variant}\n({VARIANT_LABELS[variant].split('(')[1].rstrip(')')})",
                         fontsize=10, pad=6)
            ax.set_xlim(0, 1.05)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        except Exception as exc:
            logger.warning("Feature importance fig05 failed for %s: %s", variant, exc)
            ax.text(0.5, 0.5, "Importance\nunavailable", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")
            ax.set_title(f"Model {variant}")

    fig.suptitle("XGBoost Feature Importances (Normalised Gain)\nAll Model Variants",
                 fontsize=13, y=1.02)

    _save(fig, figures_dir / "fig05_feature_importance_grid.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 06 — Latency vs F1 scatter
# ══════════════════════════════════════════════════════════════════════════════

def fig06_latency_vs_f1_scatter(
    metrics_df: pd.DataFrame,
    figures_dir: Path,
    variants: list[str] | None = None,
) -> None:
    """Latency vs F1 scatter — accuracy-speed tradeoff."""
    plt = _setup_style()
    variants = variants or ["A", "B", "C", "D"]
    df = metrics_df[metrics_df["variant"].isin(variants)].set_index("variant")

    fig, ax = plt.subplots(figsize=(9, 6))

    for v in variants:
        if v not in df.index:
            continue
        row = df.loc[v]
        lat = row.get("latency_ms_per_conn", np.nan)
        f1 = row.get("f1_macro", np.nan)
        if any(np.isnan(x) for x in [lat, f1]):
            continue
        ax.scatter(lat, f1, s=200, color=PALETTE.get(v, PALETTE["neutral"]),
                   zorder=5, edgecolors="white", linewidths=1.5,
                   label=VARIANT_LABELS.get(v, v))
        ax.annotate(
            f"  {v}  ({lat:.3f} ms, F1={f1:.3f})",
            (lat, f1), fontsize=9, color=PALETTE.get(v, "black"),
            fontweight="bold", va="center",
        )

    ax.set_xlabel("Mean Inference Latency per Connection (ms)", fontsize=13)
    ax.set_ylabel("F1 Score (Macro)", fontsize=13)
    ax.set_title("Accuracy vs. Real-Time Feasibility\nAll Model Variants", fontsize=14, pad=12)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.9)
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig06_latency_vs_f1_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 07 — BGMM anomaly score distribution (KDE by class)
# ══════════════════════════════════════════════════════════════════════════════

def fig07_bgmm_anomaly_distribution(
    y_true_str: np.ndarray,
    anomaly_scores: np.ndarray,
    figures_dir: Path,
) -> None:
    """KDE plot of BGMM anomaly scores, split by true class label."""
    plt = _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    try:
        from scipy.stats import gaussian_kde
        x_grid = np.linspace(0, 1, 400)
        for cls in LABEL_CLASSES:
            mask = y_true_str == cls
            if mask.sum() < 2:
                continue
            scores_cls = anomaly_scores[mask]
            kde = gaussian_kde(scores_cls, bw_method="scott")
            ax.plot(x_grid, kde(x_grid), lw=2.5, color=PALETTE[cls], label=cls.capitalize())
            ax.fill_between(x_grid, kde(x_grid), alpha=0.18, color=PALETTE[cls])
    except ImportError:
        # Fallback: histogram
        bins = np.linspace(0, 1, 30)
        for cls in LABEL_CLASSES:
            mask = y_true_str == cls
            if mask.sum() < 2:
                continue
            ax.hist(anomaly_scores[mask], bins=bins, density=True,
                    alpha=0.45, color=PALETTE[cls], label=cls.capitalize(), edgecolor="white")

    ax.set_xlabel("BGMM Anomaly Score", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("Tier-2 BGMM Anomaly Score Distribution\nby Ground-Truth Traffic Class",
                 fontsize=14, pad=12)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.set_xlim(0, 1)
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig07_bgmm_anomaly_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 08 — Calibration reliability diagram
# ══════════════════════════════════════════════════════════════════════════════

def fig08_calibration_reliability(
    y_true_enc: np.ndarray,
    y_proba: np.ndarray,
    figures_dir: Path,
    class_index: int = 1,  # malicious in XGB ordering
    n_bins: int = 10,
    ece: float | None = None,
) -> None:
    """Reliability (calibration) diagram for the malicious class probability."""
    from sklearn.calibration import calibration_curve

    plt = _setup_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration", alpha=0.7)

    y_binary = (y_true_enc == class_index).astype(int)
    prob_pos = y_proba[:, class_index]

    try:
        frac_pos, mean_pred = calibration_curve(y_binary, prob_pos, n_bins=n_bins, strategy="uniform")
        ece_label = f" (ECE={ece:.4f})" if ece is not None else ""
        ax.plot(mean_pred, frac_pos, "s-", color=PALETTE["malicious"], lw=2, markersize=8,
                label=f"QuicShield Tier-1 (malicious){ece_label}")
        ax.fill_between(mean_pred, frac_pos, mean_pred,
                        where=(frac_pos < mean_pred), alpha=0.15, color="red", label="Under-confident")
        ax.fill_between(mean_pred, frac_pos, mean_pred,
                        where=(frac_pos >= mean_pred), alpha=0.15, color="green", label="Over-confident")
    except Exception as exc:
        logger.warning("Calibration curve failed: %s", exc)
        ax.text(0.5, 0.5, "Calibration data unavailable",
                ha="center", va="center", transform=ax.transAxes, fontsize=11, color="gray")

    ax.set_xlabel("Mean Predicted Probability", fontsize=13)
    ax.set_ylabel("Fraction of Positives", fontsize=13)
    ax.set_title("Reliability Diagram — Tier-1 XGBoost\nMalicious Class Probability Calibration",
                 fontsize=14, pad=12)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig08_calibration_reliability.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 09 — Fused confidence score distribution
# ══════════════════════════════════════════════════════════════════════════════

def fig09_confidence_distribution(
    y_true_str: np.ndarray,
    fused_confidence: np.ndarray,
    figures_dir: Path,
    suspicious_threshold: float = 0.37,
    malicious_threshold: float = 0.48,
) -> None:
    """Histogram of fused confidence scores, colored by true class, with threshold lines."""
    plt = _setup_style()
    fig, ax = plt.subplots(figsize=(11, 6))

    bins = np.linspace(0, 1, 50)
    for cls in LABEL_CLASSES:
        mask = y_true_str == cls
        if mask.sum() < 2:
            continue
        ax.hist(fused_confidence[mask], bins=bins, density=True,
                alpha=0.50, color=PALETTE[cls], label=f"{cls.capitalize()} (n={mask.sum()})",
                edgecolor="white", linewidth=0.3)

    # Threshold lines
    ax.axvline(suspicious_threshold, color="#FF9800", lw=2.0, linestyle="--",
               label=f"Suspicious threshold ({suspicious_threshold})")
    ax.axvline(malicious_threshold, color="#F44336", lw=2.0, linestyle="-.",
               label=f"Malicious threshold ({malicious_threshold})")

    # Region shading
    ax.axvspan(0, suspicious_threshold, alpha=0.05, color="green")
    ax.axvspan(suspicious_threshold, malicious_threshold, alpha=0.05, color="orange")
    ax.axvspan(malicious_threshold, 1, alpha=0.05, color="red")

    # Region labels
    ax.text((0 + suspicious_threshold) / 2, ax.get_ylim()[1] * 0.92,
            "Benign\nZone", ha="center", fontsize=9, color="green", alpha=0.8)
    ax.text((suspicious_threshold + malicious_threshold) / 2, ax.get_ylim()[1] * 0.92,
            "Suspicious\nZone", ha="center", fontsize=9, color="darkorange", alpha=0.8)
    ax.text((malicious_threshold + 1) / 2, ax.get_ylim()[1] * 0.92,
            "Malicious\nZone", ha="center", fontsize=9, color="red", alpha=0.8)

    ax.set_xlabel("Fused Confidence Score (Beta-Binomial)", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("Fused Confidence Score Distribution\nBeta-Binomial Fusion Layer — QuicShield",
                 fontsize=14, pad=12)
    ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
    ax.set_xlim(0, 1)
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig09_confidence_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 10 — Threshold sensitivity heatmap
# ══════════════════════════════════════════════════════════════════════════════

def fig10_threshold_sensitivity_heatmap(
    sensitivity_df: pd.DataFrame,
    figures_dir: Path,
    metric: str = "f1",
) -> None:
    """Heatmap of F1 (or precision/recall) over suspicious×malicious threshold grid."""
    try:
        import seaborn as sns
    except ImportError:
        sns = None

    plt = _setup_style()

    try:
        pivot = sensitivity_df.pivot_table(
            index="suspicious_threshold",
            columns="malicious_threshold",
            values=metric,
            aggfunc="mean",
        )
    except Exception as exc:
        logger.warning("Threshold heatmap pivot failed: %s", exc)
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    if sns is not None:
        sns.heatmap(
            pivot, annot=True, fmt=".3f", cmap="YlOrRd",
            ax=ax, linewidths=0.3, linecolor="lightgray",
            annot_kws={"size": 8},
            cbar_kws={"label": f"Malicious {metric.upper()} Score"},
        )
    else:
        im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
        plt.colorbar(im, ax=ax, label=f"Malicious {metric.upper()} Score")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{c:.3f}" for c in pivot.columns], rotation=45, fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{r:.3f}" for r in pivot.index], fontsize=8)

    ax.set_xlabel("Malicious Threshold", fontsize=12)
    ax.set_ylabel("Suspicious Threshold", fontsize=12)
    ax.set_title(f"Threshold Sensitivity Analysis\nMalicious {metric.upper()} Score "
                 f"vs. Decision Thresholds", fontsize=14, pad=12)

    _save(fig, figures_dir / "fig10_threshold_sensitivity_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 11 — Per-class ROC-AUC comparison (grouped bar)
# ══════════════════════════════════════════════════════════════════════════════

def fig11_per_class_roc_auc(
    metrics_df: pd.DataFrame,
    figures_dir: Path,
    variants: list[str] | None = None,
) -> None:
    """Grouped bar — per-class ROC-AUC (benign, malicious, suspicious) for each variant."""
    plt = _setup_style()
    variants = variants or ["A", "B", "C", "D"]
    df = metrics_df[metrics_df["variant"].isin(variants)].set_index("variant").reindex(variants)

    classes_in_xgb_order = ["benign", "malicious", "suspicious"]
    x = np.arange(len(variants))
    n_cls = len(classes_in_xgb_order)
    width = 0.22

    fig, ax = plt.subplots(figsize=(12, 6))
    cls_colors = [PALETTE["benign"], PALETTE["malicious"], PALETTE["suspicious"]]

    for j, cls in enumerate(classes_in_xgb_order):
        col = f"roc_auc_{cls}"
        vals = df[col].fillna(0).values if col in df.columns else np.zeros(len(variants))
        offsets = x + (j - (n_cls - 1) / 2) * width
        bars = ax.bar(offsets, vals, width,
                      label=f"{cls.capitalize()}", color=cls_colors[j], alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xlabel("Model Variant", fontsize=13)
    ax.set_ylabel("ROC-AUC (OVR)", fontsize=13)
    ax.set_title("Per-Class ROC-AUC Comparison\nOne-vs-Rest, All Variants", fontsize=14, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, figures_dir / "fig11_per_class_roc_auc.png")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 12 — Feature correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════

def fig12_feature_correlation_heatmap(
    X: pd.DataFrame,
    figures_dir: Path,
    top_n: int = 20,
) -> None:
    """Spearman correlation heatmap of the top-N most variable features."""
    try:
        import seaborn as sns
    except ImportError:
        sns = None

    plt = _setup_style()

    # Select top_n features by variance
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    variances = X[numeric_cols].var().sort_values(ascending=False)
    top_cols = variances.head(top_n).index.tolist()
    corr = X[top_cols].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(14, 12))
    if sns is not None:
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask, cmap="coolwarm", center=0,
            ax=ax, annot=False, linewidths=0.3, linecolor="lightgray",
            vmin=-1, vmax=1, square=True,
            cbar_kws={"label": "Spearman ρ", "shrink": 0.8},
        )
    else:
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, label="Spearman ρ")
        ax.set_xticks(range(len(top_cols)))
        ax.set_xticklabels(top_cols, rotation=90, fontsize=7)
        ax.set_yticks(range(len(top_cols)))
        ax.set_yticklabels(top_cols, fontsize=7)

    ax.set_title(
        f"Spearman Feature Correlation Heatmap\nTop-{top_n} Features by Variance "
        f"(lower triangle only)", fontsize=13, pad=12
    )
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    ax.tick_params(axis="y", labelsize=8)

    _save(fig, figures_dir / "fig12_feature_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Master dispatcher
# ══════════════════════════════════════════════════════════════════════════════

def generate_all_figures(
    metrics_df: pd.DataFrame,
    variant_artifacts: dict[str, dict],
    X_test: pd.DataFrame,
    y_true_str: np.ndarray,
    fused_confidence: np.ndarray,
    anomaly_scores: np.ndarray,
    y_true_enc_d: np.ndarray,
    y_proba_d: np.ndarray,
    sensitivity_df: pd.DataFrame,
    figures_dir: Path,
    suspicious_threshold: float = 0.37,
    malicious_threshold: float = 0.48,
    ece: float | None = None,
) -> None:
    """
    Generate all 12 publication-quality figures in one call.

    Parameters correspond to the outputs produced by the EvaluationOrchestrator.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating all evaluation figures → %s", figures_dir)

    _safe(fig01_grouped_bar_f1_auc, metrics_df, figures_dir)
    _safe(fig02_roc_curve_overlay, variant_artifacts, figures_dir)
    _safe(fig03_pr_curve_overlay, variant_artifacts, figures_dir)
    _safe(fig04_confusion_matrix_grid, variant_artifacts, figures_dir)
    _safe(fig05_feature_importance_grid, variant_artifacts, figures_dir)
    _safe(fig06_latency_vs_f1_scatter, metrics_df, figures_dir)
    _safe(fig07_bgmm_anomaly_distribution, y_true_str, anomaly_scores, figures_dir)
    _safe(fig08_calibration_reliability, y_true_enc_d, y_proba_d, figures_dir,
          ece=ece)
    _safe(fig09_confidence_distribution, y_true_str, fused_confidence, figures_dir,
          suspicious_threshold=suspicious_threshold,
          malicious_threshold=malicious_threshold)
    _safe(fig10_threshold_sensitivity_heatmap, sensitivity_df, figures_dir)
    _safe(fig11_per_class_roc_auc, metrics_df, figures_dir)
    _safe(fig12_feature_correlation_heatmap, X_test, figures_dir)

    logger.info("All 12 figures generated.")


def _safe(fn, *args, **kwargs) -> None:
    """Call fn with args/kwargs; log warning on failure but don't abort."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("Figure generation failed (%s): %s", fn.__name__, exc)
