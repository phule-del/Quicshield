"""
SHAP Explainability — src/explainability/shap_explainer.py

Provides:
  - TreeExplainer (exact, fast) for the XGBoost Tier-1 model
  - Permutation-importance approximation for the BGMM Tier-2 model
    (labeled clearly as an approximation in all report outputs)
  - Per-alert top-5 feature explanation
  - Summary/beeswarm plots for paper figures
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _get_shap():
    try:
        import shap
        return shap
    except ImportError as e:
        raise ImportError("shap not installed. Run: pip install shap") from e


def _get_matplotlib():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:
        raise ImportError("matplotlib not installed.") from e


class SHAPExplainer:
    """
    SHAP-based explainability for Tier-1 XGBoost.

    Parameters
    ----------
    model        : Trained XGBClassifier or CalibratedClassifierCV.
    feature_names: List of feature names.
    """

    def __init__(self, model: Any, feature_names: list[str]) -> None:
        shap = _get_shap()
        # Unwrap calibrated model if needed
        raw_model = model
        if hasattr(model, "calibrated_classifiers_"):
            # CalibratedClassifierCV — get the underlying estimator
            raw_model = model.calibrated_classifiers_[0].estimator
        elif hasattr(model, "estimator"):
            raw_model = model.estimator

        self.explainer = shap.TreeExplainer(raw_model)
        self.feature_names = feature_names
        self._shap_values: Optional[Any] = None

    def explain(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for a feature matrix.

        Returns
        -------
        SHAP values array. For multi-class XGBoost, shape is
        (n_classes, n_samples, n_features) or (n_samples, n_features, n_classes).
        """
        shap = _get_shap()
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X
        self._shap_values = self.explainer.shap_values(X_arr)
        return self._shap_values

    def top_features(self, shap_values_row: np.ndarray, n: int = 5) -> list[dict[str, Any]]:
        """
        Return top-n contributing features for a single alert.

        Parameters
        ----------
        shap_values_row : SHAP values for a single sample (1D array, one class).
        n               : Number of top features to return.

        Returns
        -------
        List of dicts: [{"feature": name, "shap_value": float, "direction": "+"/"−"}]
        """
        idx = np.argsort(np.abs(shap_values_row))[::-1][:n]
        return [
            {
                "feature": self.feature_names[i] if i < len(self.feature_names) else f"f{i}",
                "shap_value": float(shap_values_row[i]),
                "direction": "+" if shap_values_row[i] > 0 else "−",
            }
            for i in idx
        ]

    def plot_summary(
        self,
        X: pd.DataFrame | np.ndarray,
        output_path: str | Path,
        class_index: int = 2,
        title: str = "SHAP Summary — Malicious class",
        plot_type: str = "beeswarm",
    ) -> None:
        """
        Generate and save a SHAP summary (beeswarm) plot.

        Parameters
        ----------
        X            : Feature matrix (used for feature values coloring).
        output_path  : Where to save the figure (PNG).
        class_index  : Which class to plot (0=benign, 1=suspicious, 2=malicious).
        plot_type    : "beeswarm" or "bar".
        """
        shap = _get_shap()
        plt = _get_matplotlib()

        if isinstance(X, pd.DataFrame):
            X_arr = X
        else:
            X_arr = pd.DataFrame(X, columns=self.feature_names)

        shap_vals = self.explain(X_arr)

        # Handle multi-output shap_values format
        if isinstance(shap_vals, list):
            vals_for_class = shap_vals[class_index]
        elif shap_vals.ndim == 3:
            vals_for_class = shap_vals[:, :, class_index]
        else:
            vals_for_class = shap_vals

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 6))

        try:
            if plot_type == "beeswarm":
                shap.summary_plot(
                    vals_for_class,
                    X_arr,
                    feature_names=self.feature_names,
                    show=False,
                    plot_type="dot",
                )
            else:
                shap.summary_plot(
                    vals_for_class,
                    X_arr,
                    feature_names=self.feature_names,
                    show=False,
                    plot_type="bar",
                )
        except Exception as exc:
            logger.warning("SHAP plot failed (%s) — generating bar chart fallback", exc)
            mean_abs = np.mean(np.abs(vals_for_class), axis=0)
            sorted_idx = np.argsort(mean_abs)[-20:]
            ax.barh(
                [self.feature_names[i] if i < len(self.feature_names) else f"f{i}" for i in sorted_idx],
                mean_abs[sorted_idx],
            )
            ax.set_xlabel("|SHAP value|")

        plt.title(title, fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("SHAP summary plot saved to %s", output_path)

    def plot_waterfall(
        self,
        X_row: np.ndarray,
        shap_row: np.ndarray,
        output_path: str | Path,
        title: str = "SHAP Waterfall",
    ) -> None:
        """
        Waterfall plot for a single alert's SHAP explanation.
        """
        shap = _get_shap()
        plt = _get_matplotlib()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            explanation = shap.Explanation(
                values=shap_row,
                base_values=float(self.explainer.expected_value[2]) if hasattr(self.explainer.expected_value, "__len__") else float(self.explainer.expected_value),
                data=X_row,
                feature_names=self.feature_names,
            )
            plt.figure(figsize=(10, 5))
            shap.plots.waterfall(explanation, show=False)
            plt.title(title)
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            logger.warning("Waterfall plot failed: %s", exc)

        logger.info("Waterfall plot saved to %s", output_path)


class BGMMPermutationExplainer:
    """
    Permutation-importance-style SHAP approximation for the BGMM Tier-2 model.

    ⚠️ This is NOT exact SHAP — it's a feature-permutation approximation.
    Clearly labeled as such in all report outputs and plots.
    """

    def __init__(self, bgmm_model: Any, feature_names: list[str]) -> None:
        self.bgmm = bgmm_model
        self.feature_names = feature_names

    def permutation_importance(
        self,
        X: pd.DataFrame | np.ndarray,
        n_repeats: int = 10,
        random_seed: int = 42,
    ) -> pd.Series:
        """
        Compute permutation importance for BGMM anomaly scores.

        For each feature, shuffle its values n_repeats times and compute
        the mean increase in anomaly score variance as importance.

        Returns
        -------
        pd.Series of importance scores indexed by feature name, descending.
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values.copy()
        else:
            X_arr = X.copy()

        rng = np.random.default_rng(random_seed)

        base_scores = self.bgmm.score_anomaly(X_arr)
        base_var = float(np.var(base_scores))

        importances = []
        for col_idx in range(X_arr.shape[1]):
            col_scores = []
            for _ in range(n_repeats):
                X_perm = X_arr.copy()
                X_perm[:, col_idx] = rng.permutation(X_arr[:, col_idx])
                perm_scores = self.bgmm.score_anomaly(X_perm)
                col_scores.append(float(np.mean(np.abs(perm_scores - base_scores))))
            importances.append(np.mean(col_scores))

        names = self.feature_names if len(self.feature_names) == len(importances) else [f"f{i}" for i in range(len(importances))]
        result = pd.Series(importances, index=names).sort_values(ascending=False)
        return result
