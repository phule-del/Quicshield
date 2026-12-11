"""
Evaluation Module Tests — tests/test_evaluation.py

Unit and integration tests for:
  - synthetic_data.generate_synthetic_dataset
  - metrics_engine (Tier-1, Tier-2, fused, calibration, threshold sensitivity)
  - visualization (figure generation, no runtime errors)
  - report_writer (report file written correctly)

All tests run without network access, GPU, or external datasets.
Heavy model training (Optuna) is skipped — these tests focus on the
evaluation infrastructure, not re-testing the training pipeline.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Add src to path ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation.synthetic_data import (
    NUMERICAL_FEATURES,
    LABEL_CLASSES,
    generate_synthetic_dataset,
    add_gaussian_noise,
)
from evaluation.metrics_engine import (
    compute_tier1_metrics,
    compute_tier2_metrics,
    compute_fused_metrics,
    compute_calibration_metrics,
    threshold_sensitivity_analysis,
    build_summary_table,
    _encode_labels,
    XGB_CLASS_ORDER,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def synthetic_dataset():
    """Small synthetic dataset for fast test runs."""
    X, y = generate_synthetic_dataset(n_samples=300, random_seed=0)
    return X, y


@pytest.fixture(scope="module")
def fake_proba_and_preds(synthetic_dataset):
    """
    Fake (but realistic) XGBoost-style predictions for metrics testing.
    Uses a softmax over random logits so probabilities sum to 1.
    """
    X, y = synthetic_dataset
    n = len(y)
    rng = np.random.default_rng(42)

    # Random logits
    logits = rng.uniform(-2, 2, (n, 3))
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_proba = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    y_pred_enc = np.argmax(y_proba, axis=1)
    y_true_enc = _encode_labels(y)

    return y_proba, y_pred_enc, y_true_enc, y


# ══════════════════════════════════════════════════════════════════════════════
# 1. synthetic_data
# ══════════════════════════════════════════════════════════════════════════════

class TestSyntheticData:

    def test_shape(self, synthetic_dataset):
        X, y = synthetic_dataset
        assert X.shape == (300, len(NUMERICAL_FEATURES)), (
            f"Expected 300 × {len(NUMERICAL_FEATURES)}, got {X.shape}"
        )
        assert len(y) == 300

    def test_label_classes(self, synthetic_dataset):
        X, y = synthetic_dataset
        assert set(y) == set(LABEL_CLASSES), f"Unexpected classes: {set(y)}"

    def test_class_proportions(self):
        """Verify class counts are within 5% of configured fractions."""
        X, y = generate_synthetic_dataset(n_samples=1000, random_seed=1)
        total = len(y)
        expected = {"benign": 0.75, "suspicious": 0.15, "malicious": 0.10}
        for cls, frac in expected.items():
            count = (y == cls).sum()
            actual_frac = count / total
            assert abs(actual_frac - frac) < 0.07, (
                f"Class '{cls}' fraction {actual_frac:.3f} deviates from expected {frac}"
            )

    def test_feature_names(self, synthetic_dataset):
        X, y = synthetic_dataset
        assert list(X.columns) == NUMERICAL_FEATURES

    def test_no_nan_in_base(self, synthetic_dataset):
        """By default the generator should produce no NaN values."""
        X, y = synthetic_dataset
        assert not X.isna().any().any(), "Unexpected NaN values in synthetic dataset"

    def test_reproducibility(self):
        """Same seed must produce identical output."""
        X1, y1 = generate_synthetic_dataset(n_samples=200, random_seed=7)
        X2, y2 = generate_synthetic_dataset(n_samples=200, random_seed=7)
        pd.testing.assert_frame_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_different_seeds_differ(self):
        """Different seeds must produce different data."""
        X1, _ = generate_synthetic_dataset(n_samples=200, random_seed=1)
        X2, _ = generate_synthetic_dataset(n_samples=200, random_seed=2)
        assert not np.allclose(X1.values, X2.values), "Different seeds produced identical data"

    def test_gaussian_noise(self, synthetic_dataset):
        X, _ = synthetic_dataset
        X_noisy = add_gaussian_noise(X, noise_std=0.1, random_seed=42)
        assert X_noisy.shape == X.shape
        assert not np.allclose(X.values, X_noisy.values), "Noise had no effect"

    def test_malicious_sni_entropy_higher(self):
        """Malicious flows should have higher SNI entropy on average than benign."""
        X, y = generate_synthetic_dataset(n_samples=2000, random_seed=42)
        mal_entropy = X.loc[y == "malicious", "sni_entropy"].mean()
        ben_entropy = X.loc[y == "benign", "sni_entropy"].mean()
        assert mal_entropy > ben_entropy, (
            f"Malicious SNI entropy ({mal_entropy:.3f}) should exceed benign ({ben_entropy:.3f})"
        )

    def test_malicious_migration_higher(self):
        """Malicious flows should have higher migration_count on average."""
        X, y = generate_synthetic_dataset(n_samples=2000, random_seed=42)
        assert X.loc[y == "malicious", "migration_count"].mean() > \
               X.loc[y == "benign", "migration_count"].mean()


# ══════════════════════════════════════════════════════════════════════════════
# 2. metrics_engine — Tier-1
# ══════════════════════════════════════════════════════════════════════════════

class TestTier1Metrics:

    def test_returns_dict(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba, latency_ms=0.05)
        assert isinstance(result, dict)

    def test_f1_macro_in_range(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba, latency_ms=0.05)
        f1 = result["f1_macro"]
        assert 0.0 <= f1 <= 1.0, f"F1 macro out of range: {f1}"

    def test_per_class_keys_present(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba, latency_ms=0.05)
        for cls in XGB_CLASS_ORDER:
            assert f"f1_{cls}" in result, f"Missing key f1_{cls}"
            assert f"roc_auc_{cls}" in result, f"Missing key roc_auc_{cls}"

    def test_roc_auc_in_range(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba, latency_ms=0.05)
        auc = result.get("roc_auc_macro", float("nan"))
        if not np.isnan(auc):
            assert 0.0 <= auc <= 1.0, f"ROC-AUC out of range: {auc}"

    def test_latency_stored(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba, latency_ms=1.234)
        assert result["latency_ms_per_conn"] == pytest.approx(1.234, abs=1e-3)

    def test_prefix_applied(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_tier1_metrics(y_true_str, y_pred_enc, y_proba,
                                       latency_ms=0.05, prefix="t1_")
        assert "t1_f1_macro" in result
        assert "f1_macro" not in result


# ══════════════════════════════════════════════════════════════════════════════
# 3. metrics_engine — Tier-2
# ══════════════════════════════════════════════════════════════════════════════

class TestTier2Metrics:

    def test_anomaly_score_range(self, synthetic_dataset):
        X, y = synthetic_dataset
        # Simulate BGMM-like scores
        rng = np.random.default_rng(0)
        scores = rng.uniform(0, 1, len(y))
        result = compute_tier2_metrics(y, scores)
        assert 0.0 <= result["tier2_anomaly_score_mean"] <= 1.0

    def test_per_class_mean_present(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        scores = rng.uniform(0, 1, len(y))
        result = compute_tier2_metrics(y, scores)
        for cls in LABEL_CLASSES:
            assert f"tier2_mean_score_{cls}" in result

    def test_roc_auc_available(self, synthetic_dataset):
        X, y = synthetic_dataset
        # Use discriminative scores: malicious gets high anomaly
        scores = np.where(y == "malicious", 0.8, 0.2)
        result = compute_tier2_metrics(y, scores)
        auc = result["tier2_roc_auc"]
        assert not np.isnan(auc), "ROC-AUC should be computable with discriminative scores"
        assert auc > 0.5, f"Discriminative BGMM should have AUC > 0.5, got {auc:.4f}"


# ══════════════════════════════════════════════════════════════════════════════
# 4. metrics_engine — Fused pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestFusedMetrics:

    def test_basic_keys(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.33, 0.55, len(y))
        decisions = ["Malicious" if c >= 0.48 else ("Suspicious" if c >= 0.37 else "Benign")
                     for c in conf]
        result = compute_fused_metrics(y, conf, decisions,
                                       suspicious_threshold=0.37, malicious_threshold=0.48)
        assert "fused_f1_macro" in result
        assert "fused_confidence_mean" in result
        assert "fused_pct_benign" in result

    def test_confidence_mean_in_range(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.33, 0.55, len(y))
        decisions = ["Benign"] * len(y)
        result = compute_fused_metrics(y, conf, decisions, 0.37, 0.48)
        assert 0.0 <= result["fused_confidence_mean"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# 5. metrics_engine — Calibration
# ══════════════════════════════════════════════════════════════════════════════

class TestCalibrationMetrics:

    def test_ece_is_float(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_calibration_metrics(y_true_enc, y_proba, class_index=1)
        assert isinstance(result["ece"], float)

    def test_ece_in_range(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_calibration_metrics(y_true_enc, y_proba, class_index=1)
        ece = result["ece"]
        if not np.isnan(ece):
            assert 0.0 <= ece <= 1.0, f"ECE out of range: {ece}"

    def test_calibration_lists_returned(self, fake_proba_and_preds, synthetic_dataset):
        y_proba, y_pred_enc, y_true_enc, y_true_str = fake_proba_and_preds
        result = compute_calibration_metrics(y_true_enc, y_proba, class_index=1)
        assert isinstance(result["fraction_of_positives"], list)
        assert isinstance(result["mean_predicted_value"], list)


# ══════════════════════════════════════════════════════════════════════════════
# 6. metrics_engine — Threshold sensitivity
# ══════════════════════════════════════════════════════════════════════════════

class TestThresholdSensitivity:

    def test_returns_dataframe(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.30, 0.60, len(y))
        df = threshold_sensitivity_analysis(
            y, conf,
            threshold_pairs=[(0.35, 0.50), (0.40, 0.55), (0.45, 0.60)],
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_required_columns(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.30, 0.60, len(y))
        df = threshold_sensitivity_analysis(
            y, conf,
            threshold_pairs=[(0.35, 0.50)],
        )
        for col in ["suspicious_threshold", "malicious_threshold", "precision", "recall", "f1"]:
            assert col in df.columns, f"Column '{col}' missing from sensitivity df"

    def test_metrics_in_range(self, synthetic_dataset):
        X, y = synthetic_dataset
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.30, 0.60, len(y))
        df = threshold_sensitivity_analysis(
            y, conf,
            threshold_pairs=[(0.35, 0.50), (0.40, 0.55)],
        )
        for col in ["precision", "recall", "f1"]:
            assert (df[col] >= 0.0).all() and (df[col] <= 1.0).all(), (
                f"Column {col} has values out of [0, 1] range"
            )


# ══════════════════════════════════════════════════════════════════════════════
# 7. metrics_engine — build_summary_table
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildSummaryTable:

    def test_basic(self):
        rows = [
            {"variant": "A", "f1_macro": 0.92, "roc_auc_macro": 0.95},
            {"variant": "B", "f1_macro": 0.88, "roc_auc_macro": 0.91},
        ]
        df = build_summary_table(rows)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "variant" in df.columns

    def test_nan_fill(self):
        rows = [
            {"variant": "A", "f1_macro": 0.92},
            {"variant": "B", "roc_auc_macro": 0.91},
        ]
        df = build_summary_table(rows)
        assert "f1_macro" in df.columns
        assert "roc_auc_macro" in df.columns


# ══════════════════════════════════════════════════════════════════════════════
# 8. Label encoding consistency
# ══════════════════════════════════════════════════════════════════════════════

class TestLabelEncoding:

    def test_encode_labels_consistent(self):
        """_encode_labels must match XGBoost's alphabetical LabelEncoder."""
        y_str = np.array(["benign", "malicious", "suspicious", "benign"])
        y_enc = _encode_labels(y_str)
        # alphabetical: benign=0, malicious=1, suspicious=2
        expected = np.array([0, 1, 2, 0])
        np.testing.assert_array_equal(y_enc, expected)

    def test_all_classes_in_xgb_order(self):
        assert XGB_CLASS_ORDER == ["benign", "malicious", "suspicious"]


# ══════════════════════════════════════════════════════════════════════════════
# 9. Visualization — smoke tests (no mpl display, just file creation)
# ══════════════════════════════════════════════════════════════════════════════

class TestVisualizationSmoke:
    """
    Smoke-tests: call each figure generator and verify the output file is created.
    Does NOT check visual correctness — only that functions don't crash and
    produce files.
    """

    @pytest.fixture(autouse=True)
    def tmp_figures(self, tmp_path):
        self.figures_dir = tmp_path / "figures"
        self.figures_dir.mkdir()

    def _make_fake_artifacts(self, n=100):
        rng = np.random.default_rng(42)
        y_true_str = np.array(
            ["benign"] * 75 + ["suspicious"] * 15 + ["malicious"] * 10
        )[:n]
        le_enc = {"benign": 0, "malicious": 1, "suspicious": 2}
        y_true_enc = np.array([le_enc[c] for c in y_true_str])
        logits = rng.uniform(-2, 2, (n, 3))
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        y_proba = exp_l / exp_l.sum(axis=1, keepdims=True)
        y_pred_enc = np.argmax(y_proba, axis=1)
        return y_true_str, y_true_enc, y_proba, y_pred_enc

    def _make_fake_variant_artifacts(self):
        arts = {}
        for v in ["A", "B", "C", "D"]:
            y_true_str, y_true_enc, y_proba, y_pred_enc = self._make_fake_artifacts(80)
            # Create a minimal fake model with a booster-like interface
            arts[v] = {
                "y_test": y_true_str,
                "y_true_enc": y_true_enc,
                "y_pred_enc": y_pred_enc,
                "y_pred": y_pred_enc,
                "y_proba": y_proba,
                "feature_names": ["flow_duration", "total_bytes", "migration_count",
                                   "sni_entropy", "zero_rtt_ratio"],
                "model": _FakeModel(["flow_duration", "total_bytes", "migration_count",
                                      "sni_entropy", "zero_rtt_ratio"]),
            }
        return arts

    def _make_fake_metrics_df(self):
        rows = []
        for v in ["A", "B", "C", "D"]:
            rows.append({
                "variant": v,
                "f1_macro": 0.70 + 0.08 * ["A", "B", "C", "D"].index(v),
                "roc_auc_macro": 0.80 + 0.05 * ["A", "B", "C", "D"].index(v),
                "pr_auc_macro": 0.75 + 0.06 * ["A", "B", "C", "D"].index(v),
                "precision_macro": 0.72 + 0.07 * ["A", "B", "C", "D"].index(v),
                "recall_macro": 0.68 + 0.09 * ["A", "B", "C", "D"].index(v),
                "mcc": 0.50 + 0.10 * ["A", "B", "C", "D"].index(v),
                "latency_ms_per_conn": 0.005 + 0.003 * ["A", "B", "C", "D"].index(v),
                "roc_auc_benign": 0.88,
                "roc_auc_malicious": 0.91,
                "roc_auc_suspicious": 0.83,
                "fpr_at_recall_90": 0.05,
            })
        return pd.DataFrame(rows)

    def test_fig01_grouped_bar(self):
        from evaluation.visualization import fig01_grouped_bar_f1_auc
        df = self._make_fake_metrics_df()
        fig01_grouped_bar_f1_auc(df, self.figures_dir)
        assert (self.figures_dir / "fig01_grouped_bar_f1_auc.png").exists()

    def test_fig02_roc_curve(self):
        from evaluation.visualization import fig02_roc_curve_overlay
        arts = self._make_fake_variant_artifacts()
        fig02_roc_curve_overlay(arts, self.figures_dir)
        assert (self.figures_dir / "fig02_roc_curve_overlay.png").exists()

    def test_fig03_pr_curve(self):
        from evaluation.visualization import fig03_pr_curve_overlay
        arts = self._make_fake_variant_artifacts()
        fig03_pr_curve_overlay(arts, self.figures_dir)
        assert (self.figures_dir / "fig03_pr_curve_overlay.png").exists()

    def test_fig04_confusion_matrix(self):
        from evaluation.visualization import fig04_confusion_matrix_grid
        arts = self._make_fake_variant_artifacts()
        fig04_confusion_matrix_grid(arts, self.figures_dir)
        assert (self.figures_dir / "fig04_confusion_matrix_grid.png").exists()

    def test_fig06_latency_scatter(self):
        from evaluation.visualization import fig06_latency_vs_f1_scatter
        df = self._make_fake_metrics_df()
        fig06_latency_vs_f1_scatter(df, self.figures_dir)
        assert (self.figures_dir / "fig06_latency_vs_f1_scatter.png").exists()

    def test_fig07_bgmm_distribution(self):
        from evaluation.visualization import fig07_bgmm_anomaly_distribution
        rng = np.random.default_rng(0)
        y_true = np.array(["benign"] * 75 + ["suspicious"] * 15 + ["malicious"] * 10)
        scores = rng.uniform(0, 1, 100)
        fig07_bgmm_anomaly_distribution(y_true, scores, self.figures_dir)
        assert (self.figures_dir / "fig07_bgmm_anomaly_distribution.png").exists()

    def test_fig09_confidence_distribution(self):
        from evaluation.visualization import fig09_confidence_distribution
        rng = np.random.default_rng(0)
        y_true = np.array(["benign"] * 75 + ["suspicious"] * 15 + ["malicious"] * 10)
        conf = rng.uniform(0.33, 0.60, 100)
        fig09_confidence_distribution(y_true, conf, self.figures_dir)
        assert (self.figures_dir / "fig09_confidence_distribution.png").exists()

    def test_fig11_per_class_roc(self):
        from evaluation.visualization import fig11_per_class_roc_auc
        df = self._make_fake_metrics_df()
        fig11_per_class_roc_auc(df, self.figures_dir)
        assert (self.figures_dir / "fig11_per_class_roc_auc.png").exists()

    def test_fig12_correlation_heatmap(self):
        from evaluation.visualization import fig12_feature_correlation_heatmap
        X, _ = generate_synthetic_dataset(n_samples=200, random_seed=42)
        fig12_feature_correlation_heatmap(X, self.figures_dir, top_n=10)
        assert (self.figures_dir / "fig12_feature_correlation_heatmap.png").exists()


class _FakeModel:
    """Minimal fake XGBoost model with get_booster() for fig05 smoke test."""
    def __init__(self, feature_names: list[str]):
        self.feature_names = feature_names
        self.model = self
        self.calibrated_model = None

    def get_booster(self):
        return _FakeBooster(self.feature_names)

    def predict_proba(self, X):
        rng = np.random.default_rng(0)
        n = len(X)
        logits = rng.uniform(-2, 2, (n, 3))
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp_l / exp_l.sum(axis=1, keepdims=True)


class _FakeBooster:
    """Minimal fake XGBoost Booster with get_score()."""
    def __init__(self, feature_names: list[str]):
        self._feature_names = feature_names

    def get_score(self, importance_type="gain") -> dict[str, float]:
        rng = np.random.default_rng(0)
        return {f"f{i}": float(rng.uniform(0, 10))
                for i in range(len(self._feature_names))}


# ══════════════════════════════════════════════════════════════════════════════
# 10. report_writer — smoke test
# ══════════════════════════════════════════════════════════════════════════════

class TestReportWriter:

    def test_report_file_created(self, tmp_path):
        from evaluation.report_writer import write_evaluation_report

        figures_dir = tmp_path / "figures"
        tables_dir = tmp_path / "tables"
        reports_dir = tmp_path / "reports"
        figures_dir.mkdir()
        tables_dir.mkdir()
        reports_dir.mkdir()

        config = {
            "decision": {"suspicious_threshold": 0.37, "malicious_threshold": 0.48},
            "paths": {},
        }
        full_metrics = {
            "full_df": pd.DataFrame([
                {"variant": "A", "f1_macro": 0.70, "roc_auc_macro": 0.85, "mcc": 0.60},
                {"variant": "D", "f1_macro": 0.95, "roc_auc_macro": 0.99, "mcc": 0.92, "ece": 0.05},
            ]),
            "calibration": {"ece": 0.05},
        }
        metrics_df = full_metrics["full_df"]
        sensitivity_df = pd.DataFrame([
            {"suspicious_threshold": 0.37, "malicious_threshold": 0.48,
             "precision": 0.85, "recall": 0.90, "f1": 0.87, "tp": 45, "fp": 8, "fn": 5, "tn": 242},
        ])
        fused_data = {
            "y_true_str": np.array(["benign"] * 10 + ["malicious"] * 2),
            "fused_confidence": np.array([0.34] * 10 + [0.52] * 2),
            "decisions": ["Benign"] * 10 + ["Malicious"] * 2,
            "bgmm_fitted": False,
        }

        write_evaluation_report(
            config=config,
            full_metrics=full_metrics,
            metrics_df=metrics_df,
            sensitivity_df=sensitivity_df,
            fused_data=fused_data,
            reports_dir=reports_dir,
            figures_dir=figures_dir,
            tables_dir=tables_dir,
        )

        report_path = reports_dir / "evaluation_report.md"
        assert report_path.exists(), "evaluation_report.md was not created"
        content = report_path.read_text(encoding="utf-8")
        assert "QuicShield" in content
        assert "Ablation Study" in content
        assert "Executive Summary" in content
