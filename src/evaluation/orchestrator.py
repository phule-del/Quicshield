"""
Evaluation Orchestrator — src/evaluation/orchestrator.py

End-to-end controller for the QuicShield experimental evaluation phase.

Workflow:
  1. Generate (or load from disk) the synthetic labeled QUIC flow dataset.
  2. Run stratified train/val/test split (identical to ablation study).
  3. Train four model variants (A, B, C, D) via run_ablation().
  4. For variant D: run Tier-2 BGMM and Beta-Binomial fusion.
  5. Compute all metrics via metrics_engine.
  6. Generate all 12 publication-quality figures via visualization.
  7. Write summary CSVs, per-variant CSVs, and a Markdown evaluation report.

Usage
-----
    from evaluation.orchestrator import EvaluationOrchestrator
    from config_loader import get_config
    cfg = get_config()
    orch = EvaluationOrchestrator(cfg)
    orch.run()

Or from the CLI (see scripts/run_evaluation.py):
    python scripts/run_evaluation.py
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class EvaluationOrchestrator:
    """
    Manages the full evaluation pipeline for QuicShield.

    Parameters
    ----------
    config     : Master config dict (from config_loader.get_config()).
    n_samples  : Number of synthetic flow samples to generate.
    random_seed: Global reproducibility seed (overrides config if given).
    force_retrain : If True, re-trains all models even if artifacts exist.
    """

    def __init__(
        self,
        config: dict[str, Any],
        n_samples: int = 5000,
        random_seed: int | None = None,
        force_retrain: bool = False,
    ) -> None:
        self.cfg = config
        self.n_samples = n_samples
        self.seed = random_seed if random_seed is not None else config.get("random_seed", 42)
        self.force_retrain = force_retrain

        paths = config["paths"]
        self.figures_dir = Path(paths.get("reports_figures", "reports/figures"))
        self.tables_dir = Path(paths.get("reports_tables", "reports/tables"))
        self.reports_dir = Path(paths.get("reports_dir", "reports"))

        for d in [self.figures_dir, self.tables_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self) -> dict[str, Any]:
        """
        Execute the full evaluation pipeline.

        Returns
        -------
        dict with keys: metrics_df, variant_artifacts, summary.
        """
        t_start = time.perf_counter()
        logger.info("=" * 70)
        logger.info("QuicShield — Experimental Evaluation Pipeline")
        logger.info("n_samples=%d  seed=%d", self.n_samples, self.seed)
        logger.info("=" * 70)

        # ── Step 1: Data ──────────────────────────────────────────────────────
        X, y = self._load_or_generate_data()

        # ── Step 2: Ablation study ────────────────────────────────────────────
        metrics_df, variant_artifacts = self._run_ablation(X, y)

        # ── Step 3: Tier-2 + Fusion for Model D ──────────────────────────────
        fused_data = self._run_tier2_fusion(X, y, variant_artifacts)

        # ── Step 4: Full metrics computation ──────────────────────────────────
        full_metrics = self._compute_all_metrics(
            metrics_df, variant_artifacts, y, fused_data
        )

        # ── Step 5: Threshold sensitivity ─────────────────────────────────────
        sensitivity_df = self._threshold_sensitivity(y, fused_data)

        # ── Step 6: Figures ────────────────────────────────────────────────────
        self._generate_figures(
            metrics_df, variant_artifacts, X, y, fused_data, sensitivity_df
        )

        # ── Step 7: Report ─────────────────────────────────────────────────────
        self._write_report(full_metrics, metrics_df, sensitivity_df, fused_data)

        elapsed = time.perf_counter() - t_start
        logger.info("=" * 70)
        logger.info("Evaluation complete in %.1f s", elapsed)
        logger.info("Figures → %s", self.figures_dir)
        logger.info("Tables  → %s", self.tables_dir)
        logger.info("Report  → %s", self.reports_dir / "evaluation_report.md")
        logger.info("=" * 70)

        return {
            "metrics_df": metrics_df,
            "variant_artifacts": variant_artifacts,
            "fused_data": fused_data,
            "sensitivity_df": sensitivity_df,
        }

    # ── Private steps ──────────────────────────────────────────────────────────

    def _load_or_generate_data(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Generate synthetic dataset or load from disk if cached."""
        from evaluation.synthetic_data import generate_synthetic_dataset

        cache_path = Path(self.cfg["paths"].get("processed_dir", "data/processed")) / "synthetic_eval_data.npz"
        cache_y_path = cache_path.with_suffix(".labels.npy")

        if not self.force_retrain and cache_path.exists() and cache_y_path.exists():
            logger.info("Loading cached synthetic dataset from %s", cache_path)
            data = np.load(cache_path, allow_pickle=False)
            from evaluation.synthetic_data import NUMERICAL_FEATURES
            X = pd.DataFrame(data["X"], columns=NUMERICAL_FEATURES)
            y = np.load(cache_y_path, allow_pickle=True)
            logger.info("Loaded cached dataset: X=%s", X.shape)
        else:
            logger.info("Generating synthetic dataset (n=%d, seed=%d)", self.n_samples, self.seed)
            X, y = generate_synthetic_dataset(n_samples=self.n_samples, random_seed=self.seed)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_y_path, y)
            np.savez_compressed(cache_path, X=X.values)
            logger.info("Cached synthetic dataset to %s", cache_path)

        return X, y

    def _run_ablation(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
    ) -> tuple[pd.DataFrame, dict[str, dict]]:
        """Run ablation study; return (metrics_df, variant_artifacts)."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from ablation.run_ablation import run_ablation

        logger.info("Running ablation study (4 variants)...")
        metrics_df, variant_artifacts = run_ablation(self.cfg, X, y)

        # Enrich variant_artifacts with encoded labels for downstream use
        le = LabelEncoder()
        le.fit(["benign", "malicious", "suspicious"])  # alphabetical — XGBoost order
        for variant, arts in variant_artifacts.items():
            y_str = arts["y_test"]
            if y_str.dtype == object:
                arts["y_true_enc"] = le.transform(y_str)
            else:
                arts["y_true_enc"] = y_str
            arts["y_pred_enc"] = arts["y_pred"]

        return metrics_df, variant_artifacts

    def _run_tier2_fusion(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        variant_artifacts: dict[str, dict],
    ) -> dict[str, Any]:
        """
        For Model D: run BGMM anomaly scoring and Beta-Binomial fusion
        on the held-out test set.

        Returns a dict with keys: y_true_str, anomaly_scores, fused_confidence, decisions.
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from models.tier2_bgmm import Tier2BGMM
        from models.beta_binomial_fusion import BetaBinomialFusion
        from models.decision_policy import DecisionPolicy
        from features.feature_registry import get_feature_names

        arts_d = variant_artifacts.get("D")
        if arts_d is None:
            logger.warning("Variant D artifacts not found — skipping Tier-2 fusion")
            return {}

        logger.info("Running Tier-2 BGMM + Beta-Binomial fusion for Model D...")

        # Reconstruct test split from variant artifacts
        # (run_ablation saves y_test as the same split indices used for Variant D)
        y_test_str = arts_d["y_test"]   # string labels
        y_proba_d = arts_d["y_proba"]
        feature_names_d = arts_d["feature_names"]

        # Get the test rows from X (same split indices recorded in split_indices.json)
        split_path = Path(self.cfg["paths"].get("split_indices", "data/processed/split_indices.json"))
        if split_path.exists():
            with open(split_path) as fh:
                indices = json.load(fh)
            test_idx = indices["test"]
            X_test_d = X.iloc[test_idx][feature_names_d]
            X_train_d = X.iloc[indices["train"]][feature_names_d]
        else:
            logger.warning("split_indices.json not found — using first 20%% as test approximation")
            n = len(X)
            n_test = int(n * self.cfg.get("tier1", {}).get("test_ratio", 0.20))
            X_test_d = X.tail(n_test)[feature_names_d]
            X_train_d = X.head(n - n_test)[feature_names_d]

        # BGMM behavior+context features
        beh_ctx_cols = get_feature_names("behavior") + get_feature_names("network_context")
        beh_ctx_cols = [c for c in beh_ctx_cols if c in X_train_d.columns]

        anomaly_scores = np.zeros(len(X_test_d))
        bgmm_fitted = False

        if beh_ctx_cols and len(X_train_d) >= 30:
            try:
                bgmm = Tier2BGMM(self.cfg, org_id="eval")
                bgmm.fit(X_train_d[beh_ctx_cols])
                anomaly_scores = bgmm.score_anomaly(X_test_d[beh_ctx_cols])
                bgmm_fitted = True
                logger.info("BGMM fitted on %d training samples.", len(X_train_d))
            except Exception as exc:
                logger.warning("BGMM fitting failed: %s — using zeros", exc)

        # Beta-Binomial fusion
        fusion = BetaBinomialFusion(self.cfg)
        fused_confidence = fusion.fuse_batch(y_proba_d, anomaly_scores)

        # Decision policy
        policy = DecisionPolicy(self.cfg)
        decisions = policy.decide_batch(fused_confidence)

        return {
            "y_true_str": y_test_str,
            "anomaly_scores": anomaly_scores,
            "fused_confidence": fused_confidence,
            "decisions": list(decisions),
            "bgmm_fitted": bgmm_fitted,
            "y_proba_d": y_proba_d,
            "y_true_enc_d": arts_d["y_true_enc"],
        }

    def _compute_all_metrics(
        self,
        metrics_df: pd.DataFrame,
        variant_artifacts: dict[str, dict],
        y: np.ndarray,
        fused_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute and save comprehensive metrics for all variants + fused pipeline."""
        from evaluation.metrics_engine import (
            compute_tier1_metrics,
            compute_tier2_metrics,
            compute_fused_metrics,
            compute_calibration_metrics,
            build_summary_table,
        )

        all_rows = []
        calibration_results = {}

        for variant, arts in variant_artifacts.items():
            y_true_str = arts["y_test"]
            y_pred_enc = arts["y_pred_enc"]
            y_proba = arts["y_proba"]
            y_true_enc = arts["y_true_enc"]
            latency = float(metrics_df[metrics_df["variant"] == variant]["latency_ms_per_conn"].iloc[0]) \
                if len(metrics_df[metrics_df["variant"] == variant]) > 0 else 0.0

            row = {"variant": variant}
            t1_metrics = compute_tier1_metrics(
                y_true_str, y_pred_enc, y_proba, latency,
                fixed_recall=self.cfg.get("ablation", {}).get("fixed_recall_threshold", 0.90),
            )
            row.update(t1_metrics)

            # Calibration for variant D
            if variant == "D":
                cal = compute_calibration_metrics(y_true_enc, y_proba, class_index=1)  # malicious
                calibration_results = cal
                row["ece"] = cal["ece"]

            all_rows.append(row)

        # Fused pipeline metrics
        if fused_data:
            fused_row = {"variant": "D_fused"}
            fused_row.update(compute_fused_metrics(
                fused_data["y_true_str"],
                fused_data["fused_confidence"],
                fused_data["decisions"],
                suspicious_threshold=self.cfg.get("decision", {}).get("suspicious_threshold", 0.37),
                malicious_threshold=self.cfg.get("decision", {}).get("malicious_threshold", 0.48),
            ))
            fused_row.update(compute_tier2_metrics(
                fused_data["y_true_str"],
                fused_data["anomaly_scores"],
            ))
            all_rows.append(fused_row)

        # Save comprehensive metrics CSV
        full_df = build_summary_table(all_rows)
        out_path = self.tables_dir / "evaluation_metrics_full.csv"
        full_df.to_csv(out_path, index=False)
        logger.info("Full metrics CSV saved to %s", out_path)

        # Save calibration data
        if calibration_results:
            cal_path = self.tables_dir / "calibration_data.json"
            with open(cal_path, "w") as fh:
                json.dump(calibration_results, fh, indent=2)

        return {
            "all_rows": all_rows,
            "full_df": full_df,
            "calibration": calibration_results,
        }

    def _threshold_sensitivity(
        self,
        y: np.ndarray,
        fused_data: dict[str, Any],
    ) -> pd.DataFrame:
        """Compute threshold sensitivity table and save to CSV."""
        from evaluation.metrics_engine import threshold_sensitivity_analysis

        if not fused_data:
            return pd.DataFrame()

        logger.info("Computing threshold sensitivity analysis...")
        sens_df = threshold_sensitivity_analysis(
            fused_data["y_true_str"],
            fused_data["fused_confidence"],
        )
        out_path = self.tables_dir / "threshold_sensitivity.csv"
        sens_df.to_csv(out_path, index=False)
        logger.info("Threshold sensitivity CSV saved to %s", out_path)
        return sens_df

    def _generate_figures(
        self,
        metrics_df: pd.DataFrame,
        variant_artifacts: dict[str, dict],
        X: pd.DataFrame,
        y: np.ndarray,
        fused_data: dict[str, Any],
        sensitivity_df: pd.DataFrame,
    ) -> None:
        """Generate all 12 publication figures."""
        from evaluation.visualization import generate_all_figures

        # Get test split of X for correlation heatmap
        split_path = Path(self.cfg["paths"].get("split_indices", "data/processed/split_indices.json"))
        if split_path.exists():
            with open(split_path) as fh:
                indices = json.load(fh)
            X_test = X.iloc[indices["test"]]
            y_test_str = y[indices["test"]]
        else:
            n_test = int(len(X) * 0.20)
            X_test = X.tail(n_test)
            y_test_str = y[-n_test:]

        anomaly_scores = fused_data.get("anomaly_scores", np.zeros(len(y_test_str)))
        fused_conf = fused_data.get("fused_confidence", np.full(len(y_test_str), 0.333))
        y_true_enc_d = fused_data.get("y_true_enc_d", np.zeros(len(y_test_str), dtype=int))
        y_proba_d = fused_data.get("y_proba_d", np.ones((len(y_test_str), 3)) / 3.0)
        decisions = fused_data.get("decisions", ["Benign"] * len(y_test_str))

        ece = None
        cal_path = self.tables_dir / "calibration_data.json"
        if cal_path.exists():
            with open(cal_path) as fh:
                cal = json.load(fh)
            ece = cal.get("ece")

        generate_all_figures(
            metrics_df=metrics_df,
            variant_artifacts=variant_artifacts,
            X_test=X_test,
            y_true_str=y_test_str,
            fused_confidence=fused_conf,
            anomaly_scores=anomaly_scores,
            y_true_enc_d=y_true_enc_d,
            y_proba_d=y_proba_d,
            sensitivity_df=sensitivity_df,
            figures_dir=self.figures_dir,
            suspicious_threshold=self.cfg.get("decision", {}).get("suspicious_threshold", 0.37),
            malicious_threshold=self.cfg.get("decision", {}).get("malicious_threshold", 0.48),
            ece=ece,
        )

    def _write_report(
        self,
        full_metrics: dict[str, Any],
        metrics_df: pd.DataFrame,
        sensitivity_df: pd.DataFrame,
        fused_data: dict[str, Any],
    ) -> None:
        """Write a structured Markdown evaluation report."""
        from evaluation.report_writer import write_evaluation_report
        write_evaluation_report(
            config=self.cfg,
            full_metrics=full_metrics,
            metrics_df=metrics_df,
            sensitivity_df=sensitivity_df,
            fused_data=fused_data,
            reports_dir=self.reports_dir,
            figures_dir=self.figures_dir,
            tables_dir=self.tables_dir,
        )
