"""
Tier 2 — Local Bayesian Gaussian Mixture Model — src/models/tier2_bgmm.py

Per-organization/host-group anomaly detector.
Uses sklearn's BayesianGaussianMixture (Dirichlet Process prior) fit
on an org's own historical behavior+context features (unsupervised).

Scoring converts log-likelihood to a 0-1 anomaly score via a fitted
CDF on training-set scores.
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class Tier2BGMM:
    """
    Per-org Bayesian GMM anomaly detector.

    One instance = one organization/host-group.
    """

    def __init__(self, config: dict[str, Any], org_id: str = "default") -> None:
        self.cfg = config
        self.tier2_cfg = config.get("tier2", {})
        self.random_seed = config.get("random_seed", 42)
        self.org_id = org_id

        self.bgmm: Optional[BayesianGaussianMixture] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: list[str] = []

        # CDF parameters fitted on training log-likelihoods
        self._train_ll_mean: float = 0.0
        self._train_ll_std: float = 1.0

    def fit(self, X: pd.DataFrame | np.ndarray) -> "Tier2BGMM":
        """
        Fit BGMM on organization's historical baseline.

        Parameters
        ----------
        X : Feature matrix. No labels needed (unsupervised).
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = X.astype(np.float64)

        min_samples = self.tier2_cfg.get("min_org_samples", 30)
        if len(X_arr) < min_samples:
            logger.warning(
                "Org '%s' has only %d samples (min=%d). "
                "BGMM fit may be unreliable.",
                self.org_id, len(X_arr), min_samples,
            )

        # Impute NaN with column medians
        X_arr = _impute_with_median(X_arr)

        # Standard scale
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_arr)

        n_components = self.tier2_cfg.get("n_components", 10)
        wcp = self.tier2_cfg.get("weight_concentration_prior", 0.01)
        wcp_type = self.tier2_cfg.get(
            "weight_concentration_prior_type", "dirichlet_process"
        )
        max_iter = self.tier2_cfg.get("max_iter", 500)

        self.bgmm = BayesianGaussianMixture(
            n_components=n_components,
            covariance_type="full",
            weight_concentration_prior_type=wcp_type,
            weight_concentration_prior=wcp,
            max_iter=max_iter,
            random_state=self.random_seed,
            warm_start=False,
        )

        logger.info(
            "Fitting BGMM for org '%s' on %d samples (%d features)",
            self.org_id, len(X_scaled), X_scaled.shape[1],
        )
        self.bgmm.fit(X_scaled)

        # Fit CDF parameters on training log-likelihoods
        train_ll = self.bgmm.score_samples(X_scaled)
        self._train_ll_mean = float(np.mean(train_ll))
        self._train_ll_std = float(np.std(train_ll)) or 1.0
        logger.info(
            "BGMM fitted. Train LL: mean=%.3f, std=%.3f",
            self._train_ll_mean, self._train_ll_std,
        )

        return self

    def score_anomaly(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Score new connections as anomaly probability in [0, 1].

        Higher score = more anomalous = more likely malicious.

        Method: transform log-likelihood to percentile using the
        normal CDF fitted on training log-likelihoods.
        Anomaly score = 1 - CDF(log_likelihood)
        (low LL → high anomaly score)
        """
        if self.bgmm is None:
            raise RuntimeError("BGMM not fitted. Call fit() or load() first.")

        if isinstance(X, pd.DataFrame):
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = X.astype(np.float64)

        X_arr = _impute_with_median(X_arr)
        X_scaled = self.scaler.transform(X_arr)
        log_likelihoods = self.bgmm.score_samples(X_scaled)

        # Map to anomaly score via CDF
        z_scores = (log_likelihoods - self._train_ll_mean) / self._train_ll_std
        anomaly_scores = 1.0 - norm.cdf(z_scores)
        return anomaly_scores.clip(0.0, 1.0)

    def get_component_assignments(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return the most-likely BGMM component index for each sample."""
        if self.bgmm is None:
            raise RuntimeError("BGMM not fitted.")
        if isinstance(X, pd.DataFrame):
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = X.astype(np.float64)
        X_arr = _impute_with_median(X_arr)
        X_scaled = self.scaler.transform(X_arr)
        return self.bgmm.predict(X_scaled)

    def save(self, model_dir: str | Path) -> None:
        """Persist BGMM model to disk."""
        model_dir = Path(model_dir) / self.org_id
        model_dir.mkdir(parents=True, exist_ok=True)

        with open(model_dir / "bgmm.pkl", "wb") as fh:
            pickle.dump(self.bgmm, fh)
        with open(model_dir / "scaler.pkl", "wb") as fh:
            pickle.dump(self.scaler, fh)

        meta = {
            "org_id": self.org_id,
            "feature_names": self.feature_names,
            "train_ll_mean": self._train_ll_mean,
            "train_ll_std": self._train_ll_std,
        }
        with open(model_dir / "meta.json", "w") as fh:
            json.dump(meta, fh, indent=2)

        logger.info("Saved BGMM for org '%s' to %s", self.org_id, model_dir)

    @classmethod
    def load(cls, config: dict[str, Any], model_dir: str | Path, org_id: str = "default") -> "Tier2BGMM":
        """Load a saved BGMM model."""
        model_dir = Path(model_dir) / org_id
        instance = cls(config, org_id=org_id)

        with open(model_dir / "bgmm.pkl", "rb") as fh:
            instance.bgmm = pickle.load(fh)
        with open(model_dir / "scaler.pkl", "rb") as fh:
            instance.scaler = pickle.load(fh)

        meta_path = model_dir / "meta.json"
        if meta_path.exists():
            with open(meta_path) as fh:
                meta = json.load(fh)
            instance.feature_names = meta.get("feature_names", [])
            instance._train_ll_mean = meta.get("train_ll_mean", 0.0)
            instance._train_ll_std = meta.get("train_ll_std", 1.0)

        logger.info("Loaded BGMM for org '%s' from %s", org_id, model_dir)
        return instance


def _impute_with_median(X: np.ndarray) -> np.ndarray:
    """Replace NaN with per-column median. Returns a copy."""
    X = X.copy()
    for col in range(X.shape[1]):
        col_data = X[:, col]
        nan_mask = np.isnan(col_data)
        if nan_mask.any():
            median = np.nanmedian(col_data)
            X[nan_mask, col] = median if not np.isnan(median) else 0.0
    return X
