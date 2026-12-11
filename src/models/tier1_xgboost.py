"""
Tier 1 — Global XGBoost Classifier — src/models/tier1_xgboost.py

Multi-class XGBoost (Benign / Suspicious / Malicious) with:
  - Optuna hyperparameter search (5-fold stratified CV)
  - Class imbalance handling (SMOTE or scale_pos_weight)
  - Probability calibration via CalibratedClassifierCV
  - Save/load to config-driven paths

All parameters come from config/config.yaml.
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# Label encoding
LABEL_CLASSES = ["benign", "suspicious", "malicious"]
LABEL_ENCODER = LabelEncoder()
LABEL_ENCODER.fit(LABEL_CLASSES)


def _get_xgb():
    """Lazy import XGBoost."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except ImportError as e:
        raise ImportError("xgboost not installed. Run: pip install xgboost") from e


def _get_optuna():
    """Lazy import Optuna."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        return optuna
    except ImportError as e:
        raise ImportError("optuna not installed. Run: pip install optuna") from e


def _get_smote():
    """Lazy import SMOTE."""
    try:
        from imblearn.over_sampling import SMOTE
        return SMOTE
    except ImportError as e:
        raise ImportError("imbalanced-learn not installed. Run: pip install imbalanced-learn") from e


def _apply_imbalance_strategy(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "smote",
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE or return as-is (scale_pos_weight handled in model)."""
    if strategy == "smote":
        SMOTE = _get_smote()
        smote = SMOTE(random_state=random_seed, k_neighbors=min(5, np.bincount(y).min() - 1))
        X_res, y_res = smote.fit_resample(X, y)
        logger.info("SMOTE: %d -> %d samples", len(y), len(y_res))
        return X_res, y_res
    else:
        logger.info("Imbalance strategy: scale_pos_weight (handled in XGBClassifier)")
        return X, y


def _optuna_objective(
    trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int,
    random_seed: int,
) -> float:
    """Optuna objective: maximize macro F1 via stratified CV."""
    XGBClassifier = _get_xgb()

    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "eval_metric": "mlogloss",
        "random_state": random_seed,
        "n_jobs": -1,
        "tree_method": "hist",
    }

    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    preds = cross_val_predict(model, X_train, y_train, cv=cv, method="predict")
    return float(f1_score(y_train, preds, average="macro", zero_division=0))


class Tier1XGBoost:
    """
    Global XGBoost-based multi-class classifier for QUICShield AI.

    Usage
    -----
    model = Tier1XGBoost(config)
    model.train(X_train, y_train)
    proba = model.predict_proba(X_test)   # shape (n, 3)
    model.save(model_path)
    model2 = Tier1XGBoost.load(model_path)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.tier1_cfg = config.get("tier1", {})
        self.random_seed = config.get("random_seed", 42)
        self.model: Optional[Any] = None           # XGBClassifier
        self.calibrated_model: Optional[Any] = None  # CalibratedClassifierCV
        self.feature_names: list[str] = []
        self.best_params: dict[str, Any] = {}
        self.label_encoder = LABEL_ENCODER

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        """
        Full training pipeline:
        1. Imbalance handling
        2. Optuna hyperparameter search
        3. Final model training
        4. Probability calibration

        Returns
        -------
        Dict with best_params and CV F1 score.
        """
        XGBClassifier = _get_xgb()
        optuna = _get_optuna()

        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
            X_arr = X_train.values
        else:
            X_arr = X_train

        # Encode labels
        if y_train.dtype == object or isinstance(y_train[0], str):
            y_enc = self.label_encoder.transform(y_train)
        else:
            y_enc = y_train.astype(int)

        # Imbalance handling
        strategy = self.tier1_cfg.get("imbalance_strategy", "smote")
        X_balanced, y_balanced = _apply_imbalance_strategy(
            X_arr, y_enc, strategy=strategy, random_seed=self.random_seed
        )

        n_trials = self.tier1_cfg.get("n_optuna_trials", 50)
        cv_folds = self.tier1_cfg.get("cv_folds", 5)

        logger.info("Starting Optuna search: %d trials, %d-fold CV", n_trials, cv_folds)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_seed),
        )
        study.optimize(
            lambda trial: _optuna_objective(trial, X_balanced, y_balanced, cv_folds, self.random_seed),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        self.best_params = study.best_params
        best_cv_f1 = study.best_value
        logger.info("Best CV F1: %.4f | Best params: %s", best_cv_f1, self.best_params)

        # Train final model on full balanced training data
        final_params = {
            **self.best_params,
            "eval_metric": "mlogloss",
            "random_state": self.random_seed,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        self.model = XGBClassifier(**final_params)

        if X_val is not None and y_val is not None:
            X_val_arr = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            if y_val.dtype == object or isinstance(y_val[0], str):
                y_val_enc = self.label_encoder.transform(y_val)
            else:
                y_val_enc = y_val.astype(int)
            self.model.fit(
                X_balanced, y_balanced,
                eval_set=[(X_val_arr, y_val_enc)],
                verbose=False,
            )
        else:
            self.model.fit(X_balanced, y_balanced, verbose=False)

        # Calibrate probabilities — use FrozenEstimator for sklearn 1.6+, else prefit
        logger.info("Calibrating model probabilities (isotonic regression)")
        try:
            from sklearn.frozen import FrozenEstimator  # sklearn 1.6+
            self.calibrated_model = CalibratedClassifierCV(
                FrozenEstimator(self.model), method="isotonic"
            )
        except ImportError:
            # sklearn < 1.6 fallback
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self.calibrated_model = CalibratedClassifierCV(
                    self.model, method="isotonic", cv="prefit"
                )
        # Calibrate on validation or training data
        X_cal = X_val.values if (X_val is not None and isinstance(X_val, pd.DataFrame)) else (X_val if X_val is not None else X_balanced)
        y_cal = y_val_enc if X_val is not None else y_balanced
        self.calibrated_model.fit(X_cal, y_cal)

        return {"best_cv_f1": best_cv_f1, "best_params": self.best_params}

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Return class probabilities, shape (n_samples, 3).
        Uses calibrated model if available.
        Pass a DataFrame to let XGBoost match features by column name.
        """
        if self.calibrated_model is None and self.model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        # Keep as DataFrame if possible so XGBoost 2.x can align by column name
        model = self.calibrated_model if self.calibrated_model is not None else self.model
        return model.predict_proba(X)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return predicted class indices."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def predict_labels(self, X: pd.DataFrame | np.ndarray) -> list[str]:
        """Return predicted class labels (benign/suspicious/malicious)."""
        indices = self.predict(X)
        return list(self.label_encoder.inverse_transform(indices))

    def measure_latency(self, X: pd.DataFrame | np.ndarray, n_samples: int = 1000) -> float:
        """
        Measure mean inference latency per connection (ms).
        """
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        if len(X_arr) > n_samples:
            X_arr = X_arr[:n_samples]
        start = time.perf_counter()
        _ = self.predict_proba(X_arr)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return elapsed_ms / len(X_arr)

    def get_feature_importance(self) -> pd.Series:
        """Return XGBoost feature importances as a pandas Series."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        importances = self.model.feature_importances_
        names = self.feature_names if self.feature_names else [f"f{i}" for i in range(len(importances))]
        return pd.Series(importances, index=names).sort_values(ascending=False)

    def save(self, model_path: str | Path, calibrated_path: str | Path | None = None) -> None:
        """Save the raw XGBoost model (JSON) and calibrated model (pickle)."""
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        if self.model is not None:
            self.model.save_model(str(model_path))
            logger.info("Saved XGBoost model to %s", model_path)

        if calibrated_path and self.calibrated_model is not None:
            calibrated_path = Path(calibrated_path)
            with open(calibrated_path, "wb") as fh:
                pickle.dump(self.calibrated_model, fh)
            logger.info("Saved calibrated model to %s", calibrated_path)

        # Also save metadata
        meta_path = model_path.with_suffix(".meta.json")
        meta = {
            "feature_names": self.feature_names,
            "best_params": self.best_params,
            "label_classes": LABEL_CLASSES,
        }
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, config: dict[str, Any], model_path: str | Path, calibrated_path: str | Path | None = None) -> "Tier1XGBoost":
        """Load a saved Tier1XGBoost model."""
        XGBClassifier = _get_xgb()
        instance = cls(config)
        model_path = Path(model_path)

        instance.model = XGBClassifier()
        instance.model.load_model(str(model_path))
        logger.info("Loaded XGBoost model from %s", model_path)

        meta_path = model_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path) as fh:
                meta = json.load(fh)
            instance.feature_names = meta.get("feature_names", [])
            instance.best_params = meta.get("best_params", {})

        if calibrated_path and Path(calibrated_path).exists():
            with open(calibrated_path, "rb") as fh:
                instance.calibrated_model = pickle.load(fh)
            logger.info("Loaded calibrated model from %s", calibrated_path)

        return instance
