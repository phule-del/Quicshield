"""
Decision Policy — src/models/decision_policy.py

Converts fused confidence scores into categorical decisions:
  Benign / Suspicious / Malicious

Thresholds are config-driven (never hardcoded).
Reports precision/recall at multiple threshold pairs.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

logger = logging.getLogger(__name__)

# Valid decision labels
DECISION_BENIGN = "Benign"
DECISION_SUSPICIOUS = "Suspicious"
DECISION_MALICIOUS = "Malicious"


class DecisionPolicy:
    """
    Maps confidence scores to security decisions.

    Parameters
    ----------
    config : Master config dict. Uses config['decision'] for thresholds.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        decision_cfg = config.get("decision", {})
        self.suspicious_threshold = float(decision_cfg.get("suspicious_threshold", 0.30))
        self.malicious_threshold = float(decision_cfg.get("malicious_threshold", 0.70))
        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        if not (0.0 <= self.suspicious_threshold < self.malicious_threshold <= 1.0):
            raise ValueError(
                f"Invalid thresholds: suspicious={self.suspicious_threshold}, "
                f"malicious={self.malicious_threshold}. "
                f"Must satisfy 0 ≤ suspicious < malicious ≤ 1."
            )

    def decide(self, confidence: float) -> str:
        """
        Map a single confidence score to a decision label.

        Splits are:
          [0, suspicious_threshold) → Benign
          [suspicious_threshold, malicious_threshold) → Suspicious
          [malicious_threshold, 1] → Malicious
        """
        if confidence >= self.malicious_threshold:
            return DECISION_MALICIOUS
        elif confidence >= self.suspicious_threshold:
            return DECISION_SUSPICIOUS
        else:
            return DECISION_BENIGN

    def decide_batch(self, confidence_scores: np.ndarray) -> list[str]:
        """Vectorized decision for an array of confidence scores."""
        decisions = np.full(len(confidence_scores), DECISION_BENIGN, dtype=object)
        decisions[confidence_scores >= self.suspicious_threshold] = DECISION_SUSPICIOUS
        decisions[confidence_scores >= self.malicious_threshold] = DECISION_MALICIOUS
        return list(decisions)

    def severity_code(self, decision: str) -> int:
        """Map decision to integer severity (for CEF / SIEM)."""
        return {DECISION_BENIGN: 1, DECISION_SUSPICIOUS: 5, DECISION_MALICIOUS: 10}.get(decision, 0)

    def evaluate_thresholds(
        self,
        confidence_scores: np.ndarray,
        y_true_binary: np.ndarray,
        threshold_pairs: list[tuple[float, float]] | None = None,
    ) -> pd.DataFrame:
        """
        Report precision/recall/F1 at multiple threshold pairs.

        Parameters
        ----------
        confidence_scores : Array of fused confidence scores.
        y_true_binary     : Ground-truth binary labels (0=benign, 1=malicious/suspicious).
        threshold_pairs   : List of (suspicious, malicious) tuples to evaluate.

        Returns
        -------
        DataFrame with columns: suspicious_thresh, malicious_thresh,
                                 precision, recall, f1, tp, fp, fn, tn.
        """
        if threshold_pairs is None:
            threshold_pairs = [
                (0.20, 0.50),
                (0.25, 0.60),
                (0.30, 0.70),   # default
                (0.35, 0.75),
                (0.40, 0.80),
            ]

        rows = []
        for susp_t, mal_t in threshold_pairs:
            # Binary: everything at or above suspicious_threshold = positive
            y_pred_binary = (confidence_scores >= susp_t).astype(int)

            tp = int(np.sum((y_pred_binary == 1) & (y_true_binary == 1)))
            fp = int(np.sum((y_pred_binary == 1) & (y_true_binary == 0)))
            fn = int(np.sum((y_pred_binary == 0) & (y_true_binary == 1)))
            tn = int(np.sum((y_pred_binary == 0) & (y_true_binary == 0)))

            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2 * precision * recall / (precision + recall + 1e-9)

            rows.append({
                "suspicious_thresh": susp_t,
                "malicious_thresh": mal_t,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            })

        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        return (
            f"DecisionPolicy("
            f"suspicious≥{self.suspicious_threshold}, "
            f"malicious≥{self.malicious_threshold})"
        )
