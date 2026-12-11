"""
Beta-Binomial Bayesian Confidence Fusion — src/models/beta_binomial_fusion.py

Fuses Tier-1 XGBoost class probability, Tier-2 BGMM anomaly score, and
QUIC-specific abuse flags into a single posterior confidence score.

Maintains a Beta(α, β) posterior per decision-bucket, representing:
  "how often has this cluster/class historically turned out malicious?"

Analyst Feedback Loop
---------------------
  - Analyst marks alert as True Positive  → α += 1 (more malicious evidence)
  - Analyst marks alert as False Positive → β += 1 (more benign evidence)
  - Posteriors persisted to data/processed/beta_binomial_state.json
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default uninformative Beta(1, 1) priors
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0


class BetaBinomialFusion:
    """
    Beta-Binomial Bayesian confidence fusion layer.

    Parameters
    ----------
    config : Master config dict (for alpha_init, beta_init, state path).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        fusion_cfg = config.get("fusion", {})
        self.alpha_init = float(fusion_cfg.get("alpha_init", DEFAULT_ALPHA))
        self.beta_init = float(fusion_cfg.get("beta_init", DEFAULT_BETA))
        self.state_path = Path(config["paths"]["beta_binomial_state"])

        # Posterior state: bucket_id → [alpha, beta]
        # bucket_id can be: XGBoost predicted class or BGMM component ID
        self._state: dict[str, list[float]] = defaultdict(
            lambda: [self.alpha_init, self.beta_init]
        )

        # Try to load existing state
        self._load_state()

    # ── Core scoring ──────────────────────────────────────────────────────────

    def fuse(
        self,
        tier1_proba: np.ndarray,
        tier2_score: float,
        quic_migration_flag: int = 0,
        quic_zero_rtt_flag: int = 0,
        bucket_id: str = "global",
    ) -> float:
        """
        Compute fused confidence score for a single connection.

        Parameters
        ----------
        tier1_proba         : XGBoost probability array [P(benign), P(suspicious), P(malicious)]
        tier2_score         : BGMM anomaly score in [0, 1]
        quic_migration_flag : Binary flag for rapid connection migration abuse
        quic_zero_rtt_flag  : Binary flag for 0-RTT abuse/replay
        bucket_id           : Posterior bucket to read from (e.g. predicted class or org+class)

        Returns
        -------
        Posterior mean confidence score in [0, 1] representing probability of maliciousness.
        """
        # ── Class index mapping (LabelEncoder sorts alphabetically) ───────────
        # LabelEncoder.fit(["benign","suspicious","malicious"]) sorts to:
        #   index 0 = benign, index 1 = malicious, index 2 = suspicious
        # This is opposite to LABEL_CLASSES list order — proba columns are:
        #   proba[:,0] = P(benign)     proba[:,1] = P(malicious)  proba[:,2] = P(suspicious)
        p_malicious_t1  = float(tier1_proba[1]) if len(tier1_proba) >= 2 else 0.0
        p_suspicious_t1 = float(tier1_proba[2]) if len(tier1_proba) >= 3 else 0.0

        # QUIC abuse evidence weight (each flag adds 0.1 to the evidence)
        quic_boost = 0.10 * (quic_migration_flag + quic_zero_rtt_flag)

        # Combined evidence signal — weights sum to 1.0:
        #   Tier-1 malicious (0.50), Tier-1 suspicious (0.20),
        #   Tier-2 BGMM anomaly (0.20), QUIC-specific flags (0.10)
        # This produces distinct confidence floors:
        #   Benign    (p_mal=0, p_sus=0): evidence=0.00 -> confidence=0.333
        #   Suspicious(p_mal=0, p_sus=1): evidence=0.20 -> confidence=0.400
        #   Malicious (p_mal=1, p_sus=0): evidence=0.50 -> confidence=0.500
        evidence = (
            0.50 * p_malicious_t1
            + 0.20 * p_suspicious_t1
            + 0.20 * float(tier2_score)
            + 0.10 * min(quic_boost, 1.0)
        )
        # Clamp evidence to [0.0, 1.0].
        # Non-finite QUIC flags (NaN from Zeek real pcap) can produce INT64_MIN
        # via numpy astype(int), causing equal-and-opposite cancellation in the
        # denominator (alpha_new + beta_new → 0.0) → ZeroDivisionError.
        evidence = max(0.0, min(1.0, evidence))
        if not (0.0 <= evidence <= 1.0):  # unreachable, but defensive
            logger.error("Non-finite evidence computed; using 0.0. Inputs: T1=%s T2=%s mig=%s zrtt=%s",
                         tier1_proba, tier2_score, quic_migration_flag, quic_zero_rtt_flag)
            evidence = 0.0
        alpha, beta = self._state[bucket_id]
        # Fractional update: treat evidence as a soft observation
        # (Bayesian update: observe a Bernoulli draw proportional to evidence)
        alpha_new = alpha + evidence
        beta_new = beta + (1.0 - evidence)

        # Posterior mean = alpha / (alpha + beta)
        denom = alpha_new + beta_new
        if denom == 0.0 or not np.isfinite(denom):
            logger.error(
                "Invalid Beta posterior denominator=%.6g (alpha=%.4f beta=%.4f evidence=%.4f) "
                "— falling back to uninformative prior mean 0.333",
                denom, alpha, beta, evidence,
            )
            return 1.0 / 3.0   # Beta(1,1) posterior mean — safe neutral fallback
        confidence = alpha_new / denom

        logger.debug(
            "Fusion [%s]: T1=%.3f, T2=%.3f, QUIC_boost=%.2f -> evidence=%.3f, confidence=%.3f",
            bucket_id, p_malicious_t1, tier2_score, quic_boost, evidence, confidence,
        )

        return float(confidence)

    def fuse_batch(
        self,
        tier1_probas: np.ndarray,
        tier2_scores: np.ndarray,
        quic_migration_flags: Optional[np.ndarray] = None,
        quic_zero_rtt_flags: Optional[np.ndarray] = None,
        bucket_ids: Optional[list[str]] = None,
    ) -> np.ndarray:
        """
        Vectorized fuse() for a batch of connections.

        Returns
        -------
        Array of confidence scores, shape (n_samples,).
        """
        n = len(tier1_probas)
        if quic_migration_flags is None:
            quic_migration_flags = np.zeros(n, dtype=int)
        if quic_zero_rtt_flags is None:
            quic_zero_rtt_flags = np.zeros(n, dtype=int)
        if bucket_ids is None:
            bucket_ids = ["global"] * n

        scores = np.empty(n, dtype=float)
        for i in range(n):
            scores[i] = self.fuse(
                tier1_probas[i],
                float(tier2_scores[i]),
                int(quic_migration_flags[i]),
                int(quic_zero_rtt_flags[i]),
                bucket_ids[i],
            )
        return scores

    # ── Analyst feedback loop ─────────────────────────────────────────────────

    def record_true_positive(self, bucket_id: str = "global") -> None:
        """Analyst confirms this alert as TP → update α for that bucket."""
        self._state[bucket_id][0] += 1.0
        logger.info("TP feedback recorded for bucket '%s' -> alpha=%.1f", bucket_id, self._state[bucket_id][0])
        self._save_state()

    def record_false_positive(self, bucket_id: str = "global") -> None:
        """Analyst marks alert as FP → update β for that bucket."""
        self._state[bucket_id][1] += 1.0
        logger.info("FP feedback recorded for bucket '%s' -> beta=%.1f", bucket_id, self._state[bucket_id][1])
        self._save_state()

    def get_bucket_posterior(self, bucket_id: str = "global") -> dict[str, float]:
        """Return the current Beta(α, β) parameters for a bucket."""
        alpha, beta = self._state[bucket_id]
        return {
            "alpha": alpha,
            "beta": beta,
            "posterior_mean": alpha / (alpha + beta),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_state(self) -> None:
        """Persist Beta posterior state to JSON."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w") as fh:
            json.dump(dict(self._state), fh, indent=2)

    def _load_state(self) -> None:
        """Load Beta posterior state from JSON if it exists."""
        if self.state_path.exists():
            try:
                with open(self.state_path) as fh:
                    loaded = json.load(fh)
                for k, v in loaded.items():
                    # Validate: each bucket must have [alpha, beta] with both > 0 and finite
                    if (
                        isinstance(v, (list, tuple)) and len(v) == 2
                        and all(np.isfinite(x) and x > 0 for x in v)
                    ):
                        self._state[k] = list(v)
                    else:
                        logger.warning(
                            "Skipping invalid Beta state for bucket '%s': %s — using default prior", k, v
                        )
                logger.info("Loaded Beta-Binomial state from %s (%d buckets)", self.state_path, len(loaded))
            except Exception as exc:
                logger.warning("Failed to load Beta-Binomial state: %s — starting fresh", exc)

    def save(self) -> None:
        """Public method to force-save state."""
        self._save_state()
