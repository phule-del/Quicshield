"""
Live QUIC Baseline Detector — src/models/live_baseline.py

Learns a robust non-parametric baseline from 5-second tumbling windows of
live-packet features (pw_* columns from packet_window_features.py), then
evaluates new windows against that baseline using a Modified Z-score anomaly
index.

This module is COMPLETELY SEPARATE from the supervised 54-feature XGBoost
model and its Beta-Binomial fusion layer.  It does NOT modify any trained
model files, feature schemas, or alerting weights.

Design decisions
----------------
- Features used: pw_bytes_per_second, pw_pkt_count, pw_iat_mean_ms,
                 pw_pkt_size_cv  (observable from live captures without labels)
- Baseline statistics: Median + MAD (robust to outliers, no normality assumed)
- Anomaly metric: Modified Z-score = 0.6745 * (x - median) / scale
                  Only upward surges count (volume/rate anomalies).
  max over features is used as the window score.
- Threshold: provisionally the max(99th percentile of fitting scores, 3.0)
- State persistence: JSON at path from config['paths']['live_baseline_state']
- Baseline exceedance = statistical anomaly indicator, NOT proof of malice.

Minimum observations
--------------------
At least 10 fitting windows are required before the baseline is considered
reliable.  Fewer observations are stored but the baseline is flagged as
insufficient and a WARNING is emitted on every evaluate() call.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Features derived purely from live packet metadata (no labels required)
_BASELINE_FEATURES = [
    "pw_bytes_per_second",
    "pw_pkt_count",
    "pw_iat_mean_ms",
    "pw_pkt_size_cv",
]

_MIN_FIT_WINDOWS = 10   # below this, baseline is flagged as insufficient
_ANOMALY_THRESHOLD_FLOOR = 3.0   # Modified Z-score floor (3-MAD rule)
_BASELINE_VERSION = "1.0"


class LiveBaselineDetector:
    """
    Persistent live-QUIC baseline detector based on packet-window features.

    Parameters
    ----------
    config : Master config dict.  Uses config['paths']['live_baseline_state']
             for persistence.  Falls back to data/processed/live_baseline_state.json.
    """

    def __init__(
        self,
        config: dict[str, Any],
        state_path: str | Path | None = None,
        load_state: bool = True,
    ) -> None:
        self.cfg = config
        if state_path is not None:
            p = Path(state_path)
        else:
            state_raw = config.get("paths", {}).get(
                "live_baseline_state", "data/processed/live_baseline_state.json"
            )
            p = Path(state_raw)
        if not p.is_absolute():
            repo_root = Path(__file__).parent.parent.parent
            p = repo_root / p
        self.state_path = p

        # In-memory state — populated by learn() or _load_state()
        self._profile: dict[str, dict[str, float]] = {}
        self._threshold: float = _ANOMALY_THRESHOLD_FLOOR
        self._n_fit_windows: int = 0
        self._window_seconds: float = 5.0
        self._learned_at: Optional[str] = None
        self._is_sufficient: bool = False
        self._baseline_version: str = _BASELINE_VERSION

        if load_state:
            self._load_state()

    # ── Public API ─────────────────────────────────────────────────────────────

    def learn(
        self,
        packet_df: pd.DataFrame,
        window_seconds: float = 5.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Fit the baseline from a per-packet DataFrame.

        Parameters
        ----------
        packet_df      : Output of parse_tshark_json().  Required columns:
                         uid, ts, frame_len, direction, is_quic.
        window_seconds : Tumbling window length in seconds.
        force          : If True, overwrite existing baseline without prompting.

        Returns
        -------
        dict with keys: n_fit_windows, threshold, is_sufficient, profile summary.
        """
        from features.packet_window_features import extract_packet_window_features

        if self._is_sufficient and not force:
            logger.warning(
                "A sufficient baseline already exists (%d windows, learned %s). "
                "Pass force=True to overwrite.",
                self._n_fit_windows, self._learned_at,
            )
            return self.status()

        if packet_df.empty:
            raise ValueError("packet_df is empty — cannot learn baseline.")

        # Extract all tumbling windows (per_flow=False keeps time resolution)
        logger.info("Extracting %s-second windows for baseline fitting…", window_seconds)
        window_df = extract_packet_window_features(
            packet_df, window_seconds=window_seconds, per_flow=False
        )

        if window_df.empty:
            raise ValueError("No valid windows extracted from packet data.")

        # Use 70 % for fitting, hold 30 % to calibrate threshold
        n_total = len(window_df)
        n_fit = max(1, int(n_total * 0.70))
        if n_fit == n_total and n_total > 1:
            n_fit = n_total - 1

        fit_df = window_df.iloc[:n_fit]
        cal_df = window_df.iloc[n_fit:] if n_total > n_fit else window_df

        self._profile = self._compute_robust_profile(fit_df)
        self._window_seconds = window_seconds

        # Calibrate threshold from the fit set's own distribution
        fit_scores = self._score_windows(fit_df)
        raw_tau = float(np.percentile(fit_scores, 99.0)) if len(fit_scores) else 0.0
        self._threshold = max(_ANOMALY_THRESHOLD_FLOOR, raw_tau)

        self._n_fit_windows = n_fit
        self._is_sufficient = n_fit >= _MIN_FIT_WINDOWS
        self._learned_at = datetime.now(timezone.utc).isoformat()

        if not self._is_sufficient:
            logger.warning(
                "Baseline has only %d fitting windows (minimum recommended: %d). "
                "Anomaly thresholds will be unreliable.",
                n_fit, _MIN_FIT_WINDOWS,
            )

        self._save_state()
        logger.info(
            "Baseline learned: %d fitting windows, threshold=%.3f, sufficient=%s",
            self._n_fit_windows, self._threshold, self._is_sufficient,
        )
        return self.status()

    def evaluate(
        self,
        packet_df: pd.DataFrame,
        window_seconds: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Evaluate new traffic against the learned baseline.

        Parameters
        ----------
        packet_df      : Per-packet DataFrame (same schema as for learn()).
        window_seconds : If provided, override the stored window length.

        Returns
        -------
        DataFrame indexed by window_id with columns:
            anomaly_score, is_anomaly, threshold, pw_* features, exceeded_features.
        Rows with anomaly_score > threshold are flagged as anomalous.
        """
        from features.packet_window_features import extract_packet_window_features

        if not self._profile:
            raise RuntimeError(
                "No baseline has been learned yet.  Run `quicshield baseline-learn` first."
            )

        if not self._is_sufficient:
            logger.warning(
                "Baseline has fewer than %d windows (%d). "
                "Anomaly scores may be unreliable.",
                _MIN_FIT_WINDOWS, self._n_fit_windows,
            )

        wlen = window_seconds or self._window_seconds
        window_df = extract_packet_window_features(
            packet_df, window_seconds=wlen, per_flow=False
        )

        if window_df.empty:
            logger.warning("evaluate(): no windows extracted — returning empty result")
            return pd.DataFrame()

        scores = self._score_windows(window_df)
        is_anomaly = scores > self._threshold

        # Which features exceeded their 99th-percentile baseline threshold?
        exceeded: list[str] = []
        for idx in window_df.index:
            row_exceeded: list[str] = []
            for feat, stats in self._profile.items():
                if feat in window_df.columns:
                    val = window_df.at[idx, feat]
                    if pd.isna(val):
                        continue
                    scale = stats.get("scale", stats.get("mad", 1.0))
                    if scale <= 0:
                        scale = 1.0
                    z = 0.6745 * (float(val) - stats["median"]) / scale
                    if z > self._threshold:
                        row_exceeded.append(feat)
            exceeded.append(", ".join(row_exceeded) if row_exceeded else "")

        result = window_df.copy()
        result["anomaly_score"] = scores.values
        result["is_anomaly"] = is_anomaly.values
        result["threshold"] = self._threshold
        result["exceeded_features"] = exceeded

        n_anomaly = int(is_anomaly.sum())
        logger.info(
            "Baseline evaluation: %d windows, %d anomalous (%.1f%%), threshold=%.3f",
            len(result), n_anomaly, 100.0 * n_anomaly / max(1, len(result)), self._threshold,
        )
        return result

    def status(self) -> dict[str, Any]:
        """Return a human-readable status dict."""
        return {
            "is_sufficient": self._is_sufficient,
            "n_fit_windows": self._n_fit_windows,
            "min_required_windows": _MIN_FIT_WINDOWS,
            "threshold": self._threshold,
            "window_seconds": self._window_seconds,
            "learned_at": self._learned_at,
            "baseline_version": self._baseline_version,
            "state_path": str(self.state_path),
            "features_profiled": list(self._profile.keys()),
            "profile_summary": {
                feat: {
                    "median": round(s["median"], 4),
                    "mad": round(s["mad"], 4),
                    "q95": round(s["q95"], 4),
                    "q99": round(s["q99"], 4),
                }
                for feat, s in self._profile.items()
            },
        }

    def reset(self) -> None:
        """Delete the stored baseline state (irreversible for that file only)."""
        self._profile = {}
        self._threshold = _ANOMALY_THRESHOLD_FLOOR
        self._n_fit_windows = 0
        self._is_sufficient = False
        self._learned_at = None
        if self.state_path.exists():
            self.state_path.unlink()
            logger.info("Baseline state deleted: %s", self.state_path)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _compute_robust_profile(
        self, window_df: pd.DataFrame
    ) -> dict[str, dict[str, float]]:
        """Compute Median + MAD (+ fallback scale) for each baseline feature."""
        profile: dict[str, dict[str, float]] = {}
        for feat in _BASELINE_FEATURES:
            if feat not in window_df.columns:
                logger.debug("Feature '%s' not present in window data — skipping", feat)
                continue
            vals = window_df[feat].dropna().values.astype(float)
            if len(vals) == 0:
                logger.debug("Feature '%s' has no valid (non-NaN) values — skipping", feat)
                continue
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            # When >50 % of values are identical to the median, MAD collapses to 0.
            # Fall back: mean absolute deviation, then std dev, then 1.0.
            if mad < 1e-6:
                mean_ad = float(np.mean(np.abs(vals - med)))
                scale = mean_ad if mean_ad > 1e-6 else (float(np.std(vals)) or 1.0)
            else:
                scale = mad

            profile[feat] = {
                "median": med,
                "mad": mad,
                "scale": scale,
                "q95": float(np.percentile(vals, 95)),
                "q99": float(np.percentile(vals, 99)),
                "max": float(np.max(vals)),
                "n_obs": int(len(vals)),
            }
        return profile

    def _score_windows(self, window_df: pd.DataFrame) -> pd.Series:
        """
        Compute Modified Z-score anomaly index for each window row.
        Only upward surges count (volume/rate anomalies).
        Returns a Series aligned to window_df.index.
        """
        scores = pd.Series(0.0, index=window_df.index, dtype=float)
        for feat, stats in self._profile.items():
            if feat not in window_df.columns:
                continue
            vals = window_df[feat].fillna(stats["median"]).values.astype(float)
            scale = stats.get("scale", stats.get("mad", 1.0))
            if scale <= 0:
                scale = 1.0
            z = 0.6745 * (vals - stats["median"]) / scale
            pos_z = np.maximum(0.0, z)
            scores = np.maximum(scores, pos_z)
        return scores

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "baseline_version": self._baseline_version,
            "learned_at": self._learned_at,
            "window_seconds": self._window_seconds,
            "n_fit_windows": self._n_fit_windows,
            "is_sufficient": self._is_sufficient,
            "threshold": self._threshold,
            "profile": self._profile,
        }
        with open(self.state_path, "w") as fh:
            json.dump(state, fh, indent=2)
        logger.info("Baseline state saved to %s", self.state_path)

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            with open(self.state_path) as fh:
                state = json.load(fh)
            self._baseline_version = state.get("baseline_version", _BASELINE_VERSION)
            self._learned_at = state.get("learned_at")
            self._window_seconds = float(state.get("window_seconds", 5.0))
            self._n_fit_windows = int(state.get("n_fit_windows", 0))
            self._is_sufficient = bool(state.get("is_sufficient", False))
            self._threshold = float(state.get("threshold", _ANOMALY_THRESHOLD_FLOOR))
            raw_profile = state.get("profile", {})
            # Validate each entry has required keys and finite numeric values
            profile: dict[str, dict[str, float]] = {}
            for feat, stats in raw_profile.items():
                if isinstance(stats, dict) and all(
                    k in stats for k in ("median", "mad", "scale")
                ):
                    if all(np.isfinite(v) for v in [stats["median"], stats["mad"], stats["scale"]]):
                        profile[feat] = stats
                    else:
                        logger.warning("Non-finite values in baseline profile for '%s' — skipping", feat)
                else:
                    logger.warning("Incomplete profile entry for '%s' — skipping", feat)
            self._profile = profile
            logger.info(
                "Live baseline state loaded from %s (%d features, %d windows, sufficient=%s)",
                self.state_path, len(self._profile), self._n_fit_windows, self._is_sufficient,
            )
        except Exception as exc:
            logger.warning("Failed to load live baseline state from %s: %s — starting fresh", self.state_path, exc)
