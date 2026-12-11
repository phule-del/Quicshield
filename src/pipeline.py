"""
End-to-End Pipeline — src/pipeline.py

Orchestrates the full QUICShield AI flow:
  1. Zeek log parsing
  2. Feature extraction (all three groups)
  3. Tier-1 scoring (XGBoost)
  4. Tier-2 scoring (BGMM)
  5. Beta-Binomial fusion
  6. Decision policy
  7. SHAP explanation (top-5 per alert)
  8. Alert emission (JSON → Splunk / dry-run)

All paths/credentials come from config/config.yaml via config_loader.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from config_loader import get_config, get_path, setup_logging

logger = logging.getLogger(__name__)


class QUICShieldPipeline:
    """
    Full end-to-end pipeline controller.

    Parameters
    ----------
    config_path : Optional path to config.yaml (defaults to repo root config)
    dry_run     : If True, no alerts are sent to Splunk
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        dry_run: bool = False,
    ) -> None:
        self.cfg = get_config(config_path)
        setup_logging(config_path)
        self.dry_run = dry_run

        self._tier1_model = None
        self._tier2_model = None
        self._fusion = None
        self._policy = None
        self._shap_explainer = None
        self._splunk_client = None

        self._loaded = False

    # ── Model loading ──────────────────────────────────────────────────────────

    def load_models(self) -> None:
        """Load all trained models from disk."""
        from models.tier1_xgboost import Tier1XGBoost
        from models.tier2_bgmm import Tier2BGMM
        from models.beta_binomial_fusion import BetaBinomialFusion
        from models.decision_policy import DecisionPolicy

        paths = self.cfg["paths"]
        model_path = Path(paths.get("models_dir", "data/processed/models")) / "tier1_xgboost.json"
        cal_path = model_path.with_name("tier1_xgboost_calibrated.pkl")

        if model_path.exists():
            self._tier1_model = Tier1XGBoost.load(self.cfg, model_path, cal_path if cal_path.exists() else None)
            logger.info("Tier-1 model loaded")
        else:
            logger.warning("Tier-1 model not found at %s — run `quicshield train` first", model_path)

        bgmm_dir = Path(paths.get("models_dir", "data/processed/models")) / "tier2_bgmm"
        if bgmm_dir.exists():
            try:
                self._tier2_model = Tier2BGMM.load(self.cfg, bgmm_dir, org_id="default")
                logger.info("Tier-2 BGMM loaded")
            except Exception as exc:
                logger.warning("Tier-2 model load failed: %s", exc)

        self._fusion = BetaBinomialFusion(self.cfg)
        self._policy = DecisionPolicy(self.cfg)
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load_models()

    # ── Feature extraction ────────────────────────────────────────────────────

    def extract_features(
        self,
        zeek_log_dir: str | Path,
        use_zat: bool = True,
        packet_json_path: str | Path | None = None,
    ) -> pd.DataFrame:

        """
        Parse Zeek logs from ``zeek_log_dir`` and return a merged feature DataFrame.

        Parameters
        ----------
        zeek_log_dir      : Directory containing Zeek *.log files.
        use_zat           : Use zat library for Zeek log parsing (preferred).
        packet_json_path  : Optional path to a ``tshark -T json`` export.
                            When provided, true per-packet IAT, bytes/sec, and
                            packet-size variability replace the placeholder values
                            that conn.log alone cannot supply.
        """
        from ingestion.log_parser import parse_zeek_logs, merge_logs_by_uid, parse_tshark_json
        from features.fingerprint_features import extract_fingerprint_features
        from features.behavior_features import extract_behavior_features, enrich_behavior_from_packet_log
        from features.network_context_features import extract_network_context_features
        from features.quic_migration_features import extract_migration_features
        from features.quic_zero_rtt_features import extract_zero_rtt_features
        from features.packet_window_features import extract_packet_window_features

        logger.info("Parsing Zeek logs from %s", zeek_log_dir)
        logs = parse_zeek_logs(zeek_log_dir, use_zat=use_zat)

        conn_df = logs.get("conn", pd.DataFrame())
        ssl_df = logs.get("ssl", pd.DataFrame())
        quic_df = logs.get("quic", pd.DataFrame())
        x509_df = logs.get("x509", pd.DataFrame())

        if conn_df.empty:
            logger.warning("conn.log is empty — no features to extract")
            return pd.DataFrame()

        # Fingerprint features
        fp_feat = pd.DataFrame()
        if not ssl_df.empty:
            fp_feat = extract_fingerprint_features(ssl_df, quic_df=quic_df, x509_df=x509_df)

        # Behavior features (aggregate from conn.log)
        beh_feat = extract_behavior_features(conn_df)

        # ── Optional per-packet enrichment ────────────────────────────────────
        # When a tshark JSON export is available, replace the placeholder IAT
        # values (iat_std = iat_mean * 0.5) with real per-packet statistics.
        packet_df: pd.DataFrame = pd.DataFrame()
        if packet_json_path is not None:
            try:
                packet_df = parse_tshark_json(packet_json_path)
                if not packet_df.empty:
                    beh_feat = enrich_behavior_from_packet_log(beh_feat, packet_df)
                    logger.info("IAT enriched from packet log (%d packets)", len(packet_df))
            except Exception as exc:
                logger.warning("Packet enrichment skipped (%s): %s", packet_json_path, exc)

        # QUIC-specific behavior
        mig_feat = extract_migration_features(conn_df, quic_df=quic_df if not quic_df.empty else None)
        zrtt_feat = extract_zero_rtt_features(conn_df, quic_df=quic_df if not quic_df.empty else None)

        # Merge QUIC-specific into behavior
        if not mig_feat.empty:
            for col in ["migration_count", "migration_frequency", "time_between_migrations", "rapid_migration_flag"]:
                if col in mig_feat.columns:
                    beh_feat[col] = mig_feat[col]
        if not zrtt_feat.empty:
            for col in ["zero_rtt_ratio", "zero_rtt_burst_rate", "zero_rtt_reset_flag"]:
                if col in zrtt_feat.columns:
                    beh_feat[col] = zrtt_feat[col]

        # ── Packet-window features (new — only when packet data available) ────
        # These are appended as additional columns; they do NOT replace existing
        # features and are not in the 54-feature supervised model schema.
        if not packet_df.empty:
            try:
                win_feat = extract_packet_window_features(packet_df, window_seconds=5.0)
                if not win_feat.empty:
                    for col in win_feat.columns:
                        if col not in beh_feat.columns:
                            beh_feat = beh_feat.join(win_feat[[col]], how="left")
                    logger.info("Packet-window features added: %s", list(win_feat.columns))
            except Exception as exc:
                logger.warning("Packet-window feature extraction skipped: %s", exc)

        # Network context features
        paths = self.cfg["paths"]
        ctx_feat = extract_network_context_features(
            conn_df,
            geoip_db=str(get_path("geoip_db")),
            asn_db=str(get_path("asn_db")),
            threat_intel_csv=str(get_path("threat_intel_csv")),
            baseline_hours=self.cfg.get("features", {}).get("rolling_baseline_hours", 24),
        )

        # Merge all feature sets on uid
        frames = [f for f in [fp_feat, beh_feat, ctx_feat] if not f.empty]
        if not frames:
            return pd.DataFrame()

        result = frames[0]
        for f in frames[1:]:
            result = result.join(f, how="outer", rsuffix="_dup")
            # Remove duplicate columns
            dup_cols = [c for c in result.columns if c.endswith("_dup")]
            result = result.drop(columns=dup_cols)

        logger.info("Feature extraction complete: %d connections, %d features", len(result), len(result.columns))
        return result

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score(
        self,
        feature_df: pd.DataFrame,
        conn_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Score a feature DataFrame end-to-end and return an alert DataFrame.

        Parameters
        ----------
        feature_df : Output of extract_features().
        conn_df    : Optional original conn.log for alert metadata (src/dst IP, etc.)

        Returns
        -------
        DataFrame with columns: uid, decision, confidence, tier1_score, tier2_score,
                                 quic_migration_flag, quic_zero_rtt_flag
        """
        self._ensure_loaded()

        from features.feature_registry import get_feature_names

        if feature_df.empty:
            logger.warning("Feature DataFrame is empty -- nothing to score")
            return pd.DataFrame()

        # ── Use the model's own feature list for alignment ────────────────────
        # This guarantees the column order matches what the model was trained on.
        model_feature_names: list[str] | None = None
        if self._tier1_model is not None and hasattr(self._tier1_model, "feature_names"):
            model_feature_names = self._tier1_model.feature_names

        if model_feature_names:
            # Keep only columns the model knows about; fill missing with 0
            available = [c for c in model_feature_names if c in feature_df.columns]
            missing = [c for c in model_feature_names if c not in feature_df.columns]
            if missing:
                logger.warning("Features missing from input (will be zero-filled): %s", missing[:10])
            X = feature_df.reindex(columns=model_feature_names, fill_value=0).fillna(0)
            logger.info("Aligned %d features from model metadata (%d present, %d zero-filled)",
                        len(model_feature_names), len(available), len(missing))
        else:
            # Fallback: use registry-based selection
            fp_cols = [c for c in get_feature_names("fingerprint") if c in feature_df.columns]
            beh_cols = [c for c in get_feature_names("behavior") if c in feature_df.columns]
            ctx_cols = [c for c in get_feature_names("network_context") if c in feature_df.columns]
            all_cols = fp_cols + beh_cols + ctx_cols
            numeric_cols = [c for c in all_cols
                            if pd.api.types.is_numeric_dtype(feature_df[c])]
            if not numeric_cols:
                logger.error("No numeric feature columns available for scoring")
                return pd.DataFrame()
            X = feature_df[numeric_cols].copy().fillna(0)

        # For QUIC flag lookup, use the original feature_df
        beh_cols = [c for c in get_feature_names("behavior") if c in feature_df.columns]
        ctx_cols = [c for c in get_feature_names("network_context") if c in feature_df.columns]

        # Tier-1 scoring
        tier1_proba = np.zeros((len(X), 3))  # fallback
        if self._tier1_model is not None:
            try:
                tier1_proba = self._tier1_model.predict_proba(X)
            except Exception as exc:
                logger.warning("Tier-1 scoring failed: %s", exc)

        # Tier-2 scoring
        tier2_scores = np.zeros(len(X))
        if self._tier2_model is not None:
            try:
                beh_ctx_cols = [c for c in beh_cols + ctx_cols if c in X.columns]
                if beh_ctx_cols:
                    tier2_scores = self._tier2_model.score_anomaly(X[beh_ctx_cols])
            except Exception as exc:
                logger.warning("Tier-2 scoring failed: %s", exc)

        # QUIC abuse flags — sanitise NaN/inf before integer conversion.
        # Zeek real-pcap parsing can leave NaN in these columns when a connection
        # has no migration/0-RTT events. np.nan.astype(int) produces INT64_MIN
        # on Windows, which causes equal-and-opposite cancellation to 0.0 in the
        # Beta-Binomial denominator (ZeroDivisionError).
        def _safe_flag_array(series_or_none) -> np.ndarray:
            arr = series_or_none.values if hasattr(series_or_none, "values") else series_or_none
            arr = np.where(np.isfinite(arr.astype(float)), arr.astype(float), 0.0)
            return np.clip(arr, 0, 1).astype(int)

        mig_flags  = _safe_flag_array(feature_df.get("rapid_migration_flag",  pd.Series(0, index=feature_df.index)))
        zrtt_flags = _safe_flag_array(feature_df.get("zero_rtt_reset_flag",   pd.Series(0, index=feature_df.index)))


        # Fusion
        confidence_scores = self._fusion.fuse_batch(tier1_proba, tier2_scores, mig_flags, zrtt_flags)

        # Decision
        decisions = self._policy.decide_batch(confidence_scores)

        results = pd.DataFrame({
            "uid": feature_df.index,
            "decision": decisions,
            "confidence": confidence_scores,
            # Tier-1 class probabilities — LabelEncoder alphabetical sort means:
            #   proba[:,0] = P(benign)  proba[:,1] = P(malicious)  proba[:,2] = P(suspicious)
            "tier1_score": tier1_proba[:, 1] if tier1_proba.shape[1] >= 2 else tier1_proba[:, -1],
            "p_malicious": tier1_proba[:, 1] if tier1_proba.shape[1] >= 2 else tier1_proba[:, -1],
            "p_suspicious": tier1_proba[:, 2] if tier1_proba.shape[1] >= 3 else np.zeros(len(X)),
            "tier2_score": tier2_scores,
            "quic_migration_flag": mig_flags,
            "quic_zero_rtt_flag": zrtt_flags,
            # Network metadata — populated from feature_df if available (empty for synthetic/parquet-only runs)
            # fillna ensures "nan" string never appears in output
            "src_ip":   [str(v) if str(v) not in ("nan", "None", "") else "" for v in
                         feature_df.get("src_ip", pd.Series("", index=feature_df.index)).values],
            "dst_ip":   [str(v) if str(v) not in ("nan", "None", "") else "" for v in
                         feature_df.get("dst_ip", pd.Series("", index=feature_df.index)).values],
            "src_port": [int(v) if not (isinstance(v, float) and np.isnan(v)) else 0 for v in
                         feature_df.get("src_port", pd.Series(0, index=feature_df.index)).values],
            "dst_port": [int(v) if not (isinstance(v, float) and np.isnan(v)) else 443 for v in
                         feature_df.get("dst_port", pd.Series(443, index=feature_df.index)).values],
            "sni":      [str(v) if str(v) not in ("nan", "None", "") else "" for v in
                         feature_df.get("sni", pd.Series("", index=feature_df.index)).values],
        })

        logger.info(
            "Scoring complete: %d connections | %s",
            len(results),
            results["decision"].value_counts().to_dict(),
        )
        return results

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run(
        self,
        pcap_path: str | Path,
        output_alerts: bool = True,
        packet_json_path: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        """
        Full pipeline: pcap → Zeek → features → score → alert.

        Parameters
        ----------
        pcap_path         : Path to input pcap file.
        output_alerts     : If True, emit alerts to Splunk (or dry-run file).
        packet_json_path  : Optional path to a tshark -T json export of the same
                            pcap. When provided, per-packet IAT/window features
                            are computed from real packet timestamps rather than
                            conn.log approximations.
        """
        from ingestion.zeek_runner import ZeekRunner
        from ingestion.log_parser import parse_zeek_logs
        from alerting.alert_schema import make_alert
        from alerting.splunk_hec_client import SplunkHECClient

        paths = self.cfg["paths"]
        logger.info("Starting QUICShield pipeline on %s", pcap_path)

        # Step 1: Run Zeek
        runner = ZeekRunner(
            zeek_binary=paths.get("zeek_binary", "zeek"),
            zeek_logs_dir=paths.get("zeek_logs_dir", "data/zeek_logs"),
        )
        log_dir = runner.run_on_pcap(pcap_path)

        # Step 1b: Parse conn.log now so we have conn_df for alert metadata.
        # parse_zeek_logs returns empty DataFrames (not exceptions) for missing logs.
        try:
            _logs = parse_zeek_logs(log_dir, use_zat=True)
        except Exception as exc:
            logger.warning("Log pre-parse for alert metadata failed: %s — metadata lookup disabled", exc)
            _logs = {}
        conn_df: pd.DataFrame = _logs.get("conn", pd.DataFrame())

        # Step 2: Extract features (pass optional packet JSON for IAT enrichment)
        feature_df = self.extract_features(log_dir, packet_json_path=packet_json_path)
        if feature_df.empty:
            logger.warning("No features extracted — pipeline returning empty result")
            return pd.DataFrame()

        # Step 3: Score
        scored_df = self.score(feature_df)

        # Step 4: Emit alerts
        if output_alerts and not scored_df.empty:
            client = SplunkHECClient.from_config(self.cfg, dry_run=self.dry_run)

            # Build a uid→metadata lookup from conn_df for alert enrichment.
            # conn_df may be empty for captures where conn.log was not produced;
            # that is safe — meta_lookup will simply be empty and row-level
            # fields from scored_df will be used as fallback.
            meta_lookup: dict = {}
            if not conn_df.empty:
                try:
                    # conn_df may be indexed by uid (zat) or have uid as column
                    if "uid" in conn_df.columns:
                        meta_lookup = {
                            str(r["uid"]): r
                            for _, r in conn_df.iterrows()
                        }
                    else:
                        # Assume uid is the DataFrame index
                        for uid_val, meta_row in conn_df.iterrows():
                            meta_lookup[str(uid_val)] = meta_row
                except Exception as exc:
                    logger.warning("Could not build conn metadata lookup: %s", exc)

            alerts_sent = 0
            for _, row in scored_df.iterrows():
                if row["decision"] in ("Suspicious", "Malicious"):
                    uid_str = str(row["uid"])
                    meta = meta_lookup.get(uid_str, {})
                    # Prefer conn.log metadata; fall back to scored_df columns.
                    src_ip = str(meta.get("id.orig_h", row.get("src_ip", "")))
                    dst_ip = str(meta.get("id.resp_h", row.get("dst_ip", "")))
                    try:
                        src_port = int(meta.get("id.orig_p", row.get("src_port", 0)))
                    except (TypeError, ValueError):
                        src_port = 0
                    try:
                        dst_port = int(meta.get("id.resp_p", row.get("dst_port", 443)))
                    except (TypeError, ValueError):
                        dst_port = 443
                    sni = str(meta.get("server_name", row.get("sni", "")))
                    try:
                        alert = make_alert(
                            conn_id=uid_str,
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            src_port=src_port,
                            dst_port=dst_port,
                            sni=sni,
                            decision=str(row["decision"]),
                            confidence=float(row["confidence"]),
                            tier1_score=float(row["tier1_score"]),
                            tier2_score=float(row["tier2_score"]),
                            quic_migration_flag=int(row["quic_migration_flag"]),
                            quic_zero_rtt_flag=int(row["quic_zero_rtt_flag"]),
                            model_version=self.cfg.get("alerting", {}).get("model_version", "1.0.0"),
                        )
                        if client.send_alert(alert.to_dict()):
                            alerts_sent += 1
                    except Exception as exc:
                        logger.warning("Alert construction failed for uid=%s: %s", uid_str, exc)
            logger.info("Alerts emitted: %d", alerts_sent)

        return scored_df
