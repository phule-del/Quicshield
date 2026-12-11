"""
Behavior Features — src/features/behavior_features.py

Derives flow/timing/statistical features from Zeek conn.log.
All feature names MUST match the registry in feature_registry.py.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew as scipy_skew

logger = logging.getLogger(__name__)

# Idle-gap threshold: gaps larger than this (seconds) count as "idle periods"
_IDLE_GAP_THRESHOLD_S = 1.0
# Burst window for burstiness calculation (seconds)
_BURST_WINDOW_S = 0.1


def _safe_ratio(a: float, b: float, default: float = 0.0) -> float:
    """Return a/b, or default if b == 0."""
    return a / b if b != 0 else default


def _to_float(val: Any, default: float = 0.0) -> float:
    """
    Safely convert Zeek log field values to float.

    Handles:
      - pandas Timedelta (Zeek 'duration' column when parsed via zat/pandas)
      - NaT, NaN, None
      - Normal int/float/str
    """
    if val is None:
        return default
    if isinstance(val, pd.Timedelta):
        return val.total_seconds() if not pd.isnull(val) else default
    try:
        result = float(val)
        return result if not (result != result) else default  # NaN check
    except (TypeError, ValueError):
        return default


def _burstiness_index(iat_mean: float, iat_std: float) -> float:
    """
    Burstiness = (σ - μ) / (σ + μ)
    Range [-1, 1]; 1 = very bursty, -1 = perfectly regular, 0 = Poisson.
    """
    denom = iat_std + iat_mean
    return _safe_ratio(iat_std - iat_mean, denom, default=0.0)


def extract_behavior_features(conn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract all behavior-group features from Zeek conn.log.

    Expected conn.log columns (Zeek defaults):
        uid, ts, id.orig_h, id.orig_p, id.resp_h, id.resp_p,
        proto, service, duration, orig_bytes, resp_bytes,
        conn_state, missed_bytes, orig_pkts, resp_pkts,
        orig_ip_bytes, resp_ip_bytes

    Inter-arrival times are approximated from conn.log since Zeek conn.log
    only provides aggregate counts, not per-packet timestamps. For per-packet
    IAT, we would need packet.log or raw pcap access; this is documented in
    docs/decisions.md §BEHAVIOR.

    Returns
    -------
    DataFrame indexed by uid with all behavior feature columns.
    """
    logger.info("Extracting behavior features from %d conn records", len(conn_df))

    rows: list[dict[str, Any]] = []

    for _, row in conn_df.iterrows():
        uid = row.get("uid", "")
        # Use _to_float() — Zeek duration arrives as pandas Timedelta when
        # parsed from real conn.log files via zat; float() would raise TypeError.
        duration   = _to_float(row.get("duration",   0.0))
        orig_bytes = _to_float(row.get("orig_bytes", 0))
        resp_bytes = _to_float(row.get("resp_bytes", 0))
        orig_pkts  = _to_float(row.get("orig_pkts",  0))
        resp_pkts  = _to_float(row.get("resp_pkts",  0))

        total_bytes = orig_bytes + resp_bytes
        total_pkts = orig_pkts + resp_pkts

        bytes_per_pkt = _safe_ratio(total_bytes, total_pkts)
        pkts_per_sec = _safe_ratio(total_pkts, duration)

        # IAT approximation: assume uniform inter-arrival
        # (conn.log doesn't give per-packet ts; real IAT from packet.log is
        # preferred — see decisions.md §BEHAVIOR)
        iat_mean = _safe_ratio(duration * 1000.0, total_pkts)  # ms
        # Coefficient of variation approximation (no true std available)
        iat_std = iat_mean * 0.5  # conservative placeholder
        iat_sk = 0.0              # unknown without per-packet data

        burst_idx = _burstiness_index(iat_mean, iat_std)

        # Upload/download ratio (log-scaled to handle extreme ratios)
        ud_ratio = np.log1p(orig_bytes) - np.log1p(resp_bytes)

        # Missed bytes as proxy for retransmission
        missed = float(row.get("missed_bytes", 0) or 0)
        retx_rate = _safe_ratio(missed, total_bytes)

        # Connection state → infer idle/abnormal termination
        conn_state = str(row.get("conn_state", ""))
        # States S0/S1/RSTO/RSTR often signal incomplete/reset connections
        abnormal_state = 1 if conn_state in {"S0", "S1", "RSTO", "RSTR", "OTH"} else 0

        feat: dict[str, Any] = {
            "uid": uid,
            "flow_duration": duration,
            "total_bytes": total_bytes,
            "total_packets": total_pkts,
            "bytes_per_packet": bytes_per_pkt,
            "packets_per_second": pkts_per_sec,
            "iat_mean": iat_mean,
            "iat_std": iat_std,
            "iat_skew": iat_sk,
            "burstiness_index": burst_idx,
            "upload_download_ratio": ud_ratio,
            "stream_count": np.nan,      # populated from quic.log if available
            "idle_period_count": 0,      # requires per-packet data
            "max_idle_gap_s": np.nan,    # requires per-packet data
            "retransmission_rate": retx_rate,
            "orig_bytes": orig_bytes,
            "resp_bytes": resp_bytes,
            "orig_pkts": orig_pkts,
            "resp_pkts": resp_pkts,
            # QUIC-specific (filled by quic_migration / quic_zero_rtt modules)
            "migration_count": 0,
            "migration_frequency": 0.0,
            "time_between_migrations": np.nan,
            "rapid_migration_flag": 0,
            "zero_rtt_ratio": 0.0,
            "zero_rtt_burst_rate": 0.0,
            "zero_rtt_reset_flag": 0,
        }
        rows.append(feat)

    result = pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()
    logger.info("Behavior features extracted: %d rows, %d columns", len(result), len(result.columns))
    return result


def enrich_behavior_from_packet_log(
    behavior_df: pd.DataFrame,
    packet_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enrich behavior features with true per-packet IAT statistics if a
    packet-level log (e.g., from tshark JSON export) is available.

    Parameters
    ----------
    behavior_df : Output of extract_behavior_features()
    packet_df   : Per-packet DataFrame with columns: uid, ts (epoch float)

    Returns
    -------
    behavior_df with iat_mean, iat_std, iat_skew, burstiness_index,
    idle_period_count, max_idle_gap_s updated in-place.
    """
    if packet_df.empty or "uid" not in packet_df.columns or "ts" not in packet_df.columns:
        logger.warning("packet_df is empty or missing uid/ts columns — skipping IAT enrichment")
        return behavior_df

    for uid, grp in packet_df.groupby("uid"):
        if uid not in behavior_df.index:
            continue
        ts = grp["ts"].sort_values().values
        if len(ts) < 2:
            continue

        iats = np.diff(ts) * 1000.0  # convert seconds → ms
        iats = iats[iats >= 0]

        iat_mean = float(np.mean(iats))
        iat_std = float(np.std(iats))
        iat_sk = float(scipy_skew(iats)) if len(iats) >= 3 else 0.0
        burst_idx = _burstiness_index(iat_mean, iat_std)

        # Idle periods: gaps > threshold
        gaps_s = iats / 1000.0
        idle_mask = gaps_s > _IDLE_GAP_THRESHOLD_S
        idle_count = int(np.sum(idle_mask))
        max_idle = float(np.max(gaps_s[idle_mask])) if idle_count > 0 else 0.0

        behavior_df.loc[uid, "iat_mean"] = iat_mean
        behavior_df.loc[uid, "iat_std"] = iat_std
        behavior_df.loc[uid, "iat_skew"] = iat_sk
        behavior_df.loc[uid, "burstiness_index"] = burst_idx
        behavior_df.loc[uid, "idle_period_count"] = idle_count
        behavior_df.loc[uid, "max_idle_gap_s"] = max_idle

    return behavior_df
