"""
QUIC 0-RTT Abuse / Replay Detection Features — src/features/quic_zero_rtt_features.py

0-RTT (zero round-trip time) resumption allows a client to send data in its
first flight without waiting for the server handshake to complete. If abused:
  - Replay attacks: attacker replays a captured 0-RTT session
  - Burst flooding: attacker sends 0-RTT data at abnormally high rate

Tagged as "behavior" group in the feature registry.
All feature names MUST match the registry in feature_registry.py.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from features.behavior_features import _to_float

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────────────────────
# Peak packet rate in 0-RTT burst window above this → flag as abuse
_ZERO_RTT_BURST_RATE_THRESHOLD = 100.0  # packets/second

# If 0-RTT packets are followed by a RST/RSTO/RSTR state → replay signal
_RESET_STATES = {"RSTO", "RSTR", "S0"}


def extract_zero_rtt_features(
    conn_df: pd.DataFrame,
    quic_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Extract 0-RTT abuse and replay detection features.

    When quic_df contains 0-RTT packet counts, those are used directly.
    Otherwise, we use conn.log heuristics (very short flows with high
    packet rates are a proxy for 0-RTT bursts).

    Parameters
    ----------
    conn_df : Zeek conn.log DataFrame.
    quic_df : Zeek quic.log DataFrame (optional). May contain:
              zero_rtt_bytes, total_bytes, initial_burst_rate, etc.

    Returns
    -------
    DataFrame indexed by uid with 0-RTT feature columns.
    """
    logger.info("Extracting QUIC 0-RTT features")

    if quic_df is not None and not quic_df.empty and "uid" in quic_df.columns:
        return _extract_from_quic_log(conn_df, quic_df)
    else:
        return _extract_from_conn_log(conn_df)


def _extract_from_quic_log(
    conn_df: pd.DataFrame,
    quic_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract 0-RTT features from Zeek quic.log (preferred path)."""
    rows: list[dict[str, Any]] = []
    quic_by_uid = quic_df.set_index("uid") if "uid" in quic_df.columns else quic_df

    for _, row in conn_df.iterrows():
        uid = str(row.get("uid", ""))
        conn_state = str(row.get("conn_state", ""))

        zero_rtt_bytes = 0.0
        orig_bytes = _to_float(row.get("orig_bytes"), default=0.0)
        resp_bytes = _to_float(row.get("resp_bytes"), default=0.0)
        total_bytes = orig_bytes + resp_bytes
        burst_rate = 0.0
        reset_flag = 0

        if uid in quic_by_uid.index:
            q = quic_by_uid.loc[uid]
            if isinstance(q, pd.DataFrame):
                q = q.iloc[0]
            zero_rtt_bytes = _to_float(q.get("zero_rtt_bytes"), default=0.0)
            burst_rate = _to_float(q.get("initial_burst_rate"), default=0.0)

        zero_rtt_ratio = zero_rtt_bytes / (total_bytes + 1e-9)
        burst_flag = 1 if burst_rate >= _ZERO_RTT_BURST_RATE_THRESHOLD else 0
        reset_flag = 1 if (zero_rtt_ratio > 0 and conn_state in _RESET_STATES) else 0

        rows.append({
            "uid": uid,
            "zero_rtt_ratio": zero_rtt_ratio,
            "zero_rtt_burst_rate": burst_rate,
            "zero_rtt_reset_flag": reset_flag,
        })

    return pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()


def _extract_from_conn_log(conn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate 0-RTT features from conn.log heuristics.

    Heuristic: a 0-RTT attempt appears as a very short-duration connection
    (< 0.2s) with non-zero bytes, often followed immediately by a reset.
    This is clearly labeled as an approximation in all reports.
    """
    rows: list[dict[str, Any]] = []

    for _, row in conn_df.iterrows():
        uid = str(row.get("uid", ""))
        duration = _to_float(row.get("duration"), default=0.0)
        orig_bytes = _to_float(row.get("orig_bytes"), default=0.0)
        resp_bytes = _to_float(row.get("resp_bytes"), default=0.0)
        total_bytes = orig_bytes + resp_bytes
        orig_pkts = _to_float(row.get("orig_pkts"), default=1.0)
        conn_state = str(row.get("conn_state", ""))

        # Heuristic: short flow with client bytes → 0-RTT proxy
        is_likely_zero_rtt = 1 if (duration < 0.2 and orig_bytes > 0) else 0
        zero_rtt_ratio = float(orig_bytes) / (total_bytes + 1e-9) if is_likely_zero_rtt else 0.0

        # Burst rate approximation
        burst_rate = orig_pkts / (duration + 1e-9) if is_likely_zero_rtt else 0.0

        # Replay signal: 0-RTT-like flow immediately reset
        reset_flag = 1 if (is_likely_zero_rtt and conn_state in _RESET_STATES) else 0

        rows.append({
            "uid": uid,
            "zero_rtt_ratio": zero_rtt_ratio,
            "zero_rtt_burst_rate": burst_rate,
            "zero_rtt_reset_flag": reset_flag,
        })

    return pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()
