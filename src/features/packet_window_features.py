"""
Packet-Window Features — src/features/packet_window_features.py

Computes the seven Phase-1 features from per-packet data (tshark JSON export).
Groups packets into fixed tumbling windows by flow uid and 5-second buckets.

Feature list (all new — not in the 54-feature supervised schema):
    pw_pkt_count          — packets observed in window
    pw_bytes_total        — total bytes in window
    pw_bytes_per_second   — bytes_total / window_seconds
    pw_pkt_size_mean      — mean frame length
    pw_pkt_size_std       — std dev of frame lengths (NaN if < 2 packets)
    pw_pkt_size_cv        — coefficient of variation (NaN if mean == 0 or < 2 pkts)
    pw_iat_mean_ms        — true mean inter-arrival time (ms) (NaN if < 2 packets)
    pw_iat_std_ms         — true IAT std dev (ms) (NaN if < 3 packets)
    pw_inbound_pkt_ratio  — resp_pkts / total_pkts
    pw_is_quic_confirmed  — any QUIC packet in this window
    pw_iat_computable     — bool: pkt_count >= 2
    pw_variability_computable — bool: pkt_count >= 3
    pw_missing_features   — comma-joined list of features that could not be computed

Design rules:
  - NaN is used (never 0) when a statistic cannot be computed from the data.
  - No supervised model files or fusion weights are modified.
  - Output is keyed by uid (one row per flow, aggregated across all windows).
    For multi-window flows the worst-case (max variability) window is used as
    the representative row — matching the SOC use case of flagging anomalous bursts.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default window length (seconds). Override via extract_packet_window_features(window_seconds=...)
_DEFAULT_WINDOW_S = 5.0

# Minimum packets to compute IAT (needs at least 2 timestamps for 1 diff)
_MIN_PKTS_IAT = 2
# Minimum packets to compute meaningful std / skew
_MIN_PKTS_STD = 3


def extract_packet_window_features(
    packet_df: pd.DataFrame,
    window_seconds: float = _DEFAULT_WINDOW_S,
    per_flow: bool = True,
) -> pd.DataFrame:
    """
    Compute packet-window features from a per-packet DataFrame.

    Parameters
    ----------
    packet_df      : Output of ``ingestion.log_parser.parse_tshark_json()``.
                     Required columns: uid, ts, frame_len, direction, is_quic.
    window_seconds : Tumbling window length in seconds (default: 5.0).
    per_flow       : If True, collapse multiple windows per flow into one representative
                     worst-case row (for supervised classification).
                     If False, preserve all tumbling windows indexed by window_id
                     (for time-series baseline / anomaly monitoring).

    Returns
    -------
    DataFrame with packet-window feature columns.
    """
    required = {"uid", "ts", "frame_len", "direction", "is_quic"}
    missing_cols = required - set(packet_df.columns)
    if missing_cols:
        raise ValueError(f"packet_df missing required columns: {missing_cols}")

    if packet_df.empty:
        logger.info("extract_packet_window_features: empty input — returning empty DataFrame")
        return pd.DataFrame()

    # Assign each packet to a tumbling window bucket
    df = packet_df.copy()
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"])

    # Window bucket: integer index of which 5-second window this packet falls in
    t_min = df.groupby("uid")["ts"].transform("min")
    df["_window_bucket"] = ((df["ts"] - t_min) / window_seconds).astype(int)

    all_rows: list[dict[str, Any]] = []

    for (uid, bucket), grp in df.groupby(["uid", "_window_bucket"]):
        row = _compute_window(uid, grp, window_seconds)
        row["window_bucket"] = int(bucket)
        all_rows.append(row)

    if not all_rows:
        return pd.DataFrame()

    window_df = pd.DataFrame(all_rows)

    if not per_flow:
        window_df["window_id"] = [
            f"{r['uid']}_w{r.get('window_bucket', i)}" for i, r in enumerate(all_rows)
        ]
        result = window_df.set_index("window_id")
        logger.info(
            "Packet-window features: %d windows across time, window=%.1fs",
            len(result), window_seconds,
        )
        return result

    # Per-uid: pick the window with highest pkt_size_cv (most anomalous burst)
    # NaN sorts last with na_position="last" in sort_values
    out_rows: list[dict[str, Any]] = []
    for uid, grp in window_df.groupby("uid"):
        if grp["pw_pkt_size_cv"].notna().any():
            rep = grp.loc[grp["pw_pkt_size_cv"].idxmax()]
        else:
            rep = grp.iloc[-1]
        out_rows.append(rep.to_dict())

    result = pd.DataFrame(out_rows).set_index("uid")
    logger.info(
        "Packet-window features: %d flows, window=%.1fs, columns=%s",
        len(result), window_seconds, list(result.columns),
    )
    return result


def _compute_window(uid: str, grp: pd.DataFrame, window_s: float) -> dict[str, Any]:
    """Compute all packet-window features for one (uid, window_bucket) group."""
    pkt_count = len(grp)
    sizes = grp["frame_len"].values.astype(float)
    ts_sorted = np.sort(grp["ts"].values.astype(float))

    # ── Basic counts ─────────────────────────────────────────────────────────
    bytes_total = float(np.sum(sizes))
    bytes_per_sec = bytes_total / window_s if window_s > 0 else np.nan

    # ── Packet size stats ─────────────────────────────────────────────────────
    pkt_size_mean = float(np.mean(sizes)) if pkt_count >= 1 else np.nan
    if pkt_count >= _MIN_PKTS_STD:
        pkt_size_std = float(np.std(sizes, ddof=1))
        pkt_size_cv  = (pkt_size_std / pkt_size_mean) if pkt_size_mean != 0 else np.nan
    else:
        pkt_size_std = np.nan
        pkt_size_cv  = np.nan

    # ── IAT ───────────────────────────────────────────────────────────────────
    if pkt_count >= _MIN_PKTS_IAT:
        iats_ms = np.diff(ts_sorted) * 1000.0
        iats_ms = iats_ms[iats_ms >= 0]  # drop negative (clock skew artefacts)
        iat_mean_ms = float(np.mean(iats_ms)) if len(iats_ms) >= 1 else np.nan
    else:
        iat_mean_ms = np.nan

    if pkt_count >= _MIN_PKTS_STD:
        iat_std_ms = float(np.std(iats_ms, ddof=1)) if len(iats_ms) >= 2 else np.nan
    else:
        iat_std_ms = np.nan

    # ── Direction ratio ───────────────────────────────────────────────────────
    n_resp = int((grp["direction"] == "resp").sum())
    inbound_ratio = n_resp / pkt_count if pkt_count > 0 else np.nan

    # ── QUIC confirmation ─────────────────────────────────────────────────────
    is_quic_confirmed = bool(grp["is_quic"].any())

    # ── Data-quality metadata ─────────────────────────────────────────────────
    iat_computable         = pkt_count >= _MIN_PKTS_IAT
    variability_computable = pkt_count >= _MIN_PKTS_STD

    missing: list[str] = []
    if not iat_computable:
        missing += ["pw_iat_mean_ms", "pw_iat_std_ms"]
    if not variability_computable:
        missing += ["pw_pkt_size_std", "pw_pkt_size_cv"]
    if pkt_count < 1:
        missing += ["pw_pkt_size_mean", "pw_bytes_per_second", "pw_inbound_pkt_ratio"]

    return {
        "uid":                     uid,
        "pw_pkt_count":            pkt_count,
        "pw_bytes_total":          bytes_total,
        "pw_bytes_per_second":     bytes_per_sec,
        "pw_pkt_size_mean":        pkt_size_mean,
        "pw_pkt_size_std":         pkt_size_std,
        "pw_pkt_size_cv":          pkt_size_cv,
        "pw_iat_mean_ms":          iat_mean_ms,
        "pw_iat_std_ms":           iat_std_ms,
        "pw_inbound_pkt_ratio":    inbound_ratio,
        "pw_is_quic_confirmed":    is_quic_confirmed,
        "pw_iat_computable":       iat_computable,
        "pw_variability_computable": variability_computable,
        "pw_missing_features":     ",".join(missing) if missing else "",
    }
