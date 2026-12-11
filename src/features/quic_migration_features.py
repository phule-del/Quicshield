"""
QUIC Migration Features — src/features/quic_migration_features.py

Detects connection migration abuse: rapid IP/path changes that can indicate
IP spoofing, NAT traversal abuse, or evasion of per-flow network controls.

Tagged as "behavior" group in the feature registry.
All feature names MUST match the registry in feature_registry.py.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

# Reuse the Timedelta-safe float converter from behavior_features.
# Zeek conn.log 'duration' arrives as pd.Timedelta when parsed via zat.
from features.behavior_features import _to_float as _safe_float

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────────────────────
# More than this many migrations per second → flag as rapid
_RAPID_MIGRATION_FREQ_THRESHOLD = 0.5   # migrations/second
# Minimum migrations to compute meaningful frequency
_MIN_MIGRATIONS_FOR_FREQ = 2


def extract_migration_features(
    conn_df: pd.DataFrame,
    quic_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Extract QUIC connection-migration features.

    The preferred source is a Zeek quic.log that records path-change events.
    If quic_df is not available, we approximate from conn_df by detecting
    multiple conn records for the same QUIC connection ID (cid).

    Parameters
    ----------
    conn_df : Zeek conn.log DataFrame.
    quic_df : Zeek quic.log DataFrame (optional). If it contains a
              'migration' or 'path_change' column, those are used directly.

    Returns
    -------
    DataFrame indexed by uid with migration feature columns.
    """
    logger.info("Extracting QUIC migration features")

    if quic_df is not None and not quic_df.empty and "uid" in quic_df.columns:
        return _extract_from_quic_log(conn_df, quic_df)
    else:
        return _extract_from_conn_log(conn_df)


def _extract_from_quic_log(
    conn_df: pd.DataFrame,
    quic_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract migration features from Zeek quic.log migration columns."""

    # Zeek 6 quic.log may have: uid, migration_count, migration_ts (list), etc.
    # We handle both structured and raw versions.

    rows: list[dict[str, Any]] = []

    quic_by_uid = quic_df.set_index("uid") if "uid" in quic_df.columns else quic_df

    for _, row in conn_df.iterrows():
        uid = str(row.get("uid", ""))
        duration = _safe_float(row.get("duration", 0.0), default=1.0) or 1.0

        migration_count = 0
        time_between = np.nan

        if uid in quic_by_uid.index:
            q = quic_by_uid.loc[uid]
            # Handle both single-row and multi-row uid matches
            if isinstance(q, pd.DataFrame):
                q = q.iloc[0]

            migration_count = int(q.get("migration_count", 0) or 0)
            mig_ts = q.get("migration_timestamps", None)
            if mig_ts and isinstance(mig_ts, (list, np.ndarray)) and len(mig_ts) >= 2:
                diffs = np.diff(sorted(mig_ts))
                time_between = float(np.mean(diffs))

        freq = _compute_migration_frequency(migration_count, duration)
        rapid_flag = 1 if freq >= _RAPID_MIGRATION_FREQ_THRESHOLD else 0

        rows.append({
            "uid": uid,
            "migration_count": migration_count,
            "migration_frequency": freq,
            "time_between_migrations": time_between,
            "rapid_migration_flag": rapid_flag,
        })

    return pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()


def _extract_from_conn_log(conn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate migration features from conn.log.

    When a QUIC client migrates, Zeek may create new conn records for the
    same application-level connection if it tracks by network 5-tuple.
    We detect this by grouping by source host and looking for rapid succession
    of short-duration connections to the same destination within a time window.

    This is an approximation; the quic.log path is always preferred.
    """
    rows: list[dict[str, Any]] = []

    # Sort by timestamp
    df = conn_df.copy()
    if "ts" in df.columns:
        df = df.sort_values("ts")

    # Group by src/dst pair and look for rapid connections
    pair_col_src = "id.orig_h" if "id.orig_h" in df.columns else None
    pair_col_dst = "id.resp_h" if "id.resp_h" in df.columns else None

    if pair_col_src and pair_col_dst:
        df["_pair"] = df[pair_col_src].astype(str) + "→" + df[pair_col_dst].astype(str)
        pair_counts = df.groupby("_pair")["uid"].transform("count")
    else:
        pair_counts = pd.Series(1, index=df.index)

    for idx, row in df.iterrows():
        uid = str(row.get("uid", ""))
        duration = _safe_float(row.get("duration", 0.0), default=1.0) or 1.0

        # Approximate: each conn record beyond 1 for same pair = potential migration
        pair_n = int(pair_counts.loc[idx]) if idx in pair_counts.index else 1
        migration_count = max(0, pair_n - 1)
        freq = _compute_migration_frequency(migration_count, duration)
        rapid_flag = 1 if freq >= _RAPID_MIGRATION_FREQ_THRESHOLD else 0

        rows.append({
            "uid": uid,
            "migration_count": migration_count,
            "migration_frequency": freq,
            "time_between_migrations": np.nan,
            "rapid_migration_flag": rapid_flag,
        })

    return pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()


def _compute_migration_frequency(count: int, duration_s: float) -> float:
    """Return migrations-per-second, guarded against zero duration."""
    if duration_s <= 0:
        return 0.0
    return count / duration_s
