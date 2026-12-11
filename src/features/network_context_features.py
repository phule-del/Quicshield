"""
Network Context Features — src/features/network_context_features.py

Derives contextual/environmental features:
  - Destination ASN, geo-country (offline GeoLite2)
  - Time-of-day / day-of-week
  - Source-host rolling 24h connection-count z-score (Tier-2 context)
  - Destination IP reputation (static threat-intel CSV)
  - Novel src→dst pair flag

All lookups are offline — no live paid API calls. Missing databases are
handled gracefully (NaN / default values) so the pipeline runs air-gapped.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Known CDN ASNs ────────────────────────────────────────────────────────────
_CDN_ASNS: frozenset[int] = frozenset(
    [13335, 20940, 54113, 16509, 15169, 8075, 60068, 22822, 2906, 394536]
)


# ── GeoIP loader ──────────────────────────────────────────────────────────────
def _load_geoip_readers(geoip_db: str | None, asn_db: str | None):
    """
    Try to load MaxMind GeoIP readers. Returns (city_reader, asn_reader),
    either of which may be None if the DB file is missing.
    """
    city_reader = None
    asn_reader = None
    try:
        import geoip2.database  # type: ignore

        if geoip_db and Path(geoip_db).exists():
            city_reader = geoip2.database.Reader(geoip_db)
            logger.info("Loaded GeoLite2-City from %s", geoip_db)
        else:
            logger.warning("GeoLite2-City DB not found at %s — geo features will be NaN", geoip_db)

        if asn_db and Path(asn_db).exists():
            asn_reader = geoip2.database.Reader(asn_db)
            logger.info("Loaded GeoLite2-ASN from %s", asn_db)
        else:
            logger.warning("GeoLite2-ASN DB not found at %s — ASN features will be NaN", asn_db)
    except ImportError:
        logger.warning("geoip2 library not installed — geo/ASN features will be NaN")
    except Exception as exc:
        logger.warning("Failed to load GeoIP databases: %s", exc)

    return city_reader, asn_reader


def _lookup_geo(ip: str, city_reader) -> tuple[str, str]:
    """Return (country_iso, continent) or ('', '') on failure."""
    if city_reader is None or not ip:
        return "", ""
    try:
        resp = city_reader.city(ip)
        return resp.country.iso_code or "", resp.continent.code or ""
    except Exception:
        return "", ""


def _lookup_asn(ip: str, asn_reader) -> tuple[float, str]:
    """Return (asn_number, asn_org) or (nan, '') on failure."""
    if asn_reader is None or not ip:
        return np.nan, ""
    try:
        resp = asn_reader.asn(ip)
        return float(resp.autonomous_system_number or np.nan), resp.autonomous_system_organization or ""
    except Exception:
        return np.nan, ""


# ── Threat intel loader ──────────────────────────────────────────────────────
def _load_threat_intel(threat_intel_csv: str | None) -> dict[str, int]:
    """
    Load the static threat-intel CSV. Columns: ip, reputation.
    reputation values: malicious→2, suspicious→1, benign→0.
    Returns a dict {ip: flag_int}.
    Creates a stub file with sample entries if missing.
    """
    rep_map = {"benign": 0, "suspicious": 1, "malicious": 2}
    default_stubs = [
        ("1.2.3.4", "malicious"),
        ("5.6.7.8", "suspicious"),
        ("192.0.2.0", "benign"),
        ("198.51.100.1", "malicious"),
        ("203.0.113.5", "suspicious"),
        ("10.0.0.1", "benign"),
        ("172.16.0.1", "benign"),
        ("8.8.8.8", "benign"),
        ("1.1.1.1", "benign"),
        ("185.220.101.1", "malicious"),
    ]

    if threat_intel_csv and Path(threat_intel_csv).exists():
        try:
            df = pd.read_csv(threat_intel_csv, dtype={"ip": str, "reputation": str})
            return {row["ip"]: rep_map.get(row["reputation"].lower(), 0) for _, row in df.iterrows()}
        except Exception as exc:
            logger.warning("Failed to load threat intel CSV: %s — using stub", exc)

    if threat_intel_csv:
        # Create stub
        path = Path(threat_intel_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        stub_df = pd.DataFrame(default_stubs, columns=["ip", "reputation"])
        stub_df.to_csv(path, index=False)
        logger.info("Created stub threat-intel CSV at %s", path)

    return {ip: rep_map.get(rep, 0) for ip, rep in default_stubs}


# ── Rolling baseline for z-score ─────────────────────────────────────────────
def _compute_src_host_zscore(
    conn_df: pd.DataFrame,
    baseline_hours: int = 24,
) -> pd.Series:
    """
    Compute a rolling 24h connection-count z-score per source IP.

    For each row, the z-score is computed as:
        (conn_count_in_window - mean_window_counts) / std_window_counts

    where the window is the ``baseline_hours`` preceding the connection timestamp.
    Returns a pd.Series indexed by uid.
    """
    if "ts" not in conn_df.columns or "id.orig_h" not in conn_df.columns:
        return pd.Series(0.0, index=conn_df.index if "uid" not in conn_df.columns else conn_df["uid"])

    df = conn_df[["uid", "ts", "id.orig_h"]].copy()
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.sort_values("ts")

    window_td = pd.Timedelta(hours=baseline_hours)
    z_scores: dict[str, float] = {}

    for _, row in df.iterrows():
        uid = row["uid"]
        src = row["id.orig_h"]
        t_now = row["ts"]
        t_start = t_now - window_td

        src_df = df[(df["id.orig_h"] == src) & (df["ts"] >= t_start) & (df["ts"] <= t_now)]
        # Bin into hourly counts
        hourly = src_df.set_index("ts").resample("1h").size()
        if len(hourly) < 2:
            z_scores[uid] = 0.0
            continue
        current_count = hourly.iloc[-1]
        hist_mean = hourly.iloc[:-1].mean()
        hist_std = hourly.iloc[:-1].std()
        z_scores[uid] = (current_count - hist_mean) / (hist_std + 1e-9)

    return pd.Series(z_scores)


# ── Main extraction function ──────────────────────────────────────────────────
def extract_network_context_features(
    conn_df: pd.DataFrame,
    geoip_db: str | None = None,
    asn_db: str | None = None,
    threat_intel_csv: str | None = None,
    baseline_hours: int = 24,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Extract all network-context-group features.

    Parameters
    ----------
    conn_df         : Zeek conn.log DataFrame. Must have uid, ts, id.resp_h, id.resp_p,
                      id.orig_h, id.orig_p.
    geoip_db        : Path to GeoLite2-City.mmdb (offline)
    asn_db          : Path to GeoLite2-ASN.mmdb (offline)
    threat_intel_csv: Path to static threat-intel CSV
    baseline_hours  : Rolling window for z-score computation
    history_df      : Historical conn_df (past 30 days) for novelty flag. If None,
                      novelty is computed within the provided conn_df.

    Returns
    -------
    DataFrame indexed by uid with all network-context feature columns.
    """
    logger.info("Extracting network context features from %d conn records", len(conn_df))

    city_reader, asn_reader = _load_geoip_readers(geoip_db, asn_db)
    threat_intel = _load_threat_intel(threat_intel_csv)

    # Pre-compute z-scores
    z_scores = _compute_src_host_zscore(conn_df, baseline_hours=baseline_hours)

    # Seen src→dst pairs (for novelty flag)
    history_pairs: set[tuple[str, str]] = set()
    if history_df is not None and not history_df.empty:
        for _, row in history_df.iterrows():
            src = str(row.get("id.orig_h", ""))
            dst = str(row.get("id.resp_h", ""))
            if src and dst:
                history_pairs.add((src, dst))

    rows: list[dict[str, Any]] = []

    for _, row in conn_df.iterrows():
        uid = str(row.get("uid", ""))
        dst_ip = str(row.get("id.resp_h", ""))
        src_ip = str(row.get("id.orig_h", ""))
        dst_port = int(row.get("id.resp_p", 443))

        # Timestamp
        ts = row.get("ts", 0)
        if isinstance(ts, (int, float)):
            ts_dt = pd.Timestamp(ts, unit="s", tz="UTC")
        else:
            ts_dt = pd.Timestamp(ts)

        # Geo / ASN
        country, _ = _lookup_geo(dst_ip, city_reader)
        asn_num, _asn_org = _lookup_asn(dst_ip, asn_reader)

        feat: dict[str, Any] = {
            "uid": uid,
            "dst_asn": asn_num,
            "dst_port": dst_port,
            "dst_country": country,
            "time_of_day_bucket": ts_dt.hour,
            "day_of_week": ts_dt.dayofweek,
            "is_weekend": 1 if ts_dt.dayofweek >= 5 else 0,
            "src_host_conn_zscore": float(z_scores.get(uid, 0.0)),
            "dst_ip_threat_flag": threat_intel.get(dst_ip, 0),
            "is_novel_src_dst_pair": int((src_ip, dst_ip) not in history_pairs),
            "dst_is_cdn": 1 if (not np.isnan(asn_num) and int(asn_num) in _CDN_ASNS) else 0,
        }
        rows.append(feat)

    result = pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()

    # Update novelty: if history_df is None, treat any uid not seen earlier in
    # the same batch as novel (first-occurrence-wins within batch).
    if history_df is None and not result.empty:
        seen: set[tuple[str, str]] = set()
        novelty: list[int] = []
        for _, row in conn_df.iterrows():
            pair = (str(row.get("id.orig_h", "")), str(row.get("id.resp_h", "")))
            novelty.append(0 if pair in seen else 1)
            seen.add(pair)
        result["is_novel_src_dst_pair"] = novelty

    logger.info("Network context features extracted: %d rows, %d columns", len(result), len(result.columns))

    # Close readers
    try:
        if city_reader:
            city_reader.close()
        if asn_reader:
            asn_reader.close()
    except Exception:
        pass

    return result
