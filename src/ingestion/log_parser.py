"""
Log Parser — src/ingestion/log_parser.py

Parses Zeek log files (TSV format) into pandas DataFrames.
Uses the `zat` library (Zeek Analysis Tools) for robust parsing,
with a fallback to direct TSV parsing if zat is unavailable.

All paths come from config/config.yaml — never hardcoded here.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Zeek log types we care about
_LOG_FILES = {
    "conn": "conn.log",
    "ssl": "ssl.log",
    "quic": "quic.log",
    "x509": "x509.log",
    "dns": "dns.log",
    "http": "http.log",
    "notice": "notice.log",
}


def _parse_with_zat(log_path: Path) -> pd.DataFrame:
    """Parse a Zeek log using the zat library."""
    try:
        from zat import log_to_dataframe  # type: ignore
        log_to_df = log_to_dataframe.LogToDataFrame()
        df = log_to_df.create_dataframe(str(log_path))
        logger.debug("Parsed %s via zat: %d rows", log_path.name, len(df))
        return df
    except ImportError:
        logger.warning("zat not installed — falling back to TSV parser")
        return _parse_tsv_fallback(log_path)
    except Exception as exc:
        logger.warning("zat failed on %s (%s) — falling back to TSV parser", log_path.name, exc)
        return _parse_tsv_fallback(log_path)


def _parse_tsv_fallback(log_path: Path) -> pd.DataFrame:
    """
    Minimal Zeek TSV parser.

    Zeek log format:
        # separator <tab>
        # fields    col1 col2 ...
        # types     type1 type2 ...
        # ... (other header lines starting with #)
        <data rows>
    """
    if not log_path.exists():
        logger.warning("Log file not found: %s", log_path)
        return pd.DataFrame()

    separator = "\t"
    fields: list[str] = []
    data_lines: list[str] = []

    with open(log_path, "r", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#separator"):
                # e.g.: #separator \x09
                sep_str = line.split(" ", 1)[1].strip()
                separator = sep_str.encode().decode("unicode_escape")
            elif line.startswith("#fields"):
                fields = line.split(separator)[1:]
            elif line.startswith("#"):
                continue  # skip other header lines
            else:
                data_lines.append(line)

    if not fields:
        logger.warning("No #fields header found in %s", log_path)
        return pd.DataFrame()

    if not data_lines:
        logger.info("Empty log file: %s", log_path)
        return pd.DataFrame(columns=fields)

    rows = [line.split(separator) for line in data_lines]
    df = pd.DataFrame(rows, columns=fields[: len(rows[0])]) if rows else pd.DataFrame(columns=fields)

    # Replace Zeek's "-" (null) with NaN
    df.replace("-", pd.NA, inplace=True)
    df.replace("(empty)", pd.NA, inplace=True)

    # Type coercion — parse ts as float
    if "ts" in df.columns:
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce")

    logger.debug("Parsed %s via TSV fallback: %d rows", log_path.name, len(df))
    return df


def parse_log(log_path: str | Path, use_zat: bool = True) -> pd.DataFrame:
    """
    Parse a single Zeek log file into a DataFrame.

    Parameters
    ----------
    log_path : Path to the Zeek log file.
    use_zat  : If True, try zat first; fall back to TSV parser on failure.
    """
    path = Path(log_path)
    if not path.exists():
        logger.warning("Log file does not exist: %s", path)
        return pd.DataFrame()

    if use_zat:
        return _parse_with_zat(path)
    else:
        return _parse_tsv_fallback(path)


def parse_zeek_logs(
    log_dir: str | Path,
    use_zat: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Parse all relevant Zeek logs from a directory.

    Parameters
    ----------
    log_dir : Directory containing Zeek *.log files.
    use_zat : Try zat first, then TSV fallback.

    Returns
    -------
    Dict mapping log type ("conn", "ssl", "quic", etc.) to DataFrame.
    Missing logs return empty DataFrames.
    """
    log_dir = Path(log_dir)
    results: dict[str, pd.DataFrame] = {}

    for log_type, filename in _LOG_FILES.items():
        log_path = log_dir / filename
        df = parse_log(log_path, use_zat=use_zat)
        results[log_type] = df
        if not df.empty:
            logger.info("Parsed %s: %d rows, columns: %s", filename, len(df), list(df.columns[:5]))
        else:
            logger.debug("Empty or missing: %s", filename)

    return results


def merge_logs_by_uid(
    logs: dict[str, pd.DataFrame],
    primary: str = "conn",
) -> pd.DataFrame:
    """
    Merge multiple Zeek logs by their shared `uid` field.

    Parameters
    ----------
    logs    : Dict from parse_zeek_logs()
    primary : The "base" log — others are left-joined onto it.

    Returns
    -------
    Single merged DataFrame keyed by uid.
    """
    base = logs.get(primary, pd.DataFrame())
    if base.empty:
        logger.warning("Primary log '%s' is empty — nothing to merge", primary)
        return pd.DataFrame()

    for log_type, df in logs.items():
        if log_type == primary or df.empty or "uid" not in df.columns:
            continue
        # Avoid column name collisions by suffixing
        suffix = f"_{log_type}"
        overlap = [c for c in df.columns if c in base.columns and c != "uid"]
        rename_map = {c: c + suffix for c in overlap}
        df_renamed = df.rename(columns=rename_map)
        base = base.merge(df_renamed, on="uid", how="left", suffixes=("", suffix))
        logger.debug("Merged %s into base: now %d rows, %d cols", log_type, len(base), len(base.columns))

    return base


def load_visquic_dataset(visquic_dir: str | Path) -> pd.DataFrame:
    """
    Load the VisQUIC dataset from CSV files in ``visquic_dir``.

    VisQUIC provides labeled QUIC flow features. Expected layout:
        visquic_dir/labeled/*.csv
    with a 'label' column containing class names.

    Returns a unified DataFrame with a 'label' column.
    """
    visquic_dir = Path(visquic_dir)
    label_dir = visquic_dir / "labeled"

    csv_files = list(label_dir.glob("*.csv")) if label_dir.exists() else []
    if not csv_files:
        # Also try top-level
        csv_files = list(visquic_dir.glob("*.csv"))

    if not csv_files:
        logger.warning(
            "No CSV files found in %s. "
            "Download VisQUIC from https://github.com/jpcsmith/visquic "
            "and place in data/external/visquic/",
            visquic_dir,
        )
        return pd.DataFrame()

    dfs = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            if "label" not in df.columns and "class" in df.columns:
                df = df.rename(columns={"class": "label"})
            df["source_file"] = csv_path.name
            dfs.append(df)
            logger.info("Loaded VisQUIC file: %s (%d rows)", csv_path.name, len(df))
        except Exception as exc:
            logger.warning("Failed to load %s: %s", csv_path, exc)

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    logger.info("VisQUIC dataset loaded: %d total rows", len(combined))
    return combined


def parse_tshark_json(
    json_path: str | Path,
    quic_only: bool = False,
) -> pd.DataFrame:
    """
    Parse a tshark JSON export (``tshark -T json``) into a per-packet DataFrame.

    Each row corresponds to one packet. A synthetic ``uid`` is derived from the
    network 5-tuple (src_ip, src_port, dst_ip, dst_port, proto) so rows can be
    joined back to Zeek conn.log records.

    Parameters
    ----------
    json_path : Path to the tshark ``-T json`` output file.
    quic_only : If True, drop rows that have no QUIC layer fields.

    Returns
    -------
    DataFrame with columns:
        uid         – synthetic 5-tuple key (str)
        ts          – epoch timestamp (float, seconds)
        frame_len   – frame length in bytes (int)
        direction   – 'orig' or 'resp' (str); requires ip.src matching the
                      lower-IP side; defaults to 'orig' when ambiguous
        src_ip      – source IP (str)
        dst_ip      – destination IP (str)
        src_port    – source port (int)
        dst_port    – destination port (int)
        is_quic     – True if QUIC layer fields are present (bool)

    Raises
    ------
    FileNotFoundError if json_path does not exist.
    ValueError if the file is not valid JSON.
    """
    import json as _json
    import hashlib

    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"tshark JSON file not found: {json_path}")

    with open(json_path, "r", errors="replace") as fh:
        try:
            raw = _json.load(fh)
        except _json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {json_path}: {exc}") from exc

    rows: list[dict] = []

    def _extract_field(layers_dict: dict, field_name: str, protocol: str) -> Any:
        # Check direct field export (when tshark is invoked with -e)
        if field_name in layers_dict:
            v = layers_dict[field_name]
            return v[0] if isinstance(v, list) and v else v
        # Check nested protocol object (when tshark is invoked without -e)
        proto_obj = layers_dict.get(protocol)
        if isinstance(proto_obj, dict) and field_name in proto_obj:
            v = proto_obj[field_name]
            return v[0] if isinstance(v, list) and v else v
        return None

    for pkt in raw:
        layers = pkt.get("_source", {}).get("layers", {})
        if not layers:
            continue

        ts_str = _extract_field(layers, "frame.time_epoch", "frame") or "0"
        len_str = _extract_field(layers, "frame.len", "frame") or "0"

        src_ip = (
            _extract_field(layers, "ip.src", "ip")
            or _extract_field(layers, "ipv6.src", "ipv6")
            or ""
        )
        dst_ip = (
            _extract_field(layers, "ip.dst", "ip")
            or _extract_field(layers, "ipv6.dst", "ipv6")
            or ""
        )
        src_port_val = _extract_field(layers, "udp.srcport", "udp") or 0
        dst_port_val = _extract_field(layers, "udp.dstport", "udp") or 0
        src_port = int(src_port_val) if src_port_val else 0
        dst_port = int(dst_port_val) if dst_port_val else 0

        is_quic = bool(
            "quic" in layers
            or "quic.packet_number" in layers
            or _extract_field(layers, "quic.packet_number", "quic")
        )
        if quic_only and not is_quic:
            continue

        try:
            ts = float(ts_str)
        except (TypeError, ValueError):
            ts = 0.0

        try:
            frame_len = int(float(len_str))
        except (TypeError, ValueError):
            frame_len = 0

        # Canonical 5-tuple key: sort (src,sport) vs (dst,dport) so same
        # pair always produces the same uid regardless of direction.
        a = (src_ip, src_port)
        b = (dst_ip, dst_port)
        lo, hi = (a, b) if a <= b else (b, a)
        uid_raw = f"{lo[0]}:{lo[1]}-{hi[0]}:{hi[1]}-udp"
        uid = hashlib.md5(uid_raw.encode(), usedforsecurity=False).hexdigest()[:16]

        # Direction: packets FROM the lower-IP side = 'orig', others = 'resp'
        direction = "orig" if a == lo else "resp"

        rows.append({
            "uid":       uid,
            "ts":        ts,
            "frame_len": frame_len,
            "direction": direction,
            "src_ip":    src_ip,
            "dst_ip":    dst_ip,
            "src_port":  src_port,
            "dst_port":  dst_port,
            "is_quic":   is_quic,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        logger.info("parse_tshark_json: no packets found in %s", json_path)
        return df

    df["ts"]        = pd.to_numeric(df["ts"],        errors="coerce")
    df["frame_len"] = pd.to_numeric(df["frame_len"], errors="coerce").fillna(0).astype(int)

    n_quic = int(df["is_quic"].sum())
    logger.info(
        "parse_tshark_json: %d packets (%d QUIC) from %s",
        len(df), n_quic, json_path.name,
    )
    return df

