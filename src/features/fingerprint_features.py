"""
Fingerprint Features — src/features/fingerprint_features.py

Derives identity/handshake-based features from Zeek ssl.log, quic.log, x509.log.
All feature names MUST match the registry in feature_registry.py.
"""
from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
# Known CDN ASNs for quick lookup
_CDN_ASNS: set[int] = {
    13335,  # Cloudflare
    20940,  # Akamai
    54113,  # Fastly
    16509,  # Amazon CloudFront (AWS)
    15169,  # Google (GCP/GFE)
    8075,   # Microsoft Azure CDN
    60068,  # CDN77
    22822,  # Limelight
}


# ── JA3 / JA4 hashing helpers ────────────────────────────────────────────────

def _compute_ja3(ssl_row: pd.Series) -> str:
    """
    Compute a JA3-style fingerprint from Zeek ssl.log columns.

    JA3 = MD5(SSLVersion,Ciphers,Extensions,EllipticCurves,EllipticCurvePointFormats)

    Zeek ssl.log does not expose all raw extension IDs, so we approximate using
    the available fields (version, cipher, curve). This is clearly documented in
    docs/decisions.md §FINGERPRINT.
    """
    try:
        version = str(ssl_row.get("version", ""))
        cipher = str(ssl_row.get("cipher", ""))
        curve = str(ssl_row.get("curve", ""))
        # Zeek 6+ may expose established, next_protocol etc.
        raw = f"{version},{cipher},,{curve},"
        return hashlib.md5(raw.encode()).hexdigest()
    except Exception:
        return ""


def _compute_ja3s(ssl_row: pd.Series) -> str:
    """JA3S: server-side fingerprint (ServerHello chosen cipher + version)."""
    try:
        version = str(ssl_row.get("version", ""))
        cipher = str(ssl_row.get("cipher", ""))
        raw = f"{version},{cipher},"
        return hashlib.md5(raw.encode()).hexdigest()
    except Exception:
        return ""


def _compute_ja4(ssl_row: pd.Series) -> str:
    """
    JA4 fingerprint (simplified Zeek-derivable version).
    Format: <tls_version><tcp_or_udp><count_ciphers><count_exts>_<alpn>_<sorted_ext_ids_hash>
    """
    try:
        version = str(ssl_row.get("version", "TLSv13")).replace("v", "").replace(".", "")[:4]
        alpn = str(ssl_row.get("next_protocol", "00"))[:2]
        cipher = str(ssl_row.get("cipher", ""))
        # We don't have raw extension IDs from Zeek ssl.log, approximate with cipher hash
        ext_hash = hashlib.sha256(cipher.encode()).hexdigest()[:12]
        return f"{version}u000000_{alpn}_{ext_hash}"
    except Exception:
        return ""


def _sni_entropy(sni: str) -> float:
    """Shannon entropy of the SNI hostname string."""
    if not sni or not isinstance(sni, str):
        return 0.0
    freq = {c: sni.count(c) / len(sni) for c in set(sni)}
    return -sum(p * math.log2(p) for p in freq.values() if p > 0)


# ── Main extraction function ──────────────────────────────────────────────────

def extract_fingerprint_features(
    ssl_df: pd.DataFrame,
    quic_df: pd.DataFrame | None = None,
    x509_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Extract all fingerprint-group features.

    Parameters
    ----------
    ssl_df  : Zeek ssl.log parsed into a DataFrame. Must contain at minimum:
              uid, ts, version, cipher, curve, server_name, next_protocol
    quic_df : Zeek quic.log parsed DataFrame (optional). Contains transport params.
    x509_df : Zeek x509.log parsed DataFrame (optional). For cert chain info.

    Returns
    -------
    DataFrame indexed by ``uid`` with all fingerprint feature columns.
    """
    logger.info("Extracting fingerprint features from %d SSL records", len(ssl_df))

    rows: list[dict[str, Any]] = []

    for _, row in ssl_df.iterrows():
        uid = row.get("uid", "")
        sni = str(row.get("server_name", "")) if pd.notna(row.get("server_name")) else ""

        feat: dict[str, Any] = {
            "uid": uid,
            # JA3 / JA4
            "ja3_hash": _compute_ja3(row),
            "ja3s_hash": _compute_ja3s(row),
            "ja4_hash": _compute_ja4(row),
            # Cipher suite count — Zeek exposes the negotiated cipher only;
            # we set cipher_suite_count = 1 (negotiated) as a proxy since Zeek
            # ssl.log does not expose the full offered-list. See decisions.md §FINGERPRINT.
            "cipher_suite_count": 1,
            "tls_extension_count": 0,  # populated from quic_df if available
            "supported_groups_hash": hashlib.md5(
                str(row.get("curve", "")).encode()
            ).hexdigest()[:8],
            # ALPN
            "alpn_offered": str(row.get("next_protocol", "")) if pd.notna(row.get("next_protocol")) else "",
            # QUIC version — default, overridden from quic_df below
            "quic_version": "",
            # QUIC transport params (populated from quic_df)
            "quic_initial_max_data": np.nan,
            "quic_initial_max_stream_data_bidi_local": np.nan,
            "quic_initial_max_stream_data_bidi_remote": np.nan,
            "quic_initial_max_stream_data_uni": np.nan,
            "quic_initial_max_streams_bidi": np.nan,
            "quic_initial_max_streams_uni": np.nan,
            "quic_max_idle_timeout": np.nan,
            "quic_max_udp_payload_size": np.nan,
            "quic_active_connection_id_limit": np.nan,
            "quic_ack_delay_exponent": np.nan,
            "quic_disable_active_migration": 0,
            # Initial packet
            "initial_packet_size": np.nan,
            "padding_pattern_ratio": np.nan,
            # SNI features
            "sni_present": 1 if sni else 0,
            "sni_entropy": _sni_entropy(sni),
            "sni_length": len(sni),
            # Cert features
            "cert_chain_length": np.nan,
            "cert_self_signed": 0,
        }

        rows.append(feat)

    result = pd.DataFrame(rows).set_index("uid") if rows else pd.DataFrame()

    # ── Merge QUIC transport params ──────────────────────────────────────────
    if quic_df is not None and not quic_df.empty:
        result = _merge_quic_transport_params(result, quic_df)

    # ── Merge X509 cert info ─────────────────────────────────────────────────
    if x509_df is not None and not x509_df.empty:
        result = _merge_x509_info(result, x509_df)

    logger.info("Fingerprint features extracted: %d rows, %d columns", len(result), len(result.columns))
    return result


def _merge_quic_transport_params(
    feat_df: pd.DataFrame,
    quic_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge QUIC transport parameters from quic.log into fingerprint features.
    Zeek quic.log columns vary by version; we handle missing gracefully.
    """
    quic_param_cols = {
        "version": "quic_version",
        "initial_max_data": "quic_initial_max_data",
        "initial_max_stream_data_bidi_local": "quic_initial_max_stream_data_bidi_local",
        "initial_max_stream_data_bidi_remote": "quic_initial_max_stream_data_bidi_remote",
        "initial_max_stream_data_uni": "quic_initial_max_stream_data_uni",
        "initial_max_streams_bidi": "quic_initial_max_streams_bidi",
        "initial_max_streams_uni": "quic_initial_max_streams_uni",
        "max_idle_timeout": "quic_max_idle_timeout",
        "max_udp_payload_size": "quic_max_udp_payload_size",
        "active_connection_id_limit": "quic_active_connection_id_limit",
        "ack_delay_exponent": "quic_ack_delay_exponent",
        "disable_active_migration": "quic_disable_active_migration",
        "packet_size": "initial_packet_size",
    }

    # Keep only columns that exist in quic_df
    available = {k: v for k, v in quic_param_cols.items() if k in quic_df.columns}
    if not available:
        return feat_df

    quic_subset = quic_df[["uid"] + list(available.keys())].copy() if "uid" in quic_df.columns else quic_df
    quic_subset = quic_subset.rename(columns=available)

    if "uid" in quic_subset.columns:
        quic_subset = quic_subset.set_index("uid")

    # Update feat_df with quic values where uid matches
    common_cols = [c for c in quic_subset.columns if c in feat_df.columns]
    feat_df.update(quic_subset[common_cols])
    return feat_df


def _merge_x509_info(
    feat_df: pd.DataFrame,
    x509_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge certificate chain length and self-signed flag from x509.log."""
    if "uid" not in x509_df.columns:
        return feat_df

    cert_agg = (
        x509_df.groupby("uid")
        .agg(
            cert_chain_length=("uid", "count"),
            cert_self_signed=(
                "certificate.issuer",
                lambda x: int((x == x509_df.loc[x.index, "certificate.subject"]).all()),
            ) if "certificate.issuer" in x509_df.columns else ("uid", lambda x: 0),
        )
    )

    feat_df.update(cert_agg)
    return feat_df
