"""
Feature Registry — Single Source of Truth for all QUICShield AI features.

Every feature produced in src/features/ is registered here with:
  - name      : unique snake_case identifier
  - group     : one of "fingerprint" | "behavior" | "network_context"
  - dtype     : expected pandas dtype string (e.g. "float64", "int64", "object")
  - description: one-line human-readable description for the feature dictionary

The ablation study (src/ablation/run_ablation.py) slices feature sets
exclusively by looking up group tags here — never by manual column lists.

Usage
-----
    from features.feature_registry import REGISTRY, get_feature_names

    fp_features = get_feature_names("fingerprint")
    beh_features = get_feature_names("behavior")
    ctx_features = get_feature_names("network_context")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FeatureGroup = Literal["fingerprint", "behavior", "network_context"]


@dataclass(frozen=True)
class FeatureDef:
    name: str
    group: FeatureGroup
    dtype: str
    description: str


# ============================================================
# REGISTRY — ordered list of all features
# ============================================================
REGISTRY: list[FeatureDef] = [

    # ── Fingerprint Features ─────────────────────────────────────────────────
    FeatureDef(
        name="ja3_hash",
        group="fingerprint",
        dtype="object",
        description="JA3-style MD5 hash derived from TLS ClientHello (cipher suites, extensions, groups)",
    ),
    FeatureDef(
        name="ja3s_hash",
        group="fingerprint",
        dtype="object",
        description="JA3S-style MD5 hash derived from TLS ServerHello (cipher suite chosen, extensions)",
    ),
    FeatureDef(
        name="ja4_hash",
        group="fingerprint",
        dtype="object",
        description="JA4 fingerprint: TLS version + cipher count + ext count + ALPN + sorted extensions",
    ),
    FeatureDef(
        name="cipher_suite_count",
        group="fingerprint",
        dtype="int64",
        description="Number of cipher suites advertised in ClientHello",
    ),
    FeatureDef(
        name="tls_extension_count",
        group="fingerprint",
        dtype="int64",
        description="Number of TLS extensions present in ClientHello",
    ),
    FeatureDef(
        name="supported_groups_hash",
        group="fingerprint",
        dtype="object",
        description="Hash of the supported elliptic-curve groups list (indicates TLS stack identity)",
    ),
    FeatureDef(
        name="alpn_offered",
        group="fingerprint",
        dtype="object",
        description="Comma-joined list of ALPN protocol IDs offered (e.g. 'h3,h3-29,hq-interop')",
    ),
    FeatureDef(
        name="quic_version",
        group="fingerprint",
        dtype="object",
        description="Negotiated QUIC version (e.g. '0x00000001' for RFC 9000, '0xff00001d' for draft-29)",
    ),
    FeatureDef(
        name="quic_initial_max_data",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_data (connection-level flow control limit, bytes)",
    ),
    FeatureDef(
        name="quic_initial_max_stream_data_bidi_local",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_stream_data_bidi_local",
    ),
    FeatureDef(
        name="quic_initial_max_stream_data_bidi_remote",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_stream_data_bidi_remote",
    ),
    FeatureDef(
        name="quic_initial_max_stream_data_uni",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_stream_data_uni",
    ),
    FeatureDef(
        name="quic_initial_max_streams_bidi",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_streams_bidi",
    ),
    FeatureDef(
        name="quic_initial_max_streams_uni",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: initial_max_streams_uni",
    ),
    FeatureDef(
        name="quic_max_idle_timeout",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: max_idle_timeout (ms)",
    ),
    FeatureDef(
        name="quic_max_udp_payload_size",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: max_udp_payload_size (bytes)",
    ),
    FeatureDef(
        name="quic_active_connection_id_limit",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: active_connection_id_limit (number of CIDs peer will accept)",
    ),
    FeatureDef(
        name="quic_ack_delay_exponent",
        group="fingerprint",
        dtype="float64",
        description="QUIC transport param: ack_delay_exponent",
    ),
    FeatureDef(
        name="quic_disable_active_migration",
        group="fingerprint",
        dtype="int64",
        description="QUIC transport param: disable_active_migration flag (1=disabled, 0=allowed)",
    ),
    FeatureDef(
        name="initial_packet_size",
        group="fingerprint",
        dtype="float64",
        description="Size of the first QUIC Initial packet (bytes); reflects client padding behavior",
    ),
    FeatureDef(
        name="padding_pattern_ratio",
        group="fingerprint",
        dtype="float64",
        description="Ratio of padding frames to total bytes in Initial packets",
    ),
    FeatureDef(
        name="sni_present",
        group="fingerprint",
        dtype="int64",
        description="Whether SNI (server_name) extension is present in ClientHello (1/0)",
    ),
    FeatureDef(
        name="sni_entropy",
        group="fingerprint",
        dtype="float64",
        description="Shannon entropy of the SNI hostname string (high = potentially DGA)",
    ),
    FeatureDef(
        name="sni_length",
        group="fingerprint",
        dtype="int64",
        description="Character length of the SNI hostname",
    ),
    FeatureDef(
        name="cert_chain_length",
        group="fingerprint",
        dtype="float64",
        description="Number of certificates in the presented chain (from x509.log)",
    ),
    FeatureDef(
        name="cert_self_signed",
        group="fingerprint",
        dtype="int64",
        description="Whether the leaf certificate is self-signed (1/0)",
    ),

    # ── Behavior Features ────────────────────────────────────────────────────
    FeatureDef(
        name="flow_duration",
        group="behavior",
        dtype="float64",
        description="Total flow duration from first to last observed packet (seconds)",
    ),
    FeatureDef(
        name="total_bytes",
        group="behavior",
        dtype="float64",
        description="Total bytes transferred (orig + resp) across the connection",
    ),
    FeatureDef(
        name="total_packets",
        group="behavior",
        dtype="float64",
        description="Total packet count (orig + resp) across the connection",
    ),
    FeatureDef(
        name="bytes_per_packet",
        group="behavior",
        dtype="float64",
        description="Mean payload size per packet (total_bytes / total_packets)",
    ),
    FeatureDef(
        name="packets_per_second",
        group="behavior",
        dtype="float64",
        description="Mean packet rate (total_packets / flow_duration)",
    ),
    FeatureDef(
        name="iat_mean",
        group="behavior",
        dtype="float64",
        description="Mean inter-arrival time between consecutive packets (ms)",
    ),
    FeatureDef(
        name="iat_std",
        group="behavior",
        dtype="float64",
        description="Standard deviation of inter-arrival time (ms)",
    ),
    FeatureDef(
        name="iat_skew",
        group="behavior",
        dtype="float64",
        description="Skewness of the inter-arrival time distribution",
    ),
    FeatureDef(
        name="burstiness_index",
        group="behavior",
        dtype="float64",
        description="Burstiness = (iat_std - iat_mean) / (iat_std + iat_mean); range [-1, 1]",
    ),
    FeatureDef(
        name="upload_download_ratio",
        group="behavior",
        dtype="float64",
        description="Ratio of orig bytes to resp bytes (log-scaled); asymmetry indicates exfil/download",
    ),
    FeatureDef(
        name="stream_count",
        group="behavior",
        dtype="float64",
        description="Number of HTTP/3 streams multiplexed per QUIC connection",
    ),
    FeatureDef(
        name="idle_period_count",
        group="behavior",
        dtype="int64",
        description="Number of distinct idle periods (gaps > 1s between packets) within the flow",
    ),
    FeatureDef(
        name="max_idle_gap_s",
        group="behavior",
        dtype="float64",
        description="Length of the longest idle gap (seconds)",
    ),
    FeatureDef(
        name="retransmission_rate",
        group="behavior",
        dtype="float64",
        description="Inferred packet retransmission / loss rate from Zeek conn.log state info",
    ),
    FeatureDef(
        name="orig_bytes",
        group="behavior",
        dtype="float64",
        description="Total bytes sent by the originator (client side)",
    ),
    FeatureDef(
        name="resp_bytes",
        group="behavior",
        dtype="float64",
        description="Total bytes sent by the responder (server side)",
    ),
    FeatureDef(
        name="orig_pkts",
        group="behavior",
        dtype="float64",
        description="Total packets sent by the originator",
    ),
    FeatureDef(
        name="resp_pkts",
        group="behavior",
        dtype="float64",
        description="Total packets sent by the responder",
    ),

    # QUIC-specific behavior features (tagged as "behavior")
    FeatureDef(
        name="migration_count",
        group="behavior",
        dtype="int64",
        description="Number of QUIC connection migration events (path/IP changes) observed",
    ),
    FeatureDef(
        name="migration_frequency",
        group="behavior",
        dtype="float64",
        description="Rate of connection migrations per second of flow duration",
    ),
    FeatureDef(
        name="time_between_migrations",
        group="behavior",
        dtype="float64",
        description="Mean time (seconds) between consecutive connection migration events",
    ),
    FeatureDef(
        name="rapid_migration_flag",
        group="behavior",
        dtype="int64",
        description="Binary flag: 1 if migration_frequency exceeds anomaly threshold",
    ),
    FeatureDef(
        name="zero_rtt_ratio",
        group="behavior",
        dtype="float64",
        description="Fraction of connection bytes sent in 0-RTT packets vs total bytes",
    ),
    FeatureDef(
        name="zero_rtt_burst_rate",
        group="behavior",
        dtype="float64",
        description="Peak rate of 0-RTT packet arrivals (packets per second in max burst window)",
    ),
    FeatureDef(
        name="zero_rtt_reset_flag",
        group="behavior",
        dtype="int64",
        description="Binary flag: 1 if a 0-RTT burst was immediately followed by a connection reset",
    ),

    # ── Network Context Features ─────────────────────────────────────────────
    FeatureDef(
        name="dst_asn",
        group="network_context",
        dtype="float64",
        description="Autonomous System Number of the destination IP (offline GeoLite2-ASN lookup)",
    ),
    FeatureDef(
        name="dst_port",
        group="network_context",
        dtype="int64",
        description="Destination UDP port (443 = standard QUIC; others = non-standard / suspicious)",
    ),
    FeatureDef(
        name="dst_country",
        group="network_context",
        dtype="object",
        description="ISO-3166-1 alpha-2 country code of destination IP (offline GeoLite2 lookup)",
    ),
    FeatureDef(
        name="time_of_day_bucket",
        group="network_context",
        dtype="int64",
        description="Hour-of-day bucket (0–23) at which the connection was established",
    ),
    FeatureDef(
        name="day_of_week",
        group="network_context",
        dtype="int64",
        description="Day-of-week (0=Monday … 6=Sunday) when connection was established",
    ),
    FeatureDef(
        name="is_weekend",
        group="network_context",
        dtype="int64",
        description="Binary flag: 1 if connection occurred on Saturday or Sunday",
    ),
    FeatureDef(
        name="src_host_conn_zscore",
        group="network_context",
        dtype="float64",
        description="Z-score of this source host's rolling 24h connection count vs its own baseline",
    ),
    FeatureDef(
        name="dst_ip_threat_flag",
        group="network_context",
        dtype="int64",
        description="Threat-intel reputation flag: 0=benign, 1=suspicious, 2=malicious (static CSV lookup)",
    ),
    FeatureDef(
        name="is_novel_src_dst_pair",
        group="network_context",
        dtype="int64",
        description="Binary flag: 1 if this src-IP→dst-IP pair has never appeared in org history",
    ),
    FeatureDef(
        name="dst_is_cdn",
        group="network_context",
        dtype="int64",
        description="Binary flag: 1 if destination ASN belongs to a known CDN (Cloudflare, Fastly, etc.)",
    ),
]

# ── Index for fast lookup ────────────────────────────────────────────────────
_BY_NAME: dict[str, FeatureDef] = {f.name: f for f in REGISTRY}
_BY_GROUP: dict[str, list[str]] = {}
for _f in REGISTRY:
    _BY_GROUP.setdefault(_f.group, []).append(_f.name)


def get_feature_names(group: FeatureGroup | None = None) -> list[str]:
    """
    Return feature names for a given group, or all features if group is None.

    Parameters
    ----------
    group : str or None
        "fingerprint", "behavior", "network_context", or None for all.
    """
    if group is None:
        return [f.name for f in REGISTRY]
    if group not in _BY_GROUP:
        raise ValueError(f"Unknown group '{group}'. Valid: {list(_BY_GROUP.keys())}")
    return list(_BY_GROUP[group])


def get_feature_def(name: str) -> FeatureDef:
    """Return the FeatureDef for a given feature name."""
    if name not in _BY_NAME:
        raise KeyError(f"Feature '{name}' not found in registry.")
    return _BY_NAME[name]


def get_all_groups() -> list[str]:
    """Return the list of all unique group names."""
    return list(_BY_GROUP.keys())


def generate_feature_dictionary_md() -> str:
    """
    Auto-generate the docs/feature_dictionary.md content from this registry.
    Called by the CLI: `quicshield extract-features --gen-dict`.
    """
    lines = [
        "# QUICShield AI — Feature Dictionary",
        "",
        "> Auto-generated from `src/features/feature_registry.py`. Do not edit manually.",
        "",
        f"Total features: **{len(REGISTRY)}**  ",
        f"Groups: **{', '.join(sorted(set(f.group for f in REGISTRY)))}**",
        "",
    ]

    for group in ("fingerprint", "behavior", "network_context"):
        group_features = [f for f in REGISTRY if f.group == group]
        lines += [
            f"---",
            "",
            f"## {group.replace('_', ' ').title()} Features ({len(group_features)})",
            "",
            "| Feature Name | dtype | Description |",
            "|---|---|---|",
        ]
        for feat in group_features:
            lines.append(f"| `{feat.name}` | `{feat.dtype}` | {feat.description} |")
        lines.append("")

    return "\n".join(lines)
