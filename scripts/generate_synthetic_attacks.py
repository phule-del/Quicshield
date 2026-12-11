"""
Synthetic Attack Generator — scripts/generate_synthetic_attacks.py

Generates synthetic QUIC attack scenarios by injecting:
  1. 0-RTT replay bursts into benign session profiles
  2. Rapid connection-ID migration patterns

All generated samples are labeled `is_synthetic=True` in the output CSV.
These are used to provide positive examples for QUIC-specific detectors
when VisQUIC under-represents these attack classes.

Usage:
    python scripts/generate_synthetic_attacks.py \\
        --n-benign 1000 \\
        --n-zero-rtt 200 \\
        --n-migration 200 \\
        --output data/processed/synthetic_attacks.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from features.feature_registry import get_feature_names

logger = logging.getLogger(__name__)


def generate_benign_sessions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic benign QUIC connection feature vectors."""
    rows = []
    for _ in range(n):
        row = {
            # Fingerprint features
            "ja3_hash": f"benign_{rng.integers(0, 100):04d}",
            "ja3s_hash": f"srv_{rng.integers(0, 50):04d}",
            "ja4_hash": f"ja4_benign_{rng.integers(0, 100):04d}",
            "cipher_suite_count": int(rng.integers(5, 20)),
            "tls_extension_count": int(rng.integers(4, 12)),
            "supported_groups_hash": f"grp_{rng.integers(0,10):02d}",
            "alpn_offered": "h3",
            "quic_version": "0x00000001",
            "quic_initial_max_data": float(rng.integers(1048576, 10485760)),
            "quic_initial_max_stream_data_bidi_local": float(rng.integers(262144, 1048576)),
            "quic_initial_max_stream_data_bidi_remote": float(rng.integers(262144, 1048576)),
            "quic_initial_max_stream_data_uni": float(rng.integers(262144, 1048576)),
            "quic_initial_max_streams_bidi": float(rng.integers(50, 200)),
            "quic_initial_max_streams_uni": float(rng.integers(50, 200)),
            "quic_max_idle_timeout": float(rng.integers(30000, 300000)),
            "quic_max_udp_payload_size": float(rng.integers(1200, 65535)),
            "quic_active_connection_id_limit": float(rng.integers(2, 8)),
            "quic_ack_delay_exponent": float(rng.integers(0, 10)),
            "quic_disable_active_migration": 0,
            "initial_packet_size": float(rng.integers(1200, 1452)),
            "padding_pattern_ratio": float(rng.uniform(0.05, 0.30)),
            "sni_present": 1,
            "sni_entropy": float(rng.uniform(2.5, 4.0)),
            "sni_length": int(rng.integers(8, 50)),
            "cert_chain_length": float(rng.integers(2, 4)),
            "cert_self_signed": 0,

            # Behavior features
            "flow_duration": float(rng.uniform(1.0, 120.0)),
            "total_bytes": float(rng.integers(5000, 5000000)),
            "total_packets": float(rng.integers(20, 5000)),
            "bytes_per_packet": float(rng.uniform(300, 1400)),
            "packets_per_second": float(rng.uniform(1, 100)),
            "iat_mean": float(rng.uniform(10, 1000)),
            "iat_std": float(rng.uniform(5, 500)),
            "iat_skew": float(rng.uniform(-1, 2)),
            "burstiness_index": float(rng.uniform(-0.5, 0.5)),
            "upload_download_ratio": float(rng.uniform(-2, 2)),
            "stream_count": float(rng.integers(1, 20)),
            "idle_period_count": int(rng.integers(0, 5)),
            "max_idle_gap_s": float(rng.uniform(0, 5)),
            "retransmission_rate": float(rng.uniform(0, 0.02)),
            "orig_bytes": float(rng.integers(500, 100000)),
            "resp_bytes": float(rng.integers(1000, 4000000)),
            "orig_pkts": float(rng.integers(5, 500)),
            "resp_pkts": float(rng.integers(10, 2000)),
            "migration_count": 0,
            "migration_frequency": 0.0,
            "time_between_migrations": float("nan"),
            "rapid_migration_flag": 0,
            "zero_rtt_ratio": float(rng.uniform(0, 0.05)),
            "zero_rtt_burst_rate": float(rng.uniform(0, 5)),
            "zero_rtt_reset_flag": 0,

            # Network context features
            "dst_asn": float(rng.choice([13335, 15169, 16509, 20940, 8075])),
            "dst_port": 443,
            "dst_country": rng.choice(["US", "DE", "GB", "IN", "JP"]),
            "time_of_day_bucket": int(rng.integers(9, 18)),  # business hours
            "day_of_week": int(rng.integers(0, 5)),           # weekdays
            "is_weekend": 0,
            "src_host_conn_zscore": float(rng.normal(0, 0.5)),
            "dst_ip_threat_flag": 0,
            "is_novel_src_dst_pair": int(rng.integers(0, 2)),
            "dst_is_cdn": 1,

            # Labels
            "label": "benign",
            "is_synthetic": True,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def inject_zero_rtt_attack(benign_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Create 0-RTT replay attack sessions by modifying benign templates.
    Key differences from benign:
      - Short flow duration (< 0.2s)
      - High orig_bytes relative to resp_bytes
      - zero_rtt_ratio > 0.5
      - zero_rtt_burst_rate very high
      - zero_rtt_reset_flag = 1
      - conn_state → RSTO/RSTR (simulated)
    """
    sampled = benign_df.sample(n=min(n, len(benign_df)), replace=True, random_state=rng.integers(0, 10000)).copy()
    sampled["label"] = "malicious"
    sampled["flow_duration"] = rng.uniform(0.01, 0.15, n)
    sampled["orig_bytes"] = rng.integers(5000, 50000, n).astype(float)
    sampled["resp_bytes"] = rng.integers(100, 500, n).astype(float)
    sampled["total_bytes"] = sampled["orig_bytes"] + sampled["resp_bytes"]
    sampled["orig_pkts"] = rng.integers(50, 500, n).astype(float)
    sampled["resp_pkts"] = rng.integers(2, 10, n).astype(float)
    sampled["total_packets"] = sampled["orig_pkts"] + sampled["resp_pkts"]
    sampled["bytes_per_packet"] = sampled["total_bytes"] / sampled["total_packets"]
    sampled["packets_per_second"] = sampled["orig_pkts"] / (sampled["flow_duration"] + 1e-9)
    sampled["zero_rtt_ratio"] = rng.uniform(0.60, 0.95, n)
    sampled["zero_rtt_burst_rate"] = rng.uniform(100, 2000, n)
    sampled["zero_rtt_reset_flag"] = 1
    sampled["upload_download_ratio"] = np.log1p(sampled["orig_bytes"]) - np.log1p(sampled["resp_bytes"])
    sampled["burstiness_index"] = rng.uniform(0.5, 1.0, n)
    sampled["retransmission_rate"] = rng.uniform(0.0, 0.05, n)
    sampled["is_synthetic"] = True
    return sampled


def inject_migration_attack(benign_df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Create rapid connection-migration attack sessions.
    Key differences:
      - migration_count >> 1 (many migrations)
      - migration_frequency very high
      - rapid_migration_flag = 1
      - quic_disable_active_migration = 0 (server allows it)
    """
    sampled = benign_df.sample(n=min(n, len(benign_df)), replace=True, random_state=rng.integers(0, 10000)).copy()
    sampled["label"] = "suspicious"
    sampled["migration_count"] = rng.integers(5, 50, n)
    sampled["flow_duration"] = rng.uniform(5.0, 60.0, n)
    sampled["migration_frequency"] = sampled["migration_count"] / sampled["flow_duration"]
    sampled["time_between_migrations"] = 1.0 / (sampled["migration_frequency"] + 1e-9)
    sampled["rapid_migration_flag"] = 1
    sampled["quic_disable_active_migration"] = 0
    sampled["quic_active_connection_id_limit"] = 8.0  # high limit → allows rapid CID cycling
    sampled["burstiness_index"] = rng.uniform(0.3, 0.9, n)
    # Atypical hours — after business hours
    sampled["time_of_day_bucket"] = rng.integers(22, 24, n)
    sampled["src_host_conn_zscore"] = rng.uniform(2.0, 5.0, n)  # high z-score
    sampled["is_synthetic"] = True
    return sampled


def main():
    parser = argparse.ArgumentParser(description="QUICShield AI Synthetic Attack Generator")
    parser.add_argument("--n-benign", type=int, default=1000)
    parser.add_argument("--n-zero-rtt", type=int, default=200)
    parser.add_argument("--n-migration", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/processed/synthetic_attacks.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rng = np.random.default_rng(args.seed)

    logger.info("Generating %d benign sessions...", args.n_benign)
    benign_df = generate_benign_sessions(args.n_benign, rng)

    logger.info("Generating %d 0-RTT attack sessions...", args.n_zero_rtt)
    zero_rtt_df = inject_zero_rtt_attack(benign_df, args.n_zero_rtt, rng)

    logger.info("Generating %d migration attack sessions...", args.n_migration)
    migration_df = inject_migration_attack(benign_df, args.n_migration, rng)

    combined = pd.concat([benign_df, zero_rtt_df, migration_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    logger.info("Synthetic dataset saved: %s (%d rows)", out_path, len(combined))
    logger.info("Label distribution:\n%s", combined["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
