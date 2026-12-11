"""
Synthetic QUIC Flow Data Generator — src/evaluation/synthetic_data.py

Generates reproducible, labeled synthetic feature matrices for evaluation
when no real labeled dataset (CESNET-QUIC22, VisQUIC) is available.

Design principles:
  - All three label classes (benign / suspicious / malicious) are represented.
  - Feature ranges are derived from the feature registry and published QUIC traffic
    characteristics (RFC 9000, CESNET-QUIC22 statistics).
  - Deterministic: same seed → same data.
  - Class imbalance matches realistic SOC data (75% benign, 15% suspicious, 10% malicious).
  - Numerical only — high-cardinality string columns (ja3_hash etc.) are excluded,
    matching the actual model preprocessing path that drops object dtype columns.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Numerical feature columns used by the model ─────────────────────────────
# String-dtype features (ja3_hash, ja3s_hash, ja4_hash, supported_groups_hash,
# alpn_offered, quic_version, dst_country) are excluded since the pipeline
# drops object-dtype columns before passing to XGBoost.
NUMERICAL_FEATURES: list[str] = [
    # Fingerprint (numerical only)
    "cipher_suite_count",
    "tls_extension_count",
    "quic_initial_max_data",
    "quic_initial_max_stream_data_bidi_local",
    "quic_initial_max_stream_data_bidi_remote",
    "quic_initial_max_stream_data_uni",
    "quic_initial_max_streams_bidi",
    "quic_initial_max_streams_uni",
    "quic_max_idle_timeout",
    "quic_max_udp_payload_size",
    "quic_active_connection_id_limit",
    "quic_ack_delay_exponent",
    "quic_disable_active_migration",
    "initial_packet_size",
    "padding_pattern_ratio",
    "sni_present",
    "sni_entropy",
    "sni_length",
    "cert_chain_length",
    "cert_self_signed",
    # Behavior
    "flow_duration",
    "total_bytes",
    "total_packets",
    "bytes_per_packet",
    "packets_per_second",
    "iat_mean",
    "iat_std",
    "iat_skew",
    "burstiness_index",
    "upload_download_ratio",
    "stream_count",
    "idle_period_count",
    "max_idle_gap_s",
    "retransmission_rate",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "migration_count",
    "migration_frequency",
    "time_between_migrations",
    "rapid_migration_flag",
    "zero_rtt_ratio",
    "zero_rtt_burst_rate",
    "zero_rtt_reset_flag",
    # Network context (numerical only)
    "dst_asn",
    "dst_port",
    "time_of_day_bucket",
    "day_of_week",
    "is_weekend",
    "src_host_conn_zscore",
    "dst_ip_threat_flag",
    "is_novel_src_dst_pair",
    "dst_is_cdn",
]

LABEL_CLASSES = ["benign", "suspicious", "malicious"]

# Class proportions: realistic SOC data
CLASS_FRACTIONS = {"benign": 0.75, "suspicious": 0.15, "malicious": 0.10}


def _benign_sample(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate n benign flow feature rows."""
    rows = np.zeros((n, len(NUMERICAL_FEATURES)), dtype=np.float64)
    i = 0  # column index tracker — must match NUMERICAL_FEATURES order

    # ── Fingerprint ──────────────────────────────────────────────────────────
    rows[:, i] = rng.integers(4, 20, n)          # cipher_suite_count
    i += 1
    rows[:, i] = rng.integers(6, 18, n)          # tls_extension_count
    i += 1
    rows[:, i] = rng.uniform(1e6, 10e6, n)       # quic_initial_max_data
    i += 1
    rows[:, i] = rng.uniform(1e5, 1e6, n)        # quic_initial_max_stream_data_bidi_local
    i += 1
    rows[:, i] = rng.uniform(1e5, 1e6, n)        # quic_initial_max_stream_data_bidi_remote
    i += 1
    rows[:, i] = rng.uniform(1e5, 1e6, n)        # quic_initial_max_stream_data_uni
    i += 1
    rows[:, i] = rng.uniform(50, 200, n)         # quic_initial_max_streams_bidi
    i += 1
    rows[:, i] = rng.uniform(10, 100, n)         # quic_initial_max_streams_uni
    i += 1
    rows[:, i] = rng.uniform(30000, 120000, n)   # quic_max_idle_timeout (ms)
    i += 1
    rows[:, i] = rng.integers(1200, 1500, n)     # quic_max_udp_payload_size
    i += 1
    rows[:, i] = rng.integers(2, 8, n)           # quic_active_connection_id_limit
    i += 1
    rows[:, i] = rng.integers(3, 8, n)           # quic_ack_delay_exponent
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.7, 0.3])  # quic_disable_active_migration
    i += 1
    rows[:, i] = rng.uniform(1100, 1350, n)      # initial_packet_size
    i += 1
    rows[:, i] = rng.uniform(0.0, 0.15, n)       # padding_pattern_ratio
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.05, 0.95])  # sni_present
    i += 1
    rows[:, i] = rng.uniform(2.5, 3.5, n)        # sni_entropy (normal domain)
    i += 1
    rows[:, i] = rng.integers(8, 30, n)          # sni_length
    i += 1
    rows[:, i] = rng.uniform(1, 4, n)            # cert_chain_length
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.95, 0.05])  # cert_self_signed
    i += 1

    # ── Behavior ─────────────────────────────────────────────────────────────
    rows[:, i] = rng.uniform(0.5, 120.0, n)      # flow_duration (s)
    i += 1
    rows[:, i] = rng.uniform(1000, 5_000_000, n) # total_bytes
    i += 1
    rows[:, i] = rng.uniform(10, 5000, n)        # total_packets
    i += 1
    rows[:, i] = rng.uniform(200, 1400, n)       # bytes_per_packet
    i += 1
    rows[:, i] = rng.uniform(1, 200, n)          # packets_per_second
    i += 1
    rows[:, i] = rng.uniform(5, 300, n)          # iat_mean (ms)
    i += 1
    rows[:, i] = rng.uniform(1, 150, n)          # iat_std
    i += 1
    rows[:, i] = rng.uniform(-1, 1, n)           # iat_skew
    i += 1
    rows[:, i] = rng.uniform(-0.8, 0.8, n)       # burstiness_index
    i += 1
    rows[:, i] = rng.uniform(-3, 3, n)           # upload_download_ratio (log)
    i += 1
    rows[:, i] = rng.uniform(1, 30, n)           # stream_count
    i += 1
    rows[:, i] = rng.integers(0, 5, n)           # idle_period_count
    i += 1
    rows[:, i] = rng.uniform(0, 10, n)           # max_idle_gap_s
    i += 1
    rows[:, i] = rng.uniform(0, 0.05, n)         # retransmission_rate
    i += 1
    rows[:, i] = rng.uniform(100, 3_000_000, n)  # orig_bytes
    i += 1
    rows[:, i] = rng.uniform(100, 3_000_000, n)  # resp_bytes
    i += 1
    rows[:, i] = rng.uniform(5, 2000, n)         # orig_pkts
    i += 1
    rows[:, i] = rng.uniform(5, 2000, n)         # resp_pkts
    i += 1
    rows[:, i] = rng.integers(0, 2, n)           # migration_count
    i += 1
    rows[:, i] = rng.uniform(0, 0.1, n)          # migration_frequency
    i += 1
    rows[:, i] = rng.uniform(0, 100, n)          # time_between_migrations
    i += 1
    rows[:, i] = np.zeros(n)                     # rapid_migration_flag
    i += 1
    rows[:, i] = rng.uniform(0, 0.05, n)         # zero_rtt_ratio
    i += 1
    rows[:, i] = rng.uniform(0, 5, n)            # zero_rtt_burst_rate
    i += 1
    rows[:, i] = np.zeros(n)                     # zero_rtt_reset_flag
    i += 1

    # ── Network context ──────────────────────────────────────────────────────
    rows[:, i] = rng.choice([15169, 32934, 20940, 2906, 8075], n)  # dst_asn (CDN/cloud)
    i += 1
    rows[:, i] = rng.choice([443, 8443], n, p=[0.95, 0.05])  # dst_port
    i += 1
    rows[:, i] = rng.integers(0, 24, n)          # time_of_day_bucket
    i += 1
    rows[:, i] = rng.integers(0, 7, n)           # day_of_week
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.71, 0.29])  # is_weekend
    i += 1
    rows[:, i] = rng.normal(0, 0.5, n)           # src_host_conn_zscore (normal)
    i += 1
    rows[:, i] = rng.choice([0, 1, 2], n, p=[0.97, 0.02, 0.01])  # dst_ip_threat_flag
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.90, 0.10])  # is_novel_src_dst_pair
    i += 1
    rows[:, i] = rng.choice([0, 1], n, p=[0.40, 0.60])  # dst_is_cdn
    i += 1

    return rows


def _suspicious_sample(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate n suspicious flow feature rows — intermediate anomaly signals."""
    rows = _benign_sample(n, rng)
    col = {name: idx for idx, name in enumerate(NUMERICAL_FEATURES)}

    # Elevate anomaly signals
    rows[:, col["sni_entropy"]] = rng.uniform(3.5, 4.5, n)    # higher entropy
    rows[:, col["sni_present"]] = rng.choice([0, 1], n, p=[0.20, 0.80])
    rows[:, col["cert_self_signed"]] = rng.choice([0, 1], n, p=[0.60, 0.40])
    rows[:, col["migration_count"]] = rng.integers(1, 5, n)
    rows[:, col["migration_frequency"]] = rng.uniform(0.1, 0.5, n)
    rows[:, col["rapid_migration_flag"]] = rng.choice([0, 1], n, p=[0.50, 0.50])
    rows[:, col["zero_rtt_ratio"]] = rng.uniform(0.05, 0.40, n)
    rows[:, col["zero_rtt_burst_rate"]] = rng.uniform(5, 30, n)
    rows[:, col["src_host_conn_zscore"]] = rng.normal(2.0, 0.8, n)
    rows[:, col["dst_ip_threat_flag"]] = rng.choice([0, 1, 2], n, p=[0.50, 0.35, 0.15])
    rows[:, col["is_novel_src_dst_pair"]] = rng.choice([0, 1], n, p=[0.50, 0.50])
    rows[:, col["dst_port"]] = rng.choice([443, 8443, 4433, 9000], n, p=[0.60, 0.20, 0.10, 0.10])
    rows[:, col["retransmission_rate"]] = rng.uniform(0.03, 0.20, n)
    rows[:, col["burstiness_index"]] = rng.uniform(0.5, 1.0, n)
    rows[:, col["upload_download_ratio"]] = rng.uniform(2, 6, n)
    rows[:, col["dst_is_cdn"]] = rng.choice([0, 1], n, p=[0.70, 0.30])

    return rows


def _malicious_sample(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate n malicious flow feature rows — strong attack signatures."""
    rows = _benign_sample(n, rng)
    col = {name: idx for idx, name in enumerate(NUMERICAL_FEATURES)}

    # Strong attack signals
    rows[:, col["sni_entropy"]] = rng.uniform(4.5, 6.5, n)     # DGA-like
    rows[:, col["sni_present"]] = rng.choice([0, 1], n, p=[0.40, 0.60])
    rows[:, col["cert_self_signed"]] = np.ones(n, dtype=float)
    rows[:, col["cert_chain_length"]] = rng.uniform(0, 1.5, n)

    # Aggressive migration abuse
    rows[:, col["migration_count"]] = rng.integers(5, 30, n)
    rows[:, col["migration_frequency"]] = rng.uniform(0.5, 5.0, n)
    rows[:, col["time_between_migrations"]] = rng.uniform(0.1, 5.0, n)
    rows[:, col["rapid_migration_flag"]] = np.ones(n, dtype=float)

    # 0-RTT abuse / replay
    rows[:, col["zero_rtt_ratio"]] = rng.uniform(0.40, 1.0, n)
    rows[:, col["zero_rtt_burst_rate"]] = rng.uniform(30, 200, n)
    rows[:, col["zero_rtt_reset_flag"]] = rng.choice([0, 1], n, p=[0.20, 0.80])

    # Behavioral anomalies
    rows[:, col["src_host_conn_zscore"]] = rng.normal(4.5, 1.5, n)
    rows[:, col["dst_ip_threat_flag"]] = rng.choice([1, 2], n, p=[0.30, 0.70])
    rows[:, col["is_novel_src_dst_pair"]] = np.ones(n, dtype=float)
    rows[:, col["dst_port"]] = rng.choice([4433, 9000, 1194, 53], n, p=[0.30, 0.30, 0.20, 0.20])
    rows[:, col["dst_is_cdn"]] = np.zeros(n)

    # C2-like: small bursts, long idle periods
    rows[:, col["upload_download_ratio"]] = rng.uniform(5, 12, n)
    rows[:, col["idle_period_count"]] = rng.integers(5, 30, n)
    rows[:, col["max_idle_gap_s"]] = rng.uniform(30, 600, n)
    rows[:, col["burstiness_index"]] = rng.uniform(0.8, 1.0, n)
    rows[:, col["retransmission_rate"]] = rng.uniform(0.10, 0.50, n)
    rows[:, col["total_bytes"]] = rng.uniform(500, 50000, n)       # small exfil
    rows[:, col["flow_duration"]] = rng.uniform(300, 3600, n)      # long-lived C2

    # Non-standard transport params
    rows[:, col["quic_disable_active_migration"]] = np.zeros(n)    # migration allowed
    rows[:, col["quic_max_udp_payload_size"]] = rng.integers(576, 1200, n)

    return rows


def generate_synthetic_dataset(
    n_samples: int = 5000,
    random_seed: int = 42,
    class_fractions: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Generate a labeled synthetic QUIC flow feature dataset.

    Parameters
    ----------
    n_samples      : Total number of flow samples.
    random_seed    : RNG seed for full reproducibility.
    class_fractions: Override class proportions (must sum to 1.0).

    Returns
    -------
    (X, y) where X is a DataFrame with NUMERICAL_FEATURES columns
    and y is a string label array of shape (n_samples,).
    """
    rng = np.random.default_rng(random_seed)
    fractions = class_fractions or CLASS_FRACTIONS

    # Compute per-class sample counts
    n_benign = int(n_samples * fractions["benign"])
    n_suspicious = int(n_samples * fractions["suspicious"])
    n_malicious = n_samples - n_benign - n_suspicious  # remainder

    logger.info(
        "Generating synthetic dataset: n=%d (benign=%d, suspicious=%d, malicious=%d)",
        n_samples, n_benign, n_suspicious, n_malicious,
    )

    X_b = _benign_sample(n_benign, rng)
    X_s = _suspicious_sample(n_suspicious, rng)
    X_m = _malicious_sample(n_malicious, rng)

    X = np.vstack([X_b, X_s, X_m])
    y = np.array(
        ["benign"] * n_benign
        + ["suspicious"] * n_suspicious
        + ["malicious"] * n_malicious,
        dtype=object,
    )

    # Shuffle
    perm = rng.permutation(len(y))
    X = X[perm]
    y = y[perm]

    df = pd.DataFrame(X, columns=NUMERICAL_FEATURES)

    logger.info("Synthetic dataset generated: shape=%s", df.shape)
    return df, y


def add_gaussian_noise(
    X: pd.DataFrame,
    noise_std: float = 0.05,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Add small Gaussian noise to a feature matrix (for robustness testing).

    Noise is scaled to noise_std * per-column standard deviation.
    """
    rng = np.random.default_rng(random_seed)
    X_out = X.copy()
    stds = X_out.std(axis=0).replace(0, 1.0)
    noise = rng.normal(0, noise_std, size=X_out.shape) * stds.values
    X_out += noise
    return X_out
