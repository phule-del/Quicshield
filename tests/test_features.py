"""
Tests for feature modules — tests/test_features.py

Tests that feature functions:
  1. Produce expected columns on synthetic fixtures
  2. Registry group splits work correctly
  3. Feature names are consistent between registry and modules
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from features.feature_registry import (
    REGISTRY,
    get_feature_names,
    get_all_groups,
    get_feature_def,
    generate_feature_dictionary_md,
)
from features.fingerprint_features import extract_fingerprint_features, _sni_entropy
from features.behavior_features import extract_behavior_features
from features.network_context_features import extract_network_context_features
from features.quic_migration_features import extract_migration_features
from features.quic_zero_rtt_features import extract_zero_rtt_features


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_ssl_df():
    """Minimal ssl.log DataFrame for testing."""
    return pd.DataFrame([
        {"uid": "C001", "ts": 1700000000.0, "version": "TLSv13", "cipher": "TLS_AES_256_GCM_SHA384",
         "curve": "secp256r1", "server_name": "example.com", "next_protocol": "h3"},
        {"uid": "C002", "ts": 1700000001.0, "version": "TLSv13", "cipher": "TLS_AES_128_GCM_SHA256",
         "curve": "x25519", "server_name": "abc.xn--abc123def456", "next_protocol": "h3-29"},
        {"uid": "C003", "ts": 1700000002.0, "version": "TLSv12", "cipher": "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
         "curve": "", "server_name": None, "next_protocol": None},
    ])


@pytest.fixture
def synthetic_conn_df():
    """Minimal conn.log DataFrame for testing."""
    return pd.DataFrame([
        {"uid": "C001", "ts": 1700000000.0, "id.orig_h": "10.0.0.1", "id.orig_p": 12345,
         "id.resp_h": "1.2.3.4", "id.resp_p": 443, "proto": "udp", "duration": 5.0,
         "orig_bytes": 500, "resp_bytes": 2000, "orig_pkts": 10, "resp_pkts": 20,
         "conn_state": "SF", "missed_bytes": 0},
        {"uid": "C002", "ts": 1700000001.0, "id.orig_h": "10.0.0.2", "id.orig_p": 54321,
         "id.resp_h": "5.6.7.8", "id.resp_p": 443, "proto": "udp", "duration": 0.1,
         "orig_bytes": 1000, "resp_bytes": 100, "orig_pkts": 50, "resp_pkts": 5,
         "conn_state": "RSTO", "missed_bytes": 50},
        {"uid": "C003", "ts": 1700000002.0, "id.orig_h": "10.0.0.1", "id.orig_p": 11111,
         "id.resp_h": "9.9.9.9", "id.resp_p": 443, "proto": "udp", "duration": 120.0,
         "orig_bytes": 10000, "resp_bytes": 50000, "orig_pkts": 200, "resp_pkts": 500,
         "conn_state": "SF", "missed_bytes": 0},
    ])


# ── Registry Tests ────────────────────────────────────────────────────────────

class TestFeatureRegistry:
    def test_all_features_have_valid_group(self):
        valid_groups = {"fingerprint", "behavior", "network_context"}
        for feat in REGISTRY:
            assert feat.group in valid_groups, f"Feature '{feat.name}' has invalid group '{feat.group}'"

    def test_feature_names_unique(self):
        names = [f.name for f in REGISTRY]
        assert len(names) == len(set(names)), "Duplicate feature names in registry"

    def test_get_feature_names_returns_correct_group(self):
        fp_names = get_feature_names("fingerprint")
        beh_names = get_feature_names("behavior")
        ctx_names = get_feature_names("network_context")
        # Ensure no overlap between groups
        assert not set(fp_names) & set(beh_names)
        assert not set(fp_names) & set(ctx_names)
        assert not set(beh_names) & set(ctx_names)

    def test_get_all_returns_all_features(self):
        all_names = get_feature_names(None)
        assert len(all_names) == len(REGISTRY)

    def test_get_all_groups(self):
        groups = get_all_groups()
        assert "fingerprint" in groups
        assert "behavior" in groups
        assert "network_context" in groups

    def test_invalid_group_raises(self):
        with pytest.raises(ValueError):
            get_feature_names("unknown_group")

    def test_feature_def_lookup(self):
        defn = get_feature_def("ja3_hash")
        assert defn.group == "fingerprint"
        assert defn.dtype == "object"

    def test_feature_def_missing_raises(self):
        with pytest.raises(KeyError):
            get_feature_def("nonexistent_feature_xyz")

    def test_generate_feature_dictionary_md(self):
        md = generate_feature_dictionary_md()
        assert "# QUICShield AI" in md
        assert "fingerprint" in md.lower()
        assert "behavior" in md.lower()
        assert "network_context" in md.lower()
        assert "| `ja3_hash` |" in md

    def test_quic_specific_features_tagged_as_behavior(self):
        """Migration and 0-RTT features must be in the behavior group."""
        migration_features = ["migration_count", "migration_frequency", "rapid_migration_flag"]
        zero_rtt_features = ["zero_rtt_ratio", "zero_rtt_burst_rate", "zero_rtt_reset_flag"]
        for fname in migration_features + zero_rtt_features:
            defn = get_feature_def(fname)
            assert defn.group == "behavior", f"'{fname}' should be 'behavior', got '{defn.group}'"


# ── Fingerprint Feature Tests ─────────────────────────────────────────────────

class TestFingerprintFeatures:
    def test_extracts_expected_columns(self, synthetic_ssl_df):
        fp_names = get_feature_names("fingerprint")
        result = extract_fingerprint_features(synthetic_ssl_df)
        assert not result.empty
        # Check key columns are present
        assert "ja3_hash" in result.columns
        assert "sni_entropy" in result.columns
        assert "sni_present" in result.columns

    def test_sni_presence_flag(self, synthetic_ssl_df):
        result = extract_fingerprint_features(synthetic_ssl_df)
        # C001 has SNI "example.com" → sni_present=1
        assert result.loc["C001", "sni_present"] == 1
        # C003 has SNI=None → sni_present=0
        assert result.loc["C003", "sni_present"] == 0

    def test_sni_entropy_values(self):
        # Short uniform string has low entropy
        assert _sni_entropy("aaaa") < 1.0
        # Highly varied string has higher entropy
        assert _sni_entropy("abcdefghijklmnopq") > _sni_entropy("aaaa")

    def test_sni_entropy_empty(self):
        assert _sni_entropy("") == 0.0
        assert _sni_entropy(None) == 0.0

    def test_ja3_hash_is_32_chars(self, synthetic_ssl_df):
        result = extract_fingerprint_features(synthetic_ssl_df)
        for uid, row in result.iterrows():
            assert len(row["ja3_hash"]) == 32, f"JA3 hash wrong length for {uid}"

    def test_output_indexed_by_uid(self, synthetic_ssl_df):
        result = extract_fingerprint_features(synthetic_ssl_df)
        assert result.index.name == "uid"
        assert "C001" in result.index


# ── Behavior Feature Tests ────────────────────────────────────────────────────

class TestBehaviorFeatures:
    def test_extracts_expected_columns(self, synthetic_conn_df):
        result = extract_behavior_features(synthetic_conn_df)
        assert not result.empty
        assert "flow_duration" in result.columns
        assert "total_bytes" in result.columns
        assert "packets_per_second" in result.columns
        assert "upload_download_ratio" in result.columns
        assert "burstiness_index" in result.columns

    def test_total_bytes_is_sum(self, synthetic_conn_df):
        result = extract_behavior_features(synthetic_conn_df)
        row = result.loc["C001"]
        assert row["total_bytes"] == 500 + 2000

    def test_packets_per_second_nonzero(self, synthetic_conn_df):
        result = extract_behavior_features(synthetic_conn_df)
        assert result["packets_per_second"].notna().all()
        # Duration=5.0, pkts=30 → pps=6.0
        assert abs(result.loc["C001", "packets_per_second"] - 6.0) < 0.01

    def test_retransmission_rate(self, synthetic_conn_df):
        result = extract_behavior_features(synthetic_conn_df)
        # C002 has missed_bytes=50, total=1100 → rate > 0
        assert result.loc["C002", "retransmission_rate"] > 0.0
        # C001 has missed_bytes=0 → rate = 0
        assert result.loc["C001", "retransmission_rate"] == 0.0

    def test_burstiness_range(self, synthetic_conn_df):
        result = extract_behavior_features(synthetic_conn_df)
        assert (result["burstiness_index"] >= -1.0).all()
        assert (result["burstiness_index"] <= 1.0).all()


# ── Network Context Feature Tests ─────────────────────────────────────────────

class TestNetworkContextFeatures:
    def test_extracts_expected_columns(self, synthetic_conn_df):
        result = extract_network_context_features(
            synthetic_conn_df,
            geoip_db=None,  # no DB in tests
            asn_db=None,
            threat_intel_csv=None,
        )
        assert not result.empty
        assert "dst_port" in result.columns
        assert "time_of_day_bucket" in result.columns
        assert "day_of_week" in result.columns
        assert "is_weekend" in result.columns

    def test_dst_port_values(self, synthetic_conn_df):
        result = extract_network_context_features(synthetic_conn_df)
        assert (result["dst_port"] == 443).all()

    def test_novelty_flag(self, synthetic_conn_df):
        result = extract_network_context_features(synthetic_conn_df)
        # In-batch: first occurrence of each pair should be novel
        assert result["is_novel_src_dst_pair"].dtype in [int, np.int64, np.int32]

    def test_is_weekend_values(self, synthetic_conn_df):
        result = extract_network_context_features(synthetic_conn_df)
        assert set(result["is_weekend"].unique()).issubset({0, 1})


# ── QUIC Migration Feature Tests ──────────────────────────────────────────────

class TestMigrationFeatures:
    def test_outputs_expected_columns(self, synthetic_conn_df):
        result = extract_migration_features(synthetic_conn_df)
        assert "migration_count" in result.columns
        assert "migration_frequency" in result.columns
        assert "rapid_migration_flag" in result.columns

    def test_rapid_flag_is_binary(self, synthetic_conn_df):
        result = extract_migration_features(synthetic_conn_df)
        assert set(result["rapid_migration_flag"].unique()).issubset({0, 1})


# ── QUIC 0-RTT Feature Tests ──────────────────────────────────────────────────

class TestZeroRTTFeatures:
    def test_outputs_expected_columns(self, synthetic_conn_df):
        result = extract_zero_rtt_features(synthetic_conn_df)
        assert "zero_rtt_ratio" in result.columns
        assert "zero_rtt_burst_rate" in result.columns
        assert "zero_rtt_reset_flag" in result.columns

    def test_reset_flag_for_rsto_state(self, synthetic_conn_df):
        """C002 has conn_state=RSTO and very short duration → reset_flag=1."""
        result = extract_zero_rtt_features(synthetic_conn_df)
        # C002: short flow with high orig_bytes → likely 0-RTT, RSTO → flag=1
        assert result.loc["C002", "zero_rtt_reset_flag"] == 1

    def test_ratio_in_unit_interval(self, synthetic_conn_df):
        result = extract_zero_rtt_features(synthetic_conn_df)
        assert (result["zero_rtt_ratio"] >= 0.0).all()
        assert (result["zero_rtt_ratio"] <= 1.0).all()

    def test_handles_pd_na_and_timedelta(self):
        """Ensure Zeek logs with pd.NA or pd.Timedelta duration do not crash 0-RTT extraction."""
        df_with_na = pd.DataFrame([
            {
                "uid": "C_NA_1",
                "ts": 1700000000.0,
                "duration": pd.Timedelta("0.05s"),
                "orig_bytes": pd.NA,
                "resp_bytes": pd.NA,
                "orig_pkts": pd.NA,
                "conn_state": "SF",
            },
            {
                "uid": "C_NA_2",
                "duration": pd.NA,
                "orig_bytes": 100,
                "resp_bytes": 200,
                "orig_pkts": 5,
                "conn_state": "RSTO",
            },
        ])
        result = extract_zero_rtt_features(df_with_na)
        assert len(result) == 2
        assert "C_NA_1" in result.index
        assert "C_NA_2" in result.index
        assert not np.isnan(result.loc["C_NA_1", "zero_rtt_ratio"])
        assert not np.isnan(result.loc["C_NA_2", "zero_rtt_burst_rate"])

