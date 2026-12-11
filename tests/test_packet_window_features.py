"""
Tests for packet window features and enrichment — tests/test_packet_window_features.py

Tests:
  1. extract_packet_window_features: handles 1-packet, 2-packet, and multi-packet flows cleanly.
  2. Data-quality flags and NaN preservation (no silent zero fabrication).
  3. Window aggregation and representative window selection.
  4. enrich_behavior_from_packet_log: updates behavior DataFrame when packet log exists.
  5. parse_tshark_json: correctly parses raw packet layers into DataFrame.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from features.packet_window_features import (
    extract_packet_window_features,
    _compute_window,
)
from features.behavior_features import enrich_behavior_from_packet_log
from ingestion.log_parser import parse_tshark_json


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def single_packet_df():
    return pd.DataFrame([
        {
            "uid": "flow_1",
            "ts": 1700000000.0,
            "frame_len": 1200,
            "direction": "orig",
            "is_quic": True,
        }
    ])


@pytest.fixture
def two_packet_df():
    return pd.DataFrame([
        {"uid": "flow_2", "ts": 1700000000.0, "frame_len": 1200, "direction": "orig", "is_quic": True},
        {"uid": "flow_2", "ts": 1700000000.1, "frame_len": 1200, "direction": "resp", "is_quic": True},
    ])


@pytest.fixture
def multi_packet_df():
    return pd.DataFrame([
        {"uid": "flow_3", "ts": 1700000000.0, "frame_len": 1200, "direction": "orig", "is_quic": True},
        {"uid": "flow_3", "ts": 1700000000.05, "frame_len": 64, "direction": "resp", "is_quic": True},
        {"uid": "flow_3", "ts": 1700000000.15, "frame_len": 1200, "direction": "orig", "is_quic": True},
        {"uid": "flow_3", "ts": 1700000000.30, "frame_len": 500, "direction": "resp", "is_quic": True},
    ])


# ── Packet Window Feature Tests ───────────────────────────────────────────────

class TestPacketWindowFeatures:
    def test_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["uid", "ts", "frame_len", "direction", "is_quic"])
        res = extract_packet_window_features(empty_df)
        assert res.empty

    def test_missing_columns_raises(self):
        invalid_df = pd.DataFrame([{"uid": "f1", "ts": 1700000000.0}])
        with pytest.raises(ValueError, match="missing required columns"):
            extract_packet_window_features(invalid_df)

    def test_single_packet_flow(self, single_packet_df):
        res = extract_packet_window_features(single_packet_df)
        assert len(res) == 1
        assert "flow_1" in res.index
        row = res.loc["flow_1"]

        assert row["pw_pkt_count"] == 1
        assert row["pw_bytes_total"] == 1200
        assert row["pw_iat_computable"] is False or row["pw_iat_computable"] == 0
        assert row["pw_variability_computable"] is False or row["pw_variability_computable"] == 0
        assert np.isnan(row["pw_iat_mean_ms"])
        assert np.isnan(row["pw_pkt_size_std"])
        assert "pw_iat_mean_ms" in row["pw_missing_features"]

    def test_two_packet_flow(self, two_packet_df):
        res = extract_packet_window_features(two_packet_df)
        assert len(res) == 1
        row = res.loc["flow_2"]

        assert row["pw_pkt_count"] == 2
        assert row["pw_iat_computable"] is True or row["pw_iat_computable"] == 1
        assert row["pw_variability_computable"] is False or row["pw_variability_computable"] == 0
        assert pytest.approx(row["pw_iat_mean_ms"], rel=1e-3) == 100.0  # 0.1s -> 100ms
        assert np.isnan(row["pw_pkt_size_std"])  # Needs >= 3 packets for std

    def test_multi_packet_flow(self, multi_packet_df):
        res = extract_packet_window_features(multi_packet_df, window_seconds=5.0)
        assert len(res) == 1
        row = res.loc["flow_3"]

        assert row["pw_pkt_count"] == 4
        assert row["pw_iat_computable"] is True or row["pw_iat_computable"] == 1
        assert row["pw_variability_computable"] is True or row["pw_variability_computable"] == 1
        assert not np.isnan(row["pw_pkt_size_std"])
        assert not np.isnan(row["pw_pkt_size_cv"])
        assert row["pw_is_quic_confirmed"] is True or row["pw_is_quic_confirmed"] == 1
        assert pytest.approx(row["pw_inbound_pkt_ratio"]) == 0.5  # 2 resp out of 4 pkts

    def test_tumbling_window_multi_bucket(self):
        # Create packets across two 5-second windows
        df = pd.DataFrame([
            # Window 0: 0s to 4.9s
            {"uid": "flow_multi", "ts": 1700000000.0, "frame_len": 100, "direction": "orig", "is_quic": True},
            {"uid": "flow_multi", "ts": 1700000001.0, "frame_len": 100, "direction": "orig", "is_quic": True},
            {"uid": "flow_multi", "ts": 1700000002.0, "frame_len": 100, "direction": "orig", "is_quic": True},
            # Window 1: 5.0s+ (high variability)
            {"uid": "flow_multi", "ts": 1700000006.0, "frame_len": 50, "direction": "resp", "is_quic": True},
            {"uid": "flow_multi", "ts": 1700000007.0, "frame_len": 1500, "direction": "resp", "is_quic": True},
            {"uid": "flow_multi", "ts": 1700000008.0, "frame_len": 64, "direction": "orig", "is_quic": True},
        ])
        res = extract_packet_window_features(df, window_seconds=5.0)
        assert len(res) == 1
        # Should pick Window 1 because it has higher packet size cv
        row = res.loc["flow_multi"]
        assert row["pw_pkt_size_cv"] > 0.5


# ── Behavior Enrichment Tests ────────────────────────────────────────────────

class TestEnrichBehavior:
    def test_enrich_updates_behavior_stats(self):
        behavior_df = pd.DataFrame([
            {
                "iat_mean": 50.0,
                "iat_std": 25.0,
                "iat_skew": 0.0,
                "burstiness_index": 0.0,
                "idle_period_count": 0,
                "max_idle_gap_s": 0.0,
            }
        ], index=["flow_x"])

        packet_df = pd.DataFrame([
            {"uid": "flow_x", "ts": 100.0},
            {"uid": "flow_x", "ts": 100.2},
            {"uid": "flow_x", "ts": 100.5},
        ])

        enriched = enrich_behavior_from_packet_log(behavior_df, packet_df)
        assert pytest.approx(enriched.loc["flow_x", "iat_mean"], rel=1e-2) == 250.0  # (200 + 300) / 2 = 250ms
        assert enriched.loc["flow_x", "iat_std"] > 0

    def test_enrich_empty_packet_df_graceful(self):
        behavior_df = pd.DataFrame([{"iat_mean": 50.0}], index=["flow_y"])
        empty_packet = pd.DataFrame()
        enriched = enrich_behavior_from_packet_log(behavior_df, empty_packet)
        assert enriched.loc["flow_y", "iat_mean"] == 50.0


# ── Log Parser Tshark JSON Tests ─────────────────────────────────────────────

class TestParseTsharkJson:
    def test_parse_tshark_json(self):
        mock_tshark = [
            {
                "_source": {
                    "layers": {
                        "frame": {
                            "frame.time_epoch": "1700000000.123456",
                            "frame.len": "1250",
                        },
                        "ip": {
                            "ip.src": "192.168.1.10",
                            "ip.dst": "93.184.216.34",
                        },
                        "udp": {
                            "udp.srcport": "54321",
                            "udp.dstport": "443",
                        },
                        "quic": {
                            "quic.packet_number": "1",
                        },
                    }
                }
            }
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(mock_tshark, tf)
            temp_path = tf.name

        try:
            parsed = parse_tshark_json(temp_path)
            assert len(parsed) == 1
            assert parsed.iloc[0]["frame_len"] == 1250
            assert parsed.iloc[0]["src_ip"] == "192.168.1.10"
            assert parsed.iloc[0]["dst_port"] == 443
            assert parsed.iloc[0]["is_quic"] is True or parsed.iloc[0]["is_quic"] == 1
            assert len(parsed.iloc[0]["uid"]) > 0
        finally:
            Path(temp_path).unlink(missing_ok=True)
