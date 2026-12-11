"""
Tests for alerting modules — tests/test_alerting.py

Tests that:
  1. Alert schema round-trips JSON correctly
  2. CEF formatter produces valid CEF strings
  3. Dry-run Splunk client writes JSONL
  4. make_alert factory produces correct types
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from alerting.alert_schema import (
    QUICShieldAlert,
    alert_to_json,
    alert_to_cef,
    alert_from_dict,
    make_alert,
)
from alerting.splunk_hec_client import SplunkHECClient


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_alert():
    return make_alert(
        conn_id="CTest001",
        src_ip="10.0.0.1",
        dst_ip="1.2.3.4",
        src_port=54321,
        dst_port=443,
        sni="example.com",
        decision="Malicious",
        confidence=0.85,
        tier1_score=0.80,
        tier2_score=0.75,
        quic_migration_flag=1,
        quic_zero_rtt_flag=0,
        top_shap_features=[
            {"feature": "migration_count", "shap_value": 0.45, "direction": "+"},
            {"feature": "sni_entropy", "shap_value": 0.30, "direction": "+"},
        ],
        model_version="1.0.0",
    )


@pytest.fixture
def minimal_config():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield {
            "alerting": {
                "splunk_hec_url": "http://localhost:8088/services/collector/event",
                "splunk_hec_token": "test-token",
                "splunk_index": "quicshield",
                "splunk_sourcetype": "quicshield:alert",
                "hec_timeout_s": 5,
                "model_version": "1.0.0",
            },
            "paths": {
                "alerts_sample": str(Path(tmpdir) / "alerts_sample.jsonl"),
            },
        }


# ── Alert Schema Tests ────────────────────────────────────────────────────────

class TestAlertSchema:
    def test_make_alert_returns_correct_type(self, sample_alert):
        assert isinstance(sample_alert, QUICShieldAlert)

    def test_make_alert_fields(self, sample_alert):
        assert sample_alert.conn_id == "CTest001"
        assert sample_alert.src_ip == "10.0.0.1"
        assert sample_alert.dst_ip == "1.2.3.4"
        assert sample_alert.decision == "Malicious"
        assert sample_alert.confidence == pytest.approx(0.85)
        assert sample_alert.quic_flags["migration_abuse"] == 1
        assert sample_alert.quic_flags["zero_rtt_abuse"] == 0

    def test_json_round_trip(self, sample_alert):
        json_str = alert_to_json(sample_alert)
        parsed = json.loads(json_str)
        reconstructed = alert_from_dict(parsed)

        assert reconstructed.conn_id == sample_alert.conn_id
        assert reconstructed.decision == sample_alert.decision
        assert reconstructed.confidence == pytest.approx(sample_alert.confidence)
        assert reconstructed.quic_flags == sample_alert.quic_flags
        assert len(reconstructed.top_shap_features) == len(sample_alert.top_shap_features)

    def test_json_is_valid_json(self, sample_alert):
        json_str = alert_to_json(sample_alert)
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_json_contains_required_keys(self, sample_alert):
        json_str = alert_to_json(sample_alert)
        d = json.loads(json_str)
        required_keys = [
            "timestamp", "conn_id", "src_ip", "dst_ip", "sni",
            "decision", "confidence", "tier1_score", "tier2_score",
            "quic_flags", "top_shap_features", "model_version",
        ]
        for k in required_keys:
            assert k in d, f"Missing key '{k}' in alert JSON"

    def test_cef_format_starts_with_cef0(self, sample_alert):
        cef = alert_to_cef(sample_alert)
        assert cef.startswith("CEF:0|")

    def test_cef_contains_7_pipe_sections(self, sample_alert):
        cef = alert_to_cef(sample_alert)
        # CEF header has 7 pipe-separated fields before the extension
        header_and_ext = cef.split("|")
        assert len(header_and_ext) >= 7

    def test_cef_contains_vendor(self, sample_alert):
        cef = alert_to_cef(sample_alert)
        assert "QUICShieldAI" in cef

    def test_cef_contains_severity(self, sample_alert):
        cef = alert_to_cef(sample_alert)
        # Malicious → severity 10
        assert "|10|" in cef

    def test_cef_contains_src_ip(self, sample_alert):
        cef = alert_to_cef(sample_alert)
        assert "src=10.0.0.1" in cef

    def test_benign_alert_cef_severity(self):
        alert = make_alert(
            conn_id="C000", src_ip="1.1.1.1", dst_ip="2.2.2.2",
            src_port=100, dst_port=443, sni="safe.com",
            decision="Benign", confidence=0.1, tier1_score=0.05, tier2_score=0.02,
        )
        cef = alert_to_cef(alert)
        assert "|1|" in cef

    def test_alert_timestamp_is_iso_format(self, sample_alert):
        # Should not raise
        ts = datetime.fromisoformat(sample_alert.timestamp)
        assert ts.tzinfo is not None

    def test_to_dict_is_serializable(self, sample_alert):
        d = sample_alert.to_dict()
        # Verify the dict can be JSON-serialized without error
        json_str = json.dumps(d)
        assert len(json_str) > 0


# ── Splunk HEC Client Tests ────────────────────────────────────────────────────

class TestSplunkHECClient:
    def test_dry_run_writes_jsonl(self, sample_alert, minimal_config):
        out_path = minimal_config["paths"]["alerts_sample"]
        client = SplunkHECClient.from_config(minimal_config, dry_run=True)
        success = client.send_alert(sample_alert.to_dict())
        assert success is True
        assert Path(out_path).exists()
        # Verify JSONL format
        with open(out_path) as fh:
            lines = fh.readlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["conn_id"] == "CTest001"

    def test_dry_run_batch(self, sample_alert, minimal_config):
        out_path = minimal_config["paths"]["alerts_sample"]
        client = SplunkHECClient.from_config(minimal_config, dry_run=True)
        alerts = [sample_alert.to_dict()] * 5
        result = client.send_alerts_batch(alerts)
        assert result["sent"] == 5
        assert result["failed"] == 0
        with open(out_path) as fh:
            lines = [l for l in fh.readlines() if l.strip()]
        assert len(lines) == 5

    def test_from_config_factory(self, minimal_config):
        client = SplunkHECClient.from_config(minimal_config, dry_run=True)
        assert client.hec_token == "test-token"
        assert client.index == "quicshield"
        assert client.dry_run is True

    def test_connectivity_dry_run_always_returns_true(self, minimal_config):
        client = SplunkHECClient.from_config(minimal_config, dry_run=True)
        assert client.test_connectivity() is True
