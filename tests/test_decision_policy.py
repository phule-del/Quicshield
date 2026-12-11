"""
Tests for decision policy — tests/test_decision_policy.py

Tests that:
  1. Thresholds split decisions monotonically
  2. Invalid thresholds raise ValueError
  3. Threshold evaluation table is well-formed
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.decision_policy import (
    DecisionPolicy,
    DECISION_BENIGN,
    DECISION_SUSPICIOUS,
    DECISION_MALICIOUS,
)


@pytest.fixture
def default_config():
    return {"decision": {"suspicious_threshold": 0.30, "malicious_threshold": 0.70}}


class TestDecisionPolicy:
    def test_benign_below_suspicious_threshold(self, default_config):
        policy = DecisionPolicy(default_config)
        assert policy.decide(0.0) == DECISION_BENIGN
        assert policy.decide(0.15) == DECISION_BENIGN
        assert policy.decide(0.299) == DECISION_BENIGN

    def test_suspicious_in_middle_band(self, default_config):
        policy = DecisionPolicy(default_config)
        assert policy.decide(0.30) == DECISION_SUSPICIOUS
        assert policy.decide(0.50) == DECISION_SUSPICIOUS
        assert policy.decide(0.699) == DECISION_SUSPICIOUS

    def test_malicious_above_threshold(self, default_config):
        policy = DecisionPolicy(default_config)
        assert policy.decide(0.70) == DECISION_MALICIOUS
        assert policy.decide(0.85) == DECISION_MALICIOUS
        assert policy.decide(1.0) == DECISION_MALICIOUS

    def test_monotonic_boundary_benign_to_suspicious(self, default_config):
        """Decisions must be monotonically non-decreasing in severity."""
        policy = DecisionPolicy(default_config)
        scores = np.linspace(0.0, 1.0, 1000)
        decisions = policy.decide_batch(scores)
        # Once we leave Benign, we should not return to Benign
        seen_suspicious = False
        seen_malicious = False
        for d in decisions:
            if d == DECISION_SUSPICIOUS:
                seen_suspicious = True
            if d == DECISION_MALICIOUS:
                seen_malicious = True
            if seen_suspicious and d == DECISION_BENIGN:
                pytest.fail("Non-monotonic: Suspicious → Benign")
            if seen_malicious and d != DECISION_MALICIOUS:
                pytest.fail("Non-monotonic: Malicious → lower severity")

    def test_batch_matches_individual(self, default_config):
        policy = DecisionPolicy(default_config)
        scores = np.array([0.1, 0.35, 0.75, 0.0, 1.0, 0.5, 0.29, 0.70])
        batch = policy.decide_batch(scores)
        individual = [policy.decide(float(s)) for s in scores]
        assert batch == individual

    def test_invalid_threshold_order_raises(self):
        cfg = {"decision": {"suspicious_threshold": 0.80, "malicious_threshold": 0.30}}
        with pytest.raises(ValueError, match="Must satisfy"):
            DecisionPolicy(cfg)

    def test_equal_thresholds_raises(self):
        cfg = {"decision": {"suspicious_threshold": 0.50, "malicious_threshold": 0.50}}
        with pytest.raises(ValueError):
            DecisionPolicy(cfg)

    def test_negative_threshold_raises(self):
        cfg = {"decision": {"suspicious_threshold": -0.10, "malicious_threshold": 0.70}}
        with pytest.raises(ValueError):
            DecisionPolicy(cfg)

    def test_severity_codes(self, default_config):
        policy = DecisionPolicy(default_config)
        assert policy.severity_code(DECISION_BENIGN) == 1
        assert policy.severity_code(DECISION_SUSPICIOUS) == 5
        assert policy.severity_code(DECISION_MALICIOUS) == 10

    def test_evaluate_thresholds_returns_dataframe(self, default_config):
        policy = DecisionPolicy(default_config)
        scores = np.random.default_rng(42).uniform(0, 1, 100)
        y_true = (scores > 0.5).astype(int)
        df = policy.evaluate_thresholds(scores, y_true)
        assert "precision" in df.columns
        assert "recall" in df.columns
        assert "f1" in df.columns
        assert len(df) == 5  # default 5 threshold pairs
        assert (df["precision"] >= 0.0).all()
        assert (df["precision"] <= 1.0).all()

    def test_custom_threshold_pairs(self, default_config):
        policy = DecisionPolicy(default_config)
        scores = np.array([0.1, 0.6, 0.9])
        y_true = np.array([0, 1, 1])
        pairs = [(0.3, 0.7), (0.5, 0.8)]
        df = policy.evaluate_thresholds(scores, y_true, threshold_pairs=pairs)
        assert len(df) == 2

    def test_repr_includes_thresholds(self, default_config):
        policy = DecisionPolicy(default_config)
        rep = repr(policy)
        assert "0.3" in rep or "0.30" in rep
        assert "0.7" in rep or "0.70" in rep
