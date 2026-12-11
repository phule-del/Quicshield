"""
Regression tests for Beta-Binomial Bayesian fusion.
tests/test_fusion.py

Covers the root-cause scenario and guard conditions added in the
ZeroDivisionError bugfix:

  1. Default uninformative priors produce confidence in (0,1).
  2. Non-finite QUIC flags (NaN -> INT64_MIN on Windows) do NOT crash.
  3. Corrupted state file values are skipped, falling back to defaults.
  4. Evidence is always clamped to [0, 1] regardless of input.
  5. Denominator guard: invalid state returns 1/3 not crash.
  6. fuse_batch with all-NaN flag arrays completes without exception.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.beta_binomial_fusion import BetaBinomialFusion


def _cfg(state_path: str = "nonexistent_state.json") -> dict:
    return {
        "fusion": {"alpha_init": 1.0, "beta_init": 1.0},
        "paths":  {"beta_binomial_state": state_path},
    }


BENIGN_PROBA = np.array([1.0, 0.0, 0.0])
MAL_PROBA    = np.array([0.0, 1.0, 0.0])
SUS_PROBA    = np.array([0.0, 0.0, 1.0])


class TestDefaultPriors:
    def setup_method(self):
        self.fusion = BetaBinomialFusion(_cfg())

    def test_benign_confidence_floor(self):
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, 0, 0)
        assert abs(conf - 1 / 3) < 1e-9

    def test_malicious_confidence(self):
        conf = self.fusion.fuse(MAL_PROBA, 0.0, 0, 0)
        assert abs(conf - 0.5) < 1e-9

    def test_suspicious_confidence(self):
        conf = self.fusion.fuse(SUS_PROBA, 0.0, 0, 0)
        assert abs(conf - 0.4) < 1e-9

    def test_confidence_in_unit_interval(self):
        for proba in [BENIGN_PROBA, SUS_PROBA, MAL_PROBA]:
            conf = self.fusion.fuse(proba, 0.0, 0, 0)
            assert 0.0 < conf < 1.0

    def test_ordering(self):
        c_b = self.fusion.fuse(BENIGN_PROBA, 0.0, 0, 0)
        c_s = self.fusion.fuse(SUS_PROBA,    0.0, 0, 0)
        c_m = self.fusion.fuse(MAL_PROBA,    0.0, 0, 0)
        assert c_b < c_s < c_m


class TestNonFiniteFlags:
    """Regression: ZeroDivisionError from np.nan.astype(int) -> INT64_MIN."""

    def setup_method(self):
        self.fusion = BetaBinomialFusion(_cfg())

    def test_int64_min_migration_flag(self):
        INT64_MIN = np.iinfo(np.int64).min
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, int(INT64_MIN), 0)
        assert np.isfinite(conf) and 0.0 < conf <= 1.0

    def test_int64_min_zerortt_flag(self):
        INT64_MIN = np.iinfo(np.int64).min
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, 0, int(INT64_MIN))
        assert np.isfinite(conf)

    def test_both_flags_int64_min(self):
        """The exact crash scenario: both flags INT64_MIN."""
        INT64_MIN = np.iinfo(np.int64).min
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, int(INT64_MIN), int(INT64_MIN))
        assert np.isfinite(conf) and 0.0 < conf <= 1.0

    def test_fuse_batch_all_nan_flags(self):
        """Pipeline scenario: flag arrays derived from NaN columns."""
        nan_arr = np.array([np.nan, np.nan, np.nan])
        probas  = np.vstack([BENIGN_PROBA, SUS_PROBA, MAL_PROBA])
        bad_flags = nan_arr.astype(int)   # INT64_MIN on Windows
        scores = self.fusion.fuse_batch(probas, np.zeros(3), bad_flags, bad_flags)
        assert np.all(np.isfinite(scores)), f"Non-finite: {scores}"
        assert np.all(scores > 0.0) and np.all(scores <= 1.0)

    def test_nan_tier2_score(self):
        conf = self.fusion.fuse(BENIGN_PROBA, float("nan"), 0, 0)
        assert np.isfinite(conf)

    def test_inf_tier2_score(self):
        conf = self.fusion.fuse(BENIGN_PROBA, float("inf"), 0, 0)
        assert np.isfinite(conf)


class TestCorruptedStateFile:
    def test_negative_alpha_skipped(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
            json.dump({"global": [-1.0, 1.0]}, fh)
            path = fh.name
        fusion = BetaBinomialFusion(_cfg(path))
        state = fusion._state["global"]
        assert state[0] > 0 and state[1] > 0

    def test_nan_state_skipped(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
            json.dump({"global": [None, 1.0]}, fh)
            path = fh.name
        fusion = BetaBinomialFusion(_cfg(path))
        assert fusion._state["global"][0] > 0

    def test_wrong_length_state_skipped(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
            json.dump({"global": [1.0, 1.0, 1.0]}, fh)
            path = fh.name
        fusion = BetaBinomialFusion(_cfg(path))
        assert len(fusion._state["global"]) == 2

    def test_valid_state_loaded(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
            json.dump({"global": [5.0, 2.0]}, fh)
            path = fh.name
        fusion = BetaBinomialFusion(_cfg(path))
        assert fusion._state["global"] == [5.0, 2.0]

    def test_loaded_state_shifts_confidence(self):
        """Higher alpha (more malicious history) raises confidence."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
            json.dump({"global": [5.0, 2.0]}, fh)
            path = fh.name
        conf_default = BetaBinomialFusion(_cfg()).fuse(BENIGN_PROBA, 0.0, 0, 0)
        conf_loaded  = BetaBinomialFusion(_cfg(path)).fuse(BENIGN_PROBA, 0.0, 0, 0)
        assert conf_loaded > conf_default


class TestEvidenceClamping:
    def setup_method(self):
        self.fusion = BetaBinomialFusion(_cfg())

    def test_max_signals_in_unit_interval(self):
        conf = self.fusion.fuse(MAL_PROBA, 1.0, 1, 1)
        assert 0.0 < conf <= 1.0

    def test_benign_floor_is_one_third(self):
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, 0, 0)
        assert conf >= 1 / 3 - 1e-9

    def test_returns_python_float(self):
        conf = self.fusion.fuse(BENIGN_PROBA, 0.0, 0, 0)
        assert isinstance(conf, float)
