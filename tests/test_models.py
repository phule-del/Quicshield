"""
Tests for model modules — tests/test_models.py

Tests:
  - Beta-Binomial fusion math
  - BGMM fits and scores without error on synthetic data
  - Tier-1 XGBoost trains (minimal, fast) on tiny synthetic dataset
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.beta_binomial_fusion import BetaBinomialFusion
from models.tier2_bgmm import Tier2BGMM, _impute_with_median
from models.decision_policy import DecisionPolicy


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_state_path(tmp_path):
    return str(tmp_path / "beta_state.json")


@pytest.fixture
def fusion_config(tmp_state_path):
    return {
        "fusion": {"alpha_init": 1.0, "beta_init": 1.0},
        "paths": {"beta_binomial_state": tmp_state_path},
    }


@pytest.fixture
def bgmm_config():
    return {
        "tier2": {
            "n_components": 3,
            "weight_concentration_prior_type": "dirichlet_process",
            "weight_concentration_prior": 0.01,
            "max_iter": 50,
            "min_org_samples": 5,
        },
        "random_seed": 42,
    }


@pytest.fixture
def synthetic_bgmm_data():
    """Small 2D Gaussian mixture for BGMM testing."""
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal([0, 0], 0.5, (30, 2)),
        rng.normal([5, 5], 0.5, (30, 2)),
    ])
    return pd.DataFrame(X, columns=["feat_a", "feat_b"])


# ── Beta-Binomial Fusion Tests ────────────────────────────────────────────────

class TestBetaBinomialFusion:
    def test_fuse_returns_float_in_unit_interval(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        tier1_proba = np.array([0.2, 0.3, 0.5])  # P(benign), P(susp), P(mal)
        score = fusion.fuse(tier1_proba, tier2_score=0.6)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_high_malicious_proba_gives_high_score(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        high_mal = np.array([0.05, 0.05, 0.90])
        low_mal = np.array([0.90, 0.05, 0.05])
        score_high = fusion.fuse(high_mal, tier2_score=0.8)
        score_low = fusion.fuse(low_mal, tier2_score=0.1)
        assert score_high > score_low

    def test_quic_flags_increase_score(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        proba = np.array([0.3, 0.3, 0.4])
        score_no_flags = fusion.fuse(proba, tier2_score=0.4, quic_migration_flag=0, quic_zero_rtt_flag=0)
        score_with_flags = fusion.fuse(proba, tier2_score=0.4, quic_migration_flag=1, quic_zero_rtt_flag=1)
        assert score_with_flags >= score_no_flags

    def test_batch_fuse_matches_individual(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        probas = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0.4, 0.3, 0.3]])
        t2 = np.array([0.2, 0.8, 0.5])
        batch = fusion.fuse_batch(probas, t2)
        for i in range(len(probas)):
            ind = fusion.fuse(probas[i], float(t2[i]))
            assert abs(batch[i] - ind) < 1e-10

    def test_tp_feedback_increases_alpha(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        before = fusion.get_bucket_posterior("test")["alpha"]
        fusion.record_true_positive("test")
        after = fusion.get_bucket_posterior("test")["alpha"]
        assert after == before + 1.0

    def test_fp_feedback_increases_beta(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        before = fusion.get_bucket_posterior("test")["beta"]
        fusion.record_false_positive("test")
        after = fusion.get_bucket_posterior("test")["beta"]
        assert after == before + 1.0

    def test_posterior_mean_between_0_and_1(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        posterior = fusion.get_bucket_posterior("any_bucket")
        assert 0.0 < posterior["posterior_mean"] < 1.0

    def test_state_persists_to_json(self, fusion_config):
        fusion = BetaBinomialFusion(fusion_config)
        fusion.record_true_positive("bucket_x")
        fusion.save()

        # Load in a fresh instance
        fusion2 = BetaBinomialFusion(fusion_config)
        p = fusion2.get_bucket_posterior("bucket_x")
        assert p["alpha"] == pytest.approx(2.0)  # init 1.0 + 1 TP

    def test_uninformative_prior_posterior_mean(self, fusion_config):
        """Beta(1,1) posterior mean = 0.5."""
        fusion = BetaBinomialFusion(fusion_config)
        p = fusion.get_bucket_posterior("fresh_bucket")
        assert p["posterior_mean"] == pytest.approx(0.5)


# ── BGMM Tests ────────────────────────────────────────────────────────────────

class TestTier2BGMM:
    def test_fit_and_score_shape(self, bgmm_config, synthetic_bgmm_data):
        bgmm = Tier2BGMM(bgmm_config, org_id="test_org")
        bgmm.fit(synthetic_bgmm_data)
        scores = bgmm.score_anomaly(synthetic_bgmm_data)
        assert scores.shape == (len(synthetic_bgmm_data),)

    def test_scores_in_unit_interval(self, bgmm_config, synthetic_bgmm_data):
        bgmm = Tier2BGMM(bgmm_config)
        bgmm.fit(synthetic_bgmm_data)
        scores = bgmm.score_anomaly(synthetic_bgmm_data)
        assert (scores >= 0.0).all()
        assert (scores <= 1.0).all()

    def test_outliers_score_higher(self, bgmm_config, synthetic_bgmm_data):
        bgmm = Tier2BGMM(bgmm_config)
        bgmm.fit(synthetic_bgmm_data)
        # Inlier (cluster center)
        inlier = pd.DataFrame([[0.0, 0.0]], columns=["feat_a", "feat_b"])
        # Outlier (far from both clusters)
        outlier = pd.DataFrame([[100.0, 100.0]], columns=["feat_a", "feat_b"])
        s_in = bgmm.score_anomaly(inlier)[0]
        s_out = bgmm.score_anomaly(outlier)[0]
        assert s_out > s_in

    def test_component_assignments_shape(self, bgmm_config, synthetic_bgmm_data):
        bgmm = Tier2BGMM(bgmm_config)
        bgmm.fit(synthetic_bgmm_data)
        assignments = bgmm.get_component_assignments(synthetic_bgmm_data)
        assert assignments.shape == (len(synthetic_bgmm_data),)

    def test_save_and_load(self, bgmm_config, synthetic_bgmm_data, tmp_path):
        bgmm = Tier2BGMM(bgmm_config, org_id="org1")
        bgmm.fit(synthetic_bgmm_data)
        original_scores = bgmm.score_anomaly(synthetic_bgmm_data)

        bgmm.save(str(tmp_path))
        bgmm2 = Tier2BGMM.load(bgmm_config, str(tmp_path), org_id="org1")
        loaded_scores = bgmm2.score_anomaly(synthetic_bgmm_data)

        np.testing.assert_allclose(original_scores, loaded_scores, rtol=1e-5)

    def test_impute_with_median(self):
        X = np.array([[1.0, np.nan], [np.nan, 3.0], [2.0, 4.0]])
        X_imp = _impute_with_median(X)
        assert not np.isnan(X_imp).any()
        assert X_imp[0, 1] == pytest.approx(3.5)  # median of [3.0, 4.0]
        assert X_imp[1, 0] == pytest.approx(1.5)  # median of [1.0, 2.0]

    def test_fit_not_in_place(self, bgmm_config, synthetic_bgmm_data):
        """fit() should return self for chaining."""
        bgmm = Tier2BGMM(bgmm_config)
        result = bgmm.fit(synthetic_bgmm_data)
        assert result is bgmm
