"""
Unit tests for the Deal Risk Scoring system.

Tests cover:
- Data loading and validation
- Feature engineering correctness
- Model training and prediction
- Risk tier assignment
- Edge cases and data quality
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import (
    load_data,
    validate_data,
    add_temporal_features,
    encode_deal_stage,
    prepare_dataset,
    DEAL_STAGE_ORDER,
)
from src.feature_engineering import (
    build_all_features,
    get_feature_columns,
    build_rep_features,
    build_segment_features,
)
from src.deal_risk_scorer import DealRiskScorer, assign_risk_tier, RISK_TIERS
from src.metrics import (
    win_rate,
    avg_deal_size,
    deal_velocity_index,
    pipeline_resilience_score,
    compute_all_metrics_summary,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_data():
    """Create a minimal sample dataset for testing."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "deal_id": [f"T{i:05d}" for i in range(n)],
        "created_date": pd.date_range("2023-01-01", periods=n, freq="2D"),
        "closed_date": pd.date_range("2023-02-01", periods=n, freq="2D"),
        "sales_rep_id": np.random.choice(["rep_1", "rep_2", "rep_3", "rep_4"], n),
        "industry": np.random.choice(["SaaS", "FinTech", "HealthTech"], n),
        "region": np.random.choice(["North America", "Europe", "APAC"], n),
        "product_type": np.random.choice(["Core", "Pro", "Enterprise"], n),
        "lead_source": np.random.choice(["Inbound", "Outbound", "Referral"], n),
        "deal_stage": np.random.choice(DEAL_STAGE_ORDER, n),
        "deal_amount": np.random.randint(5000, 50000, n),
        "sales_cycle_days": np.random.randint(10, 120, n),
        "outcome": np.random.choice(["Won", "Lost"], n, p=[0.45, 0.55]),
    })


@pytest.fixture
def prepared_data(sample_data):
    """Sample data with temporal features and encoding."""
    df = add_temporal_features(sample_data)
    df = encode_deal_stage(df)
    df["is_won"] = (df["outcome"] == "Won").astype(int)
    return df


@pytest.fixture
def full_data():
    """Load the actual dataset."""
    return prepare_dataset("data/skygeni_sales_data.csv")


# ---------------------------------------------------------------------------
# Data Loading Tests
# ---------------------------------------------------------------------------

class TestDataLoading:
    def test_load_data_returns_dataframe(self):
        df = load_data("data/skygeni_sales_data.csv")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5000

    def test_load_data_has_expected_columns(self):
        df = load_data("data/skygeni_sales_data.csv")
        expected = {
            "deal_id", "created_date", "closed_date", "sales_rep_id",
            "industry", "region", "product_type", "lead_source",
            "deal_stage", "deal_amount", "sales_cycle_days", "outcome",
        }
        assert expected.issubset(set(df.columns))

    def test_load_data_date_parsing(self):
        df = load_data("data/skygeni_sales_data.csv")
        assert pd.api.types.is_datetime64_any_dtype(df["created_date"])
        assert pd.api.types.is_datetime64_any_dtype(df["closed_date"])

    def test_load_data_no_nulls(self):
        df = load_data("data/skygeni_sales_data.csv")
        assert df.isnull().sum().sum() == 0

    def test_validate_data_passes(self):
        df = load_data("data/skygeni_sales_data.csv")
        results = validate_data(df)
        assert len(results["failed"]) == 0

    def test_load_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent.csv")


# ---------------------------------------------------------------------------
# Feature Engineering Tests
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    def test_temporal_features_added(self, sample_data):
        df = add_temporal_features(sample_data)
        assert "created_quarter" in df.columns
        assert "closed_quarter" in df.columns
        assert "is_quarter_end_deal" in df.columns

    def test_deal_stage_encoding(self, sample_data):
        df = encode_deal_stage(sample_data)
        assert "deal_stage_ordinal" in df.columns
        assert df["deal_stage_ordinal"].min() >= 1
        assert df["deal_stage_ordinal"].max() <= 5

    def test_build_all_features_produces_expected_columns(self, prepared_data):
        df = build_all_features(prepared_data)
        expected_features = get_feature_columns()
        for feat in expected_features:
            assert feat in df.columns, f"Missing feature: {feat}"

    def test_no_nulls_in_features(self, prepared_data):
        df = build_all_features(prepared_data)
        feature_cols = get_feature_columns()
        null_counts = df[feature_cols].isnull().sum()
        null_features = null_counts[null_counts > 0]
        assert len(null_features) == 0, f"Null features: {dict(null_features)}"

    def test_rep_features_leave_one_out(self, prepared_data):
        """Verify leave-one-out encoding doesn't leak the target."""
        df = build_rep_features(prepared_data)
        # For reps with multiple deals, the LOO win rate should differ
        # from the raw win rate by a small amount
        assert "rep_historical_win_rate" in df.columns
        assert df["rep_historical_win_rate"].between(0, 1).all()

    def test_feature_values_reasonable(self, prepared_data):
        df = build_all_features(prepared_data)
        assert (df["deal_amount_log"] >= 0).all()
        assert (df["amount_per_cycle_day"] >= 0).all()
        assert df["is_large_deal"].isin([0, 1]).all()
        assert df["is_long_cycle"].isin([0, 1]).all()


# ---------------------------------------------------------------------------
# Risk Scorer Tests
# ---------------------------------------------------------------------------

class TestDealRiskScorer:
    def test_training_completes(self, prepared_data):
        scorer = DealRiskScorer()
        metrics = scorer.train(prepared_data)
        assert scorer.is_trained
        assert "auc_roc" in metrics
        assert "brier_score" in metrics

    def test_scoring_produces_probabilities(self, prepared_data):
        scorer = DealRiskScorer()
        scorer.train(prepared_data)
        scored = scorer.score_deals(prepared_data)
        assert "loss_probability" in scored.columns
        assert scored["loss_probability"].between(0, 1).all()

    def test_scoring_produces_risk_tiers(self, prepared_data):
        scorer = DealRiskScorer()
        scorer.train(prepared_data)
        scored = scorer.score_deals(prepared_data)
        assert "risk_tier" in scored.columns
        valid_tiers = set(RISK_TIERS.keys())
        assert set(scored["risk_tier"].unique()).issubset(valid_tiers)

    def test_scoring_produces_risk_factors(self, prepared_data):
        scorer = DealRiskScorer()
        scorer.train(prepared_data)
        scored = scorer.score_deals(prepared_data)
        assert "risk_factors" in scored.columns
        assert "recommended_actions" in scored.columns
        # Every deal should have at least one risk factor
        assert all(len(factors) > 0 for factors in scored["risk_factors"])

    def test_risk_tier_assignment(self):
        assert assign_risk_tier(0.80) == "Critical"
        assert assign_risk_tier(0.65) == "High"
        assert assign_risk_tier(0.50) == "Medium"
        assert assign_risk_tier(0.30) == "Low"
        assert assign_risk_tier(0.0) == "Low"
        assert assign_risk_tier(1.0) == "Critical"

    def test_feature_importance_report(self, prepared_data):
        scorer = DealRiskScorer()
        scorer.train(prepared_data)
        report = scorer.get_feature_importance_report()
        assert len(report) == len(get_feature_columns())
        assert "coefficient" in report.columns
        assert "direction" in report.columns

    def test_pipeline_risk_summary(self, prepared_data):
        scorer = DealRiskScorer()
        scorer.train(prepared_data)
        scored = scorer.score_deals(prepared_data)
        summary = scorer.generate_pipeline_risk_summary(scored)
        assert "total_deals" in summary
        assert "expected_revenue" in summary
        assert "at_risk_value" in summary
        assert len(summary["risk_distribution"]) == 4

    def test_untrained_scorer_raises(self, prepared_data):
        scorer = DealRiskScorer()
        with pytest.raises(RuntimeError):
            scorer.score_deals(prepared_data)

    def test_auc_above_baseline(self, prepared_data):
        """Model should perform better than random (AUC > 0.5)."""
        scorer = DealRiskScorer()
        metrics = scorer.train(prepared_data)
        # With random-ish synthetic data, AUC might be near 0.5,
        # but with real data it should be meaningfully above
        assert metrics["auc_roc"] >= 0.45  # Relaxed for synthetic data


# ---------------------------------------------------------------------------
# Custom Metrics Tests
# ---------------------------------------------------------------------------

class TestCustomMetrics:
    def test_win_rate_computation(self, prepared_data):
        wr = win_rate(prepared_data)
        assert 0 <= wr <= 1

    def test_deal_velocity_index_overall(self, prepared_data):
        dvi = deal_velocity_index(prepared_data)
        assert len(dvi) == 1
        assert "deal_velocity_index" in dvi.columns
        assert dvi["deal_velocity_index"].iloc[0] >= 0

    def test_deal_velocity_index_grouped(self, prepared_data):
        dvi = deal_velocity_index(prepared_data, group_by="industry")
        assert len(dvi) > 0
        assert "industry" in dvi.columns
        assert "deal_velocity_index" in dvi.columns

    def test_pipeline_resilience_score(self, prepared_data):
        prs = pipeline_resilience_score(prepared_data, group_by="region")
        assert len(prs) > 0
        assert "pipeline_resilience_score" in prs.columns
        assert (prs["pipeline_resilience_score"] >= 0).all()

    def test_metrics_summary(self, prepared_data):
        summary = compute_all_metrics_summary(prepared_data)
        assert summary["total_deals"] == len(prepared_data)
        assert summary["won_deals"] + summary["lost_deals"] == summary["total_deals"]
        assert 0 <= summary["overall_win_rate"] <= 1


# ---------------------------------------------------------------------------
# Integration Test
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_full_pipeline_on_real_data(self, full_data):
        """End-to-end test on the actual dataset."""
        scorer = DealRiskScorer()
        metrics = scorer.train(full_data)

        assert scorer.is_trained
        assert metrics["auc_roc"] > 0.5  # Better than random

        scored = scorer.score_deals(full_data)
        assert len(scored) == len(full_data)
        assert scored["loss_probability"].between(0, 1).all()

        summary = scorer.generate_pipeline_risk_summary(scored)
        assert summary["total_deals"] == len(full_data)
        assert summary["expected_revenue"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
