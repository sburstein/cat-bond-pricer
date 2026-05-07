"""Tests for catbond.calculator (fair value spread calculator)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from catbond.calculator import fair_value_spread, spread_sensitivity
from catbond.models import CatBond, FairValueResult, Peril, TriggerType
from catbond.regression import run_regression


@pytest.fixture
def synthetic_df():
    """Synthetic dataset with known coefficients for deterministic testing."""
    np.random.seed(42)
    n = 50
    el = np.random.uniform(0.005, 0.08, n)
    peak = np.random.binomial(1, 0.4, n)
    diversifier = np.random.binomial(1, 0.3, n)
    post_ian = np.random.binomial(1, 0.5, n)

    # multiple = 2.0 + 0.005*EL_bps + 0.3*peak - 0.2*diversifier + 0.5*post_ian + noise
    multiple = (
        2.0
        + 0.005 * (el * 10_000)
        + 0.3 * peak
        - 0.2 * diversifier
        + 0.5 * post_ian
        + np.random.normal(0, 0.2, n)
    )

    return pd.DataFrame(
        {
            "expected_loss": el,
            "multiple": multiple,
            "peak_peril": peak.astype(bool),
            "peril_diversifier": diversifier.astype(bool),
            "post_ian": post_ian.astype(bool),
        }
    )


@pytest.fixture
def fitted_model(synthetic_df):
    """Fit regression on synthetic data."""
    return run_regression(synthetic_df)


@pytest.fixture
def sample_bond():
    """A typical US Hurricane cat bond for pricing."""
    return CatBond(
        deal_name="Test Pricing Bond",
        issuer="Test Re Ltd.",
        sponsor="Test Insurance Co.",
        peril=Peril.US_HURRICANE,
        territory="US",
        trigger_type=TriggerType.INDEMNITY,
        attachment_prob=0.03,
        exhaustion_prob=0.01,
        expected_loss=0.02,
        coupon_spread=0,  # placeholder, we're calculating it
        multiple=0,  # placeholder
        issue_date=date(2024, 6, 1),
        maturity=date(2027, 6, 1),
        size_millions=200.0,
    )


class TestFairValueSpread:
    def test_returns_fair_value_result(self, sample_bond, fitted_model):
        result = fair_value_spread(sample_bond, fitted_model)
        assert isinstance(result, FairValueResult)

    def test_predicted_spread_positive(self, sample_bond, fitted_model):
        result = fair_value_spread(sample_bond, fitted_model)
        assert result.predicted_spread > 0

    def test_predicted_multiple_positive(self, sample_bond, fitted_model):
        result = fair_value_spread(sample_bond, fitted_model)
        assert result.predicted_multiple > 0

    def test_ci_bounds_bracket_prediction(self, sample_bond, fitted_model):
        result = fair_value_spread(sample_bond, fitted_model)
        assert result.ci_lower < result.predicted_spread
        assert result.ci_upper > result.predicted_spread

    def test_higher_el_higher_spread(self, fitted_model):
        """Bonds with higher expected loss should have higher predicted spreads."""
        low_el = CatBond(
            deal_name="Low EL Bond",
            issuer="Test", sponsor="Test",
            peril=Peril.US_HURRICANE, territory="US",
            trigger_type=TriggerType.INDEMNITY,
            attachment_prob=0.015, exhaustion_prob=0.005,
            expected_loss=0.01, coupon_spread=0, multiple=0,
            issue_date=date(2024, 6, 1), maturity=date(2027, 6, 1),
            size_millions=100,
        )
        high_el = CatBond(
            deal_name="High EL Bond",
            issuer="Test", sponsor="Test",
            peril=Peril.US_HURRICANE, territory="US",
            trigger_type=TriggerType.INDEMNITY,
            attachment_prob=0.09, exhaustion_prob=0.03,
            expected_loss=0.06, coupon_spread=0, multiple=0,
            issue_date=date(2024, 6, 1), maturity=date(2027, 6, 1),
            size_millions=100,
        )
        result_low = fair_value_spread(low_el, fitted_model)
        result_high = fair_value_spread(high_el, fitted_model)
        assert result_high.predicted_spread > result_low.predicted_spread

    def test_post_ian_premium(self, fitted_model):
        """Post-Ian bonds should have higher predicted multiples (all else equal)."""
        pre_ian = CatBond(
            deal_name="Pre Ian Bond",
            issuer="Test", sponsor="Test",
            peril=Peril.EUROPE_WINDSTORM, territory="EU",
            trigger_type=TriggerType.INDUSTRY_LOSS,
            attachment_prob=0.03, exhaustion_prob=0.01,
            expected_loss=0.02, coupon_spread=0, multiple=0,
            issue_date=date(2021, 6, 1), maturity=date(2024, 6, 1),
            size_millions=100,
        )
        post_ian = CatBond(
            deal_name="Post Ian Bond",
            issuer="Test", sponsor="Test",
            peril=Peril.EUROPE_WINDSTORM, territory="EU",
            trigger_type=TriggerType.INDUSTRY_LOSS,
            attachment_prob=0.03, exhaustion_prob=0.01,
            expected_loss=0.02, coupon_spread=0, multiple=0,
            issue_date=date(2024, 6, 1), maturity=date(2027, 6, 1),
            size_millions=100,
        )
        result_pre = fair_value_spread(pre_ian, fitted_model)
        result_post = fair_value_spread(post_ian, fitted_model)
        assert result_post.predicted_multiple > result_pre.predicted_multiple

    def test_inputs_summary_populated(self, sample_bond, fitted_model):
        result = fair_value_spread(sample_bond, fitted_model)
        assert "deal_name" in result.inputs_summary
        assert "expected_loss_bps" in result.inputs_summary
        assert result.inputs_summary["deal_name"] == "Test Pricing Bond"


class TestSpreadSensitivity:
    def test_returns_dataframe(self, sample_bond, fitted_model):
        df = spread_sensitivity(sample_bond, fitted_model)
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self, sample_bond, fitted_model):
        df = spread_sensitivity(sample_bond, fitted_model)
        expected_cols = {
            "expected_loss", "el_bps", "predicted_multiple",
            "predicted_spread", "ci_lower", "ci_upper",
        }
        assert expected_cols.issubset(set(df.columns))

    def test_default_50_points(self, sample_bond, fitted_model):
        df = spread_sensitivity(sample_bond, fitted_model)
        assert len(df) == 50

    def test_custom_n_points(self, sample_bond, fitted_model):
        df = spread_sensitivity(sample_bond, fitted_model, n_points=20)
        assert len(df) == 20

    def test_spreads_increase_with_el(self, sample_bond, fitted_model):
        """Predicted spreads should generally increase with expected loss."""
        df = spread_sensitivity(sample_bond, fitted_model)
        # Check that the spread at the highest EL > spread at lowest EL
        assert df.iloc[-1]["predicted_spread"] > df.iloc[0]["predicted_spread"]
