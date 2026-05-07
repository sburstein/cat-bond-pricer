"""Tests for catbond.regression."""

import numpy as np
import pandas as pd
import pytest

from catbond.regression import prepare_regression_data, run_regression


@pytest.fixture
def sample_df():
    """Synthetic cat bond dataset for regression testing."""
    np.random.seed(42)
    n = 30
    el = np.random.uniform(0.005, 0.08, n)
    peak = np.random.binomial(1, 0.4, n)
    diversifier = np.random.binomial(1, 0.3, n)
    post_ian = np.random.binomial(1, 0.5, n)

    # Generate multiples with known relationship + noise
    multiple = 2.0 + 0.005 * (el * 10000) + 0.3 * peak - 0.2 * diversifier + 0.5 * post_ian
    multiple += np.random.normal(0, 0.3, n)

    return pd.DataFrame({
        "expected_loss": el,
        "multiple": multiple,
        "peak_peril": peak.astype(bool),
        "peril_diversifier": diversifier.astype(bool),
        "post_ian": post_ian.astype(bool),
    })


class TestPrepareRegressionData:
    def test_adds_el_bps(self, sample_df):
        prepped = prepare_regression_data(sample_df)
        assert "expected_loss_bps" in prepped.columns
        assert prepped["expected_loss_bps"].iloc[0] == pytest.approx(
            sample_df["expected_loss"].iloc[0] * 10_000
        )

    def test_converts_booleans(self, sample_df):
        prepped = prepare_regression_data(sample_df)
        assert prepped["peak_peril"].dtype in [np.int64, np.int32, int]

    def test_drops_na(self, sample_df):
        sample_df.loc[0, "multiple"] = None
        prepped = prepare_regression_data(sample_df)
        assert len(prepped) == len(sample_df) - 1


class TestRunRegression:
    def test_basic_regression(self, sample_df):
        output = run_regression(sample_df)
        assert output.n_obs == 30
        assert 0 < output.r_squared <= 1

    def test_coefficients(self, sample_df):
        output = run_regression(sample_df)
        coefs = output.coefficients()
        assert "expected_loss_bps" in coefs.index
        assert "peak_peril" in coefs.index
        assert "post_ian" in coefs.index

    def test_summary_string(self, sample_df):
        output = run_regression(sample_df)
        summary = output.summary()
        assert "OLS Regression Results" in summary

    def test_prediction(self, sample_df):
        output = run_regression(sample_df)
        X_new = pd.DataFrame({
            "const": [1.0],
            "expected_loss_bps": [200.0],
            "peak_peril": [1],
            "peril_diversifier": [0],
            "post_ian": [1],
        })
        pred = output.predict(X_new)
        assert len(pred) == 1
        assert pred[0] > 0  # Multiple should be positive

    def test_too_few_observations(self):
        df = pd.DataFrame({
            "expected_loss": [0.01, 0.02],
            "multiple": [3.0, 3.5],
            "peak_peril": [True, False],
            "peril_diversifier": [False, True],
            "post_ian": [True, True],
        })
        # Should still run (OLS works with n > k), but results may be poor
        output = run_regression(df)
        assert output.n_obs == 2
