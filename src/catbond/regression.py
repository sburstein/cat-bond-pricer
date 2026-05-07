"""OLS regression model: multiple ~ EL + peak_peril + diversifier + post_Ian."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper


@dataclass
class RegressionOutput:
    """Container for regression results and diagnostics."""

    results: RegressionResultsWrapper
    formula: str
    n_obs: int
    r_squared: float
    adj_r_squared: float
    f_pvalue: float

    def summary(self) -> str:
        return self.results.summary().as_text()

    def coefficients(self) -> pd.Series:
        return self.results.params

    def pvalues(self) -> pd.Series:
        return self.results.pvalues

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using the fitted model. X must include a constant."""
        return self.results.predict(X)

    def prediction_interval(
        self, X: pd.DataFrame, alpha: float = 0.05
    ) -> pd.DataFrame:
        """Return prediction interval (not confidence interval on mean)."""
        pred = self.results.get_prediction(X)
        frame = pred.summary_frame(alpha=alpha)
        return frame[["obs_ci_lower", "obs_ci_upper"]]


FORMULA_DESCRIPTION = "multiple ~ expected_loss_bps + peak_peril + peril_diversifier + post_ian"


def prepare_regression_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw warehouse DataFrame for regression.

    Adds expected_loss_bps column and converts booleans to int dummies.
    """
    reg_df = df.copy()

    # EL in bps for more interpretable coefficients
    reg_df["expected_loss_bps"] = reg_df["expected_loss"] * 10_000

    # Ensure dummy columns are numeric
    for col in ["peak_peril", "peril_diversifier", "post_ian"]:
        reg_df[col] = reg_df[col].astype(int)

    # Drop rows with missing values in key columns
    required = [
        "multiple",
        "expected_loss_bps",
        "peak_peril",
        "peril_diversifier",
        "post_ian",
    ]
    reg_df = reg_df.dropna(subset=required)

    return reg_df


def run_regression(df: pd.DataFrame) -> RegressionOutput:
    """Run OLS: multiple ~ expected_loss_bps + peak_peril + peril_diversifier + post_ian.

    Args:
        df: DataFrame from warehouse (or already prepared).
            Must contain columns: multiple, expected_loss, peak_peril,
            peril_diversifier, post_ian.

    Returns:
        RegressionOutput with fitted model and diagnostics.
    """
    reg_df = prepare_regression_data(df)

    y = reg_df["multiple"]
    X = reg_df[["expected_loss_bps", "peak_peril", "peril_diversifier", "post_ian"]]
    X = sm.add_constant(X)

    model = sm.OLS(y, X)
    results = model.fit()

    return RegressionOutput(
        results=results,
        formula=FORMULA_DESCRIPTION,
        n_obs=int(results.nobs),
        r_squared=results.rsquared,
        adj_r_squared=results.rsquared_adj,
        f_pvalue=results.f_pvalue,
    )
