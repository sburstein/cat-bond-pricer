"""Fair-value spread calculator for catastrophe bonds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from catbond.models import CatBond, FairValueResult
from catbond.regression import RegressionOutput


def fair_value_spread(
    bond: CatBond,
    model: RegressionOutput,
    alpha: float = 0.05,
) -> FairValueResult:
    """Calculate fair-value spread for a cat bond using the fitted regression.

    The model predicts the multiple (spread / EL_bps), which we then convert
    back to a spread in basis points.

    Args:
        bond: CatBond with the term sheet parameters to price.
        model: Fitted RegressionOutput from run_regression().
        alpha: Significance level for prediction interval (default 5% → 95% CI).

    Returns:
        FairValueResult with predicted spread and confidence bounds.
    """
    el_bps = bond.el_bps()

    # Build feature vector matching regression specification
    X_new = pd.DataFrame(
        {
            "const": [1.0],
            "expected_loss_bps": [el_bps],
            "peak_peril": [int(bond.peak_peril)],
            "peril_diversifier": [int(bond.peril_diversifier)],
            "post_ian": [int(bond.post_ian)],
        }
    )

    # Point prediction of the multiple
    predicted_multiple = model.predict(X_new)[0]

    # Prediction interval for the multiple
    pi = model.prediction_interval(X_new, alpha=alpha)
    multiple_lower = pi["obs_ci_lower"].iloc[0]
    multiple_upper = pi["obs_ci_upper"].iloc[0]

    # Convert multiples back to spreads (bps).
    # Guard against negative spreads, which can arise mathematically when the
    # regression predicts a negative multiple at very low EL. A spread cannot
    # be below zero in practice (investors require non-negative compensation
    # over the risk-free rate for taking on insurance risk).
    predicted_spread = max(0.0, predicted_multiple * el_bps)
    ci_lower = max(0.0, multiple_lower * el_bps)
    ci_upper = max(0.0, multiple_upper * el_bps)

    return FairValueResult(
        predicted_spread=round(predicted_spread, 1),
        ci_lower=round(ci_lower, 1),
        ci_upper=round(ci_upper, 1),
        predicted_multiple=round(predicted_multiple, 3),
        inputs_summary={
            "deal_name": bond.deal_name,
            "expected_loss_bps": el_bps,
            "peak_peril": bond.peak_peril,
            "peril_diversifier": bond.peril_diversifier,
            "post_ian": bond.post_ian,
            "peril": bond.peril.value,
            "trigger_type": bond.trigger_type.value,
        },
    )


def spread_sensitivity(
    bond: CatBond,
    model: RegressionOutput,
    el_range: tuple[float, float] = (0.005, 0.10),
    n_points: int = 50,
) -> pd.DataFrame:
    """Generate a sensitivity table: predicted spread across a range of EL values.

    Useful for plotting the fair-value curve.

    Args:
        bond: Base CatBond (peril flags taken from here).
        model: Fitted regression model.
        el_range: (min_el, max_el) as decimals.
        n_points: Number of points to evaluate.

    Returns:
        DataFrame with columns: expected_loss, el_bps, predicted_multiple,
        predicted_spread, ci_lower, ci_upper.
    """
    el_values = np.linspace(el_range[0], el_range[1], n_points)
    rows = []

    for el in el_values:
        el_bps = el * 10_000
        X_new = pd.DataFrame(
            {
                "const": [1.0],
                "expected_loss_bps": [el_bps],
                "peak_peril": [int(bond.peak_peril)],
                "peril_diversifier": [int(bond.peril_diversifier)],
                "post_ian": [int(bond.post_ian)],
            }
        )
        pred_mult = model.predict(X_new)[0]
        pi = model.prediction_interval(X_new)
        rows.append(
            {
                "expected_loss": el,
                "el_bps": el_bps,
                "predicted_multiple": pred_mult,
                "predicted_spread": pred_mult * el_bps,
                "ci_lower": pi["obs_ci_lower"].iloc[0] * el_bps,
                "ci_upper": pi["obs_ci_upper"].iloc[0] * el_bps,
            }
        )

    return pd.DataFrame(rows)
