"""Pydantic models for catastrophe bond data."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class TriggerType(str, Enum):
    """Cat bond trigger mechanism."""

    INDEMNITY = "indemnity"
    PARAMETRIC = "parametric"
    INDUSTRY_LOSS = "industry_loss"
    MODELED_LOSS = "modeled_loss"


class Peril(str, Enum):
    """Covered peril categories."""

    US_HURRICANE = "us_hurricane"
    US_EARTHQUAKE = "us_earthquake"
    EUROPE_WINDSTORM = "europe_windstorm"
    JAPAN_EARTHQUAKE = "japan_earthquake"
    JAPAN_TYPHOON = "japan_typhoon"
    US_TORNADO = "us_tornado"
    MULTI_PERIL = "multi_peril"
    WILDFIRE = "wildfire"
    FLOOD = "flood"
    OTHER = "other"


class CatBond(BaseModel):
    """Structured representation of a catastrophe bond from a term sheet."""

    # Identifiers
    deal_name: str = Field(..., description="Bond deal name (e.g., 'Residential Re 2024 Ltd.')")
    issuer: str = Field(..., description="SPV issuer name")
    sponsor: str = Field(..., description="Sponsoring insurer/reinsurer")

    # Peril & territory
    peril: Peril = Field(..., description="Primary covered peril")
    territory: str = Field(..., description="Geographic coverage territory (e.g., 'US', 'Japan', 'EU')")

    # Structure
    trigger_type: TriggerType = Field(..., description="Loss trigger mechanism")
    attachment_prob: float = Field(
        ..., ge=0, le=1, description="Attachment probability (annual)"
    )
    exhaustion_prob: float = Field(
        ..., ge=0, le=1, description="Exhaustion probability (annual)"
    )
    expected_loss: float = Field(
        ..., ge=0, le=1, description="Expected loss (annual, decimal)"
    )

    # Pricing
    coupon_spread: float = Field(
        ..., ge=0, description="Coupon spread over money-market rate (bps)"
    )
    multiple: float = Field(
        ..., ge=0, description="Multiple = coupon_spread / expected_loss"
    )

    # Terms
    issue_date: date = Field(..., description="Bond issue date")
    maturity: date = Field(..., description="Bond maturity date")
    size_millions: float = Field(..., gt=0, description="Issuance size in USD millions")

    # Derived flags for regression
    post_ian: bool = Field(
        default=False,
        description="True if issued after Hurricane Ian (2022-09-28)",
    )
    peak_peril: bool = Field(
        default=False,
        description="True if peril is US Hurricane or US Earthquake",
    )
    peril_diversifier: bool = Field(
        default=False,
        description="True if peril is non-US (diversifying for US-heavy portfolios)",
    )

    @model_validator(mode="after")
    def compute_derived_flags(self) -> "CatBond":
        """Auto-compute derived regression flags from core fields.

        Behavior note: this validator only sets flags to True when the
        underlying condition is met. It does NOT clear flags to False, so
        an explicitly-passed True value is preserved. This is intentional:
        callers can manually flag a bond as a peril_diversifier (e.g., for
        a custom peril classification) and the validator will not override.
        However, callers cannot pass False to suppress a flag that the
        condition would otherwise set, the validator will set it to True.
        """
        if self.issue_date >= date(2022, 9, 28):
            self.post_ian = True
        if self.peril in (Peril.US_HURRICANE, Peril.US_EARTHQUAKE):
            self.peak_peril = True
        if self.peril in (
            Peril.EUROPE_WINDSTORM,
            Peril.JAPAN_EARTHQUAKE,
            Peril.JAPAN_TYPHOON,
        ):
            self.peril_diversifier = True
        return self

    def el_bps(self) -> float:
        """Expected loss in basis points."""
        return self.expected_loss * 10_000


class FairValueResult(BaseModel):
    """Output of the fair-value spread calculator."""

    predicted_spread: float = Field(..., description="Predicted coupon spread (bps)")
    ci_lower: float = Field(..., description="95% CI lower bound (bps)")
    ci_upper: float = Field(..., description="95% CI upper bound (bps)")
    predicted_multiple: float = Field(..., description="Predicted multiple")
    inputs_summary: dict = Field(
        default_factory=dict, description="Echo of input parameters used"
    )
