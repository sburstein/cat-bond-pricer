"""Tests for catbond.models."""

from datetime import date

import pytest

from catbond.models import CatBond, FairValueResult, Peril, TriggerType


@pytest.fixture
def sample_bond_data():
    return {
        "deal_name": "Residential Re 2024 Ltd.",
        "issuer": "Residential Re 2024 Ltd.",
        "sponsor": "USAA",
        "peril": Peril.US_HURRICANE,
        "territory": "US",
        "trigger_type": TriggerType.INDEMNITY,
        "attachment_prob": 0.0234,
        "exhaustion_prob": 0.0098,
        "expected_loss": 0.0156,
        "coupon_spread": 575.0,
        "multiple": 3.69,
        "issue_date": date(2024, 6, 15),
        "maturity": date(2027, 6, 15),
        "size_millions": 300.0,
    }


class TestCatBond:
    def test_create_valid_bond(self, sample_bond_data):
        bond = CatBond(**sample_bond_data)
        assert bond.deal_name == "Residential Re 2024 Ltd."
        assert bond.expected_loss == 0.0156

    def test_el_bps(self, sample_bond_data):
        bond = CatBond(**sample_bond_data)
        assert bond.el_bps() == 156.0

    def test_post_ian_auto_computed(self, sample_bond_data):
        bond = CatBond(**sample_bond_data)
        # Issue date 2024-06-15 is after Hurricane Ian (2022-09-28)
        assert bond.post_ian is True

    def test_pre_ian_bond(self, sample_bond_data):
        sample_bond_data["issue_date"] = date(2021, 3, 1)
        bond = CatBond(**sample_bond_data)
        assert bond.post_ian is False

    def test_peak_peril_us_hurricane(self, sample_bond_data):
        bond = CatBond(**sample_bond_data)
        assert bond.peak_peril is True

    def test_peak_peril_us_earthquake(self, sample_bond_data):
        sample_bond_data["peril"] = Peril.US_EARTHQUAKE
        bond = CatBond(**sample_bond_data)
        assert bond.peak_peril is True

    def test_non_peak_peril(self, sample_bond_data):
        sample_bond_data["peril"] = Peril.EUROPE_WINDSTORM
        bond = CatBond(**sample_bond_data)
        assert bond.peak_peril is False

    def test_peril_diversifier(self, sample_bond_data):
        sample_bond_data["peril"] = Peril.JAPAN_EARTHQUAKE
        bond = CatBond(**sample_bond_data)
        assert bond.peril_diversifier is True

    def test_non_diversifier(self, sample_bond_data):
        bond = CatBond(**sample_bond_data)
        assert bond.peril_diversifier is False

    def test_invalid_attachment_prob(self, sample_bond_data):
        sample_bond_data["attachment_prob"] = 1.5
        with pytest.raises(Exception):
            CatBond(**sample_bond_data)

    def test_trigger_type_enum(self):
        assert TriggerType.INDEMNITY.value == "indemnity"
        assert TriggerType.PARAMETRIC.value == "parametric"
        assert TriggerType.INDUSTRY_LOSS.value == "industry_loss"
        assert TriggerType.MODELED_LOSS.value == "modeled_loss"


class TestFairValueResult:
    def test_create_result(self):
        result = FairValueResult(
            predicted_spread=575.0,
            ci_lower=450.0,
            ci_upper=700.0,
            predicted_multiple=3.69,
            inputs_summary={"el_bps": 156.0},
        )
        assert result.predicted_spread == 575.0
        assert result.ci_lower == 450.0
