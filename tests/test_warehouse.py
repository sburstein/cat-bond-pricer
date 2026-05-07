"""Tests for catbond.warehouse."""

import tempfile
from datetime import date
from pathlib import Path

import pytest

from catbond.models import CatBond, Peril, TriggerType
from catbond.warehouse import Warehouse


@pytest.fixture
def tmp_db(tmp_path):
    """Create a warehouse with a temporary database."""
    db_path = tmp_path / "test.duckdb"
    wh = Warehouse(db_path=db_path)
    yield wh
    wh.close()


@pytest.fixture
def sample_bond():
    return CatBond(
        deal_name="Test Re 2024",
        issuer="Test Re Ltd.",
        sponsor="Test Insurance",
        peril=Peril.US_HURRICANE,
        territory="US",
        trigger_type=TriggerType.INDEMNITY,
        attachment_prob=0.025,
        exhaustion_prob=0.010,
        expected_loss=0.016,
        coupon_spread=550.0,
        multiple=3.44,
        issue_date=date(2024, 6, 1),
        maturity=date(2027, 6, 1),
        size_millions=250.0,
    )


class TestWarehouse:
    def test_empty_warehouse(self, tmp_db):
        assert tmp_db.count() == 0

    def test_insert_and_count(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        assert tmp_db.count() == 1

    def test_insert_and_query_all(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        df = tmp_db.query_all()
        assert len(df) == 1
        assert df.iloc[0]["deal_name"] == "Test Re 2024"

    def test_upsert(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        tmp_db.insert_bond(sample_bond)  # Same PK, should upsert
        assert tmp_db.count() == 1

    def test_query_by_peril(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        df = tmp_db.query_by_peril("us_hurricane")
        assert len(df) == 1

        df_empty = tmp_db.query_by_peril("japan_earthquake")
        assert len(df_empty) == 0

    def test_multiple_bonds(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)

        bond2 = sample_bond.model_copy(
            update={
                "deal_name": "Another Re 2024",
                "peril": Peril.JAPAN_EARTHQUAKE,
                "issue_date": date(2024, 7, 1),
            }
        )
        tmp_db.insert_bond(bond2)
        assert tmp_db.count() == 2

    def test_delete_bond(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        assert tmp_db.count() == 1

        deleted = tmp_db.delete_bond("Test Re 2024", "2024-06-01")
        assert deleted is True
        assert tmp_db.count() == 0

    def test_delete_nonexistent_bond(self, tmp_db):
        deleted = tmp_db.delete_bond("Does Not Exist", "2024-01-01")
        assert deleted is False

    def test_query_by_date_range(self, tmp_db, sample_bond):
        tmp_db.insert_bond(sample_bond)
        bond2 = sample_bond.model_copy(
            update={
                "deal_name": "Early Bond 2023",
                "issue_date": date(2023, 1, 15),
            }
        )
        tmp_db.insert_bond(bond2)
        assert tmp_db.count() == 2

        df = tmp_db.query_by_date_range("2024-01-01", "2024-12-31")
        assert len(df) == 1
        assert df.iloc[0]["deal_name"] == "Test Re 2024"

    def test_batch_insert(self, tmp_db, sample_bond):
        bonds = [
            sample_bond.model_copy(
                update={"deal_name": f"Bond {i}", "issue_date": date(2024, i + 1, 1)}
            )
            for i in range(5)
        ]
        tmp_db.insert_bonds(bonds)
        assert tmp_db.count() == 5

    def test_context_manager(self, tmp_path):
        db_path = tmp_path / "ctx.duckdb"
        with Warehouse(db_path=db_path) as wh:
            assert wh.count() == 0


class TestInMemoryWarehouse:
    def test_in_memory_creation(self):
        wh = Warehouse(in_memory=True)
        assert wh.in_memory is True
        assert wh.count() == 0
        wh.close()

    def test_in_memory_insert_and_query(self):
        wh = Warehouse(in_memory=True)
        bond = CatBond(
            deal_name="InMem Bond",
            issuer="Test Ltd.",
            sponsor="Test Insurance",
            peril=Peril.US_HURRICANE,
            territory="US",
            trigger_type=TriggerType.INDEMNITY,
            attachment_prob=0.025,
            exhaustion_prob=0.010,
            expected_loss=0.016,
            coupon_spread=550.0,
            multiple=3.44,
            issue_date=date(2024, 6, 1),
            maturity=date(2027, 6, 1),
            size_millions=250.0,
        )
        wh.insert_bond(bond)
        assert wh.count() == 1
        df = wh.query_all()
        assert df.iloc[0]["deal_name"] == "InMem Bond"
        wh.close()

    def test_in_memory_isolation(self):
        """Two in-memory warehouses should be independent."""
        wh1 = Warehouse(in_memory=True)
        wh2 = Warehouse(in_memory=True)
        bond = CatBond(
            deal_name="Isolation Test",
            issuer="Test", sponsor="Test",
            peril=Peril.US_EARTHQUAKE, territory="US",
            trigger_type=TriggerType.PARAMETRIC,
            attachment_prob=0.02, exhaustion_prob=0.008,
            expected_loss=0.012, coupon_spread=400, multiple=3.33,
            issue_date=date(2024, 1, 1), maturity=date(2027, 1, 1),
            size_millions=100,
        )
        wh1.insert_bond(bond)
        assert wh1.count() == 1
        assert wh2.count() == 0
        wh1.close()
        wh2.close()
