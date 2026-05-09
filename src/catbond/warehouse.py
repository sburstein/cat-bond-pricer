"""DuckDB warehouse for catastrophe bond data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from catbond.models import CatBond

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "catbonds.duckdb"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS cat_bonds (
    deal_name           VARCHAR NOT NULL,
    issuer              VARCHAR NOT NULL,
    sponsor             VARCHAR NOT NULL,
    peril               VARCHAR NOT NULL,
    territory           VARCHAR NOT NULL,
    trigger_type        VARCHAR NOT NULL,
    attachment_prob     DOUBLE NOT NULL,
    exhaustion_prob     DOUBLE NOT NULL,
    expected_loss       DOUBLE NOT NULL,
    coupon_spread       DOUBLE NOT NULL,
    multiple            DOUBLE NOT NULL,
    issue_date          DATE NOT NULL,
    maturity            DATE NOT NULL,
    size_millions       DOUBLE NOT NULL,
    post_ian            BOOLEAN NOT NULL,
    peak_peril          BOOLEAN NOT NULL,
    peril_diversifier   BOOLEAN NOT NULL,
    PRIMARY KEY (deal_name, issue_date)
);
"""


class Warehouse:
    """Thin wrapper around DuckDB for cat bond storage."""

    def __init__(self, db_path: Optional[Path] = None, in_memory: bool = False):
        """Initialize warehouse.

        Args:
            db_path: Path to DuckDB file. Ignored if in_memory=True.
            in_memory: If True, use an ephemeral in-memory database (useful for tests).
        """
        self.in_memory = in_memory
        if in_memory:
            self.db_path = None
            self.conn = duckdb.connect(":memory:")
        else:
            self.db_path = db_path or DEFAULT_DB_PATH
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = duckdb.connect(str(self.db_path))
        self._ensure_table()

    def _ensure_table(self) -> None:
        self.conn.execute(CREATE_TABLE_SQL)

    def insert_bond(self, bond: CatBond) -> None:
        """Insert a single cat bond record. Upserts on (deal_name, issue_date)."""
        data = bond.model_dump()
        # Convert enums to their string values
        data["peril"] = data["peril"].value if hasattr(data["peril"], "value") else data["peril"]
        data["trigger_type"] = (
            data["trigger_type"].value
            if hasattr(data["trigger_type"], "value")
            else data["trigger_type"]
        )
        # Note: f-string interpolation here is safe because `cols` is derived
        # from Pydantic model field names (a fixed schema), not user input.
        # All actual values are passed as parameterized query placeholders.
        cols = ", ".join(data.keys())
        placeholders = ", ".join(["?"] * len(data))
        self.conn.execute(
            f"""
            INSERT OR REPLACE INTO cat_bonds ({cols})
            VALUES ({placeholders})
            """,
            list(data.values()),
        )

    def insert_bonds(self, bonds: list[CatBond]) -> None:
        """Batch insert multiple bonds."""
        for bond in bonds:
            self.insert_bond(bond)

    def query_all(self) -> pd.DataFrame:
        """Return all bonds as a DataFrame."""
        return self.conn.execute("SELECT * FROM cat_bonds ORDER BY issue_date DESC").df()

    def query_by_peril(self, peril: str) -> pd.DataFrame:
        """Return bonds filtered by peril type."""
        return self.conn.execute(
            "SELECT * FROM cat_bonds WHERE peril = ? ORDER BY issue_date DESC",
            [peril],
        ).df()

    def query_by_date_range(
        self, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """Return bonds within a date range."""
        return self.conn.execute(
            """
            SELECT * FROM cat_bonds
            WHERE issue_date BETWEEN ? AND ?
            ORDER BY issue_date DESC
            """,
            [start_date, end_date],
        ).df()

    def delete_bond(self, deal_name: str, issue_date: str) -> bool:
        """Delete a bond by its primary key (deal_name, issue_date).

        Args:
            deal_name: Bond deal name.
            issue_date: Issue date as YYYY-MM-DD string.

        Returns:
            True if a row was deleted, False if no matching row found.
        """
        before = self.count()
        self.conn.execute(
            "DELETE FROM cat_bonds WHERE deal_name = ? AND issue_date = ?",
            [deal_name, issue_date],
        )
        after = self.count()
        return after < before

    def count(self) -> int:
        """Return total number of bonds in warehouse."""
        return self.conn.execute("SELECT COUNT(*) FROM cat_bonds").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
