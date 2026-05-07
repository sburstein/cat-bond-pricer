"""Generate 30 synthetic but realistic cat bond records and save to DuckDB."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catbond.models import CatBond, Peril, TriggerType
from catbond.warehouse import Warehouse

# Realistic deal templates
DEALS = [
    # (deal_name, issuer, sponsor, peril, territory, trigger_type)
    ("Residential Re 2021 Ltd. A", "Residential Re 2021 Ltd.", "USAA", Peril.US_HURRICANE, "US", TriggerType.INDEMNITY),
    ("Kilimanjaro Re 2021-I", "Kilimanjaro Re Ltd.", "Everest Re", Peril.US_HURRICANE, "US", TriggerType.INDUSTRY_LOSS),
    ("Citrus Re 2021-1", "Citrus Re Ltd.", "Heritage Insurance", Peril.US_HURRICANE, "US-FL", TriggerType.INDEMNITY),
    ("FloodSmart Re 2021-1", "FloodSmart Re Ltd.", "NFIP/FEMA", Peril.FLOOD, "US", TriggerType.INDEMNITY),
    ("Torrey Pines Re 2022-1", "Torrey Pines Re Ltd.", "CalEQ Authority", Peril.US_EARTHQUAKE, "US-CA", TriggerType.PARAMETRIC),
    ("Nakama Re 2022-1", "Nakama Re Ltd.", "Zenkyoren", Peril.JAPAN_EARTHQUAKE, "Japan", TriggerType.PARAMETRIC),
    ("Akibare Re 2022-1", "Akibare Re Ltd.", "Tokio Marine", Peril.JAPAN_TYPHOON, "Japan", TriggerType.INDEMNITY),
    ("Windmill Re 2022-II", "Windmill Re Ltd.", "Achmea", Peril.EUROPE_WINDSTORM, "EU", TriggerType.INDUSTRY_LOSS),
    ("Bellemeade Re 2022-3", "Bellemeade Re Ltd.", "Arch Capital", Peril.MULTI_PERIL, "US", TriggerType.INDEMNITY),
    ("Residential Re 2022 Ltd. B", "Residential Re 2022 Ltd.", "USAA", Peril.US_HURRICANE, "US", TriggerType.INDEMNITY),
    ("Merna Re 2023-I", "Merna Re Ltd.", "Farm Bureau", Peril.US_HURRICANE, "US-SE", TriggerType.INDEMNITY),
    ("Sierra Re 2023-1", "Sierra Re Ltd.", "Pacific Mutual", Peril.US_EARTHQUAKE, "US-CA", TriggerType.MODELED_LOSS),
    ("Sakura Re 2023-1", "Sakura Re Ltd.", "NKSJ Holdings", Peril.JAPAN_EARTHQUAKE, "Japan", TriggerType.PARAMETRIC),
    ("Herbie Re 2023-1", "Herbie Re Ltd.", "SV SparkassenVersicherung", Peril.EUROPE_WINDSTORM, "EU", TriggerType.INDUSTRY_LOSS),
    ("Montoya Re 2023-1", "Montoya Re Ltd.", "MAPFRE", Peril.MULTI_PERIL, "EU", TriggerType.INDEMNITY),
    ("Bonanza Re 2023-2", "Bonanza Re Ltd.", "RenaissanceRe", Peril.US_HURRICANE, "US", TriggerType.INDUSTRY_LOSS),
    ("Residential Re 2024 Ltd. A", "Residential Re 2024 Ltd.", "USAA", Peril.US_HURRICANE, "US", TriggerType.INDEMNITY),
    ("Atlas Re XI", "Atlas Capital Re Ltd.", "SCOR", Peril.US_HURRICANE, "US", TriggerType.INDUSTRY_LOSS),
    ("Kizuna Re 2024-1", "Kizuna Re Ltd.", "Tokio Marine", Peril.JAPAN_TYPHOON, "Japan", TriggerType.INDEMNITY),
    ("Galilei Re 2024-1", "Galilei Re Ltd.", "Generali", Peril.EUROPE_WINDSTORM, "EU", TriggerType.MODELED_LOSS),
    ("Palmer Re 2024-1", "Palmer Re Ltd.", "Cincinnati Financial", Peril.US_TORNADO, "US-MW", TriggerType.INDEMNITY),
    ("Palisades Re 2024-1", "Palisades Re Ltd.", "Allstate", Peril.WILDFIRE, "US-CA", TriggerType.INDEMNITY),
    ("Topaz Re 2024-1", "Topaz Re Ltd.", "CoreLogic", Peril.US_HURRICANE, "US", TriggerType.MODELED_LOSS),
    ("Residential Re 2024 Ltd. B", "Residential Re 2024 Ltd.", "USAA", Peril.US_HURRICANE, "US", TriggerType.INDEMNITY),
    ("Kilimanjaro Re 2024-II", "Kilimanjaro Re Ltd.", "Everest Re", Peril.US_HURRICANE, "US", TriggerType.INDUSTRY_LOSS),
    ("East Lane Re 2025-1", "East Lane Re Ltd.", "Chubb", Peril.US_HURRICANE, "US", TriggerType.INDEMNITY),
    ("Matterhorn Re 2025-1", "Matterhorn Re Ltd.", "Swiss Re", Peril.EUROPE_WINDSTORM, "EU", TriggerType.INDUSTRY_LOSS),
    ("Cascade Re 2025-1", "Cascade Re Ltd.", "State Farm", Peril.US_EARTHQUAKE, "US-PNW", TriggerType.PARAMETRIC),
    ("Bayou Re 2025-1", "Bayou Re Ltd.", "Louisiana Citizens", Peril.US_HURRICANE, "US-LA", TriggerType.INDEMNITY),
    ("Tomoni Re 2025-1", "Tomoni Re Ltd.", "MS&AD Insurance", Peril.JAPAN_EARTHQUAKE, "Japan", TriggerType.PARAMETRIC),
]

# Realistic issue dates spanning 2021-2025
ISSUE_DATES = [
    date(2021, 4, 15), date(2021, 6, 1), date(2021, 7, 20), date(2021, 11, 10),
    date(2022, 3, 1), date(2022, 5, 15), date(2022, 7, 1), date(2022, 8, 20),
    date(2022, 10, 15), date(2022, 11, 30),
    date(2023, 2, 15), date(2023, 4, 1), date(2023, 5, 20), date(2023, 6, 15),
    date(2023, 7, 1), date(2023, 9, 10),
    date(2024, 1, 15), date(2024, 3, 1), date(2024, 4, 20), date(2024, 5, 15),
    date(2024, 6, 1), date(2024, 7, 10), date(2024, 8, 1), date(2024, 9, 15),
    date(2024, 11, 1),
    date(2025, 1, 15), date(2025, 2, 20), date(2025, 3, 1), date(2025, 3, 15),
    date(2025, 4, 1),
]


def generate_sample_bonds() -> list[CatBond]:
    """Generate 30 realistic synthetic cat bonds."""
    np.random.seed(42)
    bonds = []

    for i, (deal_name, issuer, sponsor, peril, territory, trigger) in enumerate(DEALS):
        issue = ISSUE_DATES[i]
        maturity = issue + timedelta(days=int(np.random.choice([1095, 1460, 1825])))  # 3, 4, or 5 years

        # Realistic expected loss ranges by peril
        if peril == Peril.US_HURRICANE:
            el = np.random.uniform(0.008, 0.06)
        elif peril == Peril.US_EARTHQUAKE:
            el = np.random.uniform(0.005, 0.04)
        elif peril == Peril.JAPAN_EARTHQUAKE:
            el = np.random.uniform(0.006, 0.035)
        elif peril == Peril.JAPAN_TYPHOON:
            el = np.random.uniform(0.005, 0.03)
        elif peril == Peril.EUROPE_WINDSTORM:
            el = np.random.uniform(0.003, 0.025)
        elif peril == Peril.FLOOD:
            el = np.random.uniform(0.01, 0.05)
        elif peril == Peril.WILDFIRE:
            el = np.random.uniform(0.015, 0.06)
        elif peril == Peril.US_TORNADO:
            el = np.random.uniform(0.01, 0.04)
        elif peril == Peril.MULTI_PERIL:
            el = np.random.uniform(0.01, 0.05)
        else:
            el = np.random.uniform(0.005, 0.04)

        el = round(el, 4)
        attachment_prob = round(el * np.random.uniform(1.2, 1.8), 4)
        exhaustion_prob = round(el * np.random.uniform(0.3, 0.7), 4)

        # Multiple determination: base multiple with adjustments
        # Post-Ian bonds carry higher multiples due to hardened market
        post_ian = issue >= date(2022, 9, 28)
        is_peak = peril in (Peril.US_HURRICANE, Peril.US_EARTHQUAKE)

        base_multiple = np.random.uniform(2.0, 3.0)
        if post_ian:
            base_multiple += np.random.uniform(0.3, 0.8)  # post-Ian hardening
        if is_peak:
            base_multiple += np.random.uniform(0.1, 0.4)  # peak peril premium
        if peril in (Peril.EUROPE_WINDSTORM, Peril.JAPAN_EARTHQUAKE, Peril.JAPAN_TYPHOON):
            base_multiple -= np.random.uniform(0.1, 0.3)  # diversifier discount

        # EL effect on multiple: higher EL bonds tend to have lower multiples
        base_multiple -= el * 5  # slight inverse relationship

        multiple = round(max(base_multiple, 1.5), 2)
        el_bps = el * 10000
        coupon_spread = round(multiple * el_bps, 1)

        size = round(np.random.choice([50, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500]), 0)

        bond = CatBond(
            deal_name=deal_name,
            issuer=issuer,
            sponsor=sponsor,
            peril=peril,
            territory=territory,
            trigger_type=trigger,
            attachment_prob=min(attachment_prob, 0.99),
            exhaustion_prob=min(exhaustion_prob, attachment_prob),
            expected_loss=el,
            coupon_spread=coupon_spread,
            multiple=multiple,
            issue_date=issue,
            maturity=maturity,
            size_millions=size,
        )
        bonds.append(bond)

    return bonds


def main():
    db_path = Path(__file__).resolve().parents[1] / "data" / "sample_bonds.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove existing file if present
    if db_path.exists():
        db_path.unlink()

    wh = Warehouse(db_path=db_path)
    bonds = generate_sample_bonds()
    wh.insert_bonds(bonds)

    print(f"Inserted {wh.count()} bonds into {db_path}")
    print(f"\nSample data preview:")
    df = wh.query_all()
    print(df[["deal_name", "peril", "expected_loss", "coupon_spread", "multiple", "post_ian"]].to_string())
    wh.close()


if __name__ == "__main__":
    main()
