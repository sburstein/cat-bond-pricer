"""Streamlit app for the Cat Bond Pricer."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catbond.models import CatBond, Peril, TriggerType
from catbond.warehouse import Warehouse, DEFAULT_DB_PATH
from catbond.regression import run_regression, RegressionOutput
from catbond.calculator import fair_value_spread, spread_sensitivity

SAMPLE_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_bonds.duckdb"

st.set_page_config(
    page_title="Cat Bond Pricer",
    page_icon="🌊",
    layout="wide",
)

st.title("Cat Bond Pricer")
st.caption("Term-Sheet Parser + Fair-Value Spread Calculator")

# --- Sidebar Navigation ---
page = st.sidebar.radio(
    "Navigate",
    ["📚 Learn", "Upload PDF", "Warehouse", "Regression", "Calculator"],
)


# --- Shared state ---
@st.cache_resource
def get_warehouse():
    return Warehouse()


warehouse = get_warehouse()


# ============================================================
# PAGE: Learn (concept walkthrough)
# ============================================================
if page == "📚 Learn":
    st.header("Catastrophe Bonds: A Walkthrough")
    st.caption(
        "Use this page to learn the domain. Click through the sections in order. "
        "Then explore the other tabs to interact with real data."
    )

    with st.expander("1. What is a catastrophe bond?", expanded=True):
        st.markdown(
            """
A **catastrophe bond** (cat bond) is a high-yield debt instrument used by
insurers, reinsurers, and (occasionally) corporations to transfer extreme
tail risks to capital markets, typically natural catastrophe risks like
hurricanes, earthquakes, or wildfires.

**The basic deal:**
- A **sponsor** (e.g., USAA, Allstate, Florida Citizens) needs reinsurance
  for, say, a Cat-5 Florida hurricane.
- The sponsor sets up a **Special Purpose Vehicle (SPV)** in Bermuda or
  the Cayman Islands.
- The SPV issues bonds to **institutional investors** (pension funds,
  hedge funds, dedicated ILS funds).
- Investors pay cash up front; the SPV holds that cash in a collateral
  account invested in Treasuries.
- Investors receive **coupon = risk-free rate + spread**.
- **If no catastrophe occurs** during the bond's life (typically 3 years),
  investors get their principal back at maturity.
- **If a covered event occurs and triggers the bond**, the SPV pays
  some/all of the principal to the sponsor as reinsurance recovery.
  Investors take the loss.

**Why bother?** Cat bonds let the insurance market access ~$45T of
global capital markets, vs. ~$700B of traditional reinsurance capacity.
For investors, cat bond returns are largely **uncorrelated** with
equity/credit markets (a hurricane doesn't care about the S&P 500),
which is rare and valuable.
            """
        )

    with st.expander("2. Key terminology"):
        st.markdown(
            """
| Term | Meaning |
|------|---------|
| **Attachment probability** | Annual probability the bond starts taking losses (e.g., 2.34%) |
| **Exhaustion probability** | Annual probability the bond loses 100% of principal |
| **Expected Loss (EL)** | Annual expected % of principal lost. Falls between attachment and exhaustion |
| **Coupon spread** | Yield over the risk-free rate, in basis points (bps). 100 bps = 1.00% |
| **Multiple** | spread / EL_bps. The market's "risk-adjusted price." Typical range: 2x to 6x |
| **Trigger type** | How losses are determined: indemnity (sponsor's actual losses), parametric (e.g., wind speed at a buoy), industry loss (PCS index), modeled loss |
| **Peak peril** | US Hurricane or US Earthquake — the two biggest insured catastrophe exposures globally |

**Example:** A Florida hurricane bond with EL = 1.5% and spread = 600 bps
has multiple = 600 / 150 = **4.0x**. Investors are demanding 4x the
actuarially-fair price as compensation for tail risk, illiquidity, and
model uncertainty.
            """
        )

    with st.expander("3. Why model the 'multiple'? (the core idea)"):
        st.markdown(
            """
**Multiple = spread / EL_bps** is the standard market metric because it
normalizes for the riskiness of each deal. A 600 bps spread on a 1.5% EL
bond (multiple 4x) is fundamentally different from a 600 bps spread on a
5.0% EL bond (multiple 1.2x, almost certainly underpriced).

The **regression model** here predicts the multiple as a function of:

```
multiple = β₀ + β₁·EL_bps + β₂·peak_peril + β₃·peril_diversifier + β₄·post_ian + ε
```

- **EL_bps**: market typically requires lower multiples for riskier bonds
  (`β₁ < 0`). This is because the absolute spread compensation is large
  in dollar terms even at low multiples.
- **peak_peril**: Florida wind and California EQ command higher multiples
  because they crowd out portfolio diversification (`β₂ > 0`).
- **peril_diversifier**: Japan EQ/Typhoon, European Windstorm trade at
  *lower* multiples because they diversify US-heavy portfolios (`β₃ < 0`).
- **post_ian**: After Hurricane Ian (Sep 28, 2022), the entire cat bond
  market repriced upward by 1.5-2x as capacity tightened (`β₄ > 0`).

This is **hedonic pricing** applied to insurance-linked securities:
break down each bond into its constituent risk factors and estimate the
implicit market price for each factor.
            """
        )

    with st.expander("4. Quick interactive: see the math"):
        st.markdown("Adjust the parameters of a hypothetical cat bond:")
        c1, c2, c3 = st.columns(3)
        with c1:
            demo_el = st.slider("Expected Loss (%)", 0.5, 8.0, 1.5, 0.1) / 100
        with c2:
            demo_spread = st.slider("Coupon spread (bps)", 100, 1500, 600, 25)
        with c3:
            demo_peak = st.checkbox("Peak peril (US Hurricane/EQ)?", value=True)

        demo_el_bps = demo_el * 10_000
        demo_multiple = demo_spread / demo_el_bps if demo_el_bps > 0 else 0
        st.metric("Implied Multiple", f"{demo_multiple:.2f}x")
        if demo_multiple < 2.0:
            st.warning("Multiple < 2.0x is unusual. The bond may be underpriced for its risk.")
        elif demo_multiple > 6.0:
            st.warning("Multiple > 6.0x is very high. Possibly post-event repricing or unusual structure.")
        else:
            st.success("Multiple is in the typical 2-6x range.")

        st.caption(
            f"Math: {demo_spread} bps ÷ {demo_el_bps:.0f} bps EL = "
            f"**{demo_multiple:.2f}x** multiple. "
            f"Peak peril = {'Yes' if demo_peak else 'No'}."
        )

    with st.expander("5. Hurricane Ian (Sept 28, 2022): the structural break"):
        st.markdown(
            """
**Hurricane Ian** was a Cat-4 hurricane that struck southwest Florida on
September 28, 2022, causing ~$60B of insured losses (the 2nd costliest
US hurricane after Katrina).

For the cat bond market, Ian was a watershed:
- Multiple bonds triggered, some losing 50-100% of principal
- Investors demanded much higher compensation post-event
- Multiples roughly doubled across the market (2-3x → 4-6x for FL wind)
- New issuance slowed as sponsors balked at the higher cost
- Spreads widened even for non-FL deals (contagion effect)

The `post_ian` dummy in the regression captures this structural break.
You can test whether it's statistically significant on the Regression
page using the 30 synthetic bonds we've loaded.
            """
        )

    with st.expander("6. What to explore next"):
        st.markdown(
            """
**Suggested walkthrough order:**

1. **Warehouse** → Look at the 30 synthetic cat bonds. Sort by multiple.
   Notice the higher multiples on post-Ian deals.
2. **Regression** → Run the OLS. Check the coefficients. Does the sign
   of `peak_peril` match what you'd predict? What about `peril_diversifier`?
3. **Calculator** → Price a new bond. Try a hypothetical Florida wind bond
   issued today (post-Ian, peak peril) with EL = 2%. What multiple does
   the model predict?
4. **Upload PDF** → If you have an actual Artemis term sheet PDF, upload it
   to see the Claude-powered extraction in action. (Requires `ANTHROPIC_API_KEY`.)

**Real-world context:** Cat bond outstanding is ~$45B (May 2026 estimate).
Annual issuance has grown from $7B (2020) to ~$15B (2024-25). Major
managers include Fermat Capital ($10B+ AUM), Twelve Capital, and Stone
Ridge. This is one of the fastest-growing alternative asset classes.
            """
        )

    st.divider()
    st.caption(
        "📖 Code lives in `src/catbond/`. Calculator math: `calculator.py`. "
        "Regression: `regression.py`. Pydantic models: `models.py`."
    )


# ============================================================
# PAGE: Upload PDF
# ============================================================
elif page == "Upload PDF":
    st.header("Upload Cat Bond Term Sheet")
    st.write(
        "Upload a PDF term sheet from the Artemis Deal Directory. "
        "The parser will extract structured fields using Claude and "
        "store them in the warehouse."
    )

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        # Save to data/
        save_path = Path(__file__).resolve().parents[1] / "data" / uploaded_file.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(uploaded_file.getvalue())
        st.success(f"Saved: {save_path.name}")

        if st.button("Extract & Store"):
            with st.spinner("Extracting fields with Claude..."):
                try:
                    from catbond.parser import extract_fields_from_pdf

                    bond = extract_fields_from_pdf(save_path)
                    st.json(bond.model_dump(mode="json"))

                    warehouse.insert_bond(bond)
                    st.success(
                        f"Stored {bond.deal_name} in warehouse "
                        f"({warehouse.count()} total bonds)"
                    )
                except Exception as e:
                    st.error(f"Extraction failed: {e}")

    st.divider()
    st.subheader("Manual Entry")
    st.write("Or enter bond data manually:")

    with st.form("manual_entry"):
        col1, col2 = st.columns(2)
        with col1:
            deal_name = st.text_input("Deal Name")
            issuer = st.text_input("Issuer")
            sponsor = st.text_input("Sponsor")
            peril = st.selectbox("Peril", [p.value for p in Peril])
            territory = st.text_input("Territory", value="US")
            trigger = st.selectbox("Trigger Type", [t.value for t in TriggerType])
            size = st.number_input("Size (USD millions)", min_value=0.0, value=100.0)

        with col2:
            attachment = st.number_input("Attachment Prob", min_value=0.0, max_value=1.0, value=0.02, format="%.4f")
            exhaustion = st.number_input("Exhaustion Prob", min_value=0.0, max_value=1.0, value=0.01, format="%.4f")
            el = st.number_input("Expected Loss", min_value=0.0, max_value=1.0, value=0.015, format="%.4f")
            spread = st.number_input("Coupon Spread (bps)", min_value=0.0, value=500.0)
            multiple_val = st.number_input("Multiple", min_value=0.0, value=3.33, format="%.2f")
            issue = st.date_input("Issue Date", value=date.today())
            mat = st.date_input("Maturity", value=date(date.today().year + 3, date.today().month, date.today().day))

        submitted = st.form_submit_button("Add to Warehouse")
        if submitted and deal_name:
            bond = CatBond(
                deal_name=deal_name,
                issuer=issuer,
                sponsor=sponsor,
                peril=peril,
                territory=territory,
                trigger_type=trigger,
                attachment_prob=attachment,
                exhaustion_prob=exhaustion,
                expected_loss=el,
                coupon_spread=spread,
                multiple=multiple_val,
                issue_date=issue,
                maturity=mat,
                size_millions=size,
            )
            warehouse.insert_bond(bond)
            st.success(f"Added {deal_name} ({warehouse.count()} total)")


# ============================================================
# PAGE: Warehouse
# ============================================================
elif page == "Warehouse":
    st.header("Bond Warehouse")

    # Load sample data button
    if SAMPLE_DB_PATH.exists():
        if st.button("Load Sample Data (30 bonds)"):
            sample_wh = Warehouse(db_path=SAMPLE_DB_PATH)
            sample_df = sample_wh.query_all()
            sample_wh.close()
            for _, row in sample_df.iterrows():
                bond = CatBond(
                    deal_name=row["deal_name"],
                    issuer=row["issuer"],
                    sponsor=row["sponsor"],
                    peril=row["peril"],
                    territory=row["territory"],
                    trigger_type=row["trigger_type"],
                    attachment_prob=row["attachment_prob"],
                    exhaustion_prob=row["exhaustion_prob"],
                    expected_loss=row["expected_loss"],
                    coupon_spread=row["coupon_spread"],
                    multiple=row["multiple"],
                    issue_date=row["issue_date"],
                    maturity=row["maturity"],
                    size_millions=row["size_millions"],
                )
                warehouse.insert_bond(bond)
            st.success(f"Loaded sample data. Total bonds: {warehouse.count()}")
            st.rerun()

    count = warehouse.count()
    st.metric("Total Bonds", count)

    if count > 0:
        df = warehouse.query_all()
        st.dataframe(df, use_container_width=True)

        # Filter by peril
        perils = df["peril"].unique().tolist()
        if perils:
            selected_peril = st.selectbox("Filter by peril", ["All"] + perils)
            if selected_peril != "All":
                filtered = warehouse.query_by_peril(selected_peril)
                st.dataframe(filtered, use_container_width=True)

        # Delete bond
        st.divider()
        st.subheader("Delete a Bond")
        del_name = st.selectbox("Select bond to delete", df["deal_name"].tolist())
        if del_name:
            matching = df[df["deal_name"] == del_name]
            if len(matching) > 0:
                del_date = str(matching.iloc[0]["issue_date"])
                if st.button(f"Delete {del_name}"):
                    warehouse.delete_bond(del_name, del_date)
                    st.success(f"Deleted {del_name}")
                    st.rerun()
    else:
        st.info("No bonds in warehouse. Upload a PDF or add manually.")


# ============================================================
# PAGE: Regression
# ============================================================
elif page == "Regression":
    st.header("OLS Regression")
    st.latex(r"\text{multiple} = \beta_0 + \beta_1 \cdot EL_{bps} + \beta_2 \cdot \text{peak\_peril} + \beta_3 \cdot \text{diversifier} + \beta_4 \cdot \text{post\_Ian} + \varepsilon")

    count = warehouse.count()
    if count < 5:
        st.warning(f"Need at least 5 bonds to run regression (currently {count}).")
    else:
        if st.button("Run Regression"):
            df = warehouse.query_all()
            output = run_regression(df)

            st.session_state["regression_output"] = output

            st.subheader("Results")
            st.text(output.summary())

            col1, col2, col3 = st.columns(3)
            col1.metric("R-squared", f"{output.r_squared:.4f}")
            col2.metric("Adj R-squared", f"{output.adj_r_squared:.4f}")
            col3.metric("Observations", output.n_obs)

    if "regression_output" in st.session_state:
        st.subheader("Coefficient Table")
        output = st.session_state["regression_output"]
        coef_df = pd.DataFrame(
            {
                "Coefficient": output.coefficients(),
                "P-value": output.pvalues(),
            }
        )
        st.dataframe(coef_df)


# ============================================================
# PAGE: Calculator
# ============================================================
elif page == "Calculator":
    st.header("Fair-Value Spread Calculator")

    if "regression_output" not in st.session_state:
        st.warning(
            "Run the regression first (Regression page) to enable the calculator."
        )
    else:
        model = st.session_state["regression_output"]

        st.subheader("Input Parameters")
        col1, col2 = st.columns(2)

        with col1:
            calc_el = st.slider(
                "Expected Loss (%)",
                min_value=0.1,
                max_value=15.0,
                value=2.0,
                step=0.1,
            )
            calc_peril = st.selectbox("Peril", [p.value for p in Peril], key="calc_peril")
            calc_trigger = st.selectbox(
                "Trigger Type", [t.value for t in TriggerType], key="calc_trigger"
            )

        with col2:
            calc_peak = st.checkbox("Peak Peril (US HU / US EQ)", value=False)
            calc_diversifier = st.checkbox("Peril Diversifier (non-US)", value=False)
            calc_post_ian = st.checkbox("Post-Ian (after Sep 2022)", value=True)

        if st.button("Calculate Fair Value"):
            # Create a minimal CatBond for the calculator
            dummy_bond = CatBond(
                deal_name="Calculator Input",
                issuer="N/A",
                sponsor="N/A",
                peril=calc_peril,
                territory="US",
                trigger_type=calc_trigger,
                attachment_prob=calc_el / 100 * 1.5,
                exhaustion_prob=calc_el / 100 * 0.5,
                expected_loss=calc_el / 100,
                coupon_spread=0,
                multiple=0,
                issue_date=date.today(),
                maturity=date(date.today().year + 3, date.today().month, date.today().day),
                size_millions=100,
                peak_peril=calc_peak,
                peril_diversifier=calc_diversifier,
                post_ian=calc_post_ian,
            )

            result = fair_value_spread(dummy_bond, model)

            st.subheader("Fair Value")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Predicted Spread", f"{result.predicted_spread:.0f} bps")
            col2.metric("95% CI Lower", f"{result.ci_lower:.0f} bps")
            col3.metric("95% CI Upper", f"{result.ci_upper:.0f} bps")
            col4.metric("Predicted Multiple", f"{result.predicted_multiple:.2f}x")

            # Sensitivity chart
            st.subheader("Spread vs. Expected Loss")
            sens_df = spread_sensitivity(dummy_bond, model)
            st.line_chart(
                sens_df.set_index("el_bps")[
                    ["predicted_spread", "ci_lower", "ci_upper"]
                ],
                use_container_width=True,
            )
