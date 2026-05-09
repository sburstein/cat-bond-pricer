# Cat Bond Pricer

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-49%20passed-brightgreen.svg)](tests/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A climate finance tool that parses catastrophe bond term sheets (PDFs from the Artemis Deal Directory), extracts structured fields using Claude, stores them in DuckDB, runs an OLS regression (multiple ~ EL + peak_peril + diversifier + post_Ian), and produces a fair-value spread calculator via Streamlit.

## Setup

```bash
cd cat-bond-pricer
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Set your Anthropic API key for the PDF parser:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

**Run the Streamlit app:**
```bash
streamlit run app/app.py
```

**Run tests:**
```bash
pytest
```

## Architecture

```
src/catbond/
  models.py       Pydantic models (CatBond, FairValueResult, enums)
  parser.py        PDF text extraction + Claude structured extraction
  warehouse.py     DuckDB storage (create, insert, query)
  regression.py    OLS: multiple ~ EL_bps + peak_peril + diversifier + post_Ian
  calculator.py    Fair-value spread prediction with confidence intervals

app/
  app.py           Streamlit UI (Upload, Warehouse, Regression, Calculator)

tests/             pytest suite for models, warehouse, parser, regression
data/              PDFs and DuckDB file (gitignored)
```

## Regression Specification

```
multiple = B0 + B1*EL_bps + B2*peak_peril + B3*peril_diversifier + B4*post_ian + e
```

- **EL_bps**: expected loss in basis points
- **peak_peril**: 1 if US Hurricane or US Earthquake
- **peril_diversifier**: 1 if non-US peril (Europe Windstorm, Japan EQ/Typhoon)
- **post_ian**: 1 if issued after Hurricane Ian (Sep 28, 2022)
