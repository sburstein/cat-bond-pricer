"""PDF ingestion and Claude-powered field extraction for cat bond term sheets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import pdfplumber
from anthropic import Anthropic

from catbond.models import CatBond

# Default Claude model for term-sheet extraction. Pinning the version keeps
# extraction results reproducible. To upgrade, change this constant or pass
# `model=...` explicitly to the extraction functions.
DEFAULT_CLAUDE_MODEL = os.environ.get(
    "CAT_BOND_CLAUDE_MODEL", "claude-sonnet-4-20250514"
)

# JSON schema prompt for structured extraction
EXTRACTION_PROMPT = """You are a catastrophe bond analyst. Extract structured data from this cat bond term sheet text.

Return a JSON object with exactly these fields:
{
    "deal_name": "string - the bond/deal name",
    "issuer": "string - SPV issuer name",
    "sponsor": "string - sponsoring insurer or reinsurer",
    "peril": "string - one of: us_hurricane, us_earthquake, europe_windstorm, japan_earthquake, japan_typhoon, us_tornado, multi_peril, wildfire, flood, other",
    "territory": "string - geographic coverage (e.g., US, Japan, EU)",
    "trigger_type": "string - one of: indemnity, parametric, industry_loss, modeled_loss",
    "attachment_prob": "float - attachment probability as decimal (e.g., 0.0234)",
    "exhaustion_prob": "float - exhaustion probability as decimal (e.g., 0.0098)",
    "expected_loss": "float - expected loss as decimal (e.g., 0.0156)",
    "coupon_spread": "float - coupon spread in basis points (e.g., 575)",
    "multiple": "float - spread / expected_loss_bps ratio (e.g., 3.69)",
    "issue_date": "string - YYYY-MM-DD format",
    "maturity": "string - YYYY-MM-DD format",
    "size_millions": "float - issuance size in USD millions"
}

If a field cannot be determined from the text, use your best estimate based on context or standard market conventions. For expected loss, if only the attachment and exhaustion probabilities are given, estimate EL as the midpoint.

Return ONLY the JSON object, no other text."""


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract all text from a PDF using pdfplumber."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text_parts: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    if not text_parts:
        raise ValueError(f"No extractable text found in {pdf_path}")

    return "\n\n".join(text_parts)


def extract_fields_with_claude(
    text: str,
    api_key: Optional[str] = None,
    model: str = DEFAULT_CLAUDE_MODEL,
) -> dict:
    """Send extracted PDF text to Claude for structured field extraction.

    Args:
        text: Raw text extracted from the PDF.
        api_key: Anthropic API key. If None, uses ANTHROPIC_API_KEY env var.
        model: Claude model to use.

    Returns:
        Dictionary of extracted fields.
    """
    client = Anthropic(api_key=api_key)

    message = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"{EXTRACTION_PROMPT}\n\n--- TERM SHEET TEXT ---\n{text}",
            }
        ],
    )

    response_text = message.content[0].text
    # Strip markdown code fences if present
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1])

    return json.loads(response_text)


def extract_fields_from_pdf(
    pdf_path: str | Path,
    api_key: Optional[str] = None,
    model: str = DEFAULT_CLAUDE_MODEL,
) -> CatBond:
    """Full pipeline: PDF → text → Claude extraction → validated CatBond model.

    Args:
        pdf_path: Path to the cat bond term sheet PDF.
        api_key: Anthropic API key (optional, falls back to env var).
        model: Claude model to use for extraction.

    Returns:
        Validated CatBond instance.
    """
    text = extract_text_from_pdf(pdf_path)
    fields = extract_fields_with_claude(text, api_key=api_key, model=model)
    return CatBond(**fields)
