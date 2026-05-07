"""Tests for catbond.parser."""

from unittest.mock import MagicMock, patch

import pytest

from catbond.parser import extract_text_from_pdf


class TestExtractTextFromPdf:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/path.pdf")

    @patch("catbond.parser.pdfplumber")
    def test_empty_pdf(self, mock_pdfplumber, tmp_path):
        pdf_path = tmp_path / "empty.pdf"
        pdf_path.touch()

        mock_pdf = MagicMock()
        mock_pdf.pages = [MagicMock(extract_text=MagicMock(return_value=None))]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        with pytest.raises(ValueError, match="No extractable text"):
            extract_text_from_pdf(pdf_path)

    @patch("catbond.parser.pdfplumber")
    def test_text_extraction(self, mock_pdfplumber, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.touch()

        page1 = MagicMock()
        page1.extract_text.return_value = "Page 1 content"
        page2 = MagicMock()
        page2.extract_text.return_value = "Page 2 content"

        mock_pdf = MagicMock()
        mock_pdf.pages = [page1, page2]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        text = extract_text_from_pdf(pdf_path)
        assert "Page 1 content" in text
        assert "Page 2 content" in text


class TestExtractFieldsWithClaude:
    """Integration tests — skipped unless ANTHROPIC_API_KEY is set."""

    @pytest.mark.skip(reason="Requires API key and real PDF")
    def test_full_pipeline(self):
        pass
