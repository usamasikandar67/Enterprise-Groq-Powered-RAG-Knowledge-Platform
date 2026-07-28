import os
import fitz
import pytest
from app.services.pdf_processor import PDFProcessor
from app.core.exceptions import PDFProcessingError


def test_pdf_processor_valid_pdf(tmp_path):
    """Test PDFProcessor successfully extracts page text from a valid PDF."""
    pdf_path = str(tmp_path / "test.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Hello world from RAG pipeline testing!")
    doc.save(pdf_path)
    doc.close()

    processor = PDFProcessor()
    result = processor.process_pdf(pdf_path)

    assert result["total_pages"] == 1
    assert result["filename"] == "test.pdf"
    assert len(result["pages"]) == 1
    assert "Hello world" in result["pages"][0]["text"]


def test_pdf_processor_missing_file():
    """Test PDFProcessor raises PDFProcessingError when file does not exist."""
    processor = PDFProcessor()
    with pytest.raises(PDFProcessingError):
        processor.process_pdf("/non/existent/path/document.pdf")
