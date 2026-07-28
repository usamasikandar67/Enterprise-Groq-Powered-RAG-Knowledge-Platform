import os
import fitz  # PyMuPDF
from typing import List, Dict, Any
from app.core.exceptions import PDFProcessingError
from app.core.logging_config import logger


class PDFProcessor:
    """
    Service for extracting text and metadata from PDF files using PyMuPDF (fitz).
    Handles encrypted, corrupted, empty, or unextractable PDF pages.
    """

    def process_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extract page text and document metadata from a PDF file.

        Args:
            file_path: Path to the PDF file on disk.

        Returns:
            Dict containing 'filename', 'total_pages', 'metadata', and 'pages' list.
        """
        if not os.path.exists(file_path):
            raise PDFProcessingError(f"PDF file not found at path: {file_path}")

        try:
            doc = fitz.open(file_path)
        except Exception as e:
            logger.error(f"Failed to open PDF file {file_path}: {str(e)}")
            raise PDFProcessingError(f"Corrupted or invalid PDF file: {str(e)}") from e

        if doc.is_encrypted:
            # Try to authenticate with empty password
            if not doc.authenticate(""):
                doc.close()
                raise PDFProcessingError(f"PDF file {file_path} is encrypted and password protected.")

        pages_data: List[Dict[str, Any]] = []
        total_pages = len(doc)

        for page_num in range(total_pages):
            try:
                page = doc.load_page(page_num)
                text = page.get_text("text") or ""
                clean_text = text.strip()

                if not clean_text:
                    logger.warning(f"Page {page_num + 1} of {file_path} is empty or unextractable (scanned/image-only).")

                pages_data.append({
                    "page_number": page_num + 1,
                    "text": clean_text
                })
            except Exception as page_err:
                logger.error(f"Error processing page {page_num + 1} of {file_path}: {str(page_err)}")
                pages_data.append({
                    "page_number": page_num + 1,
                    "text": ""
                })

        doc_metadata = doc.metadata or {}
        doc.close()

        logger.info(f"Processed PDF '{os.path.basename(file_path)}': {total_pages} pages extracted.")

        return {
            "filename": os.path.basename(file_path),
            "total_pages": total_pages,
            "metadata": doc_metadata,
            "pages": pages_data
        }
