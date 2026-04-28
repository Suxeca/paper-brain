"""
PDF text extraction using PyMuPDF (fitz).
"""

import logging
import os
from typing import List, Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def extract_text(pdf_path: str, max_pages: Optional[int] = None) -> str:
    """
    Extract all text from a PDF file.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: Optional limit on the number of pages to process.

    Returns:
        Extracted text as a single string.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the PDF contains no extractable text.
        RuntimeError: If PyMuPDF fails to open the document.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError(f"Not a PDF file: {pdf_path}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF {pdf_path}: {e}")

    pages_to_read = min(len(doc), max_pages) if max_pages else len(doc)

    chunks: List[str] = []
    for i in range(pages_to_read):
        page = doc[i]
        text = page.get_text("text")
        if text and text.strip():
            chunks.append(f"[Page {i+1}]\n{text.strip()}")

    doc.close()

    full_text = "\n\n".join(chunks)

    if not full_text.strip():
        raise ValueError(
            f"No extractable text found in {pdf_path}. "
            "The PDF may be scanned-image-only."
        )

    logger.info(
        f"Extracted {len(full_text)} characters from {pages_to_read} "
        f"pages of {os.path.basename(pdf_path)}"
    )
    return full_text


def extract_text_safe(pdf_path: str, max_pages: Optional[int] = None) -> str:
    """
    Safe wrapper around extract_text that returns a descriptive message on failure.
    """
    try:
        return extract_text(pdf_path, max_pages)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        logger.error(f"PDF extraction failed for {pdf_path}: {e}")
        return f"[ERROR: {e}]"