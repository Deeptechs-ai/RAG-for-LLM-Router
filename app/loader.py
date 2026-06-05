"""Document loading. PDFs are extracted with PyMuPDF; .txt/.md read as-is."""

import logging
from pathlib import Path

import pymupdf  # PyMuPDF

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def extract_pdf_text(path: str | Path) -> str:
    """Extract plain text from every page of a PDF using PyMuPDF."""
    doc = pymupdf.open(path)
    try:
        return "\n\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


def load_file(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {path.suffix}")


def load_documents(data_dir: str | Path) -> list[tuple[str, str]]:
    """Load every supported file under ``data_dir`` recursively.

    Returns a list of ``(text, source_name)`` tuples.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        logger.warning("Data directory does not exist: %s", data_dir)
        return []

    documents: list[tuple[str, str]] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            text = load_file(path)
        except Exception as exc:  # noqa: BLE001 - report and skip bad files
            logger.warning("Failed to load %s: %s", path, exc)
            continue
        if text.strip():
            documents.append((text, path.name))
            logger.info("Loaded %s (%d chars)", path.name, len(text))
    return documents
