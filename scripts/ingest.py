"""Ingest documents from a directory (default: ./data) into Weaviate Cloud.

PDFs are extracted with PyMuPDF, .txt/.md are read as-is, then chunked with
LangChain and embedded locally before being stored.

Usage:
    uv run python -m scripts.ingest            # ingests ./data
    uv run python -m scripts.ingest path/to/dir
"""

import logging
import sys

from app.loader import load_documents
from app.vectorstore import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest")


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    documents = load_documents(data_dir)
    if not documents:
        print(f"No supported documents (.pdf/.txt/.md) found in '{data_dir}'.")
        return

    store = VectorStore()
    try:
        total = 0
        for text, source in documents:
            count = store.add_text(text, source)
            print(f"  {source}: {count} chunks")
            total += count
        print(
            f"\nIngested {total} chunks from {len(documents)} document(s). "
            f"Collection '{store.collection_name}' now holds {store.count()} objects."
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
