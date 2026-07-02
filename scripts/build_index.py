"""
One-off script: catalog.json -> TF-IDF index in app/data/embeddings/.

Run this after scripts/scrape_catalog.py, and any time catalog.json changes:
    python scripts/build_index.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.indexer import build_index  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    build_index()
