"""
Builds a TF-IDF retrieval index over the cleaned catalog.

Design decision: we deliberately use scikit-learn TF-IDF instead of
sentence-transformer embeddings + FAISS/Chroma. Reasons:
  1. No torch/transformers dependency -> avoids the exact memory blowup
     (torch pulling >512MB on Render's free tier) that came up building
     ProspectNet.
  2. The catalog is a few hundred to a few thousand short product
     descriptions -- TF-IDF + cosine similarity is fast, deterministic,
     and "good enough" for keyword-rich queries like job titles, skills,
     and test names, which is exactly what recruiters type.
  3. Zero network calls at inference time (no hosted embedding API),
     which keeps us comfortably under the 30s/call budget.

Run this offline whenever catalog.json changes:
    python scripts/build_index.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import get_settings

logger = logging.getLogger(__name__)


def _doc_text(entry: Dict[str, Any]) -> str:
    """Text blob used for TF-IDF: name gets extra weight via repetition."""
    parts = [
        entry.get("name", ""),
        entry.get("name", ""),  # repeat name so title terms matter more
        entry.get("description", ""),
        " ".join(entry.get("keys", [])),
        " ".join(entry.get("job_levels", [])),
        entry.get("test_type", ""),
    ]
    return " \n ".join(p for p in parts if p)


def build_index(catalog_path: Path | None = None, index_dir: Path | None = None) -> None:
    settings = get_settings()
    catalog_path = catalog_path or settings.catalog_abs_path
    index_dir = index_dir or settings.index_abs_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog: List[Dict[str, Any]] = json.load(f)

    if not catalog:
        raise ValueError(f"Catalog at {catalog_path} is empty. Run scripts/scrape_catalog.py first.")

    documents = [_doc_text(e) for e in catalog]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(documents)

    joblib.dump(vectorizer, index_dir / "vectorizer.pkl")
    joblib.dump(matrix, index_dir / "tfidf_matrix.pkl")

    # id-to-metadata map: row index -> full catalog entry (this IS the
    # grounding source; retriever.py never returns anything not in here)
    with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)

    logger.info("Built TF-IDF index: %d documents, %d features", matrix.shape[0], matrix.shape[1])
    print(f"Indexed {matrix.shape[0]} catalog entries -> {index_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_index()
