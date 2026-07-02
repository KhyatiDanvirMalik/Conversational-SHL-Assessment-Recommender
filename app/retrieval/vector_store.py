"""
Loads the persisted TF-IDF index and exposes a simple similarity search.

This is intentionally a local, in-process, zero-network component so that
retrieval never contributes meaningfully to the 30-second per-call budget.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
from sklearn.metrics.pairwise import cosine_similarity

from app.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, index_dir: Path | None = None):
        settings = get_settings()
        self.index_dir = index_dir or settings.index_abs_dir
        self.vectorizer = None
        self.matrix = None
        self.metadata: List[Dict[str, Any]] = []
        self._loaded = False

    def load(self) -> None:
        vec_path = self.index_dir / "vectorizer.pkl"
        mat_path = self.index_dir / "tfidf_matrix.pkl"
        meta_path = self.index_dir / "metadata.json"

        if not (vec_path.exists() and mat_path.exists() and meta_path.exists()):
            raise FileNotFoundError(
                f"Index not found in {self.index_dir}. Run `python scripts/build_index.py` first."
            )

        self.vectorizer = joblib.load(vec_path)
        self.matrix = joblib.load(mat_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self._loaded = True
        logger.info("Loaded vector store: %d entries", len(self.metadata))

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def search(self, query: str, top_k: int = 30) -> List[Tuple[Dict[str, Any], float]]:
        """Returns [(catalog_entry, similarity_score), ...] sorted descending."""
        self.ensure_loaded()
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix).flatten()
        top_indices = sims.argsort()[::-1][:top_k]
        results = [(self.metadata[i], float(sims[i])) for i in top_indices if sims[i] > 0]
        return results


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
