"""
Centralized configuration for the SHL Assessment Recommender.

All tunables (LLM provider, timeouts, turn caps, file paths) live here so
that the rest of the codebase never reads os.environ directly. This makes
it trivial to override behavior in tests (see tests/conftest.py) and keeps
the 8-turn / 30-second contract from the assignment spec in exactly one
place.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (Groq) ---
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"       # used for classify + compose (needs good reasoning)
    groq_model_fast: str = "llama-3.1-8b-instant"     # reserved for cheap fallback / simple tasks

    # --- Retrieval ---
    catalog_path: str = "app/data/catalog.json"
    index_dir: str = "app/data/embeddings"
    embedding_model: str = "tfidf"

    # --- Agent / API limits (must mirror the assignment spec exactly) ---
    max_turns: int = 8                 # includes both user + assistant turns
    llm_timeout_seconds: int = 20       # per individual LLM call
    request_timeout_seconds: int = 28   # whole /chat call budget (< 30s evaluator cap)
    max_recommendations: int = 10       # hard cap on the FINAL recommendations array (assignment: 1-10)
    min_recommendations: int = 1
    retrieval_candidate_k: int = 25     # candidates shown to the composer LLM to choose max_recommendations
                                         # FROM -- kept > max_recommendations on purpose so a single
                                         # keyword-dominant facet (e.g. "Java") can't crowd out a
                                         # smaller-but-relevant facet (e.g. "stakeholders") before the
                                         # composer even gets a chance to see it

    # --- Misc ---
    log_level: str = "INFO"
    environment: str = "development"

    @property
    def catalog_abs_path(self) -> Path:
        p = Path(self.catalog_path)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def index_abs_dir(self) -> Path:
        p = Path(self.index_dir)
        return p if p.is_absolute() else BASE_DIR / p


@lru_cache
def get_settings() -> Settings:
    return Settings()
