"""
Normalizes the SHL product catalog into app/data/catalog_raw.json
(untouched dump) and app/data/catalog.json (cleaned, canonical -- the
single source of truth for URLs used throughout the app).

NOTE ON SOURCE DATA: this script originally tried to pull the catalog
from a live "mirror" URL. That URL did not resolve -- it was never a
real, reachable data source, so the fetch would fail every time and
the app would silently run with no catalog / no index / no
recommendations (schema-valid empty responses, no visible error).

SHL supplies the catalog directly as a JSON file alongside the
assignment. This script now reads that file from disk instead of
hitting the network. Point --source-file at wherever you saved it
(default: app/data/shl_product_catalog.json).

The provided file is pre-scrape-cleaned but NOT yet filtered to
"Individual Test Solutions" scope (it still contains ~8 Pre-packaged
Job Solutions, e.g. "Entry Level Cashier Solution") and has no
single-letter test_type code field yet -- that's still done below by
clean_and_filter()/clean_entry(), unchanged.

Also note: some description fields in the source file contain raw
control characters (literal newlines) inside JSON strings. json.load()
with default strict=True rejects these, so we parse with strict=False
below -- this is not a formatting choice, the real file needs it.

Usage:
    python scripts/scrape_catalog.py
    python scripts/scrape_catalog.py --source-file path/to/shl_product_catalog.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_FILE = BASE_DIR / "app" / "data" / "shl_product_catalog.json"
RAW_PATH = BASE_DIR / "app" / "data" / "catalog_raw.json"
CLEAN_PATH = BASE_DIR / "app" / "data" / "catalog.json"

# SHL's public catalog legend, used to turn the free-text `keys` category
# names into the single-letter test_type codes shown on shl.com and used
# throughout the sample conversation traces (e.g. "P", "K", "C, K").
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# Heuristic used to exclude Pre-packaged Job Solutions (out of scope per
# the assignment: "restricted to Individual Test Solutions only"). The
# source mirror does not expose an explicit solution-type field, so we
# approximate SHL's own site taxonomy with TWO signals, validated by hand
# against real catalog entries:
#   1. The product name contains the word "Solution" (catches most cases,
#      e.g. "Entry Level Cashier Solution", "Customer Service Phone Solution").
#   2. The description contains SHL's own "Precise Fit ... Solution"
#      product-line phrasing. This catches job solutions with abbreviated
#      names that DON'T contain the word "Solution" -- e.g. the real
#      catalog entry "Entry Level Customer Serv-Retail & Contact Center"
#      has no "Solution" in its name, but its description reads "The
#      Precise Fit Entry Level Customer Service Solution (Retail/Contact
#      Center) is for entry-level positions...". Signal (1) alone misses
#      this; signal (2) catches it. Verified against the live catalog
#      before shipping this filter.
# Either signal must ALSO co-occur with >=2 assessment categories (`keys`),
# since job solutions are by definition bundles of several instruments --
# this avoids false-positives on legitimate individual products whose name
# happens to include "solution"-adjacent wording.
# This remains a heuristic, not a ground-truth field -- documented as a
# known limitation in docs/approach_document.md; revisit if SHL exposes an
# explicit type field in the future.
JOB_SOLUTION_NAME_RE = re.compile(r"\bsolution\b", re.IGNORECASE)
JOB_SOLUTION_DESC_RE = re.compile(r"\bprecise fit\b", re.IGNORECASE)
JOB_SOLUTION_MIN_KEY_CATEGORIES = 2


def fetch_catalog(source_file: Path) -> List[Dict[str, Any]]:
    logger.info("Reading catalog from %s", source_file)
    if not source_file.exists():
        raise FileNotFoundError(
            f"Source catalog file not found at {source_file}. Copy the "
            f"shl_product_catalog.json SHL gave you into app/data/, or "
            f"pass --source-file <path>."
        )
    text = source_file.read_text(encoding="utf-8")
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Source catalog file is not valid JSON even with lenient parsing: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array of catalog entries")
    logger.info("Loaded %d raw entries", len(data))
    return data


def is_job_solution(entry: Dict[str, Any]) -> bool:
    name = entry.get("name", "")
    description = entry.get("description", "")
    keys = entry.get("keys", []) or []
    has_solution_signal = bool(JOB_SOLUTION_NAME_RE.search(name)) or bool(JOB_SOLUTION_DESC_RE.search(description))
    return has_solution_signal and len(keys) >= JOB_SOLUTION_MIN_KEY_CATEGORIES


def to_test_type_code(keys: List[str]) -> str:
    codes = [KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE]
    # de-dupe while preserving order
    seen = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    return ", ".join(seen)


def clean_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    keys = entry.get("keys", []) or []
    return {
        "entity_id": str(entry.get("entity_id", "")).strip(),
        "name": (entry.get("name") or "").strip(),
        "link": (entry.get("link") or "").strip(),
        "description": (entry.get("description") or "").strip(),
        "keys": keys,
        "test_type": to_test_type_code(keys),
        "job_levels": entry.get("job_levels", []) or [],
        "languages": entry.get("languages", []) or [],
        "duration": (entry.get("duration") or "").strip(),
        "remote": (entry.get("remote") or "no").strip().lower(),
        "adaptive": (entry.get("adaptive") or "no").strip().lower(),
        "scraped_at": entry.get("scraped_at", ""),
    }


def clean_and_filter(raw_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned = []
    seen_urls = set()
    skipped_job_solutions = 0
    skipped_bad = 0

    for entry in raw_entries:
        if entry.get("status") and entry["status"] != "ok":
            skipped_bad += 1
            continue
        if not entry.get("name") or not entry.get("link"):
            skipped_bad += 1
            continue
        if is_job_solution(entry):
            skipped_job_solutions += 1
            continue

        clean = clean_entry(entry)
        if clean["link"] in seen_urls:
            continue  # dedupe by URL
        seen_urls.add(clean["link"])
        cleaned.append(clean)

    logger.info(
        "Cleaned catalog: %d kept, %d skipped as job-solutions, %d skipped as bad/incomplete",
        len(cleaned), skipped_job_solutions, skipped_bad,
    )
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-file", type=Path, default=DEFAULT_SOURCE_FILE)
    args = parser.parse_args()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw = fetch_catalog(args.source_file)
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    logger.info("Wrote raw dump -> %s", RAW_PATH)

    cleaned = clean_and_filter(raw)
    with open(CLEAN_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    logger.info("Wrote canonical catalog (%d entries) -> %s", len(cleaned), CLEAN_PATH)


if __name__ == "__main__":
    main()
