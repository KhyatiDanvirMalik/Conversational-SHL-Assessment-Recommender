"""
Validates app/data/catalog.json before it's trusted as ground truth:
  - required fields present (name, link, entity_id)
  - no duplicate URLs or entity_ids
  - optionally, that every URL actually resolves (network check, slow --
    off by default; enable with --check-links)

Usage:
    python scripts/validate_catalog.py
    python scripts/validate_catalog.py --check-links
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE_DIR / "app" / "data" / "catalog.json"

REQUIRED_FIELDS = ["entity_id", "name", "link"]


def load_catalog() -> List[Dict[str, Any]]:
    if not CATALOG_PATH.exists():
        print(f"ERROR: {CATALOG_PATH} not found. Run scripts/scrape_catalog.py first.")
        sys.exit(1)
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def check_required_fields(catalog: List[Dict[str, Any]]) -> List[str]:
    errors = []
    for i, entry in enumerate(catalog):
        for field in REQUIRED_FIELDS:
            if not entry.get(field):
                errors.append(f"entry #{i} missing required field '{field}': {entry.get('name', '<no name>')}")
    return errors


def check_duplicates(catalog: List[Dict[str, Any]]) -> List[str]:
    errors = []
    url_counts = Counter(e["link"] for e in catalog if e.get("link"))
    for url, count in url_counts.items():
        if count > 1:
            errors.append(f"duplicate URL ({count}x): {url}")

    id_counts = Counter(e["entity_id"] for e in catalog if e.get("entity_id"))
    for eid, count in id_counts.items():
        if count > 1:
            errors.append(f"duplicate entity_id ({count}x): {eid}")
    return errors


def check_links_resolve(catalog: List[Dict[str, Any]]) -> List[str]:
    import requests

    errors = []
    for entry in catalog:
        url = entry.get("link")
        try:
            resp = requests.head(url, timeout=10, allow_redirects=True)
            if resp.status_code >= 400:
                # some sites reject HEAD; retry with GET
                resp = requests.get(url, timeout=10, allow_redirects=True)
            if resp.status_code >= 400:
                errors.append(f"dead link ({resp.status_code}): {url}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"link check failed for {url}: {exc}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-links", action="store_true", help="Also verify every URL resolves (slow, network-bound)")
    args = parser.parse_args()

    catalog = load_catalog()
    print(f"Loaded {len(catalog)} catalog entries from {CATALOG_PATH}")

    all_errors: List[str] = []
    all_errors += check_required_fields(catalog)
    all_errors += check_duplicates(catalog)
    if args.check_links:
        print("Checking that every URL resolves (this may take a while)...")
        all_errors += check_links_resolve(catalog)

    if all_errors:
        print(f"\nFAILED validation with {len(all_errors)} issue(s):")
        for e in all_errors[:200]:
            print(f"  - {e}")
        sys.exit(1)

    print("Catalog validation passed: no missing fields, no duplicate URLs/ids.")


if __name__ == "__main__":
    main()
