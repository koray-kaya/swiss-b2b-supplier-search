"""Batch collection runner with progress tracking and resume support.

Processes companies from data/selected_companies.json, tracks status in
data/collection_status.json. Can be stopped and restarted safely —
already-processed companies are skipped.

Usage:
    python scripts/run_collection.py              # process all pending
    python scripts/run_collection.py --limit 50   # process next 50
    python scripts/run_collection.py --status      # show progress summary

Status tracking:
    data/collection_status.json — per-company status:
    - "pending"    → not yet processed
    - "success"    → data collected, JSON saved
    - "zefix_fail" → ZEFIX lookup failed (data saved without ZEFIX metadata)
    - "scrape_fail"→ website scraping failed
    - "llm_fail"   → LLM extraction failed (data saved without extraction)
    - "error"      → unexpected error (with error message)
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

SELECTED_PATH = Path("data/selected_companies.json")
STATUS_PATH = Path("data/collection_status.json")
DATA_DIR = Path("data/raw")


def load_status() -> dict:
    """Load collection status tracker. Creates if missing."""
    if STATUS_PATH.exists():
        with open(STATUS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_status(status: dict) -> None:
    """Save collection status tracker."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def init_status() -> dict:
    """Initialize status from selected companies list."""
    with open(SELECTED_PATH, encoding="utf-8") as f:
        companies = json.load(f)

    status = load_status()

    # Add new companies, keep existing statuses
    for c in companies:
        uid = c["uid"]
        if uid not in status:
            status[uid] = {
                "status": "pending",
                "website": c.get("website", ""),
                "name": c.get("search_hints", c.get("name", uid)),
                "sector": c.get("sector", "Unknown"),
                "updated_at": None,
            }

    save_status(status)
    return status


def print_status_summary(status: dict) -> None:
    """Print human-readable progress summary."""
    counts = Counter(v["status"] for v in status.values())
    total = len(status)
    done = counts.get("success", 0) + counts.get("zefix_fail", 0) + counts.get("llm_fail", 0)

    print(f"\n{'=' * 50}")
    print(f"Collection Progress: {done}/{total} ({done/total*100:.0f}%)")
    print(f"{'=' * 50}")
    for s in ["success", "zefix_fail", "llm_fail", "scrape_fail", "error", "pending"]:
        n = counts.get(s, 0)
        bar = "█" * (n * 30 // max(total, 1))
        print(f"  {s:12s} {n:4d}  {bar}")
    print()

    # Sector breakdown for completed
    if done > 0:
        sector_counts = Counter(
            v["sector"]
            for v in status.values()
            if v["status"] in ("success", "zefix_fail", "llm_fail")
        )
        print("Sectors collected:")
        for sector, n in sector_counts.most_common():
            print(f"  {sector}: {n}")


async def process_one(uid: str, website: str, status: dict) -> None:
    """Process one company and update status tracker."""
    from b2b_text_gen.collect import (
        format_uid,
        strip_uid,
        fetch_zefix,
        parse_zefix,
        scrape_website,
        concentrate_content,
        extract_with_llm,
    )

    entry = status[uid]
    formatted_uid = format_uid(uid)
    now = datetime.now(timezone.utc).isoformat()

    try:
        # 1. ZEFIX
        zefix_raw = fetch_zefix(formatted_uid)
        if zefix_raw:
            company = parse_zefix(zefix_raw, formatted_uid, website)
        else:
            company = {
                "uid": formatted_uid,
                "name": entry.get("name", uid),
                "website_url": website,
            }
            entry["status"] = "zefix_fail"

        # 2. Scrape
        pages = await scrape_website(website, formatted_uid)
        if not pages:
            entry["status"] = "scrape_fail"
            entry["updated_at"] = now
            save_status(status)
            return

        # 3. Concentrate
        content = concentrate_content(pages)

        # 4. LLM extraction
        extraction = extract_with_llm(company, content)
        if not extraction:
            if entry["status"] != "zefix_fail":
                entry["status"] = "llm_fail"

        # Save result JSON
        result = {
            "uid": formatted_uid,
            "website": website,
            "company": company,
            "extraction": extraction,
            "pages_scraped": len(pages),
            "content_chars": len(content),
        }

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / f"{strip_uid(uid)}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # Update status
        if entry["status"] not in ("zefix_fail", "llm_fail"):
            entry["status"] = "success"
        entry["company_name"] = company.get("name", uid)
        entry["pages_scraped"] = len(pages)
        entry["products_count"] = (
            len(extraction.get("products_services", []))
            if extraction
            else 0
        )
        entry["updated_at"] = now

    except Exception as e:
        entry["status"] = "error"
        entry["error"] = str(e)
        entry["updated_at"] = now

    save_status(status)


async def run_collection(limit: int | None = None) -> None:
    """Process pending companies with progress tracking."""
    status = init_status()

    # Get pending companies
    pending = [
        (uid, info["website"])
        for uid, info in status.items()
        if info["status"] == "pending"
    ]

    if not pending:
        print("No pending companies to process.")
        print_status_summary(status)
        return

    if limit:
        pending = pending[:limit]

    print(f"Processing {len(pending)} companies...")
    print_status_summary(status)

    for i, (uid, website) in enumerate(pending):
        name = status[uid].get("name", uid)[:40]
        print(f"\n[{i+1}/{len(pending)}] {name} ({uid})")

        await process_one(uid, website, status)

        s = status[uid]["status"]
        print(f"  → {s}")

        # Brief summary every 10 companies
        if (i + 1) % 10 == 0:
            print_status_summary(status)

        # Rate limiting
        if i < len(pending) - 1:
            time.sleep(0.5)

    print_status_summary(status)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run batch collection")
    parser.add_argument("--limit", type=int, help="Max companies to process")
    parser.add_argument(
        "--status", action="store_true", help="Show progress summary only"
    )
    args = parser.parse_args()

    if args.status:
        status = load_status()
        if not status:
            print("No status file yet. Run select_companies.py first.")
        else:
            print_status_summary(status)
    else:
        asyncio.run(run_collection(limit=args.limit))
