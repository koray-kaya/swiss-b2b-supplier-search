"""Select diverse companies from the 1,487 pool for data collection.

Classifies companies into sector buckets using search_hints keywords,
then samples evenly across sectors for maximum diversity.

Usage:
    python scripts/select_companies.py --count 250
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

POOL_PATH = Path(
    "st_gallen_verified_companies/st_gallen_pilot_companies.json"
)

OUTPUT_PATH = Path("data/selected_companies.json")

# Keyword → sector mapping (German + English)
SECTOR_KEYWORDS: dict[str, list[str]] = {
    "Manufacturing": [
        "herstellung", "produktion", "fertigung", "manufacturing",
        "fabrik", "factory", "werkzeug", "tool", "maschine", "machine",
        "metall", "metal", "kunststoff", "plastic", "holz", "wood",
        "textil", "textile", "verpackung", "packaging",
    ],
    "IT_Software": [
        "software", "informatik", "digital", "internet", "web",
        "cloud", "data", "cyber", "erp", "crm", "app", "tech",
        "it-", "edv", "programmier", "hosting",
    ],
    "Construction": [
        "bau", "construction", "immobilien", "real estate",
        "architektur", "architect", "elektro", "electric",
        "sanitär", "heizung", "heating", "renovation",
        "tiefbau", "hochbau", "gebäude", "building",
    ],
    "Food_Agriculture": [
        "lebensmittel", "food", "gastro", "restaurant", "hotel",
        "bäckerei", "bakery", "metzgerei", "butcher", "wein", "wine",
        "bio", "organic", "landwirt", "agri", "farm",
    ],
    "Health_Pharma": [
        "gesundheit", "health", "medizin", "medical", "pharma",
        "dental", "optik", "optic", "therapie", "therapy",
        "pflege", "care", "spital", "hospital", "praxis",
    ],
    "Logistics_Trade": [
        "transport", "logistik", "logistics", "spedition",
        "handel", "trade", "import", "export", "grosshandel",
        "wholesale", "lager", "warehouse", "versand", "shipping",
    ],
    "Professional_Services": [
        "beratung", "consulting", "treuhand", "trust",
        "rechtsanw", "lawyer", "anwalt", "revision", "audit",
        "versicherung", "insurance", "finanz", "finance",
        "marketing", "werbung", "advertising", "kommunikation",
    ],
    "Engineering": [
        "ingenieur", "engineer", "planung", "planning",
        "automation", "robotik", "robot", "messtechnik",
        "measurement", "sensor", "steuerung", "control",
    ],
}


def classify_company(company: dict) -> str:
    """Classify a company into a sector based on search_hints and name."""
    text = (
        (company.get("search_hints") or "") + " " + (company.get("name") or "")
    ).lower()

    scores: dict[str, int] = defaultdict(int)
    for sector, keywords in SECTOR_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                scores[sector] += 1

    if scores:
        return max(scores, key=scores.get)
    return "Other"


def select_companies(count: int = 250, seed: int = 42) -> list[dict]:
    """Select diverse companies from the pool.

    Args:
        count: Target number of companies to select.
        seed: Random seed for reproducibility.

    Returns:
        List of selected company dicts with added 'sector' field.
    """
    random.seed(seed)

    with open(POOL_PATH, encoding="utf-8") as f:
        pool = json.load(f)

    # Classify all companies
    for c in pool:
        c["sector"] = classify_company(c)

    # Group by sector
    by_sector: dict[str, list[dict]] = defaultdict(list)
    for c in pool:
        by_sector[c["sector"]].append(c)

    print(f"Pool: {len(pool)} companies across {len(by_sector)} sectors")
    for sector, companies in sorted(by_sector.items()):
        print(f"  {sector}: {len(companies)}")

    # Sample evenly across sectors, then fill remaining from largest sectors
    per_sector = count // len(by_sector)
    selected = []

    for sector, companies in by_sector.items():
        random.shuffle(companies)
        take = min(per_sector, len(companies))
        selected.extend(companies[:take])

    # Fill remaining slots from sectors with leftover companies
    remaining = count - len(selected)
    if remaining > 0:
        selected_uids = {c["uid"] for c in selected}
        leftovers = [c for c in pool if c["uid"] not in selected_uids]
        random.shuffle(leftovers)
        selected.extend(leftovers[:remaining])

    print(f"\nSelected: {len(selected)} companies")
    sector_counts = defaultdict(int)
    for c in selected:
        sector_counts[c["sector"]] += 1
    for sector, n in sorted(sector_counts.items()):
        print(f"  {sector}: {n}")

    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select companies for collection")
    parser.add_argument("--count", type=int, default=250, help="Number of companies")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    selected = select_companies(count=args.count, seed=args.seed)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {OUTPUT_PATH}")
