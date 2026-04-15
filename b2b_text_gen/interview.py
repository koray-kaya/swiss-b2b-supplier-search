"""Intent interview: onboard user's company and discover search intent.

Step 2a: Ask for UID/website → check database → crawl if needed → show profile.
Step 2b: Ask what they're looking for → generate HyDE query. (TODO)

Uses the existing collect.py pipeline for company data extraction.
If the company already exists in data/raw/, loads from disk instead of crawling.
"""

import asyncio
import json
from pathlib import Path

from b2b_text_gen.collect import (
    concentrate_content,
    extract_with_llm,
    fetch_zefix,
    format_uid,
    parse_zefix,
    scrape_website,
    strip_uid,
)

# Where pre-crawled company JSONs live
DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def _load_from_database(uid: str) -> dict | None:
    """Check if company already exists in our local database.

    Looks for data/raw/{uid_without_formatting}.json.

    Args:
        uid: Company UID (any format: CHE-123.456.789 or CHE123456789).

    Returns:
        Parsed JSON dict if found, None if not in database.
    """
    clean_uid = strip_uid(uid)
    path = DATA_DIR / f"{clean_uid}.json"

    if not path.exists():
        return None

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _format_zefix(company: dict) -> str:
    """Format ZEFIX registry data for quick display.

    This is shown first while the website is still being crawled,
    giving the user something to read immediately.

    Args:
        company: Parsed ZEFIX dict from parse_zefix().

    Returns:
        Human-readable string with registry basics.
    """
    lines = []
    lines.append(f"  Company:  {company.get('name', 'Unknown')}")

    city = company.get("address_city", "")
    canton = company.get("address_canton", "")
    if city:
        lines.append(f"  Location: {city}, {canton}")

    legal_form = company.get("legal_form", "")
    if legal_form:
        lines.append(f"  Legal form: {legal_form}")

    reg_date = company.get("registration_date", "")
    if reg_date:
        lines.append(f"  Registered: {reg_date}")

    purpose = company.get("purpose", "")
    if purpose:
        display = purpose[:200] + "..." if len(purpose) > 200 else purpose
        lines.append(f"  Purpose:  {display}")

    return "\n".join(lines)


def _format_profile(result: dict) -> str:
    """Format full extracted company data for display to the user.

    Includes both ZEFIX basics and LLM-extracted details
    (products, customers, technologies, certifications).

    Args:
        result: Dict with 'company' and 'extraction' keys
                (from process_company or loaded from JSON).

    Returns:
        Human-readable summary string.
    """
    company = result.get("company", {})
    extraction = result.get("extraction") or {}

    lines = []

    # Company basics
    name = company.get("name", "Unknown")
    city = company.get("address_city", "")
    canton = company.get("address_canton", "")
    location = f"{city}, {canton}" if city else ""
    lines.append(f"  Company:  {name}")
    if location:
        lines.append(f"  Location: {location}")

    purpose = company.get("purpose", "")
    if purpose:
        display = purpose[:200] + "..." if len(purpose) > 200 else purpose
        lines.append(f"  Purpose:  {display}")

    # Products & Services
    products = extraction.get("products_services", [])
    if products:
        lines.append(f"\n  Products & Services ({len(products)}):")
        for p in products[:8]:
            name_p = p.get("name", "?")
            desc = p.get("description", "")
            if desc:
                lines.append(f"    - {name_p}: {desc[:80]}")
            else:
                lines.append(f"    - {name_p}")
        if len(products) > 8:
            lines.append(f"    ... and {len(products) - 8} more")

    # Target Customers
    customers = extraction.get("target_customers", [])
    if customers:
        segments = [c.get("segment", "?") for c in customers[:5]]
        lines.append(f"\n  Target Customers: {', '.join(segments)}")

    # Technologies
    techs = extraction.get("technologies", [])
    if techs:
        lines.append(f"  Technologies: {', '.join(techs[:6])}")

    # Certifications
    certs = extraction.get("certifications", [])
    if certs:
        lines.append(f"  Certifications: {', '.join(certs[:5])}")

    # Confidence
    confidence = extraction.get("confidence", "?")
    lines.append(f"\n  Confidence: {confidence}")

    return "\n".join(lines)


async def onboard_company() -> dict:
    """Interactive onboarding: ask for UID/website, load or crawl, show profile.

    Flow for database hit:
        1. Ask for UID → found in data/raw/ → show full profile instantly

    Flow for new company (progressive disclosure):
        1. Ask for UID → not found
        2. Ask for website
        3. Fetch ZEFIX (fast, ~1s) → show registry info immediately
        4. Crawl website + LLM extraction (slow, ~30-60s) → show full profile
        5. Ask if they want to add or correct anything

    Returns:
        Full company result dict, with optional 'user_additions' key.
    """
    print("=" * 60)
    print("  B2B Supplier Discovery — Company Onboarding")
    print("=" * 60)
    print()

    # Step 1: Ask for UID
    uid = input("Enter your company UID (e.g. CHE-123.456.789): ").strip()
    if not uid:
        print("No UID provided. Exiting.")
        return {}

    # Step 2: Check database first
    result = _load_from_database(uid)

    if result and result.get("extraction"):
        # Found in database — show full profile instantly
        name = result.get("company", {}).get("name", uid)
        print(f"\nFound in database: {name}")

    else:
        # Not in database — progressive disclosure pipeline
        print("\nCompany not in database. I'll analyze it from the web.")
        website = input("Enter company website (e.g. https://example.com): ").strip()
        if not website:
            print("No website provided. Exiting.")
            return {}

        if not website.startswith("http"):
            website = f"https://{website}"

        uid = format_uid(uid)

        # Phase 1: ZEFIX (fast — ~1 second)
        print("\nSearching commercial registry...")
        zefix_raw = fetch_zefix(uid)

        if zefix_raw:
            company = parse_zefix(zefix_raw, uid, website)
            print(f"\n{'─' * 60}")
            print("  Registry data (ZEFIX):")
            print(f"{'─' * 60}")
            print(_format_zefix(company))
        else:
            company = {"uid": uid, "name": uid, "website_url": website}
            print("  Registry lookup failed, continuing with website...")

        # Phase 2: Web crawl + LLM extraction (slow — ~30-60 seconds)
        print("\n  Now crawling your website...")
        pages = await scrape_website(website, uid)
        print(f"  {len(pages)} pages collected.")

        print("  Extracting business profile with AI...")
        content = concentrate_content(pages)
        extraction = extract_with_llm(company, content)

        # Build the full result (same structure as process_company output)
        result = {
            "uid": uid,
            "website": website,
            "company": company,
            "extraction": extraction,
            "pages_scraped": len(pages),
            "content_chars": len(content),
        }

    # Step 3: Show full profile
    if not result or not result.get("extraction"):
        print("\nCould not extract company information. Please try again.")
        return result or {}

    print(f"\n{'=' * 60}")
    print("  Here's what I found about your company:")
    print(f"{'=' * 60}\n")
    print(_format_profile(result))

    # Step 4: Ask for corrections / additions
    print(f"\n{'─' * 60}")
    additions = input(
        "Want to add or correct anything? (press Enter to skip): "
    ).strip()

    if additions:
        result["user_additions"] = additions
        print("Noted! I'll include that in the search.\n")
    else:
        result["user_additions"] = ""
        print("Great, moving on.\n")

    return result


# --- Entry point for testing ---


async def _main() -> None:
    """Run onboarding interactively for testing."""
    result = await onboard_company()
    if result and result.get("extraction"):
        print(f"\n{'=' * 60}")
        print("Onboarding complete!")
        name = result.get("company", {}).get("name", "?")
        print(f"Company: {name}")
        if result.get("user_additions"):
            print(f"User additions: {result['user_additions']}")


if __name__ == "__main__":
    asyncio.run(_main())
