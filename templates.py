"""Text generation templates for B2B embedding.

AUTORESEARCH TARGET: This is the ONLY file the optimization agent modifies.
Function signatures are fixed — only the bodies change.

Each company gets two separate texts:
- supply_text: what the company produces and sells
- demand_text: what the company needs to procure to operate
"""


def generate_supply_text(company: dict, extraction: dict | None) -> str:
    """Generate embedding text describing what the company SUPPLIES.

    Args:
        company: ZEFIX metadata (name, legal_form, city, canton, purpose, etc.)
        extraction: LLM-extracted data (products, customers, technologies, etc.)
                    Can be None if extraction failed.

    Returns:
        Embedding-ready text describing the company's supply side.
    """
    parts: list[str] = []

    legal = company.get("legal_form") or "company"
    city = company.get("address_city") or "Switzerland"
    canton = company.get("address_canton") or ""
    location = f"{city}, Canton {canton}" if canton else city
    parts.append(f"{company['name']} is a {legal} based in {location}.")

    purpose = company.get("purpose")
    if purpose and len(purpose) > 20:
        short = (
            purpose[:300].rsplit(" ", 1)[0] + "…"
            if len(purpose) > 300
            else purpose
        )
        parts.append(f"Purpose: {short}")

    if extraction:
        ps = extraction.get("products_services") or []
        if ps:
            items = [p["name"] for p in ps[:8] if p.get("name")]
            if items:
                parts.append(f"Products and services: {', '.join(items)}.")

        tc = extraction.get("target_customers") or []
        if tc:
            segs = [t["segment"] for t in tc[:5] if t.get("segment")]
            if segs:
                parts.append(f"Serves: {', '.join(segs)}.")

        techs = extraction.get("technologies") or []
        if techs:
            parts.append(f"Technologies: {', '.join(techs[:6])}.")

        certs = extraction.get("certifications") or []
        if certs:
            parts.append(f"Certifications: {', '.join(certs[:4])}.")

        kw = extraction.get("keywords") or []
        if kw:
            existing = " ".join(parts).lower()
            unique = [k for k in kw[:15] if k.lower() not in existing]
            if unique[:8]:
                parts.append(f"Keywords: {', '.join(unique[:8])}.")

    return " ".join(parts)


def generate_demand_text(company: dict, extraction: dict | None) -> str:
    """Generate embedding text describing what the company DEMANDS.

    Infers procurement needs from the company's products, technologies,
    and industry context. A packaging company needs raw materials like
    cardboard, adhesives, and printing inks.

    Args:
        company: ZEFIX metadata (name, legal_form, city, canton, purpose, etc.)
        extraction: LLM-extracted data (products, customers, technologies, etc.)
                    Can be None if extraction failed.

    Returns:
        Embedding-ready text describing the company's demand side.
    """
    parts: list[str] = []

    name = company.get("name", "Company")
    parts.append(f"{name} procurement needs:")

    if extraction:
        # Infer demand from what they produce — producers need raw materials
        ps = extraction.get("products_services") or []
        if ps:
            items = [p["name"] for p in ps[:6] if p.get("name")]
            if items:
                parts.append(
                    f"As a producer of {', '.join(items)}, "
                    f"requires raw materials, components, and machinery."
                )

        # Technologies suggest equipment and software needs
        techs = extraction.get("technologies") or []
        if techs:
            parts.append(
                f"Uses {', '.join(techs[:5])}, "
                f"requiring maintenance, upgrades, and technical supplies."
            )

        # Customer segments suggest logistics and packaging needs
        tc = extraction.get("target_customers") or []
        if tc:
            segs = [t["segment"] for t in tc[:4] if t.get("segment")]
            if segs:
                parts.append(
                    f"Serves {', '.join(segs)}, "
                    f"requiring packaging, logistics, and distribution services."
                )

        # Employee range suggests HR and office needs
        emp = extraction.get("employee_range")
        if emp:
            parts.append(f"Company size: {emp} employees.")

    # Fallback: use purpose text
    if len(parts) <= 1:
        purpose = company.get("purpose")
        if purpose and len(purpose) > 20:
            parts.append(f"Operating in: {purpose[:200]}")

    return " ".join(parts)
