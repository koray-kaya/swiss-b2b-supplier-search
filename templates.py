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

    name = company.get("name", "Company")

    if extraction:
        # Lead with products — this is the core supply signal
        ps = extraction.get("products_services") or []
        if ps:
            items = []
            for p in ps[:10]:
                pname = p.get("name", "")
                pdesc = p.get("description", "")
                if pname and pdesc:
                    items.append(f"{pname}: {pdesc}")
                elif pname:
                    items.append(pname)
            if items:
                parts.append(f"{name} supplies: {'; '.join(items)}.")

        # Customer segments show who they serve
        tc = extraction.get("target_customers") or []
        if tc:
            segs = []
            for t in tc[:6]:
                seg = t.get("segment", "")
                desc = t.get("description", "")
                if seg and desc:
                    segs.append(f"{seg} ({desc})")
                elif seg:
                    segs.append(seg)
            if segs:
                parts.append(f"Serves: {'; '.join(segs)}.")

        # Technologies show capabilities
        techs = extraction.get("technologies") or []
        if techs:
            parts.append(f"Capabilities: {', '.join(techs[:8])}.")

        # Certifications show standards compliance
        certs = extraction.get("certifications") or []
        if certs:
            parts.append(f"Standards: {', '.join(certs[:5])}.")

    # Fallback: ZEFIX purpose
    if not parts:
        purpose = company.get("purpose", "")
        if purpose and len(purpose) > 20:
            parts.append(f"{name}: {purpose[:400]}")
        else:
            parts.append(name)

    return " ".join(parts)


def generate_demand_text(company: dict, extraction: dict | None) -> str:
    """Generate embedding text describing what the company DEMANDS.

    Args:
        company: ZEFIX metadata (name, legal_form, city, canton, purpose, etc.)
        extraction: LLM-extracted data (products, customers, technologies, etc.)
                    Can be None if extraction failed.

    Returns:
        Embedding-ready text describing the company's demand side.
    """
    parts: list[str] = []

    name = company.get("name", "Company")
    parts.append(f"{name} needs the following products and services from suppliers:")

    if extraction:
        # From products → infer input materials and components needed
        ps = extraction.get("products_services") or []
        if ps:
            product_names = [p["name"] for p in ps[:6] if p.get("name")]
            categories = set()
            for p in ps:
                cat = p.get("category", "")
                if cat:
                    categories.add(cat)
            if product_names:
                parts.append(
                    f"Raw materials and components for manufacturing, such as: "
                    f"{', '.join(product_names)}."
                )
            if categories:
                parts.append(
                    f"Products and services related to: {', '.join(categories)}."
                )

        # From technologies → infer equipment and service needs
        techs = extraction.get("technologies") or []
        if techs:
            parts.append(
                f"Equipment, maintenance, and technical services for: "
                f"{', '.join(techs[:6])}."
            )

        # From customer segments → infer delivery and packaging needs
        tc = extraction.get("target_customers") or []
        if tc:
            segs = [t["segment"] for t in tc[:4] if t.get("segment")]
            if segs:
                parts.append(
                    f"Packaging, logistics, and delivery services for clients in: "
                    f"{', '.join(segs)}."
                )

        # From mentioned companies with supplier context
        mentioned = extraction.get("mentioned_companies") or []
        supplier_mentions = [
            m["name"] for m in mentioned
            if m.get("context") == "supplier" and m.get("name")
        ]
        if supplier_mentions:
            parts.append(f"Known suppliers: {', '.join(supplier_mentions)}.")

        # Certifications imply consulting and audit needs
        certs = extraction.get("certifications") or []
        if certs:
            parts.append(
                f"Quality and compliance services: {', '.join(certs[:4])} "
                f"certification, auditing, consulting."
            )

    # Restructure the text for better embedding model understanding
    if len(parts) > 1:
        supply_parts = [part for part in parts if "supplies" in part or "capabilities" in part]
        demand_parts = [part for part in parts if "needs" in part or "procurement" in part]
        if supply_parts and demand_parts:
            return "passage: " + " ".join(supply_parts) + " The company also " + " ".join(demand_parts)
        else:
            return "passage: " + " ".join(parts)
    else:
        return "passage: " + " ".join(parts)