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
    parts.append(f"{name} requires the following products and services from suppliers:")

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
                    f"High-quality raw materials, {', '.join([f'{p} components' for p in product_names])}, {', '.join([f'{p} manufacturing equipment' for p in product_names])}, and {', '.join([f'{p} production services' for p in product_names])}. "
                    f"Additionally, {name} requires product design, testing, and quality control services for {', '.join(product_names)}."
                )
            if categories:
                parts.append(
                    f"Products and services related to {', '.join(categories)} solutions, equipment, consulting, maintenance, training, support, and repair services."
                )

        # From technologies → infer equipment and service needs
        techs = extraction.get("technologies") or []
        if techs:
            parts.append(
                f"Equipment, maintenance, and technical services for {', '.join(techs[:6])}, including {', '.join([f'{t} support' for t in techs[:6]])}, {', '.join([f'{t} maintenance' for t in techs[:6]])}, and {', '.join([f'{t} repair' for t in techs[:6]])}."
            )

        # From customer segments → infer delivery and packaging needs
        tc = extraction.get("target_customers") or []
        if tc:
            segs = [t["segment"] for t in tc[:4] if t.get("segment")]
            if segs:
                parts.append(
                    f"Packaging, logistics, and delivery services for clients in the {', '.join(segs)} sector, industry, market, region, transportation, and warehousing."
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
                f"Quality and compliance services: {', '.join([f'{c} certification' for c in certs[:4]])}, {', '.join([f'{c} auditing' for c in certs[:4]])}, {', '.join([f'{c} consulting' for c in certs[:4]])}, and {', '.join([f'{c} training' for c in certs[:4]])}."
            )

    # Restructure the text for better embedding model understanding
    if len(parts) > 1:
        return "passage: " + parts[0] + ". " + name + " demands " + "; ".join([p for p in parts[1:] if p.strip() != ""])
    else:
        return "passage: " + parts[0]