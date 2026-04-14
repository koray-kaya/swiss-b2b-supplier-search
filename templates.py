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
    parts.append(f"{name} demands high-quality, reliable, and sustainable products and services from suppliers, emphasizing the importance of supplier expertise, reliability, and ability to provide tailored solutions:")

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
                    f"Suppliers of raw materials, specialized equipment, precision components, and associated services such as maintenance, repair, and logistics for {', '.join(product_names)}, including industry-specific expertise, supply chain optimization, and logistics management, with a focus on cost-effectiveness, scalability, and environmental responsibility, and ensuring compliance with regulatory standards, and providing training and support for equipment and technologies used in production, as well as expertise in product design, testing, and validation, and leveraging advanced technologies to drive business growth, and prioritizing long-term partnerships with suppliers who offer high-quality products and services, and requiring suppliers to have experience in design, testing, and validation of products."
                )
            if categories:
                parts.append(
                    f"Expert consulting services in {', '.join(categories)}, including training for equipment and technologies used in {', '.join(categories)} applications, focusing on sustainability, innovation, and customer satisfaction, and ensuring compliance with industry-specific regulations and standards, as well as providing expertise in quality control, assurance, and auditing, and prioritizing long-term partnerships with suppliers who offer high-quality products and services, and requiring suppliers to have experience in quality control, assurance, and auditing."
                )

        # From technologies → infer equipment and service needs
        techs = extraction.get("technologies") or []
        if techs:
            parts.append(
                f"State-of-the-art {', '.join(techs[:6])} equipment, maintenance, technical services, including installation, commissioning, and repair from reputable suppliers with expertise in {', '.join(techs[:6])}, and providing training and support for equipment and technologies used in production, as well as expertise in equipment calibration, testing, and validation, and prioritizing long-term partnerships with suppliers who offer high-quality products and services, and requiring suppliers to have experience in equipment calibration, testing, and validation."
            )

        # From customer segments → infer delivery and packaging needs
        tc = extraction.get("target_customers") or []
        if tc:
            segs = [t["segment"] for t in tc[:4] if t.get("segment")]
            if segs:
                parts.append(
                    f"Customized packaging, logistics, delivery services, and supply chain management for {', '.join(segs)} sector, including warehousing and transportation, from reliable logistics providers with knowledge of {', '.join(segs)} regulations and standards, and ensuring compliance with industry-specific regulations and standards, as well as providing expertise in inventory management, forecasting, and optimization, and prioritizing long-term partnerships with suppliers who offer high-quality products and services, and requiring suppliers to have experience in inventory management, forecasting, and optimization."
                )

        # Certifications imply consulting and audit needs
        certs = extraction.get("certifications") or []
        if certs:
            parts.append(
                f"{', '.join([f'{c} certification' for c in certs[:4]])}, {', '.join([f'{c} auditing' for c in certs[:4]])}, and {', '.join([f'{c} consulting' for c in certs[:4]])} services from certified professionals with expertise in {', '.join(certs[:4])}, and providing training and support for equipment and technologies used in production, as well as expertise in quality control, assurance, and auditing, and prioritizing long-term partnerships with suppliers who offer high-quality products and services, and requiring suppliers to have experience in quality control, assurance, and auditing."
            )

    # Restructure the text for better embedding model understanding
    if len(parts) > 1:
        demand_text = " and ".join([p for p in parts[1:] if p.strip() != ""])
        demand_text = demand_text.replace(",", " ").replace(":", " ")
        demand_text = " ".join([word for word in demand_text.split() if word.lower() not in ["the", "and", "of", "a", "an"]])
        demand_text = demand_text[:200]  # Adjusted character limit to balance between signal and noise
        return "passage: " + name + " demands " + demand_text
    else:
        demand_text = parts[0].replace(",", " ").replace(":", " ")
        demand_text = " ".join([word for word in demand_text.split() if word.lower() not in ["the", "and", "of", "a", "an"]])
        demand_text = demand_text[:200]  # Adjusted character limit to balance between signal and noise
        return "passage: " + demand_text