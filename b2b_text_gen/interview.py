"""Intent interview: onboard user's company and discover search intent.

Step 2a: Ask for UID/website → check database → crawl if needed → show profile.
Step 2b: Ask what they're looking for → extract structured intent → generate HyDE.

Uses the existing collect.py pipeline for company data extraction.
If the company already exists in data/raw/, loads from disk instead of crawling.

The intent extraction uses a slot-filling approach (not open-ended conversation):
- LLM extracts structured fields from user's free-text request
- Deterministic code decides if a follow-up question is needed (max 2 turns)
- HyDE generates a hypothetical supplier document for embedding search
"""

import asyncio
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from b2b_text_gen.collect import (
    concentrate_content,
    extract_with_llm,
    fetch_zefix,
    format_uid,
    parse_zefix,
    scrape_website,
    strip_uid,
)

load_dotenv()

# ─── Config ──────────────────────────────────────────────────────────────────

# Where pre-crawled company JSONs live
DATA_DIR = Path(__file__).parent.parent / "data" / "raw"

# LLM for intent extraction + HyDE generation (same CSCS API as collect.py)
LLM_BASE_URL = os.getenv("CSCS_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
LLM_API_KEY = os.getenv("CSCS_API_KEY", "")
LLM_MODEL = os.getenv("CSCS_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

# Intent extraction constraints
MAX_INTENT_TURNS = 2
MIN_CONFIDENCE_TO_PROCEED = 0.7

# Valid query types — each maps to a different kind of supplier search
VALID_QUERY_TYPES = {
    "material_supplier",
    "component_supplier",
    "service_provider",
    "equipment_supplier",
    "consulting_partner",
    "logistics_provider",
    "technology_partner",
}

# ─── Metadata Schema ─────────────────────────────────────────────────────────
# Filterable fields in our company database. The LLM uses this schema to
# separate what should be filtered structurally vs. embedded semantically.
# Distributions help the LLM understand selectivity (rare = useful filter).

METADATA_SCHEMA = {
    "city": {
        "type": "string",
        "description": "Company city. 238 of 252 companies are in St. Gallen.",
        "examples": ["St. Gallen", "Abtwil SG", "Widnau", "Romanshorn"],
        "note": "Filter only if user specifies a SPECIFIC city. "
        "'In Switzerland' = no filter (almost all are Swiss).",
    },
    "canton": {
        "type": "string",
        "description": "Swiss canton code. 241 of 252 are in SG.",
        "examples": ["SG", "TG", "SZ", "SO"],
        "note": "Filter only if user specifies a canton other than SG.",
    },
    "employee_range": {
        "type": "enum",
        "values": ["1-9", "10-49", "50-249", "250+"],
        "distribution": {"1-9": 27, "10-49": 178, "50-249": 37, "250+": 9},
        "note": "User may say '50+ employees' → filter ['50-249', '250+']. "
        "User may say 'large company' → filter ['250+'].",
    },
    "certifications": {
        "type": "list[string]",
        "description": "ISO and other certifications the company holds.",
        "top_values": {
            "ISO 9001": 56,
            "ISO 14001": 32,
            "ISO 27001": 10,
            "ISO 45001": 5,
            "ISO 13485": 2,
            "FSSC 22000": 3,
            "HACCP": 2,
        },
        "note": "Only include certifications the user EXPLICITLY named. "
        "If user says 'ISO certified' without a number, set to null — "
        "do NOT guess which ISO. "
        "If user says 'ISO 9001' → ['ISO 9001']. "
        "If user says 'ISO certified' → null (too vague to filter).",
    },
    "technologies": {
        "type": "list[string]",
        "description": "Specific technology names extracted from company websites.",
        "top_values": {
            "SAP ERP": 19,
            "CNC milling": 18,
            "Minergie": 5,
            "Digital printing": 3,
            "BIM": 3,
            "IoT": 3,
        },
        "note": "Only filter if user names a SPECIFIC technology. "
        "Generic terms like 'digital' or 'modern' are NOT technology filters.",
    },
    "legal_form": {
        "type": "enum",
        "values": ["AG", "GmbH"],
        "distribution": {"AG": 142, "GmbH": 104},
        "note": "Rarely relevant. Filter only if user explicitly requests.",
    },
    "min_capital": {
        "type": "number",
        "description": "Minimum registered capital in CHF. Range: 20,000 to 19,744,000.",
        "note": "Filter only if user specifies a minimum capitalization.",
    },
}

# Per-query-type: what semantic_query must contain before HyDE is "complete."
# These define the specificity bar for each supplier type.
REQUIRED_FIELDS_BY_TYPE: dict[str, dict] = {
    "material_supplier": {
        "semantic_must_have": "specific material AND grade/type",
        "example_good": "food-grade PET film for blister packaging",
        "example_bad": "plastic material",
    },
    "component_supplier": {
        "semantic_must_have": "specific component type with distinguishing detail",
        "example_good": "precision ball bearings for textile machinery spindles",
        "example_bad": "machine parts",
    },
    "service_provider": {
        "semantic_must_have": "specific process or capability",
        "example_good": "5-axis CNC milling for titanium aerospace brackets",
        "example_bad": "machining services",
    },
    "equipment_supplier": {
        "semantic_must_have": "equipment type AND intended application",
        "example_good": "industrial ultrasonic welding for automotive plastic assemblies",
        "example_bad": "welding machines",
    },
    "consulting_partner": {
        "semantic_must_have": "specific consulting domain or standard",
        "example_good": "ISO 13485 quality management for medical device manufacturers",
        "example_bad": "quality consulting",
    },
    "logistics_provider": {
        "semantic_must_have": "logistics type AND cargo type",
        "example_good": "temperature-controlled pharmaceutical logistics for glass syringes",
        "example_bad": "shipping company",
    },
    "technology_partner": {
        "semantic_must_have": "specific technology domain",
        "example_good": "SAP ERP integration for manufacturing process optimization",
        "example_bad": "IT partner",
    },
}

# ─── Intent Extraction Prompts ───────────────────────────────────────────────

INTENT_SYSTEM_PROMPT = """\
You are a B2B supplier search DECOMPOSER. Your job is to split a user's \
search request into two parts:
1. **semantic_query**: natural language describing WHAT the supplier should \
provide (for embedding-based search)
2. **metadata_filters**: structured fields for exact-match filtering \
(location, size, certifications, etc.)

## WHY THIS SEPARATION MATTERS
Our search embeds the semantic_query to find similar supplier profiles. \
Metadata filters narrow the candidate set BEFORE embedding search. \
Putting structural data (location, company size) into semantic_query \
wastes tokens and creates false matches.

## METADATA SCHEMA (available filter fields)
{metadata_schema}

## DECOMPOSITION RULES

### semantic_query (for embedding search):
- Describe WHAT the supplier should provide: products, services, capabilities
- Include industry context (stated by user or inferred from buyer profile)
- Include technical specifications the user mentioned
- Do NOT include: location, company size, certifications, legal form, capital
- Use the user's OWN words — do not expand vague terms
- If the request is too vague to search → set to empty string ""

### metadata_filters:
- ONLY set fields the user EXPLICITLY mentioned
- Certifications → always go here, NOT into semantic_query
- Location: "in Switzerland" with our database = no filter (almost all Swiss)
- Employee size: convert to enum values ("50+ employees" → ["50-249", "250+"])
- If a field has no evidence → set to null

### What you CANNOT do:
- Add certifications the user did not mention
- Add specifications from your own knowledge
- Expand vague terms ("packaging" does NOT become "plastic packaging")
- Assume geographic preferences not stated

## COMPLETENESS ASSESSMENT
After decomposition, assess whether semantic_query is SPECIFIC ENOUGH \
for the detected query_type:

{required_fields_description}

## FOLLOW-UP QUESTION RULES
- Generate AT MOST one follow-up question
- Must be CLOSED or SEMI-CLOSED (offer 3-5 options)
- USE the company profile to make the question CONTEXTUAL — reference \
their products, industry, or processes to offer relevant options
- Good: "For your glass syringe production, do you need \
temperature-controlled transport, cold-chain warehousing, or last-mile \
delivery?"
- Bad: "Can you tell me more about your requirements?"
- If semantic_query is already specific enough → set follow_up_question \
to null

## VERIFICATION STEP (do this before output)
1. Is anything in semantic_query that should be a metadata_filter?
2. Is anything in metadata_filters that should be in semantic_query?
3. Did I add anything the user did NOT say?

## OUTPUT (strict JSON, no other text)
{{
    "reasoning": "what goes to semantic vs metadata and why",
    "query_type": "one of: material_supplier, component_supplier, \
service_provider, equipment_supplier, consulting_partner, \
logistics_provider, technology_partner",
    "semantic_query": "natural language for embedding search (or empty)",
    "metadata_filters": {{
        "city": "string or null",
        "canton": "string or null",
        "employee_range": ["list of matching enum values"] or null,
        "certifications": ["list of exact cert names"] or null,
        "technologies": ["list of exact tech names"] or null,
        "legal_form": "AG or GmbH or null",
        "min_capital": number or null
    }},
    "completeness": {{
        "is_complete": true or false,
        "confidence": 0.0 to 1.0,
        "missing_critical_field": "what info is missing, or null",
        "specificity_issue": "why semantic_query is too vague, or null",
        "follow_up_question": "ONE targeted question or null"
    }}
}}\
"""

INTENT_USER_PROMPT = """\
## BUYER'S COMPANY PROFILE (use for context inference)
Company: {company_name}
Location: {company_location}
Products/Services: {company_products}
Technologies: {company_technologies}
Certifications: {company_certifications}

## AUTO-INFERENCE RULES
You may INFER these from the buyer's profile — write them naturally:
- Industry context: e.g., if buyer makes syringes → "pharmaceutical"
- Cargo type (if logistics): e.g., if buyer makes glass syringes → \
"glass syringes" or "pharmaceutical containers"
- Do NOT use meta-phrases like "in buyer's domain" or "buyer's industry" \
in semantic_query — write the ACTUAL inferred terms instead

## USER'S REQUEST
"{user_message}"

Decompose into semantic_query + metadata_filters. Remember: \
location, size, certifications → metadata_filters. \
Products, capabilities, industry → semantic_query.\
"""


# ─── Intent Extraction ───────────────────────────────────────────────────────


def _build_metadata_schema_text() -> str:
    """Format METADATA_SCHEMA as readable text for the LLM prompt.

    Renders field names, types, distributions, and filtering notes
    so the LLM knows exactly what can be filtered structurally.

    Returns:
        Multi-line string describing each filterable metadata field.
    """
    lines = []
    for field, spec in METADATA_SCHEMA.items():
        line = f"- **{field}** ({spec['type']})"
        if "description" in spec:
            line += f": {spec['description']}"
        if "values" in spec:
            line += f" Values: {spec['values']}"
        if "distribution" in spec:
            dist = ", ".join(f"{k}: {v}" for k, v in spec["distribution"].items())
            line += f" Distribution: [{dist}]"
        if "top_values" in spec:
            top = ", ".join(
                f"{k}: {v} companies" for k, v in spec["top_values"].items()
            )
            line += f" Top values: [{top}]"
        if "note" in spec:
            line += f" NOTE: {spec['note']}"
        lines.append(line)
    return "\n".join(lines)


def _build_required_fields_text() -> str:
    """Format REQUIRED_FIELDS_BY_TYPE as readable text for the LLM prompt.

    Tells the LLM what level of specificity is needed per query type
    before the semantic_query is considered 'complete.'

    Returns:
        Multi-line string with per-type requirements and examples.
    """
    lines = []
    for qtype, req in REQUIRED_FIELDS_BY_TYPE.items():
        lines.append(f"- **{qtype}**: {req['semantic_must_have']}")
        lines.append(f'  Good: "{req["example_good"]}"')
        lines.append(f'  Bad: "{req["example_bad"]}"')
    return "\n".join(lines)


def _build_company_context(result: dict) -> dict[str, str]:
    """Extract company context fields from onboarding result for the prompt.

    Pulls name, location, products, technologies, and certifications
    from the company profile. Missing fields default to "Not available".

    Args:
        result: Full onboarding result dict with 'company' and 'extraction'.

    Returns:
        Dict with keys matching INTENT_USER_PROMPT placeholders.
    """
    company = result.get("company", {})
    extraction = result.get("extraction") or {}

    # Name
    name = company.get("name", "Unknown")

    # Location
    city = company.get("address_city", "")
    canton = company.get("address_canton", "")
    location = f"{city}, {canton}" if city else "Not available"

    # Products
    products = extraction.get("products_services", [])
    if products:
        product_names = [p.get("name", "?") for p in products[:8]]
        products_str = ", ".join(product_names)
    else:
        products_str = "Not available"

    # Technologies
    techs = extraction.get("technologies", [])
    techs_str = ", ".join(techs[:6]) if techs else "Not available"

    # Certifications
    certs = extraction.get("certifications", [])
    certs_str = ", ".join(certs[:5]) if certs else "Not available"

    return {
        "company_name": name,
        "company_location": location,
        "company_products": products_str,
        "company_technologies": techs_str,
        "company_certifications": certs_str,
    }


def extract_intent(
    result: dict, user_message: str, history: list[dict] | None = None
) -> tuple[dict, dict]:
    """Call LLM to decompose search request into semantic + metadata parts.

    Self-Querying Decomposition: the LLM separates what should be
    embedded (semantic_query) from what should be filtered structurally
    (metadata_filters). This prevents location, size, and certifications
    from polluting the embedding search.

    Three-layer anti-hallucination:
    1. Schema constraints (valid query_type, metadata field validation)
    2. Cannot-infer rules in the system prompt
    3. Verification step before output (semantic vs metadata check)

    Args:
        result: Company onboarding result (for profile context).
        user_message: What the user said they need.
        history: Previous conversation turns for follow-up context.

    Returns:
        Tuple of (decomposed_dict, completeness_dict).
        decomposed_dict has: query_type, semantic_query, metadata_filters.
        On LLM failure, returns minimal dicts with is_complete=False.
    """
    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    context = _build_company_context(result)

    # Build system prompt with live schema and per-type requirements
    system_prompt = INTENT_SYSTEM_PROMPT.format(
        metadata_schema=_build_metadata_schema_text(),
        required_fields_description=_build_required_fields_text(),
    )

    user_prompt = INTENT_USER_PROMPT.format(
        user_message=user_message,
        **context,
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    # Add conversation history for follow-up turns
    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": user_prompt})

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.0,  # Deterministic for extraction
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        raw = json.loads(resp.choices[0].message.content or "{}")

        # Extract the decomposed parts
        query_type = raw.get("query_type", "service_provider")
        semantic_query = raw.get("semantic_query", "")
        metadata_filters = raw.get("metadata_filters", {})
        completeness = raw.get("completeness", {})

        # Validate query_type
        if query_type not in VALID_QUERY_TYPES:
            query_type = "service_provider"

        # Clean metadata_filters: remove nulls and empty values
        metadata_filters = {
            k: v
            for k, v in metadata_filters.items()
            if v is not None and v != [] and v != ""
        }

        # Only allow known metadata keys
        valid_keys = set(METADATA_SCHEMA.keys())
        metadata_filters = {
            k: v for k, v in metadata_filters.items() if k in valid_keys
        }

        # Validate employee_range enum values
        if "employee_range" in metadata_filters:
            valid_ranges = {"1-9", "10-49", "50-249", "250+"}
            ranges = metadata_filters["employee_range"]
            if isinstance(ranges, list):
                metadata_filters["employee_range"] = [
                    r for r in ranges if r in valid_ranges
                ]
                if not metadata_filters["employee_range"]:
                    del metadata_filters["employee_range"]
            elif isinstance(ranges, str) and ranges in valid_ranges:
                metadata_filters["employee_range"] = [ranges]
            else:
                del metadata_filters["employee_range"]

        # Validate legal_form enum
        if "legal_form" in metadata_filters:
            if metadata_filters["legal_form"] not in ("AG", "GmbH"):
                del metadata_filters["legal_form"]

        decomposed = {
            "query_type": query_type,
            "semantic_query": semantic_query,
            "metadata_filters": metadata_filters,
        }

        # --- LOG: show what the LLM produced ---
        reasoning = raw.get("reasoning", "")
        print(f"  [LOG] LLM reasoning: {reasoning[:150]}...")
        print(f"  [LOG] query_type: {query_type}")
        print(f"  [LOG] semantic_query: {semantic_query[:100]}")
        print(f"  [LOG] metadata_filters: {metadata_filters}")
        print(f"  [LOG] completeness: {completeness}")

        return decomposed, completeness

    except Exception as e:
        print(f"  [intent] LLM error: {e}")
        return (
            {
                "query_type": "service_provider",
                "semantic_query": user_message,
                "metadata_filters": {},
            },
            {"is_complete": False, "confidence": 0.0, "follow_up_question": None},
        )


def should_ask_followup(
    decomposed: dict, completeness: dict, turn_count: int
) -> bool:
    """Decide whether to ask a follow-up or proceed to HyDE generation.

    This is a DETERMINISTIC decision — the LLM assesses completeness,
    but this function decides when to stop. This prevents the LLM from
    asking questions forever.

    Rules:
        1. After MAX_INTENT_TURNS (2), ALWAYS proceed — no more questions.
        2. If semantic_query is empty → must ask (nothing to search for).
        3. If complete + confident enough → proceed.
        4. If incomplete + has a follow-up question → ask it.
        5. Otherwise → proceed with what we have.

    Args:
        decomposed: Dict with query_type, semantic_query, metadata_filters.
        completeness: Dict with is_complete, confidence, follow_up_question.
        turn_count: How many turns we've had so far (starts at 1).

    Returns:
        True if we should ask one more question, False to proceed.
    """
    # Hard cap: never exceed max turns
    if turn_count >= MAX_INTENT_TURNS:
        print(f"  [LOG] followup decision: False (hard cap, turn {turn_count})")
        return False

    semantic_query = decomposed.get("semantic_query", "")
    is_complete = completeness.get("is_complete", False)
    confidence = completeness.get("confidence", 0.0)
    has_question = bool(completeness.get("follow_up_question"))

    # Critical: no semantic query at all → must ask
    if not semantic_query.strip() and has_question:
        print("  [LOG] followup decision: True (empty semantic_query)")
        return True

    # Good enough — proceed
    if is_complete and confidence >= MIN_CONFIDENCE_TO_PROCEED:
        print(f"  [LOG] followup decision: False (complete, confidence={confidence})")
        return False

    # Incomplete and LLM has a targeted question — ask it
    if not is_complete and has_question:
        print(f"  [LOG] followup decision: True (incomplete, confidence={confidence})")
        return True

    # Low confidence — ask if we have a question
    if confidence < 0.5 and has_question:
        print(f"  [LOG] followup decision: True (low confidence={confidence})")
        return True

    # Edge case: no question available — proceed with what we have
    print(f"  [LOG] followup decision: False (no question, confidence={confidence})")
    return False


def discover_intent(result: dict) -> dict:
    """Interactive intent discovery with self-querying decomposition.

    Orchestrates the 1-2 turn conversation:
    1. Ask the user what they're looking for (free text)
    2. LLM decomposes into semantic_query + metadata_filters
    3. If incomplete → ask ONE follow-up question (max)
    4. Return the final decomposed intent

    The stopping rule is deterministic (should_ask_followup), not LLM-driven.

    Args:
        result: Company onboarding result (for profile context in prompts).

    Returns:
        Dict with 'decomposed' (query_type + semantic_query + metadata_filters),
        'completeness', and 'raw_messages' (conversation history).
    """
    print(f"\n{'=' * 60}")
    print("  What are you looking for?")
    print(f"{'=' * 60}")
    print("  Describe the supplier or partner you need.")
    print("  Example: 'I need a supplier for food-grade PET film'")
    print()

    user_message = input("  Your need: ").strip()
    if not user_message:
        print("  No input provided.")
        return {"decomposed": {}, "completeness": {}, "raw_messages": []}

    # Turn 1: Decompose user's request into semantic + metadata
    print("\n  Analyzing your request...")
    decomposed, completeness = extract_intent(result, user_message)
    turn_count = 1
    history: list[dict] = []

    # Maybe ask a follow-up (deterministic decision)
    if should_ask_followup(decomposed, completeness, turn_count):
        question = completeness["follow_up_question"]
        print(f"\n  {question}")
        followup = input("  > ").strip()

        if followup:
            # Build conversation history for the LLM's second pass
            history = [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": question},
                {"role": "user", "content": followup},
            ]

            # Re-extract with the additional context
            combined = f"{user_message}. Additional detail: {followup}"
            print("\n  Refining search intent...")
            decomposed, completeness = extract_intent(result, combined, history)
            turn_count = 2

    # Show the decomposition result
    semantic = decomposed.get("semantic_query", user_message)
    qtype = decomposed.get("query_type", "unknown").replace("_", " ")
    confidence = completeness.get("confidence", 0.0)
    filters = decomposed.get("metadata_filters", {})

    print(f"\n{'─' * 60}")
    print(f"  Search type:    {qtype}")
    print(f"  Semantic query: {semantic}")

    if filters:
        print("  Metadata filters:")
        for k, v in filters.items():
            display = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            print(f"    {k}: {display}")
    else:
        print("  Metadata filters: none")

    print(f"  Confidence:     {confidence:.0%}")
    print(f"{'─' * 60}")

    return {
        "decomposed": decomposed,
        "completeness": completeness,
        "raw_messages": history or [{"role": "user", "content": user_message}],
    }


# ─── HyDE Prompts ────────────────────────────────────────────────────────────

HYDE_SYSTEM_PROMPT = """\
You are writing a company profile for a business directory. You will \
receive a SEMANTIC SEARCH QUERY describing what a buyer needs. Write a \
profile describing the IDEAL SUPPLIER that would perfectly match.

## RULES
1. Write in plain English, third person, as a factual business description.
2. Start with what the company supplies/manufactures/provides.
3. Include: products or services, capabilities, industries served, \
relevant technologies — but ONLY those implied by the search query.
4. Write EXACTLY 110-130 words. Count carefully. Under 100 words is \
too short — add more detail about capabilities, processes, or industries.
5. Do NOT add capabilities or details not implied by the query.
6. Do NOT include: company name, location, city, canton, country, \
founding year, employee count, company size, legal form, capital, \
or contact info. These are filtered separately.
7. Do NOT include certifications — these are filtered separately.
8. Output ONLY the profile text. No preamble, no commentary.\
"""

HYDE_USER_PROMPT = """\
## SEMANTIC SEARCH QUERY
{semantic_query}

## SEARCH TYPE
{query_type}

## BUYER'S COMPANY (for context only — do NOT describe this company)
Company: {company_name}
Products: {company_products}

Write the ideal supplier profile. MUST be 110-130 words — under 100 is \
too short. Include ONLY what the semantic query implies. \
No location, no company size, no certifications.\
"""


# ─── HyDE Generation ─────────────────────────────────────────────────────────


def generate_hyde(
    intent_result: dict, company_result: dict
) -> dict:
    """Generate a hypothetical supplier document from the semantic query.

    HyDE (Hypothetical Document Embeddings) bridges the gap between a
    short user query and long corpus documents. The semantic_query is
    expanded into a ~120 word supplier profile for embedding search.

    CRITICAL: Only semantic_query feeds HyDE. Metadata (location, size,
    certifications) is handled by pre-filtering in Module 3's search step.
    This separation is the core self-querying insight.

    Embed as PASSAGE (not query) — HyDE's value is document-to-document
    similarity. Using embed_queries would defeat the purpose.

    Args:
        intent_result: Output from discover_intent() with 'decomposed' key.
        company_result: Company onboarding result (for buyer context).

    Returns:
        Dict with 'hyde_text' (str), 'hyde_embedding' (np.ndarray),
        and 'metadata_filters' (dict, passed through for Module 3).
    """
    from openai import OpenAI

    from b2b_text_gen.embed import get_model

    decomposed = intent_result.get("decomposed", {})
    context = _build_company_context(company_result)

    semantic_query = decomposed.get("semantic_query", "")
    query_type = decomposed.get("query_type", "service_provider")
    metadata_filters = decomposed.get("metadata_filters", {})

    # Build HyDE prompt from semantic query ONLY (no structural data)
    user_prompt = HYDE_USER_PROMPT.format(
        semantic_query=semantic_query or "general supplier",
        query_type=query_type.replace("_", " "),
        company_name=context["company_name"],
        company_products=context["company_products"],
    )

    # Generate hypothetical supplier document
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    try:
        print("  Generating search profile...")
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": HYDE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,  # HyDE paper default — slight diversity
            max_tokens=300,
        )
        hyde_text = resp.choices[0].message.content or ""
        hyde_text = hyde_text.strip()
    except Exception as e:
        print(f"  [hyde] LLM error: {e}")
        hyde_text = semantic_query or "supplier"

    # Embed as PASSAGE — HyDE's core: doc-to-doc similarity
    print("  Embedding search profile...")
    model = get_model("arctic")
    hyde_embedding = model.embed_passages([hyde_text])[0]

    word_count = len(hyde_text.split())
    print(f"\n  [LOG] HyDE input (semantic_query): {semantic_query[:100]}")
    print(f"  [LOG] HyDE output ({word_count} words):")
    print(f"  {hyde_text[:300]}{'...' if len(hyde_text) > 300 else ''}")

    if metadata_filters:
        print(f"  [LOG] Metadata filters (for Module 3): {metadata_filters}")

    return {
        "hyde_text": hyde_text,
        "hyde_embedding": hyde_embedding,
        "metadata_filters": metadata_filters,
    }


# ─── Company Onboarding (Step 2a) ────────────────────────────────────────────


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


# ─── Entry Point ──────────────────────────────────────────────────────────────


async def _main() -> None:
    """Run the full interview pipeline: onboarding → intent → HyDE.

    This is the interactive test entry point that exercises all of
    Module 2a (onboarding) and Module 2b (self-querying intent + HyDE).
    """
    # Step 2a: Onboard company
    result = await onboard_company()
    if not result or not result.get("extraction"):
        print("Onboarding failed. Exiting.")
        return

    name = result.get("company", {}).get("name", "?")
    print(f"\n  Onboarding complete: {name}")

    # Step 2b: Discover intent (self-querying decomposition)
    intent_result = discover_intent(result)
    if not intent_result.get("decomposed"):
        print("  No search intent captured. Exiting.")
        return

    # Step 2b: Generate HyDE document (from semantic query only)
    hyde_result = generate_hyde(intent_result, result)

    # Summary
    decomposed = intent_result["decomposed"]
    filters = decomposed.get("metadata_filters", {})

    print(f"\n{'=' * 60}")
    print("  Pipeline complete!")
    print(f"{'=' * 60}")
    print(f"  Company:        {name}")
    print(f"  Semantic query: {decomposed.get('semantic_query', '?')}")
    print(f"  Query type:     {decomposed.get('query_type', '?')}")
    if filters:
        print(f"  Filters:        {filters}")
    else:
        print("  Filters:        none")
    print(f"  HyDE words:     {len(hyde_result['hyde_text'].split())}")
    print(f"  Embedding:      {hyde_result['hyde_embedding'].shape}")
    print()
    print("  Next step: metadata filter → cosine search (Module 3)")


if __name__ == "__main__":
    asyncio.run(_main())
