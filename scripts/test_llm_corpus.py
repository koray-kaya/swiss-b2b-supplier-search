"""Test LLM-based corpus text generation on sample companies.

Generates supply and demand texts using various LLMs,
following the intent-driven approach:
- Short natural language sentences (not keyword lists)
- Product-first (no company name at start)
- 120-150 words target

Supports parallel execution and retry for DeepSeek R1.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"

PROVIDER = os.getenv("LLM_PROVIDER", "deepseek")  # "cscs" or "deepseek"

if PROVIDER == "deepseek":
    client = OpenAI(
        base_url="https://api.deepseek.com/v1/",
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
    )
    MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-reasoner")
else:
    client = OpenAI(
        base_url=os.getenv("CSCS_BASE_URL"),
        api_key=os.getenv("CSCS_API_KEY"),
    )
    MODEL = os.getenv("CSCS_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

MAX_RETRIES = 3
MAX_WORKERS = 5  # Parallel requests

# --- Prompts optimized for DeepSeek-R1 ---
# Rules: no system prompt (everything in user), no few-shot examples,
# numbered constraints, explicit word count, "output only" suffix.

SUPPLY_PROMPT = """Write a company description for a semantic search database. Users search with queries like "chocolate manufacturer" or "IT consulting for banks". The text must be findable by such queries.

<company_data>
{company_data}
</company_data>

Constraints:
1. Write exactly 120-150 words as flowing natural language sentences.
2. Write entirely in English. Translate all German and French terms. Keep product brand names (e.g. BAMTEC, PURACAP) unchanged.
3. Start with what the company produces or sells. Do not begin with the company name.
4. Only mention products, technologies, customers, and certifications that appear in the data above.
5. Do not invent or extrapolate information not present in the data. Incomplete text is acceptable, fabricated text is not.
6. Do not use filler phrases like "trusted partner", "commitment to quality", or "ensuring seamless integration".
7. Do not use bullet points or keyword lists.

Output only the final text. No preamble, no explanation, no commentary."""

DEMAND_PROMPT = """Write a description of what a company needs to BUY, for a semantic search database. Users searching for potential customers use queries like "needs packaging materials" or "looking for laboratory equipment".

<company_data>
{company_data}
</company_data>

Constraints:
1. Write exactly 120-150 words as flowing natural language sentences.
2. Write entirely in English. Translate all German and French terms. Keep product brand names (e.g. BAMTEC, PURACAP) unchanged.
3. For each product or technology in the data, infer what specific raw materials, components, or equipment are needed to produce or operate it.
4. Be specific: write "needs printing inks, adhesive films, and paper rolls" not "needs raw materials".
5. Every claim must trace back to a product or technology in the input data. Do not add generic needs like IT, HR, or marketing.
6. Do not start with the company name.
7. Do not use bullet points or keyword lists.

Output only the final text. No preamble, no explanation, no commentary."""


def format_company_data(data: dict) -> str:
    """Format company data for the LLM prompt."""
    company = data.get("company", {})
    extraction = data.get("extraction", {})

    parts = []
    if company.get("name"):
        parts.append(f"Company: {company['name']}")
    if company.get("purpose"):
        parts.append(f"Official purpose: {company['purpose'][:300]}")

    ps = extraction.get("products_services", [])
    if ps:
        items = [p.get("name", "") for p in ps[:8] if p.get("name")]
        parts.append(f"Products/Services: {', '.join(items)}")

    tc = extraction.get("target_customers", [])
    if tc:
        segs = [t.get("segment", "") for t in tc[:5] if t.get("segment")]
        parts.append(f"Target customers: {', '.join(segs)}")

    techs = extraction.get("technologies", [])
    if techs:
        parts.append(f"Technologies: {', '.join(techs[:6])}")

    certs = extraction.get("certifications", [])
    if certs:
        parts.append(f"Certifications: {', '.join(certs[:5])}")

    kw = extraction.get("keywords", [])
    if kw:
        parts.append(f"Keywords: {', '.join(kw[:6])}")

    return "\n".join(parts)


def generate_text_with_retry(prompt_template: str, company_data: str) -> str:
    """Call LLM with retry for empty responses (R1 thinking budget issue)."""
    import re

    prompt = prompt_template.format(company_data=company_data)

    kwargs = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }

    # R1 ignores temperature via API; others use 0.2
    if MODEL != "deepseek-reasoner":
        kwargs["temperature"] = 0.2

    if MODEL == "deepseek-reasoner":
        kwargs["max_tokens"] = 8000  # High budget for thinking + output
    else:
        kwargs["max_tokens"] = 400
        if "Qwen" in MODEL:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""

            # Strip <think>...</think> blocks if present
            if "<think>" in content:
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)

            content = content.strip()

            if content:
                return content

            # Empty response — retry with backoff
            print(f"    [retry {attempt + 1}/{MAX_RETRIES}] Empty response, waiting...")
            time.sleep(5 * (attempt + 1))

        except Exception as e:
            print(f"    [retry {attempt + 1}/{MAX_RETRIES}] Error: {e}")
            time.sleep(5 * (attempt + 1))

    return ""  # All retries failed


def generate_for_company(data: dict) -> dict:
    """Generate supply and demand texts for one company. Thread-safe."""
    name = data["company"].get("name", "?")
    company_data = format_company_data(data)

    supply = generate_text_with_retry(SUPPLY_PROMPT, company_data)
    demand = generate_text_with_retry(DEMAND_PROMPT, company_data)

    return {
        "name": name,
        "supply": supply,
        "supply_words": len(supply.split()) if supply else 0,
        "demand": demand,
        "demand_words": len(demand.split()) if demand else 0,
    }


def main():
    import random
    random.seed(42)

    all_files = sorted(DATA_DIR.glob("*.json"))
    companies = []
    for path in all_files:
        with open(path) as f:
            data = json.load(f)
        if (data.get("extraction") or {}).get("products_services"):
            companies.append(data)

    sample = random.sample(companies, 5)

    print(f"Model: {MODEL} | Provider: {PROVIDER}")
    print(f"Parallel workers: {MAX_WORKERS} | Max retries: {MAX_RETRIES}")
    print(f"{'=' * 70}\n")

    start = time.time()

    # Parallel execution
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_data = {
            executor.submit(generate_for_company, data): data
            for data in sample
        }
        for future in as_completed(future_to_data):
            result = future.result()
            results.append(result)
            print(f"  ✓ {result['name']} — supply: {result['supply_words']}w, demand: {result['demand_words']}w")

    elapsed = time.time() - start
    print(f"\nCompleted in {elapsed:.1f}s\n")

    # Print full results sorted by company name
    results.sort(key=lambda r: r["name"])
    for r in results:
        print(f"{'=' * 70}")
        print(f"COMPANY: {r['name']}")
        print(f"{'=' * 70}")
        print(f"\n--- SUPPLY TEXT ---")
        print(r["supply"])
        print(f"({r['supply_words']} words)")
        print(f"\n--- DEMAND TEXT ---")
        print(r["demand"])
        print(f"({r['demand_words']} words)")
        print()

    # Summary
    empty = sum(1 for r in results if not r["supply"] or not r["demand"])
    print(f"{'=' * 70}")
    print(f"SUMMARY: {len(results)} companies, {empty} with empty texts")
    avg_s = sum(r["supply_words"] for r in results) / len(results)
    avg_d = sum(r["demand_words"] for r in results) / len(results)
    print(f"Avg words — supply: {avg_s:.0f}, demand: {avg_d:.0f}")


if __name__ == "__main__":
    main()
