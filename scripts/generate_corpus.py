"""Generate supply and demand embedding texts for ALL companies.

Uses DeepSeek Reasoner (R1) with retry + parallel execution.
Saves results to data/corpus_texts.json.

Usage:
    python scripts/generate_corpus.py
    python scripts/generate_corpus.py --workers 10 --model deepseek-reasoner
"""

import argparse
import json
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_PATH = PROJECT_DIR / "data" / "corpus_texts.json"

MAX_RETRIES = 3

# --- Prompts (R1-optimized) ---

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


def call_llm(client: OpenAI, model: str, prompt: str) -> str:
    """Single LLM call with retry for empty responses."""
    kwargs = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }

    if model != "deepseek-reasoner":
        kwargs["temperature"] = 0.2

    if model == "deepseek-reasoner":
        kwargs["max_tokens"] = 8000
    else:
        kwargs["max_tokens"] = 400
        if "Qwen" in model:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""

            if "<think>" in content:
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)

            content = content.strip()
            if content:
                return content

            # Empty — retry with backoff
            time.sleep(5 * (attempt + 1))

        except Exception as e:
            print(f"      [retry {attempt + 1}] Error: {e}")
            time.sleep(5 * (attempt + 1))

    return ""


def process_company(client: OpenAI, model: str, data: dict) -> dict:
    """Generate supply + demand texts for one company. Thread-safe."""
    uid = data.get("uid", "unknown")
    name = data["company"].get("name", "?")
    company_data = format_company_data(data)

    supply_prompt = SUPPLY_PROMPT.format(company_data=company_data)
    demand_prompt = DEMAND_PROMPT.format(company_data=company_data)

    supply = call_llm(client, model, supply_prompt)
    demand = call_llm(client, model, demand_prompt)

    return {
        "uid": uid,
        "name": name,
        "supply_text": supply,
        "supply_words": len(supply.split()) if supply else 0,
        "demand_text": demand,
        "demand_words": len(demand.split()) if demand else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate corpus texts for all companies")
    parser.add_argument("--workers", type=int, default=10, help="Parallel workers (default: 10)")
    parser.add_argument("--model", type=str, default="deepseek-reasoner", help="Model name")
    parser.add_argument("--provider", type=str, default="deepseek", help="Provider: deepseek or cscs")
    args = parser.parse_args()

    if args.provider == "deepseek":
        client = OpenAI(
            base_url="https://api.deepseek.com/v1/",
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        )
    else:
        client = OpenAI(
            base_url=os.getenv("CSCS_BASE_URL"),
            api_key=os.getenv("CSCS_API_KEY"),
        )

    # Load all companies with valid extractions
    all_files = sorted(DATA_DIR.glob("*.json"))
    companies = []
    for path in all_files:
        with open(path) as f:
            data = json.load(f)
        if (data.get("extraction") or {}).get("products_services"):
            companies.append(data)

    print(f"Model: {args.model} | Provider: {args.provider}")
    print(f"Companies: {len(companies)} | Workers: {args.workers}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"{'=' * 70}\n")

    start = time.time()
    results = []
    completed = 0
    empty_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_idx = {
            executor.submit(process_company, client, args.model, data): i
            for i, data in enumerate(companies)
        }

        for future in as_completed(future_to_idx):
            result = future.result()
            results.append(result)
            completed += 1

            is_empty = not result["supply_text"] or not result["demand_text"]
            if is_empty:
                empty_count += 1
                marker = "⚠️ EMPTY"
            else:
                marker = "✓"

            # Progress line
            elapsed = time.time() - start
            rate = completed / elapsed * 60 if elapsed > 0 else 0
            eta = (len(companies) - completed) / (rate / 60) if rate > 0 else 0
            print(
                f"  {marker} [{completed}/{len(companies)}] "
                f"{result['name'][:40]:<40} "
                f"S:{result['supply_words']:>3}w D:{result['demand_words']:>3}w "
                f"({rate:.1f}/min, ETA:{eta:.0f}s)"
            )

    total_time = time.time() - start

    # Sort by UID for consistent output
    results.sort(key=lambda r: r["uid"])

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Summary
    print(f"\n{'=' * 70}")
    print(f"DONE in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Total: {len(results)} companies")
    print(f"Empty: {empty_count} ({empty_count/len(results)*100:.1f}%)")
    avg_s = sum(r["supply_words"] for r in results) / len(results)
    avg_d = sum(r["demand_words"] for r in results) / len(results)
    print(f"Avg words — supply: {avg_s:.0f}, demand: {avg_d:.0f}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
