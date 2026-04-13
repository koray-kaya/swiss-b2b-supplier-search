# Zefix → Embedding Text Pipeline

Given a list of Swiss company UIDs and websites, this pipeline automatically:

1. Fetches official company data from **Zefix** (Swiss commercial register API)
2. Scrapes the company website
3. Extracts structured business information with an **LLM** (products, customers, technologies)
4. Produces a `profile_text` — a clean natural language paragraph ready for embedding

Output is one JSON file per company in the `results/` folder.

---

## What is Zefix

Zefix is the Swiss Federal Commercial Register — the official government database of all registered companies in Switzerland. Every Swiss company with a legal form (AG, GmbH, SA, etc.) has a record here.

The Zefix REST API provides:
- Official registered company name
- Legal form (AG, GmbH, etc.)
- Address (street, city, ZIP, canton)
- Registration date
- Business purpose (`Zweck` field — often a 1-2 sentence description of what the company does)
- Capital and currency
- Status (active, dissolved, in liquidation)

**API base URL:** `https://www.zefix.admin.ch/ZefixPublicREST/api/v1`
**Auth:** HTTP Basic — requires a Zefix account (free registration at zefix.admin.ch)
**UID format:** `CHE-102.473.516` or `CHE102473516` — both work, the pipeline handles conversion

---

## What is CSCS

CSCS is the Swiss National Supercomputing Centre. They operate the **Swiss AI Serving Platform** — a free API for running large language models, available to researchers and students in Switzerland.

The CSCS API is **OpenAI-compatible**, meaning it uses the exact same Python SDK (`openai`) with just a different `base_url`. No code changes needed compared to using OpenAI directly.

**API base URL:** `https://api.swissai.svc.cscs.ch/v1/`
**Auth:** Bearer token — request access at platform.openai.com (CSCS portal)
**Cost:** Free for research use
**Model used here:** `meta-llama/Llama-3.3-70B-Instruct` — a capable 70B parameter model, reliable for structured JSON extraction

The pipeline also works with any OpenAI-compatible API (OpenAI, DeepSeek, Ollama, etc.) by changing the `LLM_BASE_URL` and `LLM_API_KEY` environment variables.

---

## Setup

**Install dependencies:**

```bash
pip install httpx crawl4ai openai python-dotenv
playwright install chromium
```

**Create a `.env` file in the project root:**

```env
# Zefix credentials (free account at zefix.admin.ch)
ZEFIX_USER=your@email.com
ZEFIX_PASS=yourpassword

# CSCS Swiss AI API (or replace with any OpenAI-compatible key)
CSCS_SERVING_API=your-cscs-api-key

# Optional: override LLM model
# LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
```

---

## Usage

Open `pipeline.py` and fill in the `COMPANIES` list at the bottom of the file:

```python
COMPANIES = [
    {"uid": "CHE-102.473.516", "website": "https://www.plaston.com"},
    {"uid": "CHE-112.828.934", "website": "https://www.abacus.ch"},
]
```

Both UID formats are accepted — `CHE-xxx.xxx.xxx` and `CHExxxxxxxxx` (no dashes/dots).

Run the pipeline:

```bash
python pipeline.py
```

---

## Output

A `results/` folder is created next to the script. Each company produces one JSON file:

```
results/
  CHE102473516.json
  CHE112828934.json
```

Each file contains:

```json
{
  "uid": "CHE-102.473.516",
  "website": "https://www.plaston.com",
  "company": {
    "name": "Plaston AG",
    "legal_form": "AG",
    "address_city": "Widnau",
    "address_canton": "SG",
    "purpose": "Herstellung von Kunststoffprodukten..."
  },
  "extraction": {
    "products_services": [
      {"name": "Industrial plastic cases", "description": "...", "category": "product"}
    ],
    "target_customers": [{"segment": "Power tool manufacturers", "description": "..."}],
    "technologies": ["Injection molding", "CNC machining"],
    "certifications": ["ISO 9001"],
    "employee_range": "250+",
    "keywords": ["packaging", "plastics", "Swiss manufacturing"],
    "mentioned_companies": [{"name": "Bosch", "context": "customer"}],
    "confidence": 0.9
  },
  "profile_text": "Plaston AG is a AG based in Widnau, Canton SG. Products and services: Industrial plastic cases, Tool storage systems. Serves: Power tool manufacturers, Electronics industry. Technologies: Injection molding, CNC machining. Certifications: ISO 9001.",
  "pages_scraped": 18,
  "content_chars": 9400
}
```

The `profile_text` field is the embedding-ready output — a single paragraph combining Zefix data and LLM extraction.

---

## How it Works

**Step 1 — Zefix fetch**
Calls `GET /company/uid/{uid}` with Basic auth. Returns the official company record.

**Step 2 — Web scraping**
Uses Crawl4AI with BFS (breadth-first search) deep crawling up to 20 pages. Skips noise pages (blog, news, impressum, cookie pages). For JavaScript-heavy single-page apps where BFS returns no content, falls back to rendering the homepage, extracting all internal links, and crawling each subpage directly.

**Step 3 — Content concentration**
Scores each sentence by B2B-relevant keyword density (product, manufacturing, ISO, customer, technology, etc.). Selects the highest-scoring sentences up to a 12,000 character budget. This concentrates the most useful information and strips noise.

**Step 4 — LLM extraction**
Sends the concentrated content to Llama 3.3 70B via CSCS. The model returns a structured JSON with products, customers, technologies, certifications, and more. Uses `response_format: json_object` for reliable JSON output.

**Step 5 — Profile text**
Combines Zefix fields (name, location, legal form, purpose) with LLM extraction into a single natural language paragraph under ~300 words. This format is optimized for sentence-transformers embedding models.

---

## Switching the LLM

To use a different LLM, set these environment variables:

```env
# OpenAI
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini

# DeepSeek
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-...
LLM_MODEL=deepseek-chat

# Local Ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.1:70b
```

---

## File Structure

```
zefix-to-embedding/
  pipeline.py   — the full pipeline (single file, no external project dependencies)
  README.md     — this file
  results/      — output JSON files (created on first run)
```
