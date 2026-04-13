"""Data collection pipeline: UID + Website → structured company JSON.

Takes a company (UID + website), fetches Zefix data, scrapes the website
with Crawl4AI, concentrates content, and calls LLM for structured extraction.

Does NOT generate embedding text — that's templates.py's job.

Data source: ZEFIX — Federal Commercial Registry Office (FCRO).
Open use, must provide the source.
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

# ─── Config ──────────────────────────────────────────────────────────────────

ZEFIX_USER = os.getenv("ZEFIX_USERNAME", "")
ZEFIX_PASS = os.getenv("ZEFIX_PASSWORD", "")
ZEFIX_BASE_URL = os.getenv(
    "ZEFIX_BASE_URL",
    "https://www.zefix.admin.ch/ZefixPublicREST/api/v1",
)

LLM_BASE_URL = os.getenv("CSCS_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
LLM_API_KEY = os.getenv("CSCS_API_KEY", "")
LLM_MODEL = os.getenv("CSCS_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

MAX_PAGES = 20
MAX_CHARS = 12_000
ZEFIX_DELAY = 0.5

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ─── Zefix ───────────────────────────────────────────────────────────────────


def strip_uid(uid: str) -> str:
    """Remove formatting from UID: CHE-102.473.516 → CHE102473516."""
    return uid.replace("-", "").replace(".", "")


def format_uid(raw: str) -> str:
    """Add formatting to UID: CHE102473516 → CHE-102.473.516."""
    raw = raw.strip()
    if "-" in raw:
        return raw
    digits = raw[3:]
    return f"CHE-{digits[:3]}.{digits[3:6]}.{digits[6:9]}"


def fetch_zefix(uid: str) -> dict | None:
    """Fetch company data from Zefix API by UID."""
    url = f"{ZEFIX_BASE_URL}/company/uid/{strip_uid(uid)}"
    try:
        resp = httpx.get(url, auth=(ZEFIX_USER, ZEFIX_PASS), timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and data:
            return data[0]
    except Exception as e:
        print(f"  [zefix] Error for {uid}: {e}")
    return None


def parse_zefix(raw: dict, uid: str, website: str) -> dict:
    """Map raw Zefix API response to a flat company dict."""
    address = raw.get("address") or {}
    legal_form_obj = raw.get("legalForm") or {}
    legal_form = (
        (legal_form_obj.get("shortName") or {}).get("de")
        if isinstance(legal_form_obj, dict)
        else None
    )

    street = address.get("street")
    house_number = address.get("houseNumber")
    address_street = f"{street} {house_number}" if street and house_number else street

    canton = raw.get("canton") or address.get("canton")
    capital_str = raw.get("capitalNominal")
    capital = float(capital_str) if capital_str else None

    return {
        "uid": uid,
        "name": raw.get("name", uid),
        "legal_form": legal_form,
        "status": raw.get("status"),
        "address_street": address_street,
        "address_city": address.get("city"),
        "address_zip": address.get("swissZipCode"),
        "address_canton": canton,
        "registration_date": raw.get("registrationDate"),
        "purpose": raw.get("purpose"),
        "capital": capital,
        "capital_currency": raw.get("capitalCurrency"),
        "website_url": website,
    }


# ─── Web Scraping ────────────────────────────────────────────────────────────

SKIP_URL_PATTERNS = [
    "blog", "news", "aktuell", "presse",
    "login", "signin", "register",
    "shop", "cart", "checkout",
    "impressum", "datenschutz", "privacy", "agb", "cookie",
    "sitemap", "feed", "rss",
    ".pdf", ".jpg", ".png", ".gif", ".svg",
    "mailto:", "tel:", "javascript:",
]


def _should_skip_url(url: str) -> bool:
    """Check if URL matches known noise patterns."""
    url_lower = url.lower()
    return any(p in url_lower for p in SKIP_URL_PATTERNS)


async def scrape_website(website: str, uid: str) -> list[dict]:
    """Crawl company website with BFS strategy, fallback to JS rendering.

    Returns list of {url, content} dicts with markdown text.
    """
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
    from crawl4ai.deep_crawling import BFSDeepCrawlStrategy

    pages: list[dict] = []

    browser_cfg = BrowserConfig(
        headless=True,
        user_agent="B2BTextGen/1.0 (research)",
    )

    # BFS deep crawl — primary strategy
    bfs_strategy = BFSDeepCrawlStrategy(
        max_depth=3,
        max_pages=MAX_PAGES,
    )
    run_cfg = CrawlerRunConfig(
        deep_crawl_strategy=bfs_strategy,
        page_timeout=30000,
        wait_until="domcontentloaded",
        only_text=True,
        verbose=False,
    )

    try:
        async with AsyncWebCrawler(config=browser_cfg) as crawler:
            results = await crawler.arun(website, config=run_cfg)

        if not isinstance(results, list):
            results = [results]

        for r in results:
            if not r.success:
                continue
            url = getattr(r, "url", website)
            if _should_skip_url(url):
                continue
            md = r.markdown
            content = md.raw_markdown if hasattr(md, "raw_markdown") else str(md)
            content = content.strip()
            if len(content) >= 200:
                pages.append({"url": url, "content": content})

    except Exception as e:
        print(f"  [scrape] BFS error: {e}")

    # Fallback for JS-heavy sites
    if len(pages) < 2:
        print(f"  [scrape] BFS returned {len(pages)} pages, trying JS fallback...")
        pages = await _js_fallback_crawl(website, browser_cfg)

    print(f"  [scrape] {len(pages)} pages collected for {uid}")
    return pages


async def _js_fallback_crawl(website: str, browser_cfg) -> list[dict]:
    """Render homepage with JS, extract internal links, crawl each."""
    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
    from urllib.parse import urljoin, urlparse

    pages: list[dict] = []
    base_domain = urlparse(website).netloc

    run_cfg = CrawlerRunConfig(
        page_timeout=30000,
        wait_until="networkidle",
        only_text=False,
        verbose=False,
    )

    try:
        async with AsyncWebCrawler(config=browser_cfg) as crawler:
            r = await crawler.arun(website, config=run_cfg)
            if r.success:
                md = r.markdown
                content = md.raw_markdown if hasattr(md, "raw_markdown") else str(md)
                if len(content.strip()) >= 200:
                    pages.append({"url": website, "content": content.strip()})

                html = r.html or ""
                links = re.findall(r'href=["\']([^"\']+)["\']', html)
                internal = []
                for link in links:
                    full = urljoin(website, link)
                    if (
                        urlparse(full).netloc == base_domain
                        and not _should_skip_url(full)
                        and full not in [p["url"] for p in pages]
                    ):
                        internal.append(full)

                seen = {website}
                for link in internal[:MAX_PAGES]:
                    if link in seen:
                        continue
                    seen.add(link)
                    try:
                        r2 = await crawler.arun(link, config=run_cfg)
                        if r2.success:
                            md2 = r2.markdown
                            c2 = (
                                md2.raw_markdown
                                if hasattr(md2, "raw_markdown")
                                else str(md2)
                            )
                            if len(c2.strip()) >= 200:
                                pages.append({"url": link, "content": c2.strip()})
                    except Exception:
                        pass
    except Exception as e:
        print(f"  [scrape] JS fallback error: {e}")

    return pages


# ─── Content Preparation ─────────────────────────────────────────────────────

RELEVANCE_KEYWORDS: dict[str, int] = {
    "product": 3, "service": 3, "solution": 2, "system": 2,
    "manufacture": 3, "production": 3, "technology": 3, "process": 2,
    "iso": 4, "certified": 4, "certification": 4, "quality": 2,
    "employee": 4, "employees": 4, "staff": 4, "workers": 4,
    "partner": 3, "customer": 3, "supplier": 3, "client": 2,
    "industry": 2, "sector": 2, "market": 2, "application": 2,
    "innovation": 2, "patent": 3, "research": 2, "development": 3,
    "machine": 2, "equipment": 2, "plant": 2, "facility": 2,
    "export": 2, "international": 2, "global": 2, "worldwide": 2,
    "subsidiary": 3, "group": 2, "holding": 3, "brand": 2,
}

NOISE_KEYWORDS = [
    "cookie", "cookiebot", "datenschutz", "privacy policy", "impressum",
    "google analytics", "facebook pixel", "tracking", "consent",
    "local storage", "session storage", "http-cookie",
    "newsletter abonnieren", "subscribe to", "agb",
]


def _clean_markdown(text: str) -> str:
    """Remove images, URLs, and cookie/analytics boilerplate from markdown."""
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^\)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    for pattern in [
        r"(?i)wir verwenden.*?cookies.*?(?:\n\n|\Z)",
        r"(?i)we use cookies.*?(?:\n\n|\Z)",
        r"(?i)(?:google analytics|cookiebot|facebook pixel).*?\n",
        r"(?i)(?:HTML Local Storage|HTTP[- ]Cookie).*?\n",
    ]:
        text = re.sub(pattern, "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _score_sentence(sentence: str) -> int:
    """Score a sentence by B2B keyword density. Returns -1 for noise."""
    s_lower = sentence.lower()
    if any(noise in s_lower for noise in NOISE_KEYWORDS):
        return -1
    score = 0
    for keyword, weight in RELEVANCE_KEYWORDS.items():
        if keyword in s_lower:
            score += weight
    wc = len(sentence.split())
    if wc > 10:
        score += 1
    if wc > 20:
        score += 1
    return score


def concentrate_content(pages: list[dict], max_chars: int = MAX_CHARS) -> str:
    """Select the highest-signal B2B content from scraped pages.

    Scores sentences by keyword density, deduplicates, and returns
    the top-scoring content within the character budget.
    """
    all_sentences: list[tuple[str, int]] = []

    for page in pages:
        cleaned = _clean_markdown(page["content"])
        paragraphs = re.split(r"\n\n+", cleaned)
        for para in paragraphs:
            para = para.strip()
            if len(para) < 20:
                continue
            if len(para) > 300:
                for sent in re.split(r"(?<=[.!?])\s+", para):
                    sent = sent.strip()
                    if len(sent) > 20:
                        score = _score_sentence(sent)
                        if score > 0:
                            all_sentences.append((sent, score))
            else:
                score = _score_sentence(para)
                if score > 0:
                    all_sentences.append((para, score))

    all_sentences.sort(key=lambda x: x[1], reverse=True)

    seen: set[str] = set()
    parts: list[str] = []
    total = 0
    for sent, _ in all_sentences:
        key = sent[:50].lower().strip()
        if key in seen:
            continue
        seen.add(key)
        if total + len(sent) > max_chars:
            break
        parts.append(sent)
        total += len(sent)

    return "\n\n".join(parts)


# ─── LLM Extraction ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You extract structured business data from company websites into JSON. "
    "Be thorough and specific. Return ONLY a valid JSON object."
)

USER_PROMPT = """Extract ALL business information for: {name} (UID: {uid})

Return a JSON object with these fields:

"products_services": [{{"name": "...", "description": "1 sentence", "category": "product|service"}}]
  List each distinct product line and service. A company typically has 5-15 items.

"target_customers": [{{"segment": "...", "description": "..."}}]
  List EVERY industry segment or customer type served.

"technologies": ["tech1", "tech2", ...]
  Specific technology names (e.g. "CNC milling", "SAP ERP", not generic terms).

"certifications": ["cert1", ...]
  ISO standards, quality marks, environmental standards.

"employee_range": "1-9" | "10-49" | "50-249" | "250+"

"keywords": [max 15 domain-specific terms]

"mentioned_companies": [{{"name": "...", "context": "customer|partner|supplier|group_member"}}]

"confidence": 0.0-1.0

WEBSITE CONTENT:
{content}"""


def extract_with_llm(company: dict, content: str) -> dict | None:
    """Call LLM to extract structured business profile from website content.

    Uses CSCS Swiss AI API (OpenAI-compatible) with Llama 3.3 70B.
    Returns structured dict or None on failure.
    """
    from openai import OpenAI

    if not content.strip():
        print(f"  [llm] No content for {company['name']}, skipping")
        return None

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    prompt = USER_PROMPT.format(
        name=company["name"],
        uid=company["uid"],
        content=content,
    )

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=4000,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or ""
        return json.loads(raw)
    except Exception as e:
        print(f"  [llm] Error: {e}")
        return None


# ─── Pipeline ────────────────────────────────────────────────────────────────


async def process_company(uid: str, website: str) -> dict:
    """Full collection pipeline for one company.

    ZEFIX → web scrape → content concentration → LLM extraction → JSON.
    Does NOT generate embedding text — that's handled by templates.py.
    """
    uid = format_uid(uid)
    print(f"\n{'─' * 50}")
    print(f"Processing: {uid} | {website}")

    # 1. Zefix
    print("  [1/4] Fetching Zefix data...")
    zefix_raw = fetch_zefix(uid)
    if zefix_raw:
        company = parse_zefix(zefix_raw, uid, website)
        print(f"  OK: {company['name']} ({company.get('address_city', '?')})")
    else:
        print("  FAIL: Zefix failed, using UID as name")
        company = {"uid": uid, "name": uid, "website_url": website}

    # 2. Scrape
    print("  [2/4] Scraping website...")
    pages = await scrape_website(website, uid)

    # 3. Concentrate content
    print("  [3/4] Preparing LLM input...")
    content = concentrate_content(pages)
    print(f"  OK: {len(content)} chars from {len(pages)} pages")

    # 4. LLM extraction
    print("  [4/4] LLM extraction...")
    extraction = extract_with_llm(company, content)
    if extraction:
        n_products = len(extraction.get("products_services") or [])
        confidence = extraction.get("confidence", "?")
        print(f"  OK: {n_products} products/services (confidence: {confidence})")
    else:
        print("  FAIL: LLM extraction failed or skipped")

    result = {
        "uid": uid,
        "website": website,
        "company": company,
        "extraction": extraction,
        "pages_scraped": len(pages),
        "content_chars": len(content),
    }

    # Save JSON — no profile_text, that's templates.py's job
    out_path = DATA_DIR / f"{strip_uid(uid)}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {out_path}")

    return result


async def collect_companies(companies: list[dict]) -> list[dict]:
    """Run collection pipeline for a list of companies.

    Args:
        companies: List of {"uid": "CHE...", "website": "https://..."} dicts.

    Returns:
        List of result dicts (also saved as JSON files in data/raw/).
    """
    results = []
    for i, c in enumerate(companies):
        result = await process_company(c["uid"], c["website"])
        results.append(result)
        if i < len(companies) - 1:
            time.sleep(ZEFIX_DELAY)

    print(f"\n{'=' * 50}")
    print(f"Done: {len(results)} companies processed")
    for r in results:
        name = r["company"].get("name", r["uid"])
        print(f"  {name}: {r['pages_scraped']} pages, {r['content_chars']} chars")

    return results
