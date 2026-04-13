# St. Gallen Verified Companies

This folder contains the verified company dataset from the St. Gallen pilot enrichment process (Alignor / Graviton project, Phase 2 — Spring 2026).

## File

| File | Description |
|------|-------------|
| `st_gallen_pilot_companies.json` | 515 verified SMEs from the canton of St. Gallen |

## Data Structure

Each entry in the JSON array contains the following fields:

```json
{
  "uid": "CHE-XXX-XXX-XXX",
  "website": "https://company.ch/",
  "search_hints": "Company Name AG",
  "tech_stack": {
    "cms": "WordPress",
    "framework": "Elementor",
    "ecommerce": null,
    "hosting": "Standard WordPress hosting",
    "language": "de",
    "ssl": true
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `uid` | string | Swiss company identifier (CHE format, from Zefix) |
| `website` | string | Verified and accessible company website (HTTP 200) |
| `search_hints` | string | Company name used during enrichment |
| `tech_stack` | object | Detected CMS, framework, e-commerce platform, hosting, language, SSL |

## Dataset Statistics

| Metric | Value |
|--------|-------|
| Total companies | 515 |
| Verified UIDs | 515 (100%) |
| Verified websites | 515 (100%) |
| Validation accuracy | 100% VALID_STRICT (n=50 sample) |
| Source pool | 5,045 active SMEs (AG + GmbH) from Zefix |
| Canton | St. Gallen, Switzerland |

## How This Data Was Collected

1. **Source:** Zefix (Swiss Central Business Register) — 8,370 active companies in St. Gallen
2. **SME filter:** Active AG and GmbH companies only → 5,045 SME pool
3. **Website enrichment:** Automated search + HTTP validation using Python (ThreadPoolExecutor)
4. **Validation:** HTTP 200 check + manual spot-check on n=50 sample
5. **Cleaning:** Removed 14 problematic entries; re-enriched from remaining pool to reach 515

## Usage Notes

- All UIDs are in CHE format (e.g., `CHE113386956`) and can be queried against the [Zefix API](https://www.zefix.admin.ch/ZefixPublicREST/)
- All websites have been verified to return HTTP 200 at time of collection (March 2026)
- `tech_stack` data is detected automatically and may not be 100% accurate — treat as indicative
- This dataset is intended as input for the Alignor pipeline (Steps 3–9: scraping, LLM extraction, embedding, matching)

## Source Project

Part of the **Alignor** B2B matching platform project (formerly Graviton).
- Original data: `config/st_gallen/st_gallen_pilot_companies.json`
- Enrichment guide: `config/st_gallen/ENRICHMENT_README.md`
- Last updated: March 2026
