# Data License and Attribution

## Source

This project uses data from **ZEFIX — the Central Business Name Index**, operated by the Swiss Federal Office of Justice (FOJ).

- Official site: https://www.zefix.ch
- Dataset on LINDAS: https://register.ld.admin.ch/.well-known/dataset/foj-zefix
- Dataset on opendata.swiss: https://opendata.swiss/en/dataset/zefix-zentraler-firmenindex

## Terms of use

**Open use. Must provide the source.**

Per the [opendata.swiss terms of use](https://opendata.swiss/en/terms-of-use), raw data and datasets published on the platform are not generally protected by copyright in Switzerland. They can be freely reused for commercial and non-commercial purposes, **provided the source is cited** (author, title, and a link to the dataset).

## Citation

When redistributing this data or derivative works, please include a note equivalent to:

> Data source: ZEFIX — Central Business Name Index, operated by the Swiss Federal Office of Justice. Open use. Must provide the source. https://www.zefix.ch

## Field provenance

Not every field in this repository comes from ZEFIX. The corpus mixes verified registry data with LLM-extracted enrichment from public company websites.

| Field | Source | Verified |
|---|---|---|
| `uid`, `name`, `legal_form`, `address_city`, `address_canton`, `purpose`, `capital` | ZEFIX registry | ✅ |
| `products_services`, `target_customers`, `technologies`, `certifications`, `keywords`, `employee_range`, `mentioned_companies`, `confidence` | LLM extraction from company websites | ❌ |
| `supply_text`, `demand_text` | LLM rewriting of the above | ❌ |
| Embeddings in `data/embeddings/*.npz` | Snowflake Arctic Embed L v2.0 / multilingual-e5-large | — |

**Derived fields are not part of the official ZEFIX record.** They reflect a best-effort LLM extraction and may be incomplete, out-of-date, or incorrect. They should not be relied on for regulatory, compliance, or legal purposes. For authoritative company data, query ZEFIX directly.

## Code license

The software in this repository (everything outside `data/`) is released under the MIT license — see [`LICENSE`](LICENSE).
