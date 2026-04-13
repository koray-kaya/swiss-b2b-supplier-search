# B2B Text Generation for Embeddings

**Part 1 of 3** in the *B2B Matching as Search* series.

## Series Vision

B2B company matching is fundamentally a search problem. If you're looking for suppliers for company A, you take A's demand description and search it against other companies' supply descriptions — just like a search engine.

This series builds toward that vision, one project at a time:

1. **Text Generation for Embeddings** (this project) — How to convert structured company data into text that embeddings can search effectively
2. **Fine-tuned vs API Embeddings** — Do small fine-tuned models beat large API models on B2B matching?
3. **B2B Supplier Discovery Pipeline** — Full multi-signal retrieval pipeline combining text, sector, and region signals

Each project is standalone, but together they form the retrieval backbone of a B2B supplier discovery platform.

## What We Learned Before

In [Hybrid Retrieval for Text+Tables](https://github.com/koraykaya/hybrid-retrieval-text-tables), we discovered that:

- **Pipeline architecture matters more than parameter tuning** — a funnel cutoff before re-ranking changed everything
- **Text quality drives retrieval quality** — embedding models are only as good as the text you feed them
- **Hybrid search (BM25 + dense) can match or beat pure embedding search** when the pipeline is designed correctly

This project applies those lessons to B2B company matching.

## Problem

Finding B2B partners is a retrieval problem. A packaging company and a juice producer are a natural match — but only if your embedding model can see the connection between *"corrugated cardboard for transit protection"* and *"organic juice requiring protective packaging"*.

Two decisions determine whether the model sees that connection:

**1. What you write** — how you describe each company in text  
**2. How many texts you write** — one combined text, or separate texts per intent

Writing a single text per company — mixing what a company produces with what it needs to buy — collapses supply and demand signals into noise. The model cannot distinguish whether a company is a potential supplier or a potential customer. Matching quality degrades.

The correct approach is to generate **separate texts per semantic role**:

| Text | Captures |
|------|----------|
| `supply_text` | What the company produces and sells |
| `demand_text` | What the company needs to procure to operate |

Matching then becomes directional: A's `supply_text` is searched against B's `demand_text` — and vice versa.

This project systematically tests text generation strategies for both roles and measures the retrieval impact of each.

## Research Questions

1. **Single vs. multi-text:** Does separating supply and demand into distinct texts improve matching quality?
2. **Format:** For each role, which text format performs best — key-value, natural language, or structured template?
3. **Specificity:** How much detail is needed? Does adding sector, region, or product-level specificity help or hurt?

## Approach

- Generate supply and demand texts for each company using 3–4 serialization strategies
- Measure retrieval quality (precision, nDCG, MRR) per strategy and per text role
- Use real Swiss company data enriched from multiple sources (see below)
- Test with both BM25 and dense embedding search

## Status

Planning phase — project definition and research.

## Tech Stack

TBD — will be defined during research phase.

## Data Sources

Company profiles are built from two complementary sources:

| Source | What it provides |
|--------|-----------------|
| **ZEFIX** | UID, legal address, statutory purpose text — the structural skeleton |
| **Crawl4AI** (web scraping) | Products, customers, technologies extracted from company websites |

ZEFIX alone is too sparse — purpose texts like *"Herstellung von Verpackungen"* carry almost no semantic signal for embedding models. Web scraping fills the gap with richer, more specific language.

Raw scraping output is processed by an LLM extraction step that normalises and structures the data before text generation.

**ZEFIX attribution:** Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source. https://register.ld.admin.ch/.well-known/dataset/foj-zefix

## License

MIT
