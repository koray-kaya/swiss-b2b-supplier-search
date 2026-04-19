# Swiss B2B Supplier Search

Dense retrieval over 247 Swiss B2B companies, with HyDE-generated queries and filter triage by field provenance. On a 21-query / 278-judgment evaluation, nDCG@10 reaches **0.804**.

> **Full write-up:** [Rewriting the Text Your Embedder Sees](https://workstudybuild.substack.com/p/rewriting-the-text-your-embedder)

---

## What it does

B2B supplier matching is, fundamentally, a search problem. Given a buyer's sourcing need, the task is to retrieve the right supplier from a corpus — the same shape as a search engine.

Treating it this way surfaces a specific challenge: the two sides are asymmetric. A company profile is ~120 words of rich description; a buyer intent is 10–20 words. They have to meet in the same embedding space, so both need to be rewritten.

The pipeline has three parts:

1. **Corpus text.** Each company's structured record is rewritten by an LLM into two natural-language paragraphs — a `supply_text` (what they sell) and a `demand_text` (what they buy). Each becomes a 1024-dim vector.
2. **Query text (HyDE).** A short buyer intent is expanded into a hypothetical 120-word supplier profile, then embedded as a **passage** (not a query). Document-to-document similarity replaces document-to-query similarity.
3. **Filter triage.** Only ZEFIX-verified fields (city, canton, legal form, capital) are used as hard filters. LLM-extracted fields (certifications, technologies, products) flow through the semantic text, where missing values don't eliminate a company outright.

![Pipeline overview](docs/assets/pipeline.png)

---

## Demo

```bash
git clone https://github.com/koray-kaya/swiss-b2b-supplier-search
cd swiss-b2b-supplier-search
pip install -e .
cp .env.example .env           # add LLM + embedding API keys
python app.py                  # http://localhost:7860
```

A Gradio UI opens. Type a sourcing need in free text; the system extracts intent, asks up to one clarifying question, generates a HyDE profile, and returns the top matches with a confidence band (Strong / Possible / hidden).

![Demo](docs/assets/demo.gif)

*Higher quality: [`docs/assets/demo.mp4`](docs/assets/demo.mp4).*

### API endpoints

Two endpoints are needed at runtime:

- **LLM** (intent extraction + HyDE generation) — any OpenAI-compatible endpoint: OpenAI, DeepSeek, Together, Groq, Swiss AI, etc. See [`.env.example`](.env.example) for the exact variables.
- **Embeddings** (query-side) — any OpenAI-compatible endpoint serving the model `Snowflake/snowflake-arctic-embed-l-v2.0`. Self-hosting with HuggingFace TEI is the simplest key-free option; hosted providers like HuggingFace Inference Endpoints, Snowflake Cortex, or Swiss AI also work.

Corpus embeddings are pre-computed and committed to the repo. Only the HyDE-generated query text is embedded at runtime — one embedding call per search.

---

## Three things you can do

**Run the demo.** The web UI above. Try the provided examples or pick a buyer company from the dropdown for richer HyDE context.

**Reproduce the evaluation.** The scored query set and judgments are committed to the repo:

```bash
python -m b2b_text_gen.evaluate
```

This runs the 21-query evaluation against the 247-company corpus with a fixed judgment set and reports nDCG@10, recall@10, and MRR. The numbers match the ablation table below.

**Rebuild the corpus from scratch (optional).** If you want to regenerate embeddings from the raw ZEFIX + website data, you need a ZEFIX account and an LLM key. See [`scripts/build/`](scripts/build/) for the pipeline order: `run_collection.py` → `generate_corpus.py` → `build_embeddings.py`.

---

## Design notes

Four decisions did most of the work. Each has a longer write-up in [`docs/learnings/`](docs/learnings/).

| Decision | Why | Reference |
|---|---|---|
| Two texts per company, not one | A single text averages supply and demand vectors; neither side matches well | [corpus_embedding](docs/learnings/01_corpus_embedding.md) |
| HyDE output embedded as passage, not query | Asymmetric encoders (E5, Arctic) treat `query:` and `passage:` prefixes differently; a wrong prefix erases the HyDE gain | [intent_extraction_hyde](docs/learnings/03_intent_extraction_hyde.md) |
| Filter by field provenance, not importance | Official records are verified; LLM extractions are estimates — filtering on estimates silently eliminates correct answers | [search_engine](docs/learnings/04_search_engine.md) |
| Per-type specificity gates for clarification | A single targeted follow-up question helps; open-ended "tell me more" hurts. Max two turns, then commit | [intent_interview](docs/learnings/02_intent_interview.md) |

The largest single improvement came from moving certifications out of the hard filter into the HyDE text: nDCG@10 rose from 0.444 to 0.794. The remaining filter contributes +0.010 on top.

---

## Evaluation

Setup: 21 fixed queries (7 query types × 3 examples each), each candidate judged by Claude Opus 4.6 on a 0–3 graded relevance scale. 278 judgments total.

| Configuration | nDCG@10 | Recall@10 | MRR |
|---|---|---|---|
| HyDE only | 0.794 | **0.718** | **0.490** |
| HyDE + ZEFIX filter | **0.804** | 0.587 | 0.425 |

The ZEFIX filter improves ranking quality by a small margin at a recall cost — the expected trade-off. Full breakdown by query type, including the cases where filtering over-eliminates, is in [`docs/evaluation.md`](docs/evaluation.md).

---

## Data

This project uses data from **ZEFIX — the Central Business Name Index**, operated by the Swiss Federal Office of Justice (FOJ).

Terms of use: **Open use. Must provide the source.**

- Source: https://www.zefix.ch
- Dataset: https://register.ld.admin.ch/.well-known/dataset/foj-zefix

Only the following fields come from the official ZEFIX record:

| Field | Source | Verified |
|---|---|---|
| `uid`, `name`, `legal_form`, `address_city`, `address_canton`, `purpose`, `capital` | ZEFIX | Yes |
| `products`, `target_customers`, `technologies`, `certifications`, `keywords`, `employee_range` | LLM extraction from company websites | No |
| `supply_text`, `demand_text` | LLM rewriting of the above | No |

Derived fields are **not** part of the official ZEFIX record. See [`DATA_LICENSE.md`](DATA_LICENSE.md) for the full attribution.

---

## Tech stack

- **Embedding model:** Snowflake Arctic Embed L v2.0 (1024-dim). E5-large is supported as a local alternative in [`b2b_text_gen/embed.py`](b2b_text_gen/embed.py).
- **LLM:** Any OpenAI-compatible chat endpoint (OpenAI, DeepSeek, Together, Groq, Swiss AI, self-hosted, etc.).
- **Judge model:** Claude Opus 4.6 via the Anthropic API for the evaluation set.
- **Search:** brute-force cosine similarity over 494 vectors (supply + demand). No FAISS — not needed at this scale.
- **UI:** Gradio.

---

## Repository layout

```
b2b_text_gen/          # Runtime package
  embed.py             # Embedding models (Arctic, E5)
  interview.py         # Intent extraction + HyDE generation
  search.py            # Metadata filter + dense retrieval
  evaluate.py          # Offline evaluation with LLM-as-judge
  collect.py           # ZEFIX + LLM extraction (used by scripts/build/)
scripts/
  build/               # One-time corpus build pipeline (optional)
  smoke_test.py
data/
  corpus_texts.json    # 247 × (supply_text, demand_text)
  embeddings/          # Pre-computed corpus vectors (.npz)
  raw/                 # 247 ZEFIX + LLM-extracted company JSONs
  eval/                # Query set + judgments
docs/
  learnings/           # Design notes per module
  evaluation.md        # Detailed ablation results
  assets/              # Diagrams and screenshots
app.py                 # Gradio demo
```

---

## License

Code: [MIT](LICENSE).

Data: see [`DATA_LICENSE.md`](DATA_LICENSE.md). Redistribution is permitted under the ZEFIX terms of use, with source attribution.

---

## Further reading

- [HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) — Gao, Ma, Lin & Callan (2022).
- [Snowflake Arctic Embed v2](https://www.snowflake.com/en/blog/arctic-embed-2-multilingual/) — model used for both corpus and HyDE vectors.
- [ZEFIX dataset on opendata.swiss](https://opendata.swiss/en/dataset/zefix-zentraler-firmenindex).

---

Built by [Koray Kaya](https://workstudybuild.substack.com). I build AI retrieval systems for industrial applications in Switzerland.
