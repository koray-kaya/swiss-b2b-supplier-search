# data/eval/

Fixed evaluation set for the 247-company corpus.

## Contents

| File | What |
|---|---|
| `query_set.json` | 21 queries (7 query types × 3 examples). Each carries a center company UID and an expected query type. |
| `judgments_003.json` | 278 LLM-as-judge scores on a 0–3 graded relevance scale. |
| `result_003.json` | Aggregated metrics (nDCG@10, recall@10, MRR) per configuration and per query type. |

Intermediate runs (`judgments_001.json`, `judgments_002.json`, etc.) are kept locally but excluded from the repo via `.gitignore`.

## Methodology

**Judge model.** Claude Opus 4.6 via the Anthropic API. Deterministic temperature, one pass per candidate.

**Rubric.**

- **0** — not relevant
- **1** — marginally relevant, same broad sector
- **2** — relevant, meets most of the query's requirements
- **3** — highly relevant, a genuine match

**Threshold for "relevant".** Scores ≥ 2 count as relevant for precision, recall, F1, and MRR calculations. nDCG@10 uses the graded scores directly.

## Reproducing the numbers

```bash
python -m b2b_text_gen.evaluate
```

This reads `query_set.json` + `judgments_003.json` and recomputes the metrics reported in the top-level `README.md` and in [`../../docs/evaluation.md`](../../docs/evaluation.md). **No LLM calls are made for scoring** — the judgments are cached in `judgments_003.json`.

To re-judge from scratch (issuing fresh Anthropic API calls), remove `judgments_003.json` and rerun.
