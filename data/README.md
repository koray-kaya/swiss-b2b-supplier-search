# data/

Corpus and evaluation artifacts for reproducible runs.

## Layout

```
data/
├── corpus_texts.json       # 247 companies × (supply_text, demand_text)
├── embeddings/
│   ├── arctic.npz          # Arctic Embed L v2.0 vectors (494 × 1024)
│   └── e5.npz              # multilingual-e5-large vectors (optional fallback)
├── raw/                    # 247 ZEFIX + LLM-extracted company JSONs
│   └── CHE{UID}.json
└── eval/
    ├── query_set.json      # 21 fixed evaluation queries
    ├── judgments_003.json  # 278 LLM-as-judge scores (0–3 graded)
    └── result_003.json     # Aggregated metrics
```

## Data source

ZEFIX — Central Business Name Index, operated by the Swiss Federal Office of Justice (FOJ). **Open use. Must provide the source.**

See [`../DATA_LICENSE.md`](../DATA_LICENSE.md) for the full attribution and field-by-field provenance — especially the distinction between ZEFIX-verified fields and LLM-extracted ones.

## Reproducibility

The demo (`app.py`) and the evaluation (`python -m b2b_text_gen.evaluate`) run entirely off the files in this directory. No network calls required beyond the LLM endpoint for new queries.
