# Module 1: Corpus Embedding — Research Notes

**Date:** 2026-04-15
**Status:** Research complete, implementation starting

## 1. E5 Model — How It Works

**Paper:** Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training" (arXiv:2212.03533)

**Our model:** `intfloat/multilingual-e5-large` (560M params, 1024-dim, 512 max tokens)

### Training (two stages)
1. **Weakly-supervised pre-training**: 1.3B text pairs (Reddit, Wikipedia, StackExchange) filtered to 270M high-quality pairs. Batch size 32,768. InfoNCE loss, temperature 0.01.
2. **Supervised fine-tuning**: MS-MARCO, Natural Questions, NLI — 5.08M labeled pairs with hard negatives + knowledge distillation from cross-encoder teachers.

### The prefix system ("query:" / "passage:")
Not optional decoration — architectural. The model was trained with these prefixes as soft task indicators:
- `"query: "` → "I am seeking information" (short, intent-focused)
- `"passage: "` → "I contain information" (long, content-rich)

Omitting prefixes causes measurable performance degradation.

**Usage rules:**
- Asymmetric tasks (search): `"query: "` for queries, `"passage: "` for documents
- Symmetric tasks (similarity): `"query: "` for both sides

### Significance
E5 was the **first embedding model to beat BM25** on BEIR zero-shot retrieval (42.9 vs 41.7 nDCG@10). This marked the turning point where semantic search surpassed keyword search.

## 2. Snowflake Arctic Embed L v2.0

**Model ID:** `Snowflake/snowflake-arctic-embed-l-v2.0`
**Available on CSCS:** Yes (confirmed via API)
**Architecture:** XLM-RoBERTa + RetroMAE (568M params, 1024-dim, 8192 max tokens)

### Training (three stages)
1. Masked Language Modeling (pre-existing RetroMAE checkpoint)
2. Contrastive pretraining: 1.41B query-doc pairs, batch 32,768, temp 0.02
3. Contrastive finetuning: hard negative mining with Stella 1.5B teacher, 97% FP threshold

### Key differences from E5
- **Prefix system:** Only queries get `"query: "`. Documents get NO prefix (raw text).
- **Pooling:** CLS token (not mean pooling like E5)
- **Context:** 8,192 tokens via RoPE (16x longer than E5's 512)
- **MRL:** Supports dimension reduction (1024 → 256 with ~2-3% quality loss)
- **Training data focus:** DE 16.5%, FR 11.1%, EN 37.3% — strong European language coverage

## 3. Head-to-Head Comparison

### Benchmarks (nDCG@10)

| Benchmark | Arctic v2.0 | E5-large | Winner |
|-----------|-------------|----------|--------|
| MTEB-R (English retrieval) | **0.556** | 0.514 | Arctic (+8%) |
| CLEF (Multilingual, DE/FR) | **0.541** | 0.431 | Arctic (+25%) |
| MIRACL | 0.649 | 0.651 | Tie |

**CLEF is the most relevant benchmark** for our Swiss B2B data — it tests German, French, and English on non-Wikipedia, out-of-domain data.

### Practical differences

| Aspect | Arctic v2.0 | E5-large |
|--------|-------------|----------|
| Runs on | CSCS API (HTTP) | Local (SentenceTransformer) |
| Internet needed | Yes | No |
| Speed for 250 docs | ~minutes (API calls) | ~seconds (local) |
| Offline loops | Not ideal | Perfect |

## 4. Asymmetric vs Symmetric Retrieval

**Symmetric:** Both sides are structurally similar (question ↔ question).
**Asymmetric:** Query and document are structurally different (short intent → long document).

Our project is **asymmetric retrieval**:
- Corpus (passage): Rich, broad company descriptions covering all aspects
- Query: User's specific intent — "I need a titanium aerospace parts manufacturer"

E5 and Arctic both support asymmetric retrieval through their prefix systems. This is the correct approach for our B2B matching use case.

## 5. Text Length & Embedding Quality

- **E5 max:** 512 tokens (~380-420 English words). Content beyond this is silently truncated.
- **Arctic v2 max:** 8,192 tokens (~6,000 words). Much more headroom.
- **Our corpus:** avg 119 words (~160-200 tokens) — safely within both limits.
- **Sweet spot:** 128-512 tokens. Too short (<20 tokens) = weak signal. Too long = mean pooling dilutes the signal.

## 6. Normalization & Similarity

Both models require **explicit L2 normalization** of output vectors.

After normalization: **dot product = cosine similarity** (mathematically identical).
- `normalize_embeddings=True` in SentenceTransformer
- Then `embeddings @ query.T` gives cosine similarity

Our current `embed.py` already does this correctly.

## 7. Storage Decision

250 docs × 1024 dims × 4 bytes = **~1 MB**. Trivially small.

**Chosen format:** NumPy `.npz`
- Store multiple arrays in one file: `np.savez('embeddings.npz', embeddings=emb, uids=ids)`
- FAISS is overkill for 250 docs (matters at 100k+)
- Brute-force dot product in NumPy: microseconds for 250 vectors

## 8. Key Sources

- Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training" (arXiv:2212.03533)
- Multilingual E5 Technical Report (arXiv:2402.05672)
- HuggingFace: intfloat/multilingual-e5-large model card
- HuggingFace: Snowflake/snowflake-arctic-embed-l-v2.0 model card
- LongEmbed (arXiv:2404.12096) — text length impact on embeddings

## 9. Decision

**Plan:** Implement both models, run side-by-side comparison on our 247-company corpus, then choose based on actual retrieval quality — not just benchmarks.

**Expectation:** Arctic v2.0 should win, especially for our multilingual Swiss data (CLEF +25%).

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
