# Module 2b: Intent Extraction + HyDE Query Generation — Research Notes

**Date:** 2026-04-15
**Status:** Research complete, implementation starting

## 1. HyDE Implementation Decisions

### Core Principle
HyDE converts "query-document similarity" into "document-document similarity."
Instead of embedding a short user query, generate a hypothetical document that WOULD match, then embed that.

**Paper:** Gao et al. (2022), "Precise Zero-Shot Dense Retrieval without Relevance Labels" (arXiv:2212.10496)

### Decision: HyDE Document Mimics supply_text
- User is looking for suppliers → searching against supply_text corpus
- Hypothetical document = "what would the ideal supplier's description look like?"
- Must match corpus format: ~120 words, plain English, same structure

### Decision: Embed as Passage, NOT Query
- LangChain's `HypotheticalDocumentEmbedder.embed_query()` calls `embed_documents()` internally
- Haystack uses `SentenceTransformersDocumentEmbedder` (not TextEmbedder) for HyDE
- For Arctic v2.0: NO prefix (passage mode), not "query: " prefix
- Reason: HyDE's entire value is that hypothetical doc lands near real docs in embedding space. Adding "query: " prefix would move it into query subspace, defeating the purpose.

### Decision: Single HyDE Document
- Multi-HyDE (n=5 with averaging) improves recall on large corpora
- At 247 documents, single HyDE is sufficient
- Saves 4x latency (one LLM call instead of five)
- Can upgrade to multi-HyDE later if corpus grows

### Parameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Temperature | 0.7 | Original paper default, good diversity |
| Target length | 100-130 words | Match corpus supply_text average (~120w) |
| Model | Llama-3.3-70B (CSCS) | Already in use, consistent |
| Num docs | 1 | Sufficient for 247-doc corpus |

### HyDE Failure Modes (from Adaptive HyDE paper, arXiv:2507.16754)
1. **Fact-bound queries** — direct lookup needs no hypothetical → bypass HyDE
2. **Unfamiliar domains** — LLM may generate off-base content → anchor with domain context
3. **Overly specific queries** — LLM may generalize, missing specifics → include all user-stated details
4. **Hallucination drift** — invented capabilities pull embedding wrong direction → contrastive encoder partially filters

## 2. Intent Extraction Architecture

### Structured Slot-Filling, NOT Open-Ended Conversation

The key design decision: treat intent elicitation as a **bounded slot-filling task**, not an open-ended conversation. The LLM extracts structured fields; deterministic code decides when to stop.

**Research basis:**
- Rasa CALM: flow-based slot collection with deterministic stopping
- FATA Framework: "First Ask Then Answer" — bounded turns
- Dialogue State Tracking literature: external stopping rules prevent infinite loops

### Intent Schema

```
REQUIRED (cannot generate HyDE without these):
- query_type: material_supplier | component_supplier | service_provider | 
              equipment_supplier | consulting_partner | logistics_provider | technology_partner
- what_is_needed: specific product/material/service/capability (user's own words)

RECOMMENDED (ask ONE question if missing):
- industry_context: can be inferred from company profile (must mark source)

OPTIONAL (extract if mentioned, NEVER ask):
- specifications, required_certifications, quantity_or_volume
- geographic_preference, urgency, budget_signal, relationship_type
```

### Per-Type Completeness Rules
| Query Type | "Complete Enough" Means |
|-----------|------------------------|
| material_supplier | Material name is specific (not "metal" but "stainless steel") |
| component_supplier | Component named with distinguishing detail |
| service_provider | Service capability named (not "machining" but "CNC milling") |
| equipment_supplier | Equipment type specific enough to search |
| consulting_partner | Consulting domain clear |
| logistics_provider | Service type + geography both specified |
| technology_partner | Technology domain specific |

### Anti-Hallucination: Three-Layer Defense

**Layer 1: Schema Constraints**
- Enums for categorical fields (query_type, urgency)
- Evidence grounding: every extracted value has a `source` field ("user_stated" / "inferred_from_profile" / "not_mentioned")

**Layer 2: Explicit Cannot-Infer Rules in Prompt**
- CANNOT add certifications user didn't mention
- CANNOT add specs from "common sense"
- CANNOT expand vague terms (user said "packaging" → don't assume "plastic packaging")
- CAN infer industry_context from company profile (mark as inferred)
- When uncertain → pick more general interpretation

**Layer 3: Chain-of-Verification**
- Before outputting JSON, verify each field: "Did the user actually say this?"
- If NO or UNCERTAIN → set to null

### Deterministic Stopping Rule (in code, NOT LLM)

```
Turn 1: User states need → LLM extracts intent
  → Complete + confidence >= 0.7 → proceed to HyDE
  → Incomplete → ask ONE closed/semi-closed question

Turn 2: User answers → LLM re-extracts
  → ALWAYS proceed to HyDE (hard cap: max 2 turns)
```

**Critical:** The LLM assesses completeness. Code decides when to stop. This prevents "ask forever" failure mode.

### Follow-Up Question Rules
- Maximum ONE question per turn
- Must be CLOSED or SEMI-CLOSED (offer options)
- Good: "What type of steel — carbon, stainless, or tool steel?"
- Bad: "Can you tell me more about your requirements?"
- Bad questions are worse than no questions (research: -13% nDCG@3)

## 3. Search Strategy: Dense-Only + HyDE

### Decision: No Hybrid Search

Based on Koray's own hybrid search benchmark (3,153 Swiss companies):
- Dense-only (Jina v3): nDCG **0.891**
- Hybrid (0.6/0.4 + funnel): nDCG 0.891 (no improvement)
- BM25-only: nDCG 0.741 (collapses on conceptual queries)

**Why hybrid adds no value here:**
1. **247 documents** — IDF statistics unreliable at this scale
2. **LLM-generated texts** — varied vocabulary, BM25 keyword overlap sparse
3. **HyDE already bridges vocabulary gap** — BM25's job is redundant
4. **Added complexity** for zero gain: bm25s dependency, stemmer, tokenization

**Substack narrative:** "Built a hybrid search benchmark → learned pipeline architecture > parameter tuning → applied that lesson here → invested in HyDE (real bottleneck) not BM25 (redundant signal)."

**Future note:** If corpus grows to thousands+ documents with raw unprocessed text, hybrid becomes worth reconsidering. Code exists in koray-kaya/hybrid-search-benchmark.

## 4. Combined Flow: Intent → HyDE → Search

```
onboard_company() → company profile (Module 2a ✅)
    ↓
discover_intent(company_profile) → structured intent + completeness check
    ↓ (1-2 turns max)
generate_hyde(intent, company_profile) → hypothetical supplier doc (~120 words)
    ↓
embed_passages(hyde_text) → 1024-dim vector (passage mode, NO prefix)
    ↓
cosine similarity vs supply_text embeddings → top-K results
```

## 5. Key Sources

**HyDE:**
- Gao et al. (2022), HyDE paper — arXiv:2212.10496
- LangChain HypotheticalDocumentEmbedder source code
- Haystack HyDE documentation
- Adaptive HyDE: "Never Come Up Empty" — arXiv:2507.16754
- Multi-HyDE for Financial RAG — arXiv:2509.16369

**Intent Elicitation:**
- AGENT-CQ: LLM-generated clarifying questions — arXiv:2410.19692
- Modeling Future Conversation Turns (ICLR 2025) — arXiv:2410.13788
- Estimating Usefulness of Clarifying Questions — arXiv:2401.11463
- Rasa CALM: flow-based slot collection
- FATA: First Ask Then Answer — arXiv:2508.08308

**Anti-Hallucination:**
- Chain-of-Verification (CoVe) prompting
- Structured output schema design (Collin Wilkins)
- Pydantic/Instructor for constrained LLM output

**Hybrid Search (Koray's benchmark):**
- Substack: workstudybuild.substack.com/p/does-hybrid-search-always-win-i-tested
- GitHub: koray-kaya/hybrid-search-benchmark

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
