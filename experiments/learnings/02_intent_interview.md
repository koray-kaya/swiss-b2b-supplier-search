# Module 2: Intent Interview + Query Generation — Research Notes

**Date:** 2026-04-15
**Status:** Research complete, implementation starting

## 1. Conversational Search — Academic Foundation

**Key paper:** Radlinski & Craswell (2017), "A Theoretical Framework for Conversational Search" (CHIIR 2017)

Five principles for conversational search systems:
1. **User Revealment** — help the user express their true information need
2. **System Revealment** — show what the system can do
3. **Mixed Initiative** — both system and user can direct the conversation
4. **Memory** — refer back to earlier parts of the conversation
5. **Set Retrieval** — reason about complementary result sets

**Survey:** Mo et al. (2024), "A Survey of Conversational Search" (arXiv:2410.15576)
- Four modules: query reformulation, search clarification, conversational retrieval, response generation
- Key finding: dense retrievers encoding entire context outperform those using only reformulated queries

## 2. How Many Questions? — 3-5 Is Optimal

Research findings on diminishing returns:
- 3 questions → 41% intent identification
- 4 questions → 52%
- 5 questions → 59%
- Beyond 5 → minimal improvement

**Critical:** Question QUALITY matters more than quantity. Bad questions reduce performance by 13% compared to no questions at all.

**Source:** "Clarifying the Path to User Satisfaction" (EACL 2024 Findings)

## 3. Reference Interview Model (Library Science)

The original concept behind intent elicitation. RUSA (ALA) guidelines:
- Start with **open-ended** questions (never yes/no)
- **Paraphrase** to confirm understanding
- **Follow up** to verify satisfaction
- Only 55-65% of users leave satisfied — usually because librarians skip follow-up

Our system applies this: crawl first → show findings → ask for corrections → then ask intent.

## 4. Query Generation Approaches

### A) LLM Summary (Most common in production)
Summarize conversation into focused query text.
- Simple, fast, predictable
- Used by most RAG systems

### B) HyDE — Hypothetical Document Embeddings (Our choice)
**Paper:** Gao et al. (2022), "Precise Zero-Shot Dense Retrieval without Relevance Labels" (ACL 2023, arXiv:2212.10496)

**Core idea:** Instead of embedding the short user query, ask an LLM to generate a hypothetical document that WOULD match the query. Embed that document instead.

**Why it works:** Short queries (5-10 words) produce weak embeddings — not enough semantic signal. A hypothetical document (100-150 words) is structurally similar to corpus documents, so it lands closer in embedding space.

**Important detail:** The hypothetical document may contain hallucinations — that's OK. We never read it. We only use its embedding as a "search probe" in vector space.

**Results:** Matches fine-tuned retrievers with zero training data. 3-15% improvement over standard query embedding.

**How we use it:**
1. User gives company UID → system crawls → builds company profile
2. User states intent ("I need a steel supplier")
3. LLM generates: "What would the ideal supplier look like?" (hypothetical passage)
4. Embed this passage with embed_passages (NOT embed_queries — because it resembles a passage)
5. Cosine search against corpus → top-K results

**Analogy:** Finding someone in a crowd.
- Normal query: "Tall person" → too vague, many matches
- HyDE: "Tall, blue shirt, glasses, holding coffee" → specific, finds the right person

### C) Multi-Query Decomposition
Break one query into 3-5 sub-queries by facet (industry + capability + location + size).
Each sub-query retrieves independently, then merge results.
- LangChain MultiQueryRetriever, LlamaIndex Query Transform
- Good for complex B2B queries with 7-12 facets

### D) Query2Doc
**Paper:** Wang et al. (2023), "Query2Doc: Query Expansion with Large Language Models" (EMNLP 2023)
Similar to HyDE but concatenates pseudo-document WITH original query.
3-15% improvement on MS-MARCO/TREC DL.

## 5. Our Conversation Flow (Finalized)

```
User enters UID or website URL
    ↓
System crawls website (collect.py pipeline — already built)
    ↓
System shows: "I found these about your company:
  - Products: steel reinforcement, BAMTEC systems
  - Industry: construction
  - Customers: building contractors
  Want to add or correct anything?"
    ↓
User confirms or adds info
    ↓
System asks: "What kind of supplier/partner are you looking for?"
    ↓
User states intent
    ↓
(Optional) System asks clarifying question if intent is vague
    ↓
System confirms: "So you're looking for X — is that right?"
    ↓
LLM generates hypothetical supplier document (HyDE)
    ↓
Embed hypothetical document → cosine search → top-K results
```

**Key UX decision:** Don't ask "tell me about your company" — crawl first, then show findings. Creates a "wow" moment and saves user effort.

## 6. Query Length for Dense Retrieval

- **Sweet spot:** 50-150 words for query text
- Too short (<10 words) → weak embedding signal
- Too long (>300 words) → mean pooling dilutes signal
- HyDE naturally produces 100-150 word queries (passage-length) — ideal for our corpus

## 7. B2B Search Specifics

- B2B queries are more complex than consumer: multi-faceted requirements
- Average B2B query decomposes into 7-12 sub-queries
- 25% of B2B buyers now use GenAI for supplier research (Digital Commerce 360, 2025)
- Academic: "Online content match-making in B2B markets" (Industrial Marketing Management, 2020) — Doc2Vec for B2B matching across 180M sessions

## 8. Key Sources

**Conversational Search:**
- Radlinski & Craswell (2017), "A Theoretical Framework for Conversational Search" (CHIIR 2017)
- Mo et al. (2024), "A Survey of Conversational Search" (arXiv:2410.15576)
- TREC CAsT (2019-2021) — Conversational Assistance Track

**Intent Elicitation:**
- Zamani et al. (2020), "Generating Clarifying Questions for IR" (WWW 2020) + MIMICS dataset
- "Clarifying the Path to User Satisfaction" (EACL 2024)
- RUSA Reference Interview Guidelines (ALA, 2023)

**Query Generation:**
- Gao et al. (2022), "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE) — arXiv:2212.10496
- Wang et al. (2023), "Query2Doc" (EMNLP 2023)
- ConvGQR (ACL 2023), IterCQR (NAACL 2024)

**B2B:**
- "Online content match-making in B2B markets" (Industrial Marketing Management, 2020)
- Digital Commerce 360 — GenAI in B2B vendor discovery (2025)

**Production Systems:**
- Perplexity: 5-stage RAG pipeline, multi-turn search plans
- ChatGPT Search: query reformulation → retrieval → synthesis
- Microsoft Azure RAG: +22 NDCG@3 with query rewriting + semantic ranker

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
