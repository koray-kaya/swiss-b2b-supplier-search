# Module 3: Search Engine — Validation Report

**Date:** 2026-04-15
**Corpus:** 247 Swiss companies, Arctic v2.0 embeddings (1024-dim, L2-normalized)
**Pattern:** Self-querying decomposition → metadata pre-filter → cosine similarity

---

## 1. Index Health

| Metric | Value |
|--------|-------|
| Companies in index | 247 |
| Embedding dimension | 1024 |
| Companies with raw metadata | 241/247 (97.6%) |
| Companies with supply text | 247/247 (100%) |
| Missing metadata | 6 companies (edge case UIDs) |

---

## 2. Data Distribution Analysis

### 2.1 Geographic Distribution

| City | Count | % of Corpus |
|------|-------|-------------|
| St. Gallen | 238 | 94.1% |
| Other (8 cities) | 15 | 5.9% |

| Canton | Count | % |
|--------|-------|---|
| SG | 241 | 95.3% |
| TG | 3 | 1.2% |
| SZ, SO | 1 each | 0.4% each |

**Implication:** City/canton filters are only useful when the user specifically wants a non-St. Gallen supplier. For most queries, these filters pass 94%+ of the corpus — low selectivity.

### 2.2 Company Size

| Employee Range | Count | % |
|---------------|-------|---|
| 10-49 | 178 | 70.4% |
| 50-249 | 37 | 14.6% |
| 1-9 | 27 | 10.7% |
| 250+ | 9 | 3.6% |
| Missing | 2 | 0.8% |

**Implication:** Filtering for "250+" is very restrictive (only 8 companies in index). The "50-249 + 250+" combo is a practical "medium-to-large" filter (44 companies, 17.8%).

### 2.3 Certifications

| Metric | Value |
|--------|-------|
| Companies with any cert | 111/253 (43.9%) |
| Unique certifications | 152 |
| Top: ISO 9001 | 56 companies |
| Top: ISO 14001 | 32 companies |
| Top: ISO 27001 | 10 companies |

**Implication:** Certification is a powerful but risky filter. ISO 9001 keeps 25.5% of corpus; ISO 27001 keeps only 4.9%. Combined filters (ISO 9001 + ISO 14001) keep 13.4%.

### 2.4 Technologies

| Metric | Value |
|--------|-------|
| Companies with any tech | 198/253 (78.3%) |
| Unique technologies | 912 |
| Top: SAP ERP | 19 companies |
| Top: CNC milling | 18 companies |
| Top: CNC (fuzzy match) | 36 companies |

**Implication:** Technology vocabulary is very diverse (912 unique values). Fuzzy substring matching is essential — "CNC" catches both "CNC milling" (18), "CNC" (4), "CNC-Frasen" (2), and other variants.

### 2.5 Legal Form & Capital

| Legal Form | Count | % |
|-----------|-------|---|
| AG | 142 | 56.1% |
| GmbH | 104 | 41.1% |

| Capital Range | Count | % |
|--------------|-------|---|
| < 50K CHF | 98 | 39.8% |
| 50K-100K | 5 | 2.0% |
| 100K-500K | 126 | 51.2% |
| 500K-1M | 8 | 3.3% |
| 1M+ | 9 | 3.7% |

---

## 3. Single Filter Selectivity

How much each filter narrows the 247-company corpus:

| Filter | Remaining | % Kept | Eliminated |
|--------|-----------|--------|------------|
| city=St. Gallen | 233 | 94.3% | 14 |
| city=Zurich | 0 | 0.0% | 247 |
| canton=SG | 236 | 95.5% | 11 |
| canton=TG | 3 | 1.2% | 244 |
| legal_form=AG | 140 | 56.7% | 107 |
| employee_range=[10-49] | 178 | 72.1% | 69 |
| employee_range=[50-249, 250+] | 44 | 17.8% | 203 |
| employee_range=[250+] | 8 | 3.2% | 239 |
| min_capital=100K | 141 | 57.1% | 106 |
| min_capital=500K | 16 | 6.5% | 231 |
| min_capital=1M | 8 | 3.2% | 239 |
| certifications=[ISO 9001] | 63 | 25.5% | 184 |
| certifications=[ISO 14001] | 34 | 13.8% | 213 |
| certifications=[ISO 27001] | 12 | 4.9% | 235 |
| certifications=[ISO 9001 + 14001] | 33 | 13.4% | 214 |
| technologies=[CNC] | 36 | 14.6% | 211 |
| technologies=[SAP] | 20 | 8.1% | 227 |
| technologies=[BIM] | 8 | 3.2% | 239 |

**Key Insight:** Certifications and technologies are the most powerful filters (eliminating 75-97% of corpus). City/canton filters have almost no effect in this St. Gallen-dominated corpus.

---

## 4. Filter Combination Tests (AND Logic)

| Combination | Remaining | % | Relaxation? |
|-------------|-----------|---|-------------|
| ISO 9001 + St. Gallen | 59 | 23.9% | No |
| ISO 9001 + 50-249+ employees | 24 | 9.7% | No |
| CNC + ISO 9001 | 28 | 11.3% | No |
| SAP + AG + St. Gallen | 13 | 5.3% | No |
| ISO 27001 + 250+ + Zurich | 0 | 0.0% | Yes — dropped city, employee_range |
| ISO 9001 + ISO 14001 + 50-249+ | 16 | 6.5% | No |

**Filter relaxation works correctly:** When ISO 27001 + 250+ + Zurich produces 0 results, the system drops city first (→2 results, still <5), then employee_range (→12 results, >=5). ISO 27001 is preserved as the most semantically relevant filter.

---

## 5. Fuzzy Matching Verification

All 10 test cases PASSED:

| Company Value | Filter Value | Expected | Result |
|--------------|-------------|----------|--------|
| ISO 9001:2015 | ISO 9001 | match | PASS |
| ISO 14001:2015 | ISO 14001 | match | PASS |
| CNC milling | CNC | match | PASS |
| CNC | CNC milling | match | PASS |
| CNC-Frasen | CNC | match | PASS |
| SAP ERP | SAP | match | PASS |
| BIM | BPI | no match | PASS |
| [] (empty) | ISO 9001 | no match | PASS |
| ISO 9001, ISO 14001 | ISO 9001, ISO 14001 | match | PASS |
| ISO 9001 | ISO 9001, ISO 14001 | no match | PASS |

Bidirectional substring matching handles version suffixes (ISO 9001 vs 9001:2015), abbreviations (CNC vs CNC milling), and German variants (CNC-Frasen) without false positives (BIM vs BPI).

---

## 6. Speed Benchmarks

### 6.1 Metadata Filtering Speed (1000 iterations)

| Filter Config | Avg | P95 | Remaining |
|--------------|-----|-----|-----------|
| No filter | 0.001ms | 0.001ms | 247 |
| Single: city | 0.050ms | 0.060ms | 233 |
| Single: ISO 9001 | 0.102ms | 0.115ms | 63 |
| Single: CNC | 0.210ms | 0.235ms | 36 |
| Combo: ISO 9001 + city | 0.144ms | 0.162ms | 59 |
| Combo: CNC + ISO 9001 + 50-249+ | 0.348ms | 0.380ms | 14 |

### 6.2 Full Search Pipeline (100 iterations)

| Search Config | Avg | P95 | Candidates | Relaxations |
|--------------|-----|-----|------------|-------------|
| No filter, top-10 | 0.070ms | 0.058ms | 247 | 0 |
| ISO 9001, top-10 | 0.140ms | 0.143ms | 63 | 0 |
| CNC + ISO 9001, top-5 | 0.342ms | 0.407ms | 28 | 0 |
| Tight (relaxation), top-5 | 0.450ms | 0.478ms | 12 | 2 |

### 6.3 Pure Cosine Similarity Speed (10000 iterations)

| Corpus Size | Avg |
|-------------|-----|
| 247 (full) | 6.4 microseconds |
| 63 (filtered) | 2.7 microseconds |
| 12 (tight filter) | 1.6 microseconds |

**Summary:** Full search pipeline completes in <0.5ms. Cosine similarity takes <7 microseconds. A vector database would add connection overhead exceeding the actual search time.

---

## 7. Search Quality: Filter vs No-Filter

### 7.1 CNC Machining Supplier

Query: "Precision CNC machining for industrial components"
Filters: `certifications=[ISO 9001], technologies=[CNC]`

| | No Filter (247 candidates) | With Filter (28 candidates) |
|---|---|---|
| #1 | Laser Kosmetik GmbH (0.660) | Lindenmann Engineering (0.507) [ISO 9001:2015] |
| #2 | Grindingexpert Consulting (0.582) | Debrunner Metallservice (0.493) [ISO 9001] |
| #3 | Hoffmann Technics (0.567) | Gebr. Zotti (0.460) [ISO 9001] |
| Top-5 mean score | 0.576 | 0.474 |

**Observation:** Unfiltered search has higher scores but includes companies without CNC capability or quality certifications. Filtered search guarantees ISO 9001 + CNC technology in every result — higher precision at the cost of lower similarity scores.

### 7.2 IT Security Consulting

Query: "Cybersecurity consulting, ISO 27001 implementation"
Filters: `certifications=[ISO 27001]`

| | No Filter (247) | With Filter (12) |
|---|---|---|
| #1 | Contool AG (0.546) | ACSG Consulting (0.546) [ISO 27001] |
| #2 | ACSG Consulting (0.546) | Confedes Treuhand (0.519) [ISO 27001] |
| Top-5 mean | 0.537 | 0.511 |

**Observation:** The top result (ACSG Consulting) appears in both — it has ISO 27001 AND high semantic similarity. Filtering removes false positives like "Contool AG" that rank high semantically but lack the required certification.

### 7.3 Packaging Material Supplier

Query: "Food-grade packaging materials, PET films"
Filters: `certifications=[ISO 9001], employee_range=[50-249, 250+]`

| | No Filter (247) | With Filter (24) |
|---|---|---|
| #1 | Darmhandels AG (0.601) | Klarer Fenster AG (0.520) [ISO 9001] |
| #4 | All4Labels Schweiz (0.481) | All4Labels Schweiz (0.481) [ISO 9001, FSSC 22000] |
| Top-5 mean | 0.508 | 0.439 |

**Observation:** All4Labels (actual label/packaging company) drops from #4 to #2 when filtered — filtering promotes truly relevant suppliers. Biotta AG (#9 unfiltered → #4 filtered) is a beverage company with FSSC 22000 food safety certification — correctly promoted by filtering.

---

## 8. Score Distribution

Full corpus cosine similarity (CNC query, 247 companies):

| Metric | Value |
|--------|-------|
| Min | 0.029 |
| Max | 0.576 |
| Mean | 0.204 |
| Median | 0.187 |
| Std Dev | 0.085 |

```
Score distribution:
[0.0-0.2):  132 companies (53.4%)
[0.2-0.3):   86 companies (34.8%)
[0.3-0.4):   21 companies ( 8.5%)
[0.4-0.5):    7 companies ( 2.8%)
[0.5-0.6):    1 company   ( 0.4%)
[0.6+    ):    0 companies ( 0.0%)
```

**Key insight:** Score distribution is left-skewed. Most companies score 0.1-0.3 (low relevance). Only ~3% score above 0.4 (meaningful match). This confirms that top-K ranking is the right approach — there's clear separation between relevant and irrelevant companies.

---

## 9. Exclude-UID Test

A company searching with its own embedding:
- **With self:** #1 = B. Heer AG (score=1.000) — perfect self-match, as expected
- **Without self (exclude_uid):** #1 = B+R Logistik AG (score=0.582) — self correctly excluded

---

## 10. Summary

| KPI | Result | Status |
|-----|--------|--------|
| Index loading | 247 companies, 241 with metadata | OK |
| Fuzzy matching | 10/10 test cases passed | OK |
| Filter selectivity | Certification: 75-97% elimination, City: 0-6% | OK |
| Filter relaxation | Progressive, preserves semantic filters | OK |
| Full search speed | <0.5ms per query (filter + cosine + ranking) | OK |
| Cosine speed | 6.4 microseconds for 247 docs | OK |
| Score separation | Top-K clearly separated from rest (0.4+ vs 0.2 mean) | OK |
| Exclude-UID | Self correctly excluded from results | OK |

### What This Report Does NOT Cover (Module 4)

These metrics require LLM-as-judge evaluation:
- **Precision@K** — what % of top-K results are actually relevant suppliers?
- **Recall@K** — what % of all relevant suppliers appear in top-K?
- **F1** — harmonic mean of precision and recall
- **nDCG@K** — normalized discounted cumulative gain (position-aware)
- **MRR** — mean reciprocal rank of first relevant result
- **Filter vs no-filter comparison** — does pre-filtering actually improve these metrics?

These are the standard RAG evaluation metrics and the core content of the Substack article. They belong in Module 4: Evaluation v2.

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
