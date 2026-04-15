# Module 3: Search Engine — Research Notes

**Date:** 2026-04-15
**Status:** Research complete, implementation starting

## 1. Core Insight: Not Everything Should Be Searched Semantically

Module 2b'de self-querying decomposition ile kullanici sorgusunu ikiye ayirdik:
- **semantic_query** → embedding space'te aranacak (cosine similarity)
- **metadata_filters** → yapisal olarak filtrelenecek (exact/substring match)

Bu ayrim RAG sistemlerinin performansini kanitlanmis sekilde artiriyor. Asagida akademik ve pratik kanitlar.

## 2. Filter-Then-Search: Akademik Kanit

### 2.1 Query Attribute Modeling (QAM)
**Paper:** "Query Attribute Modeling: Improving search relevance with Semantic Search and Meta Data Filtering" — arXiv:2508.04683 (Aug 2025)

**Core idea:** Kullanici sorgusunu iki paralel yola ayir:
1. **Metadata tags** — marka, malzeme, fiyat araligi gibi yapisal ozellikler
2. **Semantic elements** — baglam, niyet, implicit tercihler

**4 asamali pipeline:**
1. Query Decomposition → LLM (GPT-4) sorguyu parse eder
2. Metadata Filtering → dataset'i yapisal filtrelerle daralt
3. Similarity Search → Nomic embeddings ile cosine similarity
4. Final Ranking → Cross-encoder (msmarco-MiniLM) ile rerank

**Sonuclar (Amazon Toys dataset, 10K item):**

| Metrik | QAM | Semantic-only | BM25 | Hybrid (RRF) |
|--------|-----|---------------|------|---------------|
| mAP@5 | **52.99%** | 49.75% | 24.32% | 43.03% |
| P@5 | **36.00%** | 32.19% | 17.50% | 30.00% |

- Semantic-only'ye gore **+%6.5** iyilesme
- BM25'e gore **+%28.7** iyilesme
- Hybrid search'u bile geciyor (+%9.96)

**Bizim sistem icin anlami:** Tam olarak bizim yaptigimiz sey — LLM ile sorguyu decompose et, metadata filtrele, sonra semantic search. QAM'in rerank adimi bizde yok (247 doc'ta gereksiz), ama ilk 3 adim ayni.

### 2.2 Metadata-Driven RAG (Financial QA)
**Paper:** arXiv:2510.24402 (Oct 2025)

**Yaklasim:** Iki fazli sistem:
- **Offline:** LLM ile document-level ve chunk-level metadata uret (ozetler, entity listleri, Q&A pairleri)
- **Online:** Pre-retrieval metadata filtering + post-retrieval metadata-aware reranking

**Sonuclar:**
- Baseline (naive RAG) F1: **32.9**
- Metadata-driven F1: **43.2** → **%31 artis**
- Hallucination: %18.5 → %14.7 (azalma)

**Key insight:** "Well-designed, feature-based reranker can serve as powerful alternative to proprietary solutions while reducing latency."

### 2.3 Metadata for Better RAG
**Paper:** "Utilizing Metadata for Better Retrieval-Augmented Generation" — arXiv:2601.11863 (Jan 2026)

4 yaklasim karsilastirildi (SEC 10-K filings, OpenAI text-embedding-3-small):

| Yaklasim | Context@5 (General) | Context@5 (In-Depth) |
|----------|---------------------|----------------------|
| No metadata | 33.33% | 31.67% |
| Meta-prefix (MaT) | 55.00% | 65.00% |
| Dual-encoder (unified) | **63.33%** | 60.00% |

**3 onemli bulgu:**
1. **Intra-document cohesion artar** — ayni dokumanin chunk'lari embedding space'te yakinlasir
2. **Inter-document confusion azalir** — farkli dokumanlar daha ayirt edilir
3. **Score variance genisler** — relevant vs irrelevant ayrimi daha net

**Bizim icin:** Biz metadata'yi embedding'e gommuyor, ayri filtreliyoruz. Bu daha bile iyi cunku metadata (sehir, sertifika) semantic space'i kirletmiyor.

### 2.4 MetaRAG (Enterprise Knowledge Retrieval)
**Paper:** arXiv:2512.05411 (Dec 2025)

**Yaklasim:** LLM ile 3 kategori metadata uret:
- Content metadata (tip, keyword, entity)
- Technical metadata (servis, tool)
- Semantic metadata (ozet, intent)

**En iyi config:** Naive chunking + prefix-fusion embedding
- NDCG: **0.813**
- P@10: **0.798**
- Hit Rate@10: **0.900**
- P95 latency: **12.7-25.6ms**

**Kritik bulgu:** "Metadata %10 katki = en iyi oran. Daha fazlasi content representation'i seyreltiyor." Bu "seasoning effect" olarak adlandiriliyor — az baharat lezzet katar, cok baharat bozar.

### 2.5 Self-Query Retrieval Benchmark
**Kaynak:** DEV.to — "RAG Retrieval Performance Enhancement Practices" (2025)

| Retrieval Method | Precision | Recall | F1 Score |
|-----------------|-----------|--------|----------|
| Basic Vector | 75% | 70% | 72.5% |
| Hybrid (BM25+Dense) | 80% | 78% | 83.5% |
| **Self-Query** | **88%** | **85%** | **86.5%** |

Self-query, hybrid search'u bile geciyor. Nedeni: metadata filtreleme, semantic arama yapmadan once irrelevant dokumanlari eliyor.

## 3. Pre-Filtering vs Post-Filtering

### 3.1 Uc Yaklasim

| Yaklasim | Nasil Calisir | Avantaj | Dezavantaj |
|-----------|--------------|---------|------------|
| **Pre-filter** | Once metadata filtrele, sonra ANN/brute-force | k sonuc garantisi, precision yuksek | Buyuk corpus'ta yavaslar |
| **Post-filter** | Once ANN, sonra metadata ile ele | ANN hizi sabit | k sonuc garanti degil, recall riski |
| **In-algorithm** | HNSW/IVF icinde filtreleme | En hizli, recall korunur | Vektor DB gerektirir (Qdrant, Pinecone) |

### 3.2 Benchmark Verileri

**Kaynak:** "The Achilles Heel of Vector Search: Filters" (2025)

Azure AI Search benchmarklari (100K-1B dokuman, 1536-dim):
- **<%30 filtreleme** → pre ve post-filter performansi esit
- **>%30 filtreleme** → pre-filter avantajli
- **Cok selective filter** → exact search (brute force) en hizli

**Specific numbers:**
- Pinecone-p2: ~800 QPS (unfiltered) → ~600 QPS (filtered, 16 threads)
- Zilliz: ~750 QPS → ~700 QPS
- P95 latency: 10-30ms iyilesme (30-50ms'e dusty)
- Brute-force fallback: 200-300ms latency spike (buyuk index'lerde)

### 3.3 Bizim Karar: Pre-Filtering

**Neden pre-filter bizim icin dogru:**

1. **247 dokuman** — brute-force cosine: `hyde_embedding @ supply_embeddings.T` ~0.2ms. ANN index (HNSW, IVF) overhead'i arama suresinden fazla.

2. **Selective filtreler mumkun** — `city=Zurich` → ~5 sirket. Post-filter ile top-10'dan 9'u elenebilir, geriye 1 sonuc kalir.

3. **Metadata yapisal** — lokasyon, sertifika, sirket buyuklugu embedding'de degil. Bunlari semantic space'te aramak yanlis sonuc verir (Azure ornegi: 2010 filmi sorunca 1993-94 filmleri donuyor).

4. **k sonuc garantisi** — pre-filter her zaman istenen sayida sonuc dondurur (yeterli aday varsa).

5. **Vektör DB gereksiz** — 247 × 1024 = ~1MB RAM. NumPy brute-force yeterli. FAISS/Qdrant/Pinecone dependency eklemek karmasiklik kazandirmaz, hiz kazandirmaz.

**Kaynak destegi:**
- Azure AI Search: "prefiltering guarantees that k results are returned — bias favors recall and precision over speed"
- DEV.to: "for limited data, pre-filtering with distance-based calculations offers practical advantages"
- MLOps Community: "brute-force method is particularly suitable for small corpora where database overhead isn't necessary"

## 4. Fuzzy Metadata Matching

### 4.1 Problem

Kullanici "ISO 9001" der, corpus'ta "ISO 9001:2015" var. "CNC" der, "CNC milling" var.

### 4.2 Secenekler

| Yaklasim | Avantaj | Dezavantaj | Ornek |
|----------|---------|------------|-------|
| Exact match | Basit, hatasiz | Varyasyonlari kacirrir | "ISO 9001" ≠ "ISO 9001:2015" |
| **Substring** | Varyasyonlari yakalar | False positive riski dusuk | "ISO 9001" ⊂ "ISO 9001:2015" ✓ |
| Edit distance | Typo tolere eder | False positive riski yuksek | "BIM" ↔ "BPI" (yanlis eslesme) |
| N-gram | Konfigurasyonu iyi | Overkill kucuk vocabulary'de | 30 sertifika icin gereksiz |
| Embedding similarity | Semantic anlam | Yavas, karmasik | Basit filtre icin gereksiz |

### 4.3 Karar: Bidirectional Case-Insensitive Substring

```
Kural: Filtre degeri VEYA sirket degeri digerinin substring'i ise → eslesme
```

Ornekler:
- `filter="ISO 9001"`, `company="ISO 9001:2015"` → ✓ (filter ⊂ company)
- `filter="CNC"`, `company="CNC milling"` → ✓ (filter ⊂ company)
- `filter="CNC milling"`, `company="CNC"` → ✓ (company ⊂ filter, bidirectional)
- `filter="BIM"`, `company="BPI"` → ✗ (substring degil)
- `filter="ISO 9001"`, `company=[]` → ✗ (bos liste)

**Neden bu yeterli:**
- Vocabulary kontrollu (~30 unique certification, ~50 unique technology) — hepsi LLM-extracted
- Varyasyonlar tahmin edilebilir: versiyonlu isimler (ISO 9001:2015), kisaltmalar (CNC)
- Eslesmeyen edge case'ler (Almanca "CNC-Fräsen") HyDE semantic match'e birakilir
- Filter = bonus hassasiyet, asil guc cosine similarity'de

**Matching semantics:** Filtre listesindeki TUM degerler en az bir sirket degerinde match olmali (AND logic).
- `filter=["ISO 9001", "ISO 14001"]` → sirketin her iki sertifikasi da olmali

## 5. Filter Relaxation Strategy

### 5.1 Problem

Tight filtreler tum adaylari eleyebilir. Ornek: `city="Zurich"` + `certifications=["ISO 27001"]` → 0 sonuc.

### 5.2 Hard vs Soft Filters

**Kaynak:** OptyxStack — "Metadata Filters in RAG: Why Good Documents Disappear Before Retrieval Starts" (2025)

- **Hard filters:** Tenant isolation, access control gibi non-negotiable gates. Asla relax edilmemeli.
- **Soft filters:** Kullanici tercihleri. Ranking boost veya progressive relaxation uygulanabilir.

**Bizim durum:** Tum 7 filtre "soft" — hepsi kullanici tercihi, hicbiri guvenlik kisitlamasi degil.

### 5.3 Progressive Relaxation

```
min_candidates = 5 esigi altinda:

Relaxation sirasi (en az selective → en cok selective):
1. legal_form     → AG/GmbH ayrimi nadiren onemli
2. min_capital    → nadiren belirtilir
3. city           → canton kalir (daha genis)
4. canton         → cografi kisitlama tamamen kalkar
5. employee_range → boyut tercihi kalkar
6. certifications → onemli ama kisitlayici (%44'unde var)
7. technologies   → benzer durum
8. Full corpus    → hicbir filtre yok, uyari ile
```

Her birakilin filtre icin acik uyari mesaji: `"Relaxed: 'city' filter dropped (Zurich) — too few candidates (2 < 5)"`

**Neden bu sira:**
- Yapisal filtreler (legal form, capital, geography) semantik olarak en az anlamli
- Sertifika ve teknoloji kullanicinin gercek ihtiyacina daha yakin → en son birakilir
- Ama onlar da 0 sonuc'tan iyidir

### 5.4 Logging

Production'da olculecek metrikler (OptyxStack onerisi):
- **Empty filtered candidate rate** — filtre sonrasi 0 aday orani
- **Low candidate rate** — filtre sonrasi <5 aday orani  
- **Relaxation frequency** — hangi filtreler en cok relax ediliyor
- **Per-filter selectivity** — her filtrenin ortalama eleme orani

## 6. Implementation Architecture

### 6.1 Pipeline

```
Module 2b Output
├── hyde_embedding (1024-dim, L2-normalized, passage space)
├── metadata_filters {city, canton, employee_range, ...}
└── query_type (material_supplier, service_provider, ...)
        │
        ▼
Module 3: Search Engine
├── 1. load_index()     ← npz + raw JSON + corpus_texts (cached)
├── 2. pre-filter       ← metadata AND logic, boolean mask
├── 3. relax if needed  ← progressive fallback, warnings
├── 4. cosine search    ← hyde_embedding @ filtered_supply_embeddings.T
├── 5. top-K ranking    ← argsort descending
└── 6. build results    ← uid, name, score, supply_text, metadata
        │
        ▼
SearchResponse {results, diagnostics, warnings}
```

### 6.2 Why NumPy, Not a Vector Database

| Faktor | NumPy | Vektor DB (FAISS/Qdrant) |
|--------|-------|--------------------------|
| 247 doc arama | ~0.2ms | ~0.1ms + startup overhead |
| Memory | ~1MB | Index + metadata store |
| Dependency | Zaten var | Ek kurulum |
| Filtering | Python dict/list | DB-native (daha hizli buyuk olcekte) |
| Complexity | Minimal | Config, connection, schema |
| Scalability | <10K doc'a kadar iyi | 10K+ doc'ta gerekli |

**Karar:** NumPy. 247 doc'ta vektor DB overhead > arama suresi. Corpus 10K+ buyurse tekrar degerlendirilecek.

## 7. Score Interpretation

- L2-normalized vektorler → dot product = cosine similarity
- Deger araligi: [-1, 1], pratikte [0, 1] (pozitif embedding'ler)
- **Typical ranges** (Arctic v2.0, B2B corpus):
  - 0.7+ → cok guclu eslesme
  - 0.5-0.7 → iyi eslesme
  - 0.3-0.5 → zayif eslesme
  - <0.3 → muhtemelen ilgisiz
- Score ≠ probability. Threshold yerine relative ranking kullan.
- Top-K icinde score farki bilgilendirici:
  - Tight cluster (hepsi ~0.6) → benzer kalitede adaylar
  - Spread (0.8, 0.5, 0.3) → acik kazanan var

## 8. Key Sources

**Academic Papers:**
- QAM: "Query Attribute Modeling" — arXiv:2508.04683 (Aug 2025)
- MetaRAG: "Systematic Framework for Enterprise Knowledge Retrieval" — arXiv:2512.05411 (Dec 2025)
- Metadata-Driven RAG: arXiv:2510.24402 (Oct 2025)
- Metadata for RAG: "Utilizing Metadata for Better RAG" — arXiv:2601.11863 (Jan 2026)
- HyDE: "Precise Zero-Shot Dense Retrieval" — arXiv:2212.10496 (Dec 2022)

**Technical Blogs & Benchmarks:**
- "The Achilles Heel of Vector Search: Filters" (2025) — pre/post filter benchmarks
- OptyxStack: "Metadata Filters in RAG: Why Good Documents Disappear" (2025)
- Azure AI Search: "Boost RAG Performance with Metadata Filters" (Microsoft, 2025)
- "Pre and Post Filtering in Vector Search" (DEV.to, 2025)
- "RAG Retrieval Performance Enhancement" — self-query benchmark (DEV.to, 2025)

**Frameworks & Patterns:**
- LangChain SelfQueryRetriever — production self-querying pattern
- Haystack QueryMetadataExtractor — LLM-based filter extraction
- Elastic Search Labs: "Self querying retrievers with Elasticsearch"

**Koray's Prior Work:**
- Hybrid Search Benchmark: github.com/koray-kaya/hybrid-search-benchmark
- Finding: dense = hybrid at 3,153 Swiss companies → no BM25 needed here either

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
