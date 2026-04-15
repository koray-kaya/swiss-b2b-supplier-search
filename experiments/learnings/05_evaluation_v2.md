# Module 4: Evaluation v2 — Research Notes

**Date:** 2026-04-15
**Status:** Research complete, implementation starting
**Context:** Module 3 (search engine) tamamlandi. Simdi filter-then-search pattern'inin gercekten ise yarayip yaramadigini kanitlamamiz lazim. Bu, Substack yazisinin ana hikayesi.

## 1. Neden Evaluation Kritik?

Module 3 validation raporunda filter davranisi ve hiz olctuk — ama bunlar **mekanik** testler.
Asil soru: **"Filter-then-search gercekten DAHA IYI tedarikci buluyor mu?"**

Bunu kanitlamak icin:
- Ground truth olustur (LLM-as-judge)
- Retrieval metriklerini olc (Precision, Recall, F1, nDCG, MRR)
- Ablation study yap: filter var vs yok karsilastirmasi
- Sonuclari portfolio ve Substack icin raporla

## 2. RAG Evaluation Metrikleri — Tam Liste

### 2.1 Retrieval-Level Metrikleri (Bizim Odagimiz)

| Metrik | Formula | Ne Olcer | Neden Onemli |
|--------|---------|----------|--------------|
| **Precision@K** | relevant_in_top_k / K | Top-K'nin ne kadari dogru | Noise: yanlislar context'i kirletir, halucinasyon artar |
| **Recall@K** | relevant_in_top_k / total_relevant | Dogru sonuclarin ne kadari bulundu | Coverage: onemli tedarikci kacirildiysa kullanici memnuniyeti duser |
| **F1@K** | 2 * P * R / (P + R) | Precision-Recall dengesi | Tek sayi ile karsilastirma |
| **MRR** | 1 / rank_of_first_relevant | Ilk dogru sonucun pozisyonu | UX: kullanici ilk sonucu gorur, #1'de olması kritik |
| **nDCG@K** | DCG@K / ideal_DCG@K | Siralama kalitesi (position-aware) | En zengin metrik: hem relevance hem pozisyon onemli |

### 2.2 Formüller

**Precision@K:**
```
P@K = |{relevant docs in top-K}| / K
```

**Recall@K:**
```
R@K = |{relevant docs in top-K}| / |{all relevant docs}|
```

**MRR (Mean Reciprocal Rank):**
```
MRR = (1/|Q|) * SUM(1/rank_i)  where rank_i = position of first relevant result
```

**nDCG@K (Normalized Discounted Cumulative Gain):**
```
DCG@K = rel_1 + SUM(rel_i / log2(i+1))  for i=2..K
IDCG@K = DCG with ideal ranking (all relevant docs first)
nDCG@K = DCG@K / IDCG@K
```

**Graded relevance icin nDCG:** Bizim confidence skorlari (0-1) dogrudan relevance grading olarak kullanilabilir.

### 2.3 Good vs Bad Thresholds (2025 Standards)

**Kaynak:** LangCopilot RAG Evaluation 101, Qdrant Best Practices

| Metrik | Minimum | Hedef | Kritik Uygulamalar |
|--------|---------|-------|-------------------|
| Precision@K | 50% | >=70% | Genel QA |
| Recall@K | 60% | >=80% | Medikal/Legal |
| MRR | 0.5 | >0.7 | Pozisyon-hassas |
| nDCG@10 | 0.70 | >0.85 | Domain-spesifik |

**Bizim durum:** B2B supplier matching, domain-spesifik. Hedef: nDCG@10 > 0.70, Precision@5 > 60%.

### 2.4 Generation-Level Metrikleri (Su An Degil)

Bu metrikleri Module 5 (chatbot) sonrasinda olcecegiz:
- **Faithfulness** — LLM yaniti retrieved context'e mi dayaniyor?
- **Answer Relevance** — Yanit soruyu cevapliyor mu?
- **Hallucination Rate** — Uydurma bilgi var mi?

Module 4 sadece **retrieval** kalitesine odaklanacak.

## 3. LLM-as-Judge Yaklasimi

### 3.1 Neden LLM-as-Judge?

- 247 sirket, binlerce potansiyel pair → insan annotation pratik degil
- LLM-as-judge scalable, tekrarlanabilir, ve %80+ human agreement (SIGIR 2025)
- Bizde zaten calisan bir judge var (`judge.py` — `find_expected_suppliers()`)

### 3.2 Mevcut Judge Analizi

Mevcut `judge.py`:
- **Center company approach** — rastgele bir "musteri" sec, pool'dan tedarikci bul
- **Confidence-weighted precision** — LLM her tedarikci icin 0-1 confidence veriyor
- **Pool-based** — 30 sirketlik havuzdan degerlendirme

**Sorunlar:**
1. Pool rastgele — ayni sirketi farkli havuzlarda farkli degerlendirirlebilir
2. Pool kucuk (30) — gercek corpus 247, recall anlamli degil
3. Demand text / supply text jenerik template'lerden uretiliyor (autoresearch)
4. Module 3'un HyDE + filter pipeline'ini kullanmiyor

### 3.3 Yeni Judge Tasarimi

**Degisiklikler:**
1. **Tam corpus evaluation** — 247 sirketin tumune karsi, pool-based degil
2. **HyDE-based retrieval** — Module 3'un `search()` fonksiyonunu kullan
3. **Ablation**: Ayni query'yi filter ile ve filtersiz calistir, karsilastir
4. **Graded relevance** — binary (relevant/not) yerine 0-3 skala
5. **Daha zengin metrikler** — F1'e ek olarak nDCG, MRR

### 3.4 Graded Relevance Skalasi

**Kaynak:** TREC evaluation standards, LLM-as-judge best practices (Evidently AI 2025)

| Skor | Anlam | Ornek |
|------|-------|-------|
| 3 | **Highly Relevant** — dogrudan tedarikci olabilir | CNC atolyesi → metal isleyen firmaya |
| 2 | **Relevant** — makul tedarikci, ama tam uyum degil | Genel muhendislik → spesifik malzeme |
| 1 | **Marginally Relevant** — cok dolayli baglanti | IT danismanlik → metal isleyen firma |
| 0 | **Not Relevant** — hicbir tedarik iliskisi yok | Kozmetik → insaat |

**Neden 4-point skala:**
- Binary (0/1) cok kaba — "iyi eslesme" ile "mukemmel eslesme" ayirt edilemiyor
- 5+ skala LLM'de tutarsiz (Evidently AI: "binary or three-option scales outperform")
- 4-point: yeterince granular nDCG icin, yeterince basit tutarlilik icin

### 3.5 Judge Prompt Tasarimi

**Best practices (Evidently AI, MonteCarloData 2025):**
- Tek seferde tek kriter degerlendir (multi-criteria → tutarsizlik)
- Her skor ne anlama geliyor acikca tanimla
- Chain-of-thought: once dusun, sonra skorla
- JSON output: parse edilebilir, analiz icin
- Dusuk temperature (0.0): tutarlilik icin

## 4. Ablation Study Tasarimi

### 4.1 Ana Hikaye

**Soru:** "Self-querying decomposition (metadata filter + semantic search) sadece semantic search'ten daha mi iyi?"

**Kanitlama yontemi:** Ayni sorguyu iki farkli konfigurasyonla calistir:

| Config | Filter | HyDE | Aciklama |
|--------|--------|------|----------|
| **A: Baseline** | Yok | Var | Sadece semantic search (HyDE embedding vs tum corpus) |
| **B: Filter+Search** | Var | Var | Metadata pre-filter → daraltilmis corpus'ta semantic search |

### 4.2 Test Senaryolari

Her test senaryosu:
1. Bir "musteri" sirket sec (center company)
2. LLM ile bu sirketin tedarikci ihtiyacini olustur (query_type + semantic_query + metadata_filters)
3. Config A ile search yap → top-K sonuc
4. Config B ile search yap → top-K sonuc
5. LLM-as-judge ile her iki sonuc setini degerlendir
6. Metrikleri hesapla

### 4.3 Evaluation Round Sayisi

- **Variance reduction** icin yeterli round gerekli
- 247 sirketin hepsini center olarak kullanmak ideal ama pahalı (LLM calls)
- **Karar: 20-30 round** — istatistiksel anlamlilik icin yeterli, maliyet kontrol altinda
- Stratified sampling: her query_type'dan en az 2-3 round

### 4.4 Istatistiksel Anlamlilik

**Kaynak:** Two-Step RAG paper (IEEE Latin America Transactions)

- Paired test (ayni query, iki config) → Wilcoxon signed-rank test veya paired t-test
- Bootstrap confidence intervals (n=30 ile yeterli)
- Effect size: Cohen's d veya raw improvement ratio

## 5. Mevcut Kodu Ne Kadar Reuse Edebiliriz?

### 5.1 `judge.py` — Buyuk Olcude Reuse

- `_call_llm()` — dogrudan reuse
- `find_expected_suppliers()` → **yeniden yaz**: pool-based degil, HyDE-based
- `evaluate_retrieval()` → **genislet**: nDCG, MRR ekle

### 5.2 `evaluate.py` — Pattern'i Reuse, Kodu Degil

- Center company approach → **koru** (iyi yaklasim)
- Pool-based random sampling → **degistir** (tam corpus)
- Template-based text gen → **degistir** (HyDE pipeline)
- Run logging → **reuse**

### 5.3 `search.py` — Dogrudan Reuse

- `search()` fonksiyonu → Config A (no filter) ve Config B (with filter) icin

## 6. Implementation Plani

### 6.1 Yeni Dosya: `b2b_text_gen/evaluate_v2.py`

Mevcut `evaluate.py`'yi bozmadan yeni dosya. (Eski dosya autoresearch loop icin sabit kalmali.)

### 6.2 Fonksiyonlar

```
evaluate_v2.py
├── generate_test_scenarios()    ← N center company, her biri icin query olustur
├── judge_relevance()            ← Graded relevance (0-3) for search results
├── compute_metrics()            ← P@K, R@K, F1, nDCG, MRR hesapla
├── run_ablation()               ← Config A vs Config B karsilastirmasi
├── run_evaluation_v2()          ← Full pipeline orkestrasyonu
└── generate_report()            ← Sonuclari markdown tablo olarak yaz
```

### 6.3 Test Senaryosu Uretimi

**Manuel degil, otomatik:**
1. Rastgele N center company sec (stratified by sector)
2. Her biri icin `discover_intent()` simulate et (veya LLM ile query uret)
3. `generate_hyde()` ile HyDE embedding olustur
4. Iki config ile `search()` cagir
5. Judge ile degerlendir

**Soru:** `discover_intent()` interaktif (kullanicidan input bekliyor). Evaluation icin bunu otomatize etmeliyiz → LLM ile synthetic query uretimi.

### 6.4 Synthetic Query Generation

Her center company icin:
1. Company profile'ina bak
2. LLM ile "Bu sirket ne tur tedarikci arar?" sorusunu cevapla
3. query_type, semantic_query, metadata_filters uret
4. generate_hyde() ile embedding olustur

Bu, evaluation'in tamamen otomatik olmasini saglar.

## 7. Substack Hikayesi

### 7.1 Narrative Arc

1. **Problem:** B2B tedarikci kesfinde jenerik semantic search yetersiz (autoresearch baseline: F1=0.57)
2. **Insight:** Her sey semantik aranmamali — yapisal bilgi (sertifika, lokasyon) ayri filtrelenmeli
3. **Solution:** Self-querying decomposition → HyDE → filter-then-search
4. **Evidence:** Ablation study — filter vs no-filter, metrik karsilastirmasi
5. **Result:** nDCG/F1 iyilesmesi, hangi filtreler en cok etki ediyor

### 7.2 Sunulacak Metrikler

| Metrik | Baseline (no filter) | Filter+Search | Improvement |
|--------|---------------------|---------------|-------------|
| Precision@5 | ? | ? | ? |
| Recall@10 | ? | ? | ? |
| F1@10 | ? | ? | ? |
| nDCG@10 | ? | ? | ? |
| MRR | ? | ? | ? |

Bu tablo Substack yazisinin ana gorselidir.

### 7.3 Ek Analizler

- **Per-filter impact:** Hangi filtre en cok iyilestirme getiriyor? (cert > tech > city?)
- **Per-query-type breakdown:** material_supplier vs service_provider icin farklar
- **Score distribution shift:** Filter ile top-K skorlari nasil degisiyor?
- **Relaxation impact:** Relax edilen sorgularda kalite nasil?

## 8. Module 3 Iyilestirme Firsatlari

Evaluation sonuclari su iyilestirmelere yol acabilir:

1. **Filter relaxation threshold:** 5 mi yoksa 3 mu daha iyi?
2. **Relaxation order:** Sertifika mi yoksa technology mi once birakilmali?
3. **Fuzzy matching sensitivity:** Substring mi yoksa token-overlap mi daha iyi?
4. **Score threshold:** Dusuk skorlu sonuclari kesmeli miyiz?
5. **Top-K degeri:** 5 mi 10 mu en iyi P/R dengesi?
6. **Demand-side search:** Supply_text yerine demand_text ile arama daha mi iyi?

## 9. Key Sources

**RAG Evaluation Surveys:**
- "RAG Evaluation in the Era of LLMs: A Comprehensive Survey" — arXiv:2504.14891 (Apr 2025)
- "Evaluation of RAG: A Survey" — arXiv:2405.07437 (May 2024)
- "RAG: A Comprehensive Survey of Architectures" — arXiv:2506.00054 (Jun 2025)

**LLM-as-Judge:**
- "LLMs-as-Judges: A Comprehensive Survey" — arXiv:2412.05579 (Dec 2024)
- "Benchmarking LLM-based Relevance Judgment" — SIGIR 2025, arXiv:2504.12558
- "Principles and Guidelines for LLM Judges" — ACM ICTIR 2025
- "TRUE: Reproducible Framework for LLM-Driven Relevance" — arXiv:2509.25602
- Evidently AI: "LLM-as-a-judge: complete guide" (2025)
- MonteCarloData: "7 Best Practices & Evaluation Templates" (2025)

**Metadata Filtering Impact:**
- "Two-Step RAG for Metadata Filtering" — IEEE Latin America Transactions (2024)
  - Quality 1.94x, Agreement 2.31x, Accuracy 2.51x improvement
- "Multi-Meta-RAG: Database Filtering with LLM-Extracted Metadata" — arXiv:2406.13213
- "Metadata-Driven RAG for Financial QA" — arXiv:2510.24402

**Evaluation Frameworks:**
- RAGAS: arXiv:2309.15217 (EACL 2024 Demo) — context precision, recall, faithfulness
- ARES: LLM judges + classifier for RAG evaluation
- RAGChecker: atomic claim-level precision and recall

**Metric Formulas:**
- Stanford IR course: Evaluation handout (nDCG, MAP formulas)
- Pinecone: "Evaluation Measures in Information Retrieval"
- Weaviate: "Evaluation Metrics for Search and Recommendation"

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.
