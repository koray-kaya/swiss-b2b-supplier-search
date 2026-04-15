# Evaluation Report: Filter-Then-Search vs Pure Semantic Search

**Run:** 003  
**Rounds:** 21  
**Relevance threshold:** score >= 2 (on 0-3 scale)  
**Judge:** Claude Opus 4.6 (Claude Code)  

---

## Summary

| Metric | Baseline (A) | Filter+Search (B) | Delta | Improvement | W/L/T |
|--------|-------------|-------------------|-------|-------------|-------|
| Precision@5 | 0.238 ± 0.244 | 0.209 ± 0.243 | -0.029 | +-12.0% | 2W/5L/14T |
| Precision@10 | 0.171 ± 0.198 | 0.152 ± 0.199 | -0.019 | +-11.1% | 1W/5L/15T |
| Recall@10 | 0.718 ± 0.428 | 0.587 ± 0.444 | -0.131 | +-18.2% | 1W/5L/15T |
| F1@10 | 0.252 ± 0.227 | 0.220 ± 0.229 | -0.032 | +-12.7% | 1W/5L/15T |
| nDCG@5 | 0.829 ± 0.191 | 0.832 ± 0.191 | +0.003 | +0.4% | 8W/5L/8T |
| nDCG@10 | 0.794 ± 0.149 | 0.804 ± 0.178 | +0.009 | +1.2% | 11W/5L/5T |
| MRR | 0.490 ± 0.423 | 0.425 ± 0.426 | -0.065 | +-13.3% | 3W/4L/14T |

---

## Per Query Type (nDCG@10)

| Query Type | Baseline (A) | Filter+Search (B) | Delta | N |
|-----------|-------------|-------------------|-------|---|
| component_supplier | 0.660 | 0.737 | +0.078 | 3 |
| consulting_partner | 0.746 | 0.722 | -0.023 | 3 |
| equipment_supplier | 0.728 | 0.602 | -0.127 | 3 |
| logistics_provider | 0.941 | 0.984 | +0.043 | 3 |
| material_supplier | 0.859 | 0.914 | +0.056 | 3 |
| service_provider | 0.901 | 0.847 | -0.054 | 3 |
| technology_partner | 0.726 | 0.821 | +0.095 | 3 |

---

## Statistical Significance (Bootstrap 95% CI)

| Metric | Mean Delta | 95% CI | Significant? |
|--------|-----------|--------|-------------|
| Precision@5 | -0.029 | [-0.076, +0.019] | Mixed |
| Precision@10 | -0.019 | [-0.043, +0.000] | Mixed |
| Recall@10 | -0.131 | [-0.282, -0.008] | No |
| F1@10 | -0.032 | [-0.067, +0.000] | Mixed |
| nDCG@5 | +0.003 | [-0.089, +0.090] | Mixed |
| nDCG@10 | +0.009 | [-0.044, +0.057] | Mixed |
| MRR | -0.065 | [-0.202, +0.051] | Mixed |

---

Data source: ZEFIX — Federal Commercial Registry Office (FCRO). Open use, must provide the source.