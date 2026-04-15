# Model Comparison — Corpus Text Generation
**Date:** 2026-04-14
**Task:** Generate supply and demand embedding texts from structured company data
**Test set:** 5 companies (medical, wine, filtration, construction, steel)

## Models Tested

| Model | Provider | Thinking | Status |
|-------|----------|----------|--------|
| Llama 3.3 70B | CSCS | No | ✅ Tested |
| Qwen 3.5 397B | CSCS | No | ✅ Tested |
| Qwen 3.5 397B | CSCS | Yes | ❌ Removed from CSCS |
| DeepSeek Chat (V3) | DeepSeek API | No | ✅ Tested |
| DeepSeek Reasoner (R1) | DeepSeek API | Yes | ⚠️ Supply texts empty (token issue) |
| Apertus 70B | CSCS | No | ❌ Poor quality |

## Word Count Summary (Supply / Demand)

| Company | Llama 3.3 | Qwen no-think | DS Chat | DS Reasoner |
|---------|-----------|---------------|---------|-------------|
| Arztpraxis | 70 / 85 | 86 / 127 | 118 / 120 | 79 / 146 |
| amiata | 86 / 95 | 106 / 161 | 112 / 120 | 58 / 125 |
| Filtrox | 76 / 114 | 106 / 134 | 110 / 117 | 69 / 124 |
| Berger | 74 / 89 | 103 / 133 | 108 / 124 | 83 / 114 |
| Debrunner | 84 / 95 | 109 / 134 | 114 / 114 | 69 / 128 |
| **Average** | **78 / 96** | **102 / 138** | **112 / 119** | **72 / 127** |

Target: 100-150 words (~130-195 tokens)

## Quality Assessment

### DeepSeek Chat (V3) — ⭐ BEST OVERALL
- Hits 100-120 word target consistently for both supply AND demand
- Very specific inferences: "diatomaceous earth, perlite, pleated membranes"
- Minimal hallucination
- No filler phrases
- English translation clean
- One minor issue: amiata supply mentions "concerts and events" (from input data, but irrelevant for embedding)

### DeepSeek Reasoner (R1) — ⭐ BEST DEMAND TEXT
- Demand texts are the highest quality across all models
- Extremely specific: "horn manure and horn silica", "precision-molded plastic discs"
- Zero hallucination in demand texts
- Problem: Supply texts often empty (thinking consumes all tokens)
- Problem: Even with 4000 max_tokens, supply still empty for some companies

### Qwen 3.5 397B (no thinking) — GOOD
- Longest texts (avg 102/138 words)
- Very detailed, specific inferences
- One hallucination in amiata ("concerts and events")
- Removed from CSCS during testing — no longer available

### Llama 3.3 70B — BASELINE
- Shortest texts (avg 78/96 words) — below target
- Some Almanca terms not translated
- More filler phrases than others
- Adequate but clearly inferior

### Apertus 70B — POOR
- Does not follow word count constraints (191-296 words)
- Repeats itself extensively
- Adds meta-commentary ("Note: The text is within the 120-150 word limit" — it wasn't)
- Hallucinates: adds "BAMTEC and PURACAP" to wrong company
- Not suitable for this task

## Prompt Engineering Findings

### Anti-Hallucination (all models)
- "STRICT RULE: Only use information present in the data" — effective
- Negative examples ("do NOT do this") — very effective
- "Incomplete text is acceptable, fabricated text is not" — helps

### R1-Specific Learnings
- No system prompt (everything in user message)
- No few-shot examples (degrades R1 performance)
- Numbered constraints work well
- "Output only the final text, no preamble" — essential
- Temperature ignored via API endpoint
- Needs high max_tokens (4000+) for thinking chain

### General
- Explicit word count ("Write exactly 120-150 words") more effective than vague ("be detailed")
- XML delimiters for data sections (<company_data>) help structure
- "Do not start with company name" universally followed

## Round 2: DS Reasoner with Retry + Parallel (8000 tokens)

After adding retry mechanism (max 3 attempts with backoff) and parallel execution (5 workers):
- **0 empty texts** — all 10 texts generated successfully
- Supply avg: 115 words | Demand avg: 125 words
- Total time: 285s for 10 requests (parallel)

| Company | Supply words | Demand words |
|---------|-------------|-------------|
| Arztpraxis | 137 | 111 |
| Berger | 107 | 127 |
| Debrunner | 112 | 157 |
| Filtrox | 111 | 109 |
| amiata | 109 | 122 |

Quality: Highest across all models. Extremely specific inferences, zero hallucination in demand texts.

## Decision

**Primary model: DeepSeek Reasoner (R1)** with retry + parallel.
- Best quality for both supply and demand texts
- Retry mechanism handles empty response issue reliably
- 8000 max_tokens budget sufficient

**Backup: DeepSeek Chat (V3)** — faster, cheaper, nearly as good. Use if R1 latency is a problem for 247 companies.

## Future Experiments
- [ ] Snowflake Arctic Embed v2 as alternative embedding model (available on CSCS)
- [ ] Full 247 company corpus generation with DS Reasoner
- [ ] Intent interview → query text → search pipeline test
