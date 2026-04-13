# B2B Text Generation Optimization — Autoresearch Program

## Goal

Optimize `templates.py` to maximize the METRIC score (F1) printed by `evaluate.py`.
Baseline score: **0.2129**. Target: **0.40+**.

The score measures how well embedding-based retrieval finds realistic B2B suppliers
for a given customer company. Higher = the text you generate leads to better matches.

## What You Optimize

File: `templates.py` — the ONLY file you may edit.

Two functions with FIXED signatures:

```python
def generate_supply_text(company: dict, extraction: dict | None) -> str:
    """What the company produces and sells."""

def generate_demand_text(company: dict, extraction: dict | None) -> str:
    """What the company needs to procure to operate."""
```

Input fields available in `company` dict:
- name, legal_form, address_city, address_canton, purpose, capital

Input fields available in `extraction` dict:
- products_services: [{name, description, category}]
- target_customers: [{segment, description}]
- technologies: [str]
- certifications: [str]
- employee_range: str
- keywords: [str]
- mentioned_companies: [{name, context}]
- confidence: float

## Rules

- ONLY modify `templates.py`
- Do NOT change function signatures
- Do NOT write company-specific or sector-specific text (e.g., "steel cables for cable cars")
- Write GENERAL, TRANSFERABLE strategies that work across any company
- Each experiment must complete in under 2 minutes
- Do NOT modify any files in `b2b_text_gen/` — they are fixed

## Experiment Ideas

- Natural language paragraph vs key-value pairs vs structured template
- Field ordering: products first? purpose first? technologies first?
- Detail level: all products or top 3? Full descriptions or just names?
- Supply text: focus on what they make, who they serve, what tech they use
- Demand text: infer procurement needs from products (if you make plastic cases, you need plastic resin, molds, machinery)
- Demand text: use mentioned_companies with context="supplier" as signal
- Keyword density: more keywords help embedding similarity?
- Purpose field from ZEFIX: include or exclude? It's often German legalese
- Certifications and employee range: useful signal or noise?
- Separator tokens: commas, semicolons, newlines, bullet points
- Prefix tokens: "query: " vs "passage: " for e5 model compatibility

## Research

When stuck (3 consecutive discards or every 5 iterations):
- Search the web for: "text serialization for embeddings", "document representation
  for dense retrieval", "query formulation information retrieval", "B2B entity matching"
- Log findings in `experiments/research_notes.md`
- Cite sources in commit messages

## Experiment Loop

1. Read current `templates.py` and recent results in `experiments/results.tsv`
2. Form a hypothesis — what change might improve the score?
3. Edit `templates.py`
4. Commit: `git add templates.py && git commit -m "hypothesis description"`
5. Run: `python -m b2b_text_gen.evaluate > run.log 2>&1`
6. Extract: `grep "^METRIC" run.log`
7. If score IMPROVED over best so far → keep the commit
8. If score EQUAL or WORSE → revert: `git checkout -- templates.py && git reset HEAD~1`
9. Log result in `experiments/results.tsv` (append a line)
10. Go to step 1. NEVER STOP — continue until manually interrupted.

## Results Logging

Append to `experiments/results.tsv` after each experiment:
```
run\tcommit\tscore\tprecision\trecall\tstatus\tdescription
```

The first line should be the baseline result.

## Important Context

- Embedding model is `intfloat/multilingual-e5-large` (multilingual, normalized)
- The model uses "passage: " prefix internally — your text is treated as a passage
- Swiss companies: content is German, French, or English
- The LLM judge evaluates whether retrieval found realistic supplier-customer pairs
- Each eval round picks a random center company + random pool — results have variance
- The demand_text is the HARDER problem — supply is what they say, demand must be INFERRED
