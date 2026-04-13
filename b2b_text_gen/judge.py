"""LLM-as-Judge for B2B match quality evaluation.

Center company approach: For a given "center" company, the LLM identifies
which companies in the pool could realistically be its suppliers. This creates
a dynamic ground truth that retrieval results are measured against.

Uses CSCS API (Llama 3.3 70B) with temperature=0 for deterministic scoring.
"""

import json
import os

from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("CSCS_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
LLM_API_KEY = os.getenv("CSCS_API_KEY", "")
LLM_MODEL = os.getenv("CSCS_MODEL", "meta-llama/Llama-3.3-70B-Instruct")


def _call_llm(system: str, user: str) -> dict | None:
    """Make a JSON-mode LLM call. Returns parsed dict or None."""
    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or ""
        return json.loads(raw)
    except Exception as e:
        print(f"  [judge] LLM error: {e}")
        return None


def find_expected_suppliers(
    center_company: dict,
    pool_companies: list[dict],
) -> list[dict]:
    """Ask LLM which companies in the pool could supply the center company.

    This creates the dynamic ground truth for each evaluation round.

    Args:
        center_company: The "customer" company dict (with company + extraction).
        pool_companies: List of candidate supplier dicts.

    Returns:
        List of expected suppliers: [{uid, name, reason, confidence}].
    """
    system = (
        "You are a B2B supply chain expert. Given a customer company and a list "
        "of potential suppliers, identify which suppliers could realistically "
        "provide products or services to the customer. "
        "Only flag CLEAR matches, not vague possibilities. "
        "Return ONLY a valid JSON object."
    )

    # Build center company description
    center_name = center_company["company"].get("name", center_company["uid"])
    center_ext = center_company.get("extraction") or {}
    center_products = [
        p["name"] for p in (center_ext.get("products_services") or [])[:6]
        if p.get("name")
    ]
    center_techs = (center_ext.get("technologies") or [])[:5]
    center_purpose = center_company["company"].get("purpose", "")[:200]

    center_desc = f"""Company: {center_name}
Products/Services: {', '.join(center_products) if center_products else 'unknown'}
Technologies: {', '.join(center_techs) if center_techs else 'unknown'}
Purpose: {center_purpose}"""

    # Build pool descriptions (compact)
    pool_text = ""
    for c in pool_companies:
        name = c["company"].get("name", c["uid"])
        ext = c.get("extraction") or {}
        products = [
            p["name"] for p in (ext.get("products_services") or [])[:4]
            if p.get("name")
        ]
        pool_text += f"\n- {name} (UID: {c['uid']}): {', '.join(products) if products else 'no products listed'}"

    user = f"""CUSTOMER (looking for suppliers):
{center_desc}

POTENTIAL SUPPLIERS:
{pool_text}

Which of these companies could REALISTICALLY supply products or services to {center_name}?
Consider: raw materials, components, equipment, services, packaging, logistics.
Only include CLEAR supplier-customer relationships, not vague ones.

Return JSON:
{{"expected_suppliers": [
  {{"uid": "CHE...", "name": "...", "reason": "brief explanation", "confidence": 0.0-1.0}}
]}}
If none are realistic suppliers, return: {{"expected_suppliers": []}}"""

    result = _call_llm(system, user)
    if not result:
        return []

    return result.get("expected_suppliers", [])


def evaluate_retrieval(
    retrieved_uids: list[str],
    expected_suppliers: list[dict],
) -> dict:
    """Compare retrieval results against LLM's expected suppliers.

    Args:
        retrieved_uids: Ordered list of UIDs returned by retrieval (top-K).
        expected_suppliers: LLM's expected suppliers [{uid, name, reason, confidence}].

    Returns:
        Dict with precision, recall, f1, and match details.
    """
    expected_uid_set = {s["uid"] for s in expected_suppliers}
    retrieved_uid_set = set(retrieved_uids)

    # True positives: retrieved AND expected
    tp_uids = retrieved_uid_set & expected_uid_set
    # False positives: retrieved but NOT expected
    fp_uids = retrieved_uid_set - expected_uid_set
    # False negatives: expected but NOT retrieved
    fn_uids = expected_uid_set - retrieved_uid_set

    # Weighted precision: confidence-weighted true positives
    confidence_map = {s["uid"]: s.get("confidence", 0.5) for s in expected_suppliers}

    tp_weighted = sum(confidence_map.get(uid, 0.5) for uid in tp_uids)
    total_retrieved = len(retrieved_uids)
    total_expected = len(expected_suppliers)

    precision = tp_weighted / total_retrieved if total_retrieved > 0 else 0.0
    recall = len(tp_uids) / total_expected if total_expected > 0 else 1.0

    # F1
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": list(tp_uids),
        "false_positives": list(fp_uids),
        "false_negatives": list(fn_uids),
        "n_retrieved": total_retrieved,
        "n_expected": total_expected,
    }
