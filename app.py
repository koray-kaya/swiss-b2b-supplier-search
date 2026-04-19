"""Swiss B2B supplier search — single-page demo.

A Gradio web UI where a user optionally picks a buyer company from the
247-company corpus, describes a sourcing need, and sees the top 10
matching Swiss suppliers. The system clarifies once if the intent is
too vague, generates a HyDE profile, and runs dense retrieval.

Run:
    python app.py

Then open http://localhost:7860 in a browser.

Data source: ZEFIX — Swiss Federal Office of Justice.
Terms of use: Open use. Must provide the source.
https://www.zefix.ch
"""

from __future__ import annotations

import os

import gradio as gr
from dotenv import load_dotenv

from b2b_text_gen.interview import (
    _load_from_database,
    extract_intent,
    generate_hyde,
    should_ask_followup,
)
from b2b_text_gen.search import SearchResponse, get_index, search

load_dotenv()

# ─── Config ──────────────────────────────────────────────────────────────────

TOP_K = 10
EMBEDDING_MODEL = "arctic"
SNIPPET_CHARS = 240
COMPANY_CONTEXT_PURPOSE_CHARS = 180

# Score bands — cosine similarity interpretation for the UI.
# Calibrated against the 278-judgment evaluation set. Below 0.55 matches
# are typically off-topic; above 0.70 they are consistently on-topic.
STRONG_MATCH_THRESHOLD = 0.70
POSSIBLE_MATCH_THRESHOLD = 0.55

# Always show at least this many results, even if all are weak — prevents an
# empty UI for edge queries while the labels still communicate confidence.
MIN_RESULTS_SHOWN = 3

# Score-to-color mapping — plain HTML span, no emoji.
BAND_STYLES = {
    "strong": ("#16a34a", "Strong"),
    "possible": ("#ca8a04", "Possible"),
    "weak": ("#6b7280", "Weak"),
}

# Pre-load the corpus index once at startup (~1MB for 247 companies).
INDEX = get_index(model=EMBEDDING_MODEL)

# Anonymous buyer context used when no company is selected.
ANONYMOUS_BUYER: dict = {"company": {}, "extraction": {}}

ATTRIBUTION = (
    "*Data: **ZEFIX** (Swiss Federal Office of Justice). "
    "Open use. Must provide the source. "
    "Derived fields (certifications, technologies, products) are "
    "LLM-extracted from public websites and are not part of the "
    "official ZEFIX record.*"
)

EXAMPLES = [
    "ISO 9001 certified precision CNC machining for aerospace components",
    "Industrial automation and control system integrator in Switzerland",
    "Laser cutting and sheet metal fabrication for custom industrial parts",
]

# Hide Gradio's built-in footer ("Built with Gradio · Use via API · Settings")
# which renders in the browser's system locale and would otherwise appear in
# German/Turkish for local users. The app's own ATTRIBUTION block remains
# and provides the ZEFIX credit in English.
CUSTOM_CSS = """
footer { display: none !important; }
"""

CORPUS_CAVEAT_SHORT = (
    "The corpus is a 247-company sample from the Swiss Commercial Registry, "
    "concentrated in the St. Gallen industrial belt (metal, automation, "
    "packaging, textile). Queries outside this focus may return weaker matches."
)


# ─── Company picker ──────────────────────────────────────────────────────────


def _build_company_choices() -> list[tuple[str, str]]:
    """Build the dropdown options: 'Name — City, Canton' → UID.

    Returns a list of (label, value) tuples, sorted alphabetically by name.
    """
    choices: list[tuple[str, str]] = []
    for uid in INDEX.uids:
        name = INDEX.metadata.get(uid, {}).get("name") or ""
        # Fall back to index.names if metadata lacks name
        if not name:
            idx = INDEX.uid_to_idx.get(uid)
            if idx is not None:
                name = INDEX.names[idx]
        city = INDEX.metadata.get(uid, {}).get("city") or ""
        canton = INDEX.metadata.get(uid, {}).get("canton") or ""
        loc = f"{city}, {canton}" if city and canton else (city or canton or "")
        label = f"{name} — {loc}" if loc else name
        choices.append((label, uid))
    choices.sort(key=lambda c: c[0].lower())
    return choices


COMPANY_CHOICES = _build_company_choices()


def _selected_company_card(uid: str | None) -> str:
    """Render a small markdown card describing the selected buyer company."""
    if not uid:
        return (
            "_No buyer company selected. Search runs anonymously — "
            "pick a company above for richer HyDE context._"
        )

    raw = _load_from_database(uid)
    if not raw:
        return f"_Company `{uid}` not found in local database._"

    company = raw.get("company", {})
    extraction = raw.get("extraction") or {}

    name = company.get("name", "Unknown")
    city = company.get("address_city", "")
    canton = company.get("address_canton", "")
    loc = f"{city}, {canton}" if city and canton else (city or canton or "")

    purpose = (company.get("purpose") or "").strip()
    if len(purpose) > COMPANY_CONTEXT_PURPOSE_CHARS:
        purpose = purpose[:COMPANY_CONTEXT_PURPOSE_CHARS].rstrip() + "…"

    products = extraction.get("products_services") or []
    product_names = ", ".join(p.get("name", "") for p in products[:5] if p.get("name"))

    lines = [f"**Buyer context:** {name}"]
    if loc:
        lines.append(f"· {loc}")
    if purpose:
        lines.append(f"\n> {purpose}")
    if product_names:
        lines.append(f"\n_Products / services:_ {product_names}")
    return " ".join(lines) if len(lines) == 2 else "\n".join(lines)


# ─── Chat logic ──────────────────────────────────────────────────────────────


def respond(
    message: str, history: list[dict], selected_uid: str | None
) -> list[dict]:
    """Append user message + bot reply to history.

    Args:
        message: User input from the textbox.
        history: Current Gradio 'messages' list for the chatbot.
        selected_uid: UID of the buyer company, or None for anonymous.

    Returns:
        Updated history with user turn + bot response appended.
    """
    message = (message or "").strip()
    if not message:
        return history

    history = history + [{"role": "user", "content": message}]

    if not _api_key_present():
        history.append({"role": "assistant", "content": _missing_key_error()})
        return history

    buyer = _load_buyer_context(selected_uid)
    exclude_uid = selected_uid or None

    # Count prior user turns (before this one) for the follow-up cap.
    turn_count = sum(1 for m in history if m.get("role") == "user")

    llm_history = [
        {"role": m["role"], "content": m["content"]}
        for m in history[:-1]
        if m.get("role") in ("user", "assistant")
    ]

    try:
        decomposed, completeness = extract_intent(
            result=buyer,
            user_message=message,
            history=llm_history,
        )
    except Exception as exc:
        history.append(
            {"role": "assistant", "content": f"**Intent extraction failed.** `{exc}`"}
        )
        return history

    if should_ask_followup(decomposed, completeness, turn_count):
        history.append(
            {"role": "assistant", "content": _format_followup(completeness)}
        )
        return history

    try:
        hyde = generate_hyde({"decomposed": decomposed}, buyer)
    except Exception as exc:
        history.append(
            {"role": "assistant", "content": f"**HyDE generation failed.** `{exc}`"}
        )
        return history

    response = search(
        hyde_embedding=hyde["hyde_embedding"],
        metadata_filters=hyde["metadata_filters"] or None,
        query_type=decomposed["query_type"],
        hyde_text=hyde["hyde_text"],
        exclude_uid=exclude_uid,
        top_k=TOP_K,
    )

    history.append(
        {
            "role": "assistant",
            "content": _format_results(decomposed, hyde["hyde_text"], response),
        }
    )
    return history


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _api_key_present() -> bool:
    return bool(os.getenv("LLM_API_KEY", "").strip()) and bool(
        os.getenv("EMBEDDING_API_KEY", "").strip()
    )


def _load_buyer_context(uid: str | None) -> dict:
    if not uid:
        return ANONYMOUS_BUYER
    raw = _load_from_database(uid)
    return raw or ANONYMOUS_BUYER


def _missing_key_error() -> str:
    return (
        "**Missing API key.** The demo needs two endpoints:\n\n"
        "- `LLM_API_KEY` for intent extraction and HyDE generation (any "
        "OpenAI-compatible provider).\n"
        "- `EMBEDDING_API_KEY` for Arctic Embed v2 at runtime.\n\n"
        "Copy `.env.example` to `.env`, fill both keys, and restart the app."
    )


def _format_followup(completeness: dict) -> str:
    question = completeness.get("follow_up_question") or "Could you clarify?"
    return f"**One clarification, please.**\n\n{question}"


def _band_for(score: float) -> str:
    if score >= STRONG_MATCH_THRESHOLD:
        return "strong"
    if score >= POSSIBLE_MATCH_THRESHOLD:
        return "possible"
    return "weak"


def _score_badge(score: float) -> str:
    """Inline colored dot + label for a score band."""
    band = _band_for(score)
    color, label = BAND_STYLES[band]
    return (
        f'<span style="color:{color};font-size:1.1em">●</span> '
        f'<span style="color:{color}">{label}</span>'
    )


def _truncate_results(results: list) -> tuple[list, int]:
    """Keep strong/possible matches; fall back to top-N if all are weak.

    Returns:
        (kept_results, n_below_threshold) — n_below_threshold is the number
        of results that were hidden because they fell below the POSSIBLE cutoff.
    """
    good = [r for r in results if r.score >= POSSIBLE_MATCH_THRESHOLD]
    if len(good) >= MIN_RESULTS_SHOWN:
        hidden = len(results) - len(good)
        return good, hidden
    # All weak — show top N to avoid an empty UI, with a caveat label.
    kept = results[:MIN_RESULTS_SHOWN]
    hidden = len(results) - len(kept)
    return kept, hidden


def _format_results(
    decomposed: dict, hyde_text: str, response: SearchResponse
) -> str:
    """Render the top matches as a markdown block with score bands + HyDE details."""
    if not response.results:
        return (
            "No matching suppliers found. Try rephrasing your request, or "
            "remove location constraints — the corpus is concentrated in "
            "Canton St. Gallen."
        )

    kept, hidden = _truncate_results(response.results)
    all_weak = all(r.score < POSSIBLE_MATCH_THRESHOLD for r in kept)

    lines: list[str] = [
        f"**Query type.** `{decomposed['query_type']}`",
        f"**Interpreted need.** {decomposed['semantic_query']}",
    ]

    filters = decomposed.get("metadata_filters", {})
    if filters:
        filter_bits = ", ".join(f"`{k}={v}`" for k, v in filters.items())
        lines.append(f"**Filters.** {filter_bits}")

    if response.filters_relaxed:
        relaxed_bits = ", ".join(response.filters_relaxed)
        lines.append(f"**Filters relaxed.** {relaxed_bits}")

    # Collapsible HyDE — shows the hypothetical profile we actually embedded.
    lines.append("")
    lines.append("<details>")
    lines.append(
        "<summary><i>See the hypothetical supplier profile we searched with "
        "(HyDE)</i></summary>\n"
    )
    lines.append(f"> {hyde_text}")
    lines.append("</details>")
    lines.append("")

    if all_weak:
        lines.append(
            "**Limited match.** None of the corpus companies strongly match "
            "this query — the best we can offer is shown below. "
            "This usually means the corpus doesn't cover this specialization well."
        )
        lines.append("")

    header = f"### Top {len(kept)} matches"
    if hidden > 0:
        header += f" · *{hidden} weaker matches hidden*"
    lines.append(header)
    lines.append("")

    for r in kept:
        city = r.metadata.get("city", "")
        canton = r.metadata.get("canton", "")
        location = f"{city}, {canton}" if city else (canton or "—")
        badge = _score_badge(r.score)
        lines.append(
            f"**{r.rank}. {r.name}** · {location} · "
            f"{badge} · score `{r.score:.3f}`"
        )
        snippet = r.supply_text[:SNIPPET_CHARS].rstrip()
        if len(r.supply_text) > SNIPPET_CHARS:
            snippet += "…"
        lines.append(f"> {snippet}")
        lines.append("")

    lines.append("---")
    lines.append(f"*{CORPUS_CAVEAT_SHORT}*")
    lines.append("")
    lines.append(ATTRIBUTION)
    return "\n".join(lines)


# ─── UI ──────────────────────────────────────────────────────────────────────


def _on_company_change(uid: str | None) -> tuple[str, list[dict]]:
    """Update the buyer card and clear chat history when company changes."""
    return _selected_company_card(uid), []


with gr.Blocks(title="Swiss B2B Supplier Search", css=CUSTOM_CSS) as demo:
    gr.Markdown("# Swiss B2B Supplier Search")
    gr.Markdown(
        "Describe the Swiss supplier you're looking for. The system asks up "
        "to one clarifying question, then returns the top matches from a "
        "247-company corpus. Pick a buyer company above for richer search "
        "context, or leave it empty for an anonymous query."
    )
    with gr.Accordion("About the corpus", open=False):
        gr.Markdown(CORPUS_CAVEAT_SHORT)

    company_dropdown = gr.Dropdown(
        choices=COMPANY_CHOICES,
        value=None,
        label="Your company (optional)",
        info="Type to search. Leave empty to search anonymously.",
        filterable=True,
        allow_custom_value=False,
    )
    company_card = gr.Markdown(value=_selected_company_card(None))

    chatbot = gr.Chatbot(height=480, label="Search")

    with gr.Row():
        msg_input = gr.Textbox(
            placeholder="e.g. CNC machining workshop near Zurich",
            show_label=False,
            scale=9,
            container=False,
        )
        send_btn = gr.Button("Send", scale=1, variant="primary")

    with gr.Row():
        clear_btn = gr.Button("Clear chat", size="sm")

    gr.Examples(examples=EXAMPLES, inputs=[msg_input], label="Try an example")

    gr.Markdown(ATTRIBUTION)

    # Wire events -------------------------------------------------------------

    company_dropdown.change(
        fn=_on_company_change,
        inputs=[company_dropdown],
        outputs=[company_card, chatbot],
    )

    submit_args = {
        "fn": respond,
        "inputs": [msg_input, chatbot, company_dropdown],
        "outputs": [chatbot],
    }
    msg_input.submit(**submit_args).then(lambda: "", outputs=[msg_input])
    send_btn.click(**submit_args).then(lambda: "", outputs=[msg_input])

    clear_btn.click(lambda: [], outputs=[chatbot])


if __name__ == "__main__":
    demo.launch()
