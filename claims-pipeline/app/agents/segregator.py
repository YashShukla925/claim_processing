"""
Segregator Agent
────────────────
• Reads every page of the PDF
• Asks the LLM to classify each page into one of 9 document types
• Populates state.page_classification and routes page numbers to the
  three downstream extraction agents
"""

from __future__ import annotations
import json
import logging

from app.graph.state import PipelineState
from app.utils.pdf_utils import extract_text_by_page, page_count
from app.utils.llm import chat_json

logger = logging.getLogger(__name__)

DOCUMENT_TYPES = [
    "claim_forms",
    "cheque_or_bank_details",
    "identity_document",
    "itemized_bill",
    "discharge_summary",
    "prescription",
    "investigation_report",
    "cash_receipt",
    "other",
]

# Map document type → which extraction agent handles it
_AGENT_ROUTING = {
    "identity_document": "id",
    "discharge_summary": "discharge",
    "itemized_bill": "itemized",
}

SYSTEM_PROMPT = """
You are a medical-claims document classifier.

Given the text content of individual PDF pages, classify each page into
exactly one of the following document types:

  claim_forms, cheque_or_bank_details, identity_document, itemized_bill,
  discharge_summary, prescription, investigation_report, cash_receipt, other

Respond ONLY with a valid JSON object (no markdown fences, no extra text)
with this exact structure:
{
  "classifications": {
    "<page_number_as_string>": "<document_type>"
  }
}

Use the page numbers provided in the input. If a page has very little text
or is ambiguous, use your best judgment and classify it as "other".
""".strip()


def segregator_node(state: PipelineState) -> PipelineState:
    """LangGraph node: classify every PDF page and route to agents."""
    logger.info("Segregator: starting classification for %s", state.pdf_path)

    n_pages = page_count(state.pdf_path)
    page_texts = extract_text_by_page(state.pdf_path)

    # Build a condensed prompt with all pages
    pages_block_parts: list[str] = []
    for pg in range(1, n_pages + 1):
        text = page_texts.get(pg, "").strip()
        snippet = text[:800] if text else "(no extractable text)"
        pages_block_parts.append(f"=== Page {pg} ===\n{snippet}")

    pages_block = "\n\n".join(pages_block_parts)

    user_prompt = (
        f"The PDF has {n_pages} page(s). "
        "Classify each page:\n\n"
        + pages_block
    )

    try:
        result = chat_json(system=SYSTEM_PROMPT, user=user_prompt, max_tokens=1024)
        raw_classifications: dict[str, str] = result.get("classifications", {})
    except Exception as exc:
        logger.error("Segregator LLM error: %s", exc)
        state.errors.append(f"segregator_error: {exc}")
        # Fallback: mark everything as "other"
        raw_classifications = {str(pg): "other" for pg in range(1, n_pages + 1)}

    # Normalise and store
    page_classification: dict[int, str] = {}
    id_pages: list[int] = []
    discharge_pages: list[int] = []
    itemized_pages: list[int] = []

    for pg in range(1, n_pages + 1):
        doc_type = raw_classifications.get(str(pg), "other").strip().lower()
        if doc_type not in DOCUMENT_TYPES:
            doc_type = "other"
        page_classification[pg] = doc_type

        agent = _AGENT_ROUTING.get(doc_type)
        if agent == "id":
            id_pages.append(pg)
        elif agent == "discharge":
            discharge_pages.append(pg)
        elif agent == "itemized":
            itemized_pages.append(pg)

    state.page_classification = page_classification
    state.id_pages = id_pages
    state.discharge_pages = discharge_pages
    state.itemized_pages = itemized_pages

    logger.info(
        "Segregator done. id=%s discharge=%s itemized=%s",
        id_pages,
        discharge_pages,
        itemized_pages,
    )
    return state
