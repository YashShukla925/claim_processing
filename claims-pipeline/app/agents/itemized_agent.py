"""
Itemized Bill Agent
────────────────────
Extracts line-item costs and totals from itemized_bill pages.
"""

from __future__ import annotations
import logging

from app.graph.state import PipelineState
from app.utils.pdf_utils import extract_pages_text
from app.utils.llm import chat_json

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a medical-claims itemized-bill extractor.

Extract EVERY line item and all financial totals from the bill pages.
Respond ONLY with a valid JSON object (no markdown fences) with this structure:

{
  "bill_number": "",
  "bill_date": "",
  "patient_name": "",
  "hospital": "",
  "items": [
    {
      "description": "",
      "category": "",
      "quantity": null,
      "unit_price": null,
      "amount": null,
      "currency": "INR"
    }
  ],
  "subtotal": null,
  "discounts": null,
  "taxes": null,
  "total_amount": null,
  "currency": "INR",
  "amount_paid": null,
  "balance_due": null,
  "payment_mode": "",
  "raw_notes": ""
}

Use null for numeric fields that are not present.
currency defaults to "INR" unless stated otherwise.
Calculate total_amount from items if not explicitly stated.
""".strip()


def itemized_agent_node(state: PipelineState) -> PipelineState:
    """LangGraph node: extract itemized bill information."""
    if not state.itemized_pages:
        logger.info("Itemized Agent: no pages assigned, skipping.")
        state.itemized_data = {"status": "no_itemized_pages_found"}
        return state

    logger.info("Itemized Agent: processing pages %s", state.itemized_pages)
    text = extract_pages_text(state.pdf_path, state.itemized_pages)

    try:
        state.itemized_data = chat_json(
            system=SYSTEM_PROMPT,
            user=f"Extract all itemized bill information from the following pages:\n\n{text}",
        )
    except Exception as exc:
        logger.error("Itemized Agent error: %s", exc)
        state.errors.append(f"itemized_agent_error: {exc}")
        state.itemized_data = {"error": str(exc)}

    return state
