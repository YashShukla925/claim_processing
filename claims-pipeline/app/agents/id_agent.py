"""
ID Agent
────────
Extracts patient identity and policy information from identity_document pages.
"""

from __future__ import annotations
import logging

from app.graph.state import PipelineState
from app.utils.pdf_utils import extract_pages_text
from app.utils.llm import chat_json

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a medical-claims identity extractor.

Extract ALL identity and insurance/policy information visible in the text.
Respond ONLY with a valid JSON object (no markdown fences) with this structure:

{
  "patient_name": "",
  "date_of_birth": "",
  "gender": "",
  "id_numbers": {
    "national_id": "",
    "passport": "",
    "driving_license": "",
    "other": []
  },
  "policy_details": {
    "policy_number": "",
    "insurer": "",
    "group_number": "",
    "member_id": "",
    "valid_from": "",
    "valid_to": ""
  },
  "contact": {
    "address": "",
    "phone": "",
    "email": ""
  },
  "raw_notes": ""
}

Use empty strings for missing fields. Put anything that doesn't fit into raw_notes.
""".strip()


def id_agent_node(state: PipelineState) -> PipelineState:
    """LangGraph node: extract identity information."""
    if not state.id_pages:
        logger.info("ID Agent: no pages assigned, skipping.")
        state.id_data = {"status": "no_identity_pages_found"}
        return state

    logger.info("ID Agent: processing pages %s", state.id_pages)
    text = extract_pages_text(state.pdf_path, state.id_pages)

    try:
        state.id_data = chat_json(
            system=SYSTEM_PROMPT,
            user=f"Extract identity information from the following pages:\n\n{text}",
        )
    except Exception as exc:
        logger.error("ID Agent error: %s", exc)
        state.errors.append(f"id_agent_error: {exc}")
        state.id_data = {"error": str(exc)}

    return state
