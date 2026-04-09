"""
Discharge Summary Agent
───────────────────────
Extracts clinical discharge information from discharge_summary pages.
"""

from __future__ import annotations
import logging

from app.graph.state import PipelineState
from app.utils.pdf_utils import extract_pages_text
from app.utils.llm import chat_json

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a medical-claims discharge-summary extractor.

Extract ALL clinical information from the discharge summary pages.
Respond ONLY with a valid JSON object (no markdown fences) with this structure:

{
  "patient_name": "",
  "admission_date": "",
  "discharge_date": "",
  "length_of_stay_days": null,
  "admission_type": "",
  "ward_or_unit": "",
  "primary_diagnosis": "",
  "secondary_diagnoses": [],
  "procedures_performed": [],
  "attending_physician": {
    "name": "",
    "designation": "",
    "registration_number": ""
  },
  "referring_physician": "",
  "hospital": {
    "name": "",
    "address": "",
    "registration_number": ""
  },
  "discharge_condition": "",
  "follow_up_instructions": "",
  "raw_notes": ""
}

Use empty strings / null / [] for missing fields.
""".strip()


def discharge_agent_node(state: PipelineState) -> PipelineState:
    """LangGraph node: extract discharge summary information."""
    if not state.discharge_pages:
        logger.info("Discharge Agent: no pages assigned, skipping.")
        state.discharge_data = {"status": "no_discharge_pages_found"}
        return state

    logger.info("Discharge Agent: processing pages %s", state.discharge_pages)
    text = extract_pages_text(state.pdf_path, state.discharge_pages)

    try:
        state.discharge_data = chat_json(
            system=SYSTEM_PROMPT,
            user=f"Extract discharge summary information from the following pages:\n\n{text}",
        )
    except Exception as exc:
        logger.error("Discharge Agent error: %s", exc)
        state.errors.append(f"discharge_agent_error: {exc}")
        state.discharge_data = {"error": str(exc)}

    return state
