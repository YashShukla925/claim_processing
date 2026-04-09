"""
Aggregator Node
───────────────
Merges all agent results into the final JSON response.
"""

from __future__ import annotations
import logging
from datetime import datetime, timezone

from app.graph.state import PipelineState

logger = logging.getLogger(__name__)


def aggregator_node(state: PipelineState) -> PipelineState:
    """LangGraph node: combine all extraction results."""
    logger.info("Aggregator: combining results for claim %s", state.claim_id)

    state.final_output = {
        "claim_id": state.claim_id,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "page_classification": {
            str(k): v for k, v in state.page_classification.items()
        },
        "agent_routing": {
            "id_pages": state.id_pages,
            "discharge_pages": state.discharge_pages,
            "itemized_pages": state.itemized_pages,
        },
        "extracted_data": {
            "identity": state.id_data,
            "discharge_summary": state.discharge_data,
            "itemized_bill": state.itemized_data,
        },
        "errors": state.errors,
    }

    logger.info("Aggregator: done.")
    return state
