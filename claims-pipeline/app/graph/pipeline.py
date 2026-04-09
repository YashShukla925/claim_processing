"""
LangGraph Pipeline
──────────────────
Builds and compiles the following graph:

  START
    │
    ▼
  segregator_node          (classifies every page)
    │
    ├──► id_agent_node      ─┐
    ├──► discharge_agent_node ├──► aggregator_node ──► END
    └──► itemized_agent_node ─┘

The three extraction agents run in parallel (fan-out / fan-in).
"""

from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
import operator

from app.graph.state import PipelineState
from app.agents.segregator import segregator_node
from app.agents.id_agent import id_agent_node
from app.agents.discharge_agent import discharge_agent_node
from app.agents.itemized_agent import itemized_agent_node
from app.agents.aggregator import aggregator_node

# ── LangGraph imports ────────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END

# We need a TypedDict-compatible state for LangGraph.
# We bridge our dataclass to a plain dict schema.
from typing import Annotated, Any


# LangGraph works best with TypedDict or Annotated dict.
# We use a simple wrapper: each node receives and returns a plain dict.

def _dc_to_dict(state: PipelineState) -> dict[str, Any]:
    return {
        "claim_id": state.claim_id,
        "pdf_path": state.pdf_path,
        "page_classification": state.page_classification,
        "id_pages": state.id_pages,
        "discharge_pages": state.discharge_pages,
        "itemized_pages": state.itemized_pages,
        "id_data": state.id_data,
        "discharge_data": state.discharge_data,
        "itemized_data": state.itemized_data,
        "final_output": state.final_output,
        "errors": state.errors,
    }


def _dict_to_dc(d: dict[str, Any]) -> PipelineState:
    s = PipelineState()
    for k, v in d.items():
        if hasattr(s, k):
            setattr(s, k, v)
    return s


# ── Node wrappers ────────────────────────────────────────────────────────────

def _wrap(node_fn):
    """Wrap a PipelineState node function to accept / return dicts."""
    def wrapper(state_dict: dict[str, Any]) -> dict[str, Any]:
        state = _dict_to_dc(state_dict)
        new_state = node_fn(state)
        next_state = _dc_to_dict(new_state)
        return {
            key: value
            for key, value in next_state.items()
            if state_dict.get(key) != value
        }
    return wrapper


# ── Build graph ──────────────────────────────────────────────────────────────

def build_graph():
    from typing import TypedDict, Any as _Any

    class GraphState(TypedDict, total=False):
        claim_id: str
        pdf_path: str
        page_classification: dict
        id_pages: list
        discharge_pages: list
        itemized_pages: list
        id_data: dict
        discharge_data: dict
        itemized_data: dict
        final_output: dict
        errors: Annotated[list, operator.add]

    graph = StateGraph(GraphState)

    graph.add_node("segregator", _wrap(segregator_node))
    graph.add_node("id_agent", _wrap(id_agent_node))
    graph.add_node("discharge_agent", _wrap(discharge_agent_node))
    graph.add_node("itemized_agent", _wrap(itemized_agent_node))
    graph.add_node("aggregator", _wrap(aggregator_node))

    # Fan-out from segregator to the three extraction agents
    graph.set_entry_point("segregator")
    graph.add_edge("segregator", "id_agent")
    graph.add_edge("segregator", "discharge_agent")
    graph.add_edge("segregator", "itemized_agent")

    # Fan-in: all three agents must complete before aggregator
    graph.add_edge("id_agent", "aggregator")
    graph.add_edge("discharge_agent", "aggregator")
    graph.add_edge("itemized_agent", "aggregator")

    graph.add_edge("aggregator", END)

    return graph.compile()


_compiled_graph = None


def _get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


# ── Public async entry point ─────────────────────────────────────────────────

async def run_pipeline(claim_id: str, pdf_path: str) -> dict[str, Any]:
    """
    Run the full LangGraph pipeline and return the aggregated JSON output.
    Runs the synchronous LangGraph in a thread pool to avoid blocking the
    FastAPI event loop.
    """
    graph = _get_graph()

    initial_state: dict[str, Any] = _dc_to_dict(
        PipelineState(claim_id=claim_id, pdf_path=pdf_path)
    )

    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        final_state = await loop.run_in_executor(
            pool, lambda: graph.invoke(initial_state)
        )

    return final_state.get("final_output", final_state)
