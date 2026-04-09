from typing import Any
from dataclasses import dataclass, field


@dataclass
class PipelineState:
    """Shared state that flows through every LangGraph node."""

    # ── Inputs ──────────────────────────────────────────────────────────────
    claim_id: str = ""
    pdf_path: str = ""

    # ── Segregator output ────────────────────────────────────────────────────
    # Maps page_number (1-indexed) → document_type string
    page_classification: dict[int, str] = field(default_factory=dict)

    # ── Per-agent page slices ────────────────────────────────────────────────
    # Each agent receives only its own subset of page images/texts
    id_pages: list[int] = field(default_factory=list)
    discharge_pages: list[int] = field(default_factory=list)
    itemized_pages: list[int] = field(default_factory=list)

    # ── Extraction results ───────────────────────────────────────────────────
    id_data: dict[str, Any] = field(default_factory=dict)
    discharge_data: dict[str, Any] = field(default_factory=dict)
    itemized_data: dict[str, Any] = field(default_factory=dict)

    # ── Final aggregated output ──────────────────────────────────────────────
    final_output: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
