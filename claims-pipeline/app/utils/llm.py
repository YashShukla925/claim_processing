"""
Thin wrapper around the Google Gemini client.

Uses Gemini Flash for fast classification/extraction.
Falls back gracefully so the pipeline can still return partial results
if the API key is missing (useful for local testing).
"""

from __future__ import annotations
import json
import os
import re
from pathlib import Path
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv

_configured = False
_dotenv_loaded = False
_default_model: str | None = None


def _load_project_env() -> None:
    global _dotenv_loaded
    if _dotenv_loaded:
        return

    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env", override=False)
    _dotenv_loaded = True


def _ensure_configured() -> None:
    global _configured, _default_model
    if not _configured:
        _load_project_env()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY environment variable not set.")
        genai.configure(api_key=api_key)
        _default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        _configured = True


def _get_default_model() -> str:
    _ensure_configured()
    return _default_model or "gemini-2.5-flash"


def chat(
    system: str,
    user: str,
    model: str | None = None,
    max_tokens: int = 2048,
) -> str:
    """Return the text response from Gemini."""
    selected_model = model or _get_default_model()
    gemini_model = genai.GenerativeModel(
        model_name=selected_model,
        system_instruction=system,
        generation_config=genai.GenerationConfig(max_output_tokens=max_tokens),
    )
    response = gemini_model.generate_content(user)
    return response.text


def chat_json(
    system: str,
    user: str,
    model: str | None = None,
    max_tokens: int = 2048,
) -> Any:
    """
    Call Gemini and parse the response as JSON.
    Strips markdown fences if present.
    """
    raw = chat(system=system, user=user, model=model, max_tokens=max_tokens)
    # Strip ```json ... ``` fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    return json.loads(cleaned)
