"""The sole model transport is AgentBridge."""

from __future__ import annotations

import os
from urllib.parse import urlparse

DEFAULT_BASE_URL = "http://127.0.0.1:8082/api/v1"
DEFAULT_MODEL_ID = "codex/gpt-6.2-sol"


def base_url(value: str | None = None) -> str:
    value = (value or os.getenv("AGENTBRIDGE_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.hostname == "openrouter.ai"
    ):
        raise ValueError("Configure an AgentBridge HTTP endpoint")
    return value


def model_id(value: str) -> str:
    if (
        value.startswith(("codex/", "claudecode/"))
        or (value.startswith("openrouter/") and value.count("/") >= 2)
        or value == "openrouter/default"
    ):
        return value
    return f"openrouter/{value}"


def reasoning_options(model: str) -> dict[str, str]:
    """Request high reasoning explicitly for the default model."""
    return {"reasoning_effort": "high"} if model == DEFAULT_MODEL_ID else {}
