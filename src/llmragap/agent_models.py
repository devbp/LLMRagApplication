"""Which chat models the RAG agent can use.

The list comes from OpenRouter's GET /api/v1/models/user with OPENROUTER_API_KEY, so it only
contains models this key's account may use (its provider and privacy settings applied).
The agent calls search tools, so only models that support tool calling are listed.
"""

import os

import httpx
import streamlit as st
from dotenv import find_dotenv, load_dotenv

from llmragap.files_embeddings import DEFAULT_EMBEDDING_MODEL

load_dotenv(find_dotenv())  # OPENROUTER_API_KEY from the project .env

MODELS_URL = "https://openrouter.ai/api/v1/models/user"
# /models/user has no embedding models; they have their own list.
EMBEDDING_MODELS_URL = "https://openrouter.ai/api/v1/embeddings/models"
DEFAULT_AGENT_MODEL = "openai/gpt-4o-mini"  # OpenRouter model id (without the "openrouter:" prefix)


@st.cache_data(ttl=3600, show_spinner="Loading available models...")
def list_agent_models() -> list[str]:
    """Sorted ids of the models for this API key that support tool calling.

    Cached for an hour. If OpenRouter can't be reached, returns only the default model.
    """
    try:
        response = httpx.get(
            MODELS_URL,
            headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"},
            timeout=20,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return [DEFAULT_AGENT_MODEL]
    return sorted(
        m["id"] for m in response.json().get("data", []) if "tools" in (m.get("supported_parameters") or [])
    )


def default_index(models: list[str], default: str = DEFAULT_AGENT_MODEL) -> int:
    """Position of the default model in the list (0 if it isn't there)."""
    return models.index(default) if default in models else 0


@st.cache_data(ttl=3600, show_spinner="Loading embedding models...")
def list_embedding_models() -> list[str]:
    """Sorted ids of OpenRouter's embedding models (GET /api/v1/embeddings/models).

    Cached for an hour. If OpenRouter can't be reached, returns only the default model.
    """
    try:
        response = httpx.get(
            EMBEDDING_MODELS_URL,
            headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"},
            timeout=20,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return [DEFAULT_EMBEDDING_MODEL]
    return sorted(m["id"] for m in response.json().get("data", []))
