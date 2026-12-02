"""Streamlit resources shared by all pages.

One FilesEmbeddings per embedding model for the whole app: it caches each collection's
keyword (BM25) index and clears it when documents are added or a collection is reset, so
every page must use the same instance to see those changes.

The embedding model is chosen on the settings page and kept in st.session_state, so the
chat, test-case and settings pages of one session all use the same model.
"""

import streamlit as st

from llmragap.files_embeddings import (
    CIVIL_CODE_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
    GERMAN_LAW_COLLECTION,
    INSURANCE_COLLECTION,
    MEDICINE_COLLECTION,
    FilesEmbeddings,
)

# Label shown in the UI -> Chroma collection name.
COLLECTIONS = {
    "Insurance law (VVG)": INSURANCE_COLLECTION,
    "Civil code (BGB)": CIVIL_CODE_COLLECTION,
    "Other German laws": GERMAN_LAW_COLLECTION,
    "Medicine": MEDICINE_COLLECTION,
}

EMBEDDING_MODEL_KEY = "embedding_model"  # session_state key: the chosen embedding model id


def current_embedding_model() -> str:
    """The embedding model this session uses (set on the settings page)."""
    return st.session_state.get(EMBEDDING_MODEL_KEY, DEFAULT_EMBEDDING_MODEL)


@st.cache_resource(max_entries=5)
def get_files_embeddings_for(embedding_model: str) -> FilesEmbeddings:
    """Open the Chroma collections of one embedding model once, for all pages and sessions."""
    return FilesEmbeddings(embedding_model=embedding_model)


def get_files_embeddings() -> FilesEmbeddings:
    """The FilesEmbeddings for this session's embedding model."""
    return get_files_embeddings_for(current_embedding_model())
