"""Streamlit settings page: choose the embedding model, add PDFs to a Chroma collection,
or reset a collection.

Opened from main_app.py after login, or on its own:
    uv run streamlit run src/llmragap/settings_gui.py
"""

import os
from collections import Counter

import streamlit as st

from llmragap.agent_models import default_index, list_embedding_models
from llmragap.app_resources import COLLECTIONS, EMBEDDING_MODEL_KEY, current_embedding_model, get_files_embeddings
from llmragap.files_embeddings import DEFAULT_EMBEDDING_MODEL, LAW_COLLECTION, law_name_from_file
from llmragap.session_cost import init_session_costs, money, save_session_cost, show_cost_save_error

EMBEDDING_WIDGET_KEY = "embedding_model_select"  # the selectbox's own key


def plural(n: int, word: str) -> str:
    """'1 chunk', '3 chunks' (with thousands separators)."""
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def format_cost(usage: dict) -> str:
    """'1,234 tokens, $0.000123' for a {"tokens", "cost_usd"} dict."""
    return f"{usage['tokens']:,} tokens, {money(usage['cost_usd'])}"


# ---------- embedding model ----------


def render_embedding_model() -> None:
    """Choose the embedding model; say which of its collections are still empty."""
    st.subheader("Embedding model")
    models = list_embedding_models()
    # The choice is saved under EMBEDDING_MODEL_KEY, which the chat and test-case pages read.
    # The selectbox has its own key because Streamlit drops a widget's state when you leave
    # its page; it is filled from the saved choice whenever it is missing.
    if st.session_state.get(EMBEDDING_WIDGET_KEY) not in models:
        saved = current_embedding_model()
        st.session_state[EMBEDDING_WIDGET_KEY] = (
            saved if saved in models else models[default_index(models, DEFAULT_EMBEDDING_MODEL)]
        )
    st.session_state[EMBEDDING_MODEL_KEY] = st.selectbox(
        "Model used to embed and search documents",
        models,
        key=EMBEDDING_WIDGET_KEY,
        help="Vectors from different models can't be compared, so each model has its own collections. "
        "After switching, documents must be embedded again with the new model.",
    )

    vectors = get_files_embeddings()
    st.caption("Chroma collections: " + ", ".join(f"`{vectors.chroma_name(c)}`" for c in COLLECTIONS.values()))

    empty = [label for label, name in COLLECTIONS.items() if chunk_count(name) == 0]
    if empty:
        st.info(
            f"No documents are embedded with this model yet for: {', '.join(empty)}. "
            "Upload their PDFs under **Add documents** below; the chat can't find them until then."
        )


# ---------- collections overview ----------


def chunk_count(collection_name: str) -> int | None:
    """Chunks stored in a collection for the current embedding model; None if it can't be read."""
    try:
        return get_files_embeddings().load_chroma_db(collection_name)._collection.count()
    except Exception:
        return None


def render_overview() -> None:
    """Chunk count per collection, plus the chunks per law in the law collection."""
    st.subheader("Collections")
    st.caption(f"Chunks stored with `{current_embedding_model()}`")
    counts = {label: chunk_count(name) for label, name in COLLECTIONS.items()}
    for col, (label, count) in zip(st.columns(len(counts)), counts.items()):
        col.metric(label, "?" if count is None else f"{count:,}", help="Chunks stored", border=True)
    laws = chunks_per_law()
    if laws:
        st.caption("German laws: " + " · ".join(f"**{law}** {n:,}" for law, n in laws.items()))


def chunks_per_law() -> dict[str, int]:
    """How many chunks of each law are in the law collection, largest first."""
    try:
        metadatas = get_files_embeddings().load_chroma_db(LAW_COLLECTION).get(include=["metadatas"])["metadatas"]
    except Exception:
        return {}
    return dict(Counter((m or {}).get("law", "unknown") for m in metadatas).most_common())


# ---------- adding files ----------


def save_upload(upload) -> str:
    """Save an uploaded file into the data folder and return its full path."""
    vectors = get_files_embeddings()
    os.makedirs(vectors.data_dir, exist_ok=True)
    # basename() keeps a crafted file name from writing outside the data folder.
    file_path = os.path.join(vectors.data_dir, os.path.basename(upload.name))
    with open(file_path, "wb") as f:
        f.write(upload.getbuffer())
    return file_path


def show_blocked_chunks(container, name: str, blocked: list[dict]) -> None:
    """Warn about chunks the safety check kept out of the database, with their text."""
    if not blocked:
        return
    pages = sorted({b["page"] + 1 for b in blocked if isinstance(b["page"], int)})
    where = f" (page {', '.join(map(str, pages))})" if pages else ""
    container.warning(
        f"{name}: {plural(len(blocked), 'chunk')}{where} not stored: they look like prompt "
        "injection (instructions aimed at the AI).",
        icon=":material/shield:",
    )
    with container.expander(f"Chunks not stored from {name}"):
        for b in blocked:
            page = f"p. {b['page'] + 1}" if isinstance(b["page"], int) else "page unknown"
            st.caption(f"{page} · {b['label']} · {b['reason']}")
            st.text(b["text"])


def add_files(uploads, collection_name: str, replace: bool, law: str = "", safety_check: bool = True) -> None:
    """Embed each uploaded PDF into the collection and report what happened.

    law: law name for the law collection; empty = guessed from each file name.
    safety_check: check chunks for prompt injection before embedding them."""
    vectors = get_files_embeddings()
    n_files = len(uploads)
    multiple = n_files > 1
    # Overall bar: each file is an equal share; inside a file it moves with its chunks.
    overall = st.progress(0, text=f"0/{n_files} files done") if multiple else None
    file_bar = st.progress(0)
    results = st.container()  # one result line per file, in upload order
    totals = {"added": 0, "skipped": 0, "failed": 0, "chunks": 0, "tokens": 0, "cost_usd": 0.0}

    for index, upload in enumerate(uploads):
        name = os.path.basename(upload.name)
        label = f"{name} ({index + 1}/{n_files})" if multiple else name
        step = "reading, splitting and safety-checking" if safety_check else "reading and splitting"
        file_bar.progress(0, text=f"{label}: {step} PDF...")

        def show_progress(done: int, total: int, index=index, label=label) -> None:
            """Called by FilesEmbeddings after each batch: move this file's bar and the overall bar.
            (index and label are bound as defaults so each file's callback keeps its own values.)"""
            fraction = done / total if total else 1.0
            file_bar.progress(fraction, text=f"{label}: embedding {done}/{total} chunks")
            if overall:
                overall.progress((index + fraction) / n_files, text=f"{index}/{n_files} files done · embedding {name}")

        try:
            file_path = save_upload(upload)
            if replace:
                count = vectors.update_document(
                    collection_name, file_path, progress=show_progress, law=law, safety_check=safety_check
                )
            else:
                count = vectors.add_document(
                    collection_name, file_path, progress=show_progress, law=law, safety_check=safety_check
                )
        except Exception as e:
            totals["failed"] += 1
            results.error(f"{name}: {e}")
        else:
            show_blocked_chunks(results, name, vectors.last_blocked_chunks)
            if not count and not vectors.last_blocked_chunks:
                totals["skipped"] += 1
                results.info(f"{name} is already in '{collection_name}', skipped (no cost).")
            else:
                usage = vectors.last_upload_usage
                totals["added"] += 1
                totals["chunks"] += count
                totals["tokens"] += usage["tokens"]
                totals["cost_usd"] += usage["cost_usd"]
                action = "stored" if replace else "added"
                law_note = f" as law **{law.strip() or law_name_from_file(name)}**" if collection_name == LAW_COLLECTION else ""
                check_note = "" if safety_check else " · not safety-checked"
                results.success(
                    f"{name}: {count} chunks {action} in '{collection_name}'{law_note} "
                    f"({format_cost(usage)}){check_note}."
                )
                st.session_state.upload_costs.append(
                    {"file": name, "collection": collection_name, "chunks": count, **usage}
                )
        if overall:
            overall.progress((index + 1) / n_files, text=f"{index + 1}/{n_files} files done")

    file_bar.empty()
    if overall:
        overall.empty()
        parts = [f"{totals['added']} embedded"]
        if totals["skipped"]:
            parts.append(f"{totals['skipped']} skipped")
        if totals["failed"]:
            parts.append(f"{totals['failed']} failed")
        st.markdown(f"**{n_files} files:** {', '.join(parts)} · {totals['chunks']:,} chunks · {format_cost(totals)}")
    if totals["added"]:  # something was embedded, so the session cost changed
        save_session_cost()


def render_upload_form() -> None:
    """Upload form (files, collection, law name, replace, safety check) and this session's uploads."""
    st.subheader("Add documents")
    with st.form("upload_form", clear_on_submit=True):
        uploads = st.file_uploader(
            "PDF files",
            type="pdf",
            accept_multiple_files=True,
            help="Select or drop several PDFs at once; they are embedded one after another.",
        )
        collection_label = st.selectbox("Collection", list(COLLECTIONS))
        law = st.text_input(
            "Law name (German laws only, optional)",
            placeholder="e.g. BGB, StGB, Mietrecht",
            help="Stored with every chunk and shown in answers. Leave empty to take it from the "
            "file name: 'englisch_bgb.pdf' becomes BGB, 'German_Criminal_Code.pdf' becomes StGB. "
            "With several files, leave it empty so each file gets its own name.",
        )
        replace = st.checkbox(
            "Replace if already stored",
            help="Off: files already in the collection are skipped. "
            "On: their chunks are re-embedded and updated in place.",
        )
        safety_check = st.checkbox(
            "Safety-check chunks for prompt injection",
            value=True,
            help="On: every chunk is checked with free patterns, and chunks that mention AI or "
            "instructions also by a small classifier model (adds a little time and cost); "
            "flagged chunks are not stored. Off: everything is stored unchecked. Only turn it "
            "off for files you trust.",
        )
        submitted = st.form_submit_button("Add to database", icon=":material/upload:", type="primary", width="stretch")

    if submitted:
        if not uploads:
            st.warning("Choose at least one PDF first.")
        else:
            add_files(uploads, COLLECTIONS[collection_label], replace, law, safety_check)

    uploads_done = st.session_state.upload_costs
    if uploads_done:
        total = {"tokens": sum(u["tokens"] for u in uploads_done), "cost_usd": sum(u["cost_usd"] for u in uploads_done)}
        with st.expander(f"Uploaded this session: {plural(len(uploads_done), 'file')} · {format_cost(total)}"):
            for u in reversed(uploads_done):  # latest first
                st.caption(f"{u['file']} → {u['collection']}: {u['chunks']} chunks · {format_cost(u)}")


# ---------- resetting a collection ----------


def reset_collection(collection_name: str) -> None:
    """Empty the collection and report how many chunks were deleted."""
    try:
        with st.spinner(f"Resetting {collection_name}..."):
            deleted = get_files_embeddings().reset_collection(collection_name)
        st.success(f"'{collection_name}' is now empty ({deleted} chunks deleted).")
    except Exception as e:
        st.error(f"Could not reset '{collection_name}': {e}")


def render_reset_form() -> None:
    """Form that empties a whole collection, guarded by a confirmation checkbox."""
    st.subheader("Reset collection")
    st.caption("Deletes every chunk in the collection. The PDF files themselves are kept.")
    with st.form("reset_form", clear_on_submit=True):
        collection_label = st.selectbox("Collection to reset", list(COLLECTIONS))
        confirmed = st.checkbox("I understand this deletes all chunks in the collection")
        submitted = st.form_submit_button(
            "Reset collection", icon=":material/delete_forever:", type="primary", width="stretch"
        )

    if submitted:
        if not confirmed:
            st.warning("Tick the confirmation box to reset the collection.")
        else:
            reset_collection(COLLECTIONS[collection_label])


# ---------- page ----------

st.set_page_config(page_title="Settings", page_icon=":material/settings:")
init_session_costs()  # upload costs are part of the session cost
show_cost_save_error()
st.title(":material/settings: Vector Database Settings")

render_embedding_model()
st.divider()

add_tab, reset_tab = st.tabs([":material/upload_file: Add documents", ":material/delete_forever: Reset collection"])
with add_tab:
    render_upload_form()
with reset_tab:
    render_reset_form()

st.divider()
render_overview()  # drawn last, so the counts include what was just added or reset
