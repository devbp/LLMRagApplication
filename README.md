# llmragap

An app for building retrieval-augmented generation (RAG) systems from your own law and
medical documents. Upload PDFs in the app, and an agent answers questions using only
those documents, citing the file and page for each answer.

- **Upload:** on the settings page, upload PDFs into a collection: *Insurance law (VVG)*,
  *Civil code (BGB)* or *Medicine* (drug leaflets, guidelines, ...). Each file is split
  into chunks, embedded through OpenRouter with the embedding model you choose, and stored
  in Chroma.
- **Agent:** in the chat, the agent picks the right collection for the question, searches it
  with semantic, keyword (BM25) or hybrid search, and answers with citations. Questions
  the documents don't cover are refused. You can choose the chat model, and a side panel
  shows each search with its retrieved chunks and scores.
- **Evaluation:** generate test cases from the stored chunks, then let DeepEval score the
  agent's answers (answer relevancy, faithfulness, contextual precision and recall).
- **Costs:** embedding, chat and evaluation costs are shown in the app and saved per user.

## Files

| File | Purpose |
|---|---|
| `src/llmragap/files_embeddings.py` | `FilesEmbeddings`: embedding PDFs into Chroma, search modes, embedding cost |
| `src/llmragap/Main_Rag_Agent.py` | The RAG agent (search tools per collection) and chat cost callback |
| `src/llmragap/agent.md` | The agent's system prompt: answer only from the documents, with citations |
| `src/llmragap/beforegaurdrail.py` | Middleware that blocks unwanted input before the agent runs |
| `src/llmragap/bm25_search.py` | BM25 keyword search |
| `src/llmragap/main_app.py` | Login page and navigation between the app pages |
| `src/llmragap/auth_api.py` | Login/sign-up API (Supabase) |
| `src/llmragap/chat_gui.py` | Streamlit chat: ask questions, choose the model, see searches and costs, export as PDF |
| `src/llmragap/settings_gui.py` | Streamlit settings: choose the embedding model, upload PDFs, reset collections |
| `src/llmragap/agent_models.py` | Lists the chat and embedding models available for the OpenRouter key |
| `src/llmragap/app_resources.py` | Shared collections and embedding-model choice for all pages |
| `src/llmragap/chat_export.py` | Builds the chat-history PDF |
| `src/llmragap/generate_test_data_chroma.py` | Test cases generated from chunks already in Chroma |
| `src/llmragap/test_data_gui.py` | Streamlit page to generate, review and run test cases |
| `src/llmragap/eval_rag.py` | Runs test cases through the agent and scores them |
| `src/llmragap/llm_costs.py`, `session_cost.py` | Cost tracking and saving per user session |
| `eval_data/` | Test cases and evaluation results (JSON) |
| `example_data/` | Uploaded PDFs are saved here (not in git) |

## Setup

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.
2. Install dependencies: `uv sync`
3. Start the app (see below), open **Settings** and upload your law and medical PDFs.

## Run

```powershell
# Ask sample questions from the command line (uses the documents already uploaded)
uv run python src/llmragap/Main_Rag_Agent.py

# Chat app with login: start the auth API, then the app (login page -> chat page).
# Once, in the Supabase SQL editor: run supabase/session_costs.sql (cost of each session per user).
# (Table created before the test generation/evaluation costs? Run supabase/session_costs_add_eval.sql.)
uv run uvicorn llmragap.auth_api:app --port 8000
uv run streamlit run src/llmragap/main_app.py

# Chat app without login
uv run streamlit run src/llmragap/chat_gui.py

# Generate test cases from the stored chunks, then evaluate
uv run python src/llmragap/generate_test_data_chroma.py --collection insurance_docs
# ...or in the browser: "Test case generator" in main_app's sidebar, or on its own:
uv run streamlit run src/llmragap/test_data_gui.py
uv run python src/llmragap/eval_rag.py --input eval_data/insurance_docs_test_cases.json --mode hybrid
```

Evaluation results are written to `eval_data/law_eval_results.json` (change with `--output`).
