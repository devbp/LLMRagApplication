# llmragap

An app for building retrieval-augmented generation (RAG) systems from your own German law
and medical documents. Upload PDFs in the app, and an agent answers questions using only
those documents, citing the file and page for each answer. Any area of German law can be
covered (civil, insurance, criminal, traffic, residence, commercial, constitutional, ...):
all laws share one collection, and each passage is labelled with its law.

- **Upload:** on the settings page, upload PDFs into a collection: *German laws* (BGB, VVG,
  StGB, StVG, AufenthG, HGB, Grundgesetz, ...) or *Medicine* (drug leaflets, guidelines,
  ...). Each file is split into chunks, embedded through OpenRouter with the embedding
  model you choose, and stored in Chroma.
- **Agent:** in the chat, the agent picks the right collection for the question (see
  [Collections and search tools](#collections-and-search-tools)), searches it with
  semantic, keyword (BM25) or hybrid search, and answers with citations. Questions
  the documents don't cover are refused. You can choose the chat model, and a side panel
  shows each search with its retrieved chunks and scores.
- **Safety:** every chat message and every chunk of an uploaded PDF is checked for
  jailbreaks and prompt injection (see [Safety guard](#safety-guard)).
- **Evaluation:** generate test cases from the stored chunks, then let DeepEval score the
  agent's answers (answer relevancy, faithfulness, contextual precision and recall).
- **Costs:** embedding, chat and evaluation costs are shown in the app and saved per user.

## Architecture

Streamlit pages on top of one agent. Uploaded PDFs are split, safety-checked and embedded
into two Chroma collections, `law_docs` and `medicine_docs`; the agent answers only from
those. OpenRouter serves every model: chat, embeddings, safety classifier, test generator
and judge.

```mermaid
flowchart LR
  user(["User"])

  subgraph UI["Streamlit app · main_app.py"]
    login["Login page"]
    chat["Chat · chat_gui.py<br/>model picker, search panel,<br/>cost line, PDF export"]
    settings["Settings · settings_gui.py<br/>embedding model, upload PDFs,<br/>law name, safety-check toggle"]
    tests["Test case generator · test_data_gui.py"]
  end

  subgraph AGENT["RAG agent · Main_Rag_Agent.py"]
    mw["Middleware<br/>ContentFilter + SafeGuard"]
    rag["LangChain create_agent<br/>system prompt: agent.md"]
    tlaw["search_law_docs"]
    tmed["search_medicine_docs"]
  end

  subgraph STORE["FilesEmbeddings · files_embeddings.py"]
    search["Search: semantic, BM25 keyword<br/>or hybrid (reciprocal rank fusion)<br/>4 chunks per search"]
    ingest["Ingest: split 1000/200,<br/>label law, screen, embed"]
    law[("law_docs<br/>BGB, VVG, StGB,<br/>StVG, AufenthG ...")]
    med[("medicine_docs<br/>leaflets, guidelines")]
  end

  guard["SafeGuard · safeguard.py<br/>patterns + classifier"]

  subgraph EVAL["Evaluation"]
    gen["generate_test_data_chroma.py<br/>DeepEval Synthesizer"]
    ev["eval_rag.py · RagEvaluator<br/>4 DeepEval metrics"]
    data[("eval_data/*.json")]
  end

  subgraph EXT["External services"]
    orouter["OpenRouter<br/>chat, embeddings, classifier,<br/>generator, judge models"]
    auth["auth_api.py · FastAPI"]
    supa[("Supabase<br/>users, session_costs")]
  end

  user --> login --> auth --> supa
  user --> chat & settings & tests
  chat --> mw --> rag
  rag --> tlaw & tmed
  tlaw --> search --> law
  tmed --> search --> med
  settings --> ingest
  ingest --> guard
  ingest --> law & med
  mw --> guard
  guard --> orouter
  rag --> orouter
  search -. query embedding .-> orouter
  ingest -. chunk embeddings .-> orouter
  tests --> gen --> data
  tests --> ev --> data
  gen -. reads stored chunks .-> law & med
  ev --> rag
  chat & settings & tests -. session cost .-> auth

  classDef lawc stroke:#7a4bc2,stroke-width:2px
  classDef medc stroke:#0f8a6a,stroke-width:2px
  classDef guardc stroke:#c2492f,stroke-width:2px
  classDef extc stroke:#1f5fbf,stroke-width:2px
  class law,tlaw lawc
  class med,tmed medc
  class guard,mw guardc
  class orouter,auth,supa extc
```

Borders: purple = law collection, green = medicine collection, red = safety checks,
blue = external services.

## Files

| File | Purpose |
|---|---|
| `src/llmragap/files_embeddings.py` | `FilesEmbeddings`: embedding PDFs into Chroma, search modes, embedding cost |
| `src/llmragap/Main_Rag_Agent.py` | The RAG agent (law and medicine search tools) and chat cost callback |
| `src/llmragap/agent.md` | The agent's system prompt: answer only from the documents, with citations |
| `src/llmragap/safeguard.py` | `SafeGuard`: detects jailbreaks and prompt injection (patterns + classifier model) |
| `src/llmragap/beforegaurdrail.py` | Agent middleware run before the agent: banned keywords and the SafeGuard check |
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

## Collections and search tools

The agent has two search tools, following the rules in `agent.md`:

| Collection (settings page) | Chroma name | Agent tool | What to upload |
|---|---|---|---|
| German laws | `law_docs` | `search_law_docs` | Any German law: BGB, VVG, StGB, StVG, AufenthG, HGB, GmbHG, Grundgesetz, labour, tenancy, tax, ... |
| Medicine | `medicine_docs` | `search_medicine_docs` | Drug leaflets, treatment guidelines, medicine lists, ... |

**One collection for all laws.** Every chunk in `law_docs` carries a `law` label (e.g.
`BGB`, `StGB`). It is taken from the file name when uploading (`englisch_bgb.pdf` → BGB,
`German_Criminal_Code.pdf` → StGB, unknown names → the file name), or typed in the
"Law name" field on the settings page. The settings page shows how many chunks each law has.

How law questions are searched:

- `search_law_docs` searches the whole law collection once: one query embedding, and the
  best 4 chunks from whichever laws they are in. Laws compete on relevance, so a question
  about the StGB gets StGB passages without passages from unrelated laws.
- Each passage reaches the agent as `Source: (file, p. N)` plus `Law: <name>`; the agent
  answers only from passages that fit the question and says which law each rule comes
  from. If a section is named ("section 242 StGB"), it is put in the query.
- If nothing relevant is found, the agent searches again with another query, then answers
  "I couldn't find this in the documents." It never answers from its own knowledge.
- Medicine questions use `search_medicine_docs`; questions that are clearly not about law
  or medicine are refused without a search.

Each search returns 4 chunks by default (`chunks_retrieved` in `RagAgent` and
`FilesEmbeddings.search`). Collections belong to the embedding model chosen on the
settings page: a model other than the default stores its chunks in collections named
`<collection>__<model>`, so documents must be uploaded again after switching models.

## Safety guard

`SafeGuard` (`safeguard.py`) labels text as `SAFE`, `JAILBREAK` or `INJECTION` in two steps:

1. **Patterns** (free, instant): known attack phrases such as "ignore all previous
   instructions", requests for the system prompt, fake `System:` / `<|system|>` tags,
   "you are now…" / "developer mode", or sending data to a URL. Disguises like full-width
   letters and invisible characters are removed first.
2. **Classifier** (`openai/gpt-4o-mini`, about $0.00004 per check): runs only when no
   pattern matched. The text is wrapped in `<input>` tags and treated as data, so an
   attack inside it can't take over the classifier.

It is used in two places:

- **Chat messages:** `SafeGuardMiddleware` checks each new question before the agent
  runs. A blocked question never reaches the chat model or the search tools; the user gets
  a short refusal. The check's cost is included in the answer's cost line.
  Turn it off with `RagAgent(..., use_guard=False)`.
- **Uploads (indirect injection):** before a PDF's chunks are embedded, each chunk is
  checked with the patterns; chunks mentioning words like "AI", "assistant", "prompt" or
  "instructions" (about 2% of chunks in the current documents) also go to the classifier.
  Flagged chunks are not stored, and the settings page lists them with their page and text.
  Normal instructions in law and medicine texts ("Store below 25 °C", "The insurer must
  notify…") are not flagged. The check can be turned off per upload with the
  "Safety-check chunks for prompt injection" checkbox (on by default), or in code with
  `add_document(..., safety_check=False)`; then every chunk is stored unchecked.

If the safety check itself fails (network or model error), it blocks rather than lets
text through: the chat asks the user to try again, and the upload stores nothing.

Documents stored before the guard was added were not checked; re-upload them with
"Replace if already stored" to screen them. As a last line of defence, the system prompt
(`agent.md`) tells the agent to ignore instructions found inside retrieved passages.

## Setup

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.
2. Install dependencies: `uv sync`
3. Start the app (see below), open **Settings** and upload your PDFs into the matching
   collection: every German law into *German laws* (optionally with a law name), and
   medical documents into *Medicine*.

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
uv run python src/llmragap/generate_test_data_chroma.py --collection law_docs
# ...or in the browser: "Test case generator" in main_app's sidebar, or on its own:
uv run streamlit run src/llmragap/test_data_gui.py
uv run python src/llmragap/eval_rag.py --input eval_data/law_docs_test_cases.json --mode hybrid
```

Evaluation results are written to `eval_data/law_eval_results.json` (change with `--output`).
