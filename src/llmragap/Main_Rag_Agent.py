import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.outputs import LLMResult

from llmragap.beforegaurdrail import ContentFilterMiddleware, SafeGuardMiddleware
from llmragap.safeguard import SafeGuard

# Storage and search live in files_embeddings.py; these names are re-exported here
# so `from llmragap.Main_Rag_Agent import FilesEmbeddings, ...` keeps working.
from llmragap.files_embeddings import (  # noqa: F401
    CIVIL_CODE_COLLECTION,
    DATA_DIR,
    DEFAULT_CHUNKS_RETRIEVED,
    DEFAULT_SELECTION_MODE,
    GERMAN_LAW_COLLECTION,
    INSURANCE_COLLECTION,
    MEDICINE_COLLECTION,
    PERSIST_DIR,
    SEARCH_MODES,
    FilesEmbeddings,
)

load_dotenv(find_dotenv())  # OPENROUTER_API_KEY from the project .env


class ChatCostCallback(BaseCallbackHandler):
    """Adds up tokens and cost of every chat model call made during one agent run.

    OpenRouter puts the billed cost in each reply's response_metadata["cost"].
    Pass an instance in the run config, e.g.
        agent.invoke(inputs, config={"callbacks": [cost := ChatCostCallback()]})
    """

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                if message is None:
                    continue
                self.calls += 1
                usage = getattr(message, "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)
                self.cost_usd += float(message.response_metadata.get("cost") or 0.0)

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
        }


class RagAgent:
    """A document-only agent (rules in agent.md):

    - law questions       -> one tool searches ALL German law collections together:
                             insurance (VVG), civil code (BGB) and other German laws
    - medicine questions  -> searches the medicine collection
    - follow-ups          -> reworks its previous answer without a new search
    - anything else       -> refuses with a fixed message; never answers from its own knowledge
    """

    # The system prompt lives in agent.md next to this file, so it can be edited without touching code.
    SYSTEM_PROMPT = (Path(__file__).resolve().parent / "agent.md").read_text(encoding="utf-8").strip()

    # Searched together for every law question (search_law_docs), with the name the agent sees.
    LAW_COLLECTIONS = {
        INSURANCE_COLLECTION: "Insurance Contract Act (VVG)",
        CIVIL_CODE_COLLECTION: "Civil Code (BGB)",
        GERMAN_LAW_COLLECTION: "Other German laws",
    }

    def __init__(
        self,
        files_embeddings: FilesEmbeddings,
        selection_mode: str = DEFAULT_SELECTION_MODE,
        model: str = "openrouter:openai/gpt-4o-mini",
        chunks_retrieved: int = DEFAULT_CHUNKS_RETRIEVED,
        require_search: bool = False,
        use_guard: bool = True,
    ):
        """chunks_retrieved: how many chunks one search of one collection returns
        (a law search returns up to this many per law collection).

        use_guard=True checks every new question for jailbreaks and prompt injection
        (SafeGuardMiddleware) before the agent runs.

        require_search=True forces at least one search tool call before every answer
        (used by the evaluation, where every question is about the documents). The chat
        keeps it False so off-topic questions are refused, and follow-ups like
        "shorten that" are answered, without a search."""
        if selection_mode not in SEARCH_MODES:
            raise ValueError(f"selection_mode must be one of {SEARCH_MODES}, got {selection_mode!r}")
        self.files = files_embeddings
        self.selection_mode = selection_mode
        self.model = model
        self.chunks_retrieved = chunks_retrieved
        self.require_search = require_search
        self.guard = SafeGuard() if use_guard else None
        self.chat_model = init_chat_model(model)
        self.agent = self._build_agent()

    def search_collection(self, collection_name: str, query: str) -> list[Document]:
        """Search one collection with this agent's selection_mode."""
        return self.files.search(collection_name, query, self.selection_mode, self.chunks_retrieved)

    def search_all_laws(self, query: str) -> dict[str, list[Document]]:
        """Search every law collection: {law name: its chunks}, in LAW_COLLECTIONS order."""
        return {law: self.search_collection(name, query) for name, law in self.LAW_COLLECTIONS.items()}

    @staticmethod
    def citation(doc: Document) -> str:
        """'englisch_vvg.pdf, p. 13' for a chunk.

        Pages are stored 0-based (see load_pdf_pages), so add 1 to match the page number
        a PDF viewer shows.
        """
        file = os.path.basename(doc.metadata.get("source", "unknown document"))
        page = doc.metadata.get("page")
        return f"{file}, p. {page + 1}" if isinstance(page, int) else file

    @classmethod
    def format_results(cls, results: list[Document]) -> str:
        """Turn search results into text the agent can read, each passage headed by its citation."""
        if not results:
            return "No matching passages found."
        return "\n\n---\n\n".join(
            f"Source: ({cls.citation(doc)})\n{doc.page_content}" for doc in results
        )

    @classmethod
    def format_law_results(cls, results_by_law: dict[str, list[Document]]) -> str:
        """One block per law collection, so the agent sees where each passage comes from
        and which laws had nothing on the query."""
        return "\n\n".join(
            f"=== {law} ===\n{cls.format_results(docs)}" for law, docs in results_by_law.items()
        )

    def _build_agent(self):
        """Create the LangChain agent with its two search tools: laws and medicine."""

        # response_format="content_and_artifact": each tool returns (text for the agent, the chunks).
        # The agent only sees the text; the chat page and the evaluation read the chunks
        # (ToolMessage.artifact), e.g. to show them with their scores.

        @tool(parse_docstring=True, response_format="content_and_artifact")
        def search_law_docs(query: str) -> tuple[str, list[Document]]:
            """Search ALL German law documents for passages relevant to a query.

            Every call searches the Insurance Contract Act (VVG), the Civil Code (BGB) and
            all other uploaded German laws (e.g. StGB, HGB, GmbHG, Grundgesetz, labour,
            tenancy, tax or administrative law) and returns the best passages of each,
            grouped by law. Use it for every question about German law.

            Args:
                query: Search query, e.g. "When can a policyholder cancel the policy?",
                    "general limitation period" or "section 242 StGB".

            Returns:
                The most relevant passages per law, each labelled with its file and page number.
            """
            results_by_law = self.search_all_laws(query)
            docs = [doc for law_docs in results_by_law.values() for doc in law_docs]
            return self.format_law_results(results_by_law), docs

        @tool(parse_docstring=True, response_format="content_and_artifact")
        def search_medicine_docs(query: str) -> tuple[str, list[Document]]:
            """Search the medicine documents for passages relevant to a query.

            Use this for questions about medicines and active substances: what they are
            used for, dosage, side effects, interactions, contraindications and treatments.

            Args:
                query: Search query, e.g. "side effects of ibuprofen" or "maximum daily dose".

            Returns:
                The most relevant passages, each labelled with its file and page number.
            """
            docs = self.search_collection(MEDICINE_COLLECTION, query)
            return self.format_results(docs), docs

        @wrap_model_call
        def force_search_first(request, handler):
            """Until a search has run for the latest question, the model must call a tool."""
            last_question = max(
                (i for i, m in enumerate(request.messages) if isinstance(m, HumanMessage)), default=-1
            )
            searched = any(isinstance(m, ToolMessage) for m in request.messages[last_question + 1:])
            if not searched:
                request = request.override(tool_choice="any")  # OpenRouter: tool_choice="required"
            return handler(request)

        # Middleware runs in list order: the filters first, so a blocked question never
        # reaches the model or the search tools. The keyword filter is free; the SafeGuard
        # (jailbreak / prompt injection) may call a small classifier model.
        middleware = [ContentFilterMiddleware(banned_keywords=["hack", "exploit", "malware"])]
        if self.guard is not None:
            middleware.append(SafeGuardMiddleware(self.guard))
        if self.require_search:
            middleware.append(force_search_first)

        return create_agent(
            model=self.chat_model,
            tools=[search_law_docs, search_medicine_docs],
            system_prompt=self.SYSTEM_PROMPT,
            middleware=middleware,
        )

    def invoke(self, question: str) -> dict:
        """Run the agent and return the full result, including tool calls and tool outputs."""
        return self.agent.invoke({"messages": [{"role": "user", "content": question}]})

    def ask(self, question: str) -> str:
        """Run the agent and return only its final answer."""
        return self.invoke(question)["messages"][-1].text

    @staticmethod
    def ask_selection_mode() -> str:
        """Read the mode from the command line, or ask the user (Enter = default)."""
        if len(sys.argv) > 1:
            mode = sys.argv[1].strip().lower()
        else:
            mode = input(
                f"Search mode {SEARCH_MODES} [default: {DEFAULT_SELECTION_MODE}]: "
            ).strip().lower() or DEFAULT_SELECTION_MODE
        if mode not in SEARCH_MODES:
            raise SystemExit(f"Unknown search mode {mode!r}. Choose one of {SEARCH_MODES}.")
        return mode


if __name__ == "__main__":
    files = FilesEmbeddings()

    # Documents are uploaded on the settings page; warn if a collection is still empty.
    for collection_name in (INSURANCE_COLLECTION, CIVIL_CODE_COLLECTION, GERMAN_LAW_COLLECTION, MEDICINE_COLLECTION):
        if files.load_chroma_db(collection_name)._collection.count() == 0:
            print(f"Note: '{collection_name}' is empty. Upload its PDFs on the settings page.")

    selection_mode = RagAgent.ask_selection_mode()
    print(f"Using {selection_mode} search.")
    rag_agent = RagAgent(files, selection_mode)

    questions = [
        "What is the standard limitation period under the Civil Code?",  # law search
        "What is the capital of Nepal?",                                   # off-topic: refused
    ]
    for question in questions:
        print(f"\nQ: {question}")
        print(f"A: {rag_agent.ask(question)}")
