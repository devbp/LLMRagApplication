"""Agent middleware that runs before the agent and can end a run early.

ContentFilterMiddleware: free keyword filter (banned words, whole words only).
SafeGuardMiddleware:     jailbreak / prompt-injection check (patterns + classifier, see safeguard.py).

Both look only at the latest user message and, when they block it, return a fixed
answer with jump_to="end", so the chat model and the search tools never run.
"""

import re
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.config import get_config
from langgraph.runtime import Runtime

from llmragap.safeguard import SafeGuard


def latest_question(state: AgentState):
    """The latest user message. The chat sends the whole history on every turn, so only
    the newest question is new; earlier ones were already checked."""
    return next((m for m in reversed(state["messages"]) if m.type == "human"), None)


def stop_with(answer: str) -> dict[str, Any]:
    """End the run at once with this answer: no model call, no search."""
    return {"messages": [{"role": "assistant", "content": answer}], "jump_to": "end"}


class ContentFilterMiddleware(AgentMiddleware):
    """Deterministic guardrail: Block requests containing banned keywords.

    Checks the LATEST user message: the chat sends the whole history on every turn,
    so checking only the first message would let a banned word in a later question
    through. Keywords match whole words only ("hack" blocks "hack a server" but not
    "shackle"; "exploit" does not block "exploitation").
    """

    def __init__(self, banned_keywords: list[str]):
        """Compile the keywords into one case-insensitive, whole-word regex."""
        super().__init__()
        self.banned_keywords = [kw.lower() for kw in banned_keywords]
        self.pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(kw) for kw in self.banned_keywords) + r")\b", re.IGNORECASE
        )

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """End the run with a refusal if the latest question has a banned word; else None (continue)."""
        last_question = latest_question(state)
        if last_question is None:
            return None

        # Check for banned keywords (whole words)
        if self.pattern.search(last_question.text):
            return stop_with("I cannot process requests containing inappropriate content. Please rephrase your request.")

        return None


class SafeGuardMiddleware(AgentMiddleware):
    """Blocks jailbreaks and prompt injection in the latest user message (see safeguard.py).

    Runs before the agent, so a blocked message never reaches the chat model or the search
    tools. If the safety check itself fails (network or model error), the message is blocked
    too: an attack must not get through just because the check was unavailable.
    """

    BLOCKED = (
        "I can't process this message: it looks like an attempt to change or get around my "
        "instructions. Please ask a question about the law or medicine documents."
    )
    UNAVAILABLE = "The safety check is unavailable right now, so your message was not processed. Please try again."

    def __init__(self, guard: SafeGuard):
        """guard: the SafeGuard that classifies each new question."""
        super().__init__()
        self.guard = guard

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """End the run if the latest question is a jailbreak or injection, or if the check
        itself fails (fail closed); return None to let the agent run."""
        last_question = latest_question(state)
        if last_question is None:
            return None
        try:
            # The run's config carries its callbacks, so the chat's cost line includes this check.
            verdict = self.guard.check(last_question.text, "user", config=get_config())
        except Exception as e:
            print(f"SafeGuard failed, message blocked: {e}")
            return stop_with(self.UNAVAILABLE)
        if verdict.blocked:
            print(f"SafeGuard blocked a message: {verdict.label} ({verdict.reason})")
            return stop_with(self.BLOCKED)
        return None
