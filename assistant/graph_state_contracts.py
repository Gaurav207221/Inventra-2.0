"""Additive, dependency-light contracts for Inventra's specialized graph workflows.

These adapters do not replace or mutate the existing LangGraph TypedDict states.
They translate at the orchestration boundary while leaving graph implementations,
security checks, tool execution, and provider selection in their current modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


_CANONICAL_STATUSES = frozenset(
    {
        "running",
        "success",
        "partial",
        "blocked",
        "unsupported",
        "needs_clarification",
        "error",
    }
)
_STATUS_ALIASES = {
    "classification_error": "error",
    "invalid_request": "error",
    "failed": "error",
}


@dataclass(frozen=True)
class GraphRequest:
# common request envelope (wrapper) used by all graph adapters

    question: str
    session: Any = None
    context: Mapping[str, Any] = field(default_factory=dict)
    execution_context: Any = None
    understanding_result: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(self.context, Mapping):
            raise TypeError("context must be a mapping")

    @property
    def normalized_question(self) -> str:
        return self.question.strip()

    def copied_context(self) -> dict[str, Any]:
        return dict(self.context)


@dataclass(frozen=True)
class GraphOutcome:
# common result envelope for graph adapters (graph-specific details stay in raw_state)
    status: str
    answer: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    raw_state: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.status not in _CANONICAL_STATUSES:
            raise ValueError(f"unsupported canonical status: {self.status}")
        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")
        if not isinstance(self.context, Mapping):
            raise TypeError("context must be a mapping")
        if not isinstance(self.raw_state, Mapping):
            raise TypeError("raw_state must be a mapping")

    @property
    def ok(self) -> bool:
        return self.status in {"success", "partial"} and bool(self.answer.strip())


def _require_execution_context(request: GraphRequest) -> None:
# check trusted context object is present (required), without importing its class
    if request.execution_context is None:
        raise ValueError("a trusted execution_context is required for agent graphs")


def build_inventory_agent_state(request: GraphRequest) -> dict[str, Any]:
# create input for existing InventoryAgentState (same old shape, deterministic)
    _require_execution_context(request)
    if request.session is None:
        raise ValueError("a database session is required for agent graphs")
    state = {
        "question": request.normalized_question,
        "context": request.copied_context(),
        "session": request.session,
        "execution_context": request.execution_context,
        "attempt_count": 0,
        "use_llm": False,
    }
    if request.understanding_result is not None:
        state["understanding_result"] = request.understanding_result
    return state


def build_ollama_agent_state(
    request: GraphRequest,
    *,
    messages: list[Any],
    bound_model: Any,
    tool_map: Mapping[str, Any],
    max_iterations: int = 4,
) -> dict[str, Any]:
# create input for existing OllamaAgentState (after caller setup, same old shape)
    _require_execution_context(request)
    if request.session is None:
        raise ValueError("a database session is required for agent graphs")
    if not 1 <= max_iterations <= 8:
        raise ValueError("max_iterations must be between 1 and 8")
    if not isinstance(messages, list):
        raise TypeError("messages must be a list")
    if not isinstance(tool_map, Mapping):
        raise TypeError("tool_map must be a mapping")
    if bound_model is None:
        raise ValueError("bound_model is required")
    return {
        "question": request.normalized_question,
        "context": request.copied_context(),
        "messages": list(messages),
        "bound_model": bound_model,
        "tool_map": dict(tool_map),
        "session": request.session,
        "execution_context": request.execution_context,
        "tool_results": [],
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "status": "running",
    }


def build_refinement_state(question: str, verified_answer: str) -> dict[str, Any]:
# create input for existing CopilotGraphState (answer refinement, same old shape)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(verified_answer, str) or not verified_answer.strip():
        raise ValueError("verified_answer must be a non-empty string")
    return {"question": question.strip(), "verified_answer": verified_answer.strip()}


def normalize_graph_outcome(state: Mapping[str, Any] | None) -> GraphOutcome:
# convert any supported graph result into common format (raw fields are not removed)
    if not isinstance(state, Mapping):
        return GraphOutcome(
            status="error",
            error_message="Graph returned an invalid state.",
            raw_state={},
        )

    raw_status = state.get("status", "error")
    status = _STATUS_ALIASES.get(raw_status, raw_status) if isinstance(raw_status, str) else "error"
    if status not in _CANONICAL_STATUSES:
        status = "error"

    answer = state.get("final_answer")
    if not isinstance(answer, str) or not answer.strip():
        answer = state.get("verified_answer")
    if not isinstance(answer, str):
        answer = ""

    context = state.get("updated_context")
    if not isinstance(context, Mapping):
        context = state.get("context")
    if not isinstance(context, Mapping):
        context = {}

    error_message = state.get("error_message")
    if error_message is not None and not isinstance(error_message, str):
        error_message = "Graph reported an unspecified error."

    return GraphOutcome(
        status=status,
        answer=answer,
        context=dict(context),
        error_message=error_message,
        raw_state=dict(state),
    )


def normalize_refinement_outcome(state: Mapping[str, Any] | None) -> GraphOutcome:
# normalize answer-refinement graph result (this schema has no status field)
    if not isinstance(state, Mapping):
        return normalize_graph_outcome(state)
    answer = state.get("final_answer")
    if not isinstance(answer, str) or not answer.strip():
        answer = state.get("generated_answer")
    if not isinstance(answer, str) or not answer.strip():
        answer = state.get("verified_answer")
    if not isinstance(answer, str):
        answer = ""
    return GraphOutcome(
        status="success" if answer.strip() else "error",
        answer=answer,
        raw_state=dict(state),
        error_message=None if answer.strip() else "No validated answer was produced.",
    )
