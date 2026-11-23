# orchestration layer for Inventra Copilot
# only calls assistant.copilot_service.answer_question, no extra logic here
# (no intent, tool plan, authorization, graph routing or database code repeated)
# old Copilot modules can stay same, no change needed
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


DEFAULT_ERROR_MESSAGE = (
    "Inventra Copilot could not complete this request safely. Please try again."
)


@dataclass(frozen=True, slots=True)
class CopilotRequest:
    """Normalized input contract for one Copilot turn."""

    session: Any
    question: str
    context: Mapping[str, Any] | None = None
    execution_context: Any = None

    def normalized_question(self) -> str:
        return self.question.strip() if isinstance(self.question, str) else ""

    def copied_context(self) -> dict[str, Any]:
        if isinstance(self.context, Mapping):
            return dict(self.context)
        return {}


@dataclass(frozen=True, slots=True)
class CopilotResponse:
    # fixed output format (old context stays as plain dictionary)
    answer: str
    context: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"
    error_code: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    def as_legacy_tuple(self) -> tuple[str, dict[str, Any]]:
        """Return the exact tuple shape expected by existing UI callers."""
        return self.answer, dict(self.context)


Responder = Callable[..., Any]


class CopilotOrchestrator:
    # single public entry for request, calls old Copilot logic
    # responder can be passed for testing, else uses answer_question
    # import is lazy (inside function) to avoid circular import
    def __init__(
        self,
        responder: Responder | None = None,
        *,
        error_message: str = DEFAULT_ERROR_MESSAGE,
    ) -> None:
        if responder is not None and not callable(responder):
            raise TypeError("responder must be callable")
        if not isinstance(error_message, str) or not error_message.strip():
            raise ValueError("error_message must be a non-empty string")
        self._responder = responder
        self._error_message = error_message.strip()

    def _resolve_responder(self) -> Responder:
        if self._responder is not None:
            return self._responder
        from assistant.copilot_service import answer_question

        return answer_question

    def run(self, request: CopilotRequest) -> CopilotResponse:
        if not isinstance(request, CopilotRequest):
            raise TypeError("request must be a CopilotRequest")

        question = request.normalized_question()
        context = request.copied_context()

        # Preserve the established empty-question behavior without invoking
        # any classifier, graph, provider, or tool.
        if not question:
            return CopilotResponse(
                answer="Please enter a question.",
                context=context,
            )

        try:
            raw_result = self._resolve_responder()(
                session=request.session,
                prompt=question,
                context=context,
                execution_context=request.execution_context,
            )
        except Exception:
            # Keep the boundary fail-closed. Do not leak exception details,
            # credentials, SQL, provider output, or internal implementation.
            return CopilotResponse(
                answer=self._error_message,
                context=context,
                status="error",
                error_code="COPILOT_EXECUTION_FAILED",
            )

        if (
            not isinstance(raw_result, tuple)
            or len(raw_result) != 2
            or not isinstance(raw_result[0], str)
            or not isinstance(raw_result[1], dict)
        ):
            return CopilotResponse(
                answer=self._error_message,
                context=context,
                status="error",
                error_code="INVALID_COPILOT_RESPONSE",
            )

        answer, updated_context = raw_result
        if not answer.strip():
            return CopilotResponse(
                answer=self._error_message,
                context=context,
                status="error",
                error_code="EMPTY_COPILOT_RESPONSE",
            )

        # Copy the returned context so downstream UI code cannot mutate an
        # object owned by a service/test double after this boundary returns.
        return CopilotResponse(
            answer=answer,
            context=dict(updated_context),
            status="completed",
        )


def orchestrate_copilot_request(
    session: Any,
    question: str,
    context: Mapping[str, Any] | None = None,
    execution_context: Any = None,
    *,
    responder: Responder | None = None,
) -> CopilotResponse:
    # easy entry point to use the orchestration layer (shortcut for callers)
    request = CopilotRequest(
        session=session,
        question=question,
        context=context,
        execution_context=execution_context,
    )
    return CopilotOrchestrator(responder=responder).run(request)
