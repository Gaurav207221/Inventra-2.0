# error + fallback rules for Inventra graph workflows
# fail-closed: if something fails, give safe fallback (don't allow)
# no dependency on LangGraph, database or LLM, and no tool execution
# old graph nodes not changed, use it at orchestration layer when needed
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping


CANONICAL_STATUSES = frozenset(
    {"running", "success", "partial", "blocked", "unsupported", "error"}
)
STATUS_ALIASES = {
    "classification_error": "error",
    "invalid_request": "error",
    "failed": "error",
}

SAFE_MESSAGES = {
    "invalid_request": "Please enter a valid question and try again.",
    "interpretation_failed": "I couldn't understand that request. Please rephrase it.",
    "planning_failed": "I couldn't safely prepare that request. Please try rephrasing it.",
    "execution_failed": "I couldn't complete that operation. Please check the result before trying again.",
    "blocked": "I can't perform that action because it isn't permitted.",
    "timeout": "The request took too long. Please try again.",
    "internal_error": "Something went wrong while processing your request.",
}


@dataclass(frozen=True)
class GraphFailure:
# cleaned failure details (no raw exception text for users)

    status: str
    code: str
    stage: str
    message: str
    retryable: bool
    fallback_allowed: bool


def canonical_status(value: Any) -> str:
# return supported status only, unknown or wrong value is blocked (fail closed)
    if not isinstance(value, str):
        return "error"
    normalized = STATUS_ALIASES.get(value.strip().lower(), value.strip().lower())
    return normalized if normalized in CANONICAL_STATUSES else "error"


def safe_error_message(code: str) -> str:
# return safe message for user (no exception details shown)
    if not isinstance(code, str):
        return SAFE_MESSAGES["internal_error"]
    return SAFE_MESSAGES.get(code.strip().lower(), SAFE_MESSAGES["internal_error"])


def build_graph_failure(
    *,
    status: Any,
    code: str,
    stage: str,
    execution_started: bool = False,
    security_blocked: bool = False,
) -> GraphFailure:
# build consistent failure + safe fallback decision
# fallback only for unsupported request or error before execution
# after execution starts, failure is final (so no duplicate operation)
# security block is always final
    normalized_status = canonical_status(status)
    normalized_stage = stage.strip().lower() if isinstance(stage, str) else "unknown"
    blocked = security_blocked or normalized_status == "blocked" or code == "blocked"
    if blocked:
        return GraphFailure(
            status="blocked", code="blocked", stage=normalized_stage,
            message=safe_error_message("blocked"), retryable=False,
            fallback_allowed=False,
        )

    is_error = normalized_status == "error"
    is_unsupported = normalized_status == "unsupported"
    fallback_allowed = is_unsupported or (is_error and not execution_started)
    retryable = is_error and not execution_started
    message_code = code if code in SAFE_MESSAGES else "internal_error"
    return GraphFailure(
        status=normalized_status,
        code=code if isinstance(code, str) and code else "internal_error",
        stage=normalized_stage,
        message=safe_error_message(message_code),
        retryable=retryable,
        fallback_allowed=fallback_allowed,
    )


def choose_fallback(
    primary: Mapping[str, Any] | None,
    fallback: Mapping[str, Any] | None,
    *,
    execution_started: bool = False,
    security_blocked: bool = False,
) -> dict[str, Any]:
# select primary or fallback result (security outcome is never overridden)
# primary and fallback are copied, so caller's dictionaries are not changed
# fallback accepted only if it has usable answer + success/partial status
# else keep primary result
    primary_copy = dict(primary) if isinstance(primary, Mapping) else {}
    primary_status = canonical_status(primary_copy.get("status"))
    if security_blocked or primary_status == "blocked":
        primary_copy["status"] = "blocked"
        primary_copy.setdefault("error_code", "blocked")
        primary_copy["error_message"] = safe_error_message("blocked")
        return primary_copy

    if primary_status in {"success", "partial"}:
        primary_copy["status"] = primary_status
        return primary_copy

    decision = build_graph_failure(
        status=primary_status,
        code=primary_copy.get("error_code", "internal_error"),
        stage=primary_copy.get("stage", "unknown"),
        execution_started=execution_started,
        security_blocked=security_blocked,
    )
    primary_copy["status"] = decision.status
    primary_copy["error_code"] = decision.code
    primary_copy["error_message"] = decision.message
    primary_copy["fallback_allowed"] = decision.fallback_allowed

    if not decision.fallback_allowed or not isinstance(fallback, Mapping):
        return primary_copy

    fallback_copy = dict(fallback)
    fallback_status = canonical_status(fallback_copy.get("status"))
    answer = fallback_copy.get("answer", fallback_copy.get("final_answer", ""))
    if fallback_status in {"success", "partial"} and isinstance(answer, str) and answer.strip():
        fallback_copy["status"] = fallback_status
        fallback_copy["fallback_used"] = True
        fallback_copy["fallback_reason"] = decision.code
        return fallback_copy
    return primary_copy
