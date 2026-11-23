from assistant.graph_error_policy import (
    build_graph_failure,
    canonical_status,
    choose_fallback,
    safe_error_message,
)


def test_status_aliases_are_normalized():
    assert canonical_status("classification_error") == "error"
    assert canonical_status(" SUCCESS ") == "success"


def test_unknown_or_invalid_status_fails_closed():
    assert canonical_status("unexpected") == "error"
    assert canonical_status(None) == "error"


def test_safe_message_does_not_expose_unknown_exception_text():
    assert safe_error_message("secret traceback text") == (
        "Something went wrong while processing your request."
    )


def test_blocked_is_never_retryable_or_fallback_eligible():
    result = build_graph_failure(
        status="blocked", code="blocked", stage="planning", execution_started=False
    )
    assert result.status == "blocked"
    assert result.retryable is False
    assert result.fallback_allowed is False


def test_security_block_overrides_other_status():
    result = build_graph_failure(
        status="error", code="internal_error", stage="planning",
        security_blocked=True,
    )
    assert result.status == "blocked"
    assert result.fallback_allowed is False


def test_unsupported_request_can_use_fallback():
    result = build_graph_failure(
        status="unsupported", code="interpretation_failed", stage="interpretation"
    )
    assert result.fallback_allowed is True
    assert result.retryable is False


def test_pre_execution_error_can_use_fallback():
    result = build_graph_failure(
        status="error", code="planning_failed", stage="planning",
        execution_started=False,
    )
    assert result.fallback_allowed is True
    assert result.retryable is True


def test_execution_error_is_terminal_to_prevent_duplicate_execution():
    result = build_graph_failure(
        status="error", code="execution_failed", stage="execution",
        execution_started=True,
    )
    assert result.fallback_allowed is False
    assert result.retryable is False


def test_successful_primary_is_preserved_without_fallback():
    primary = {"status": "success", "answer": "verified"}
    result = choose_fallback(primary, {"status": "success", "answer": "other"})
    assert result["answer"] == "verified"
    assert "fallback_used" not in result


def test_blocked_primary_cannot_be_overridden_by_successful_fallback():
    result = choose_fallback(
        {"status": "blocked", "error_code": "blocked"},
        {"status": "success", "answer": "should not run"},
    )
    assert result["status"] == "blocked"
    assert "fallback_used" not in result


def test_pre_execution_error_accepts_valid_fallback():
    result = choose_fallback(
        {"status": "error", "error_code": "planning_failed", "stage": "planning"},
        {"status": "success", "answer": "deterministic answer"},
    )
    assert result["answer"] == "deterministic answer"
    assert result["fallback_used"] is True


def test_execution_error_does_not_accept_fallback():
    result = choose_fallback(
        {"status": "error", "error_code": "execution_failed", "stage": "execution"},
        {"status": "success", "answer": "must not retry"},
        execution_started=True,
    )
    assert result["status"] == "error"
    assert "fallback_used" not in result


def test_invalid_fallback_is_ignored():
    result = choose_fallback(
        {"status": "unsupported", "error_code": "interpretation_failed"},
        {"status": "success", "answer": "   "},
    )
    assert result["status"] == "unsupported"


def test_inputs_are_not_mutated():
    primary = {"status": "unsupported", "error_code": "interpretation_failed"}
    fallback = {"status": "success", "answer": "ok"}
    choose_fallback(primary, fallback)
    assert "fallback_allowed" not in primary
    assert "fallback_used" not in fallback
