from assistant.copilot_orchestrator import (
    CopilotOrchestrator,
    CopilotRequest,
    CopilotResponse,
    orchestrate_copilot_request,
)


def test_empty_question_returns_prompt_without_calling_responder():
    called = False

    def responder(**kwargs):
        nonlocal called
        called = True
        return "unexpected", {}

    result = CopilotOrchestrator(responder).run(
        CopilotRequest(session=object(), question="  ", context={"keep": 1})
    )

    assert result.answer == "Please enter a question."
    assert result.context == {"keep": 1}
    assert result.ok is True
    assert called is False


def test_delegates_to_existing_contract_and_preserves_execution_context():
    session = object()
    execution_context = object()
    received = {}

    def responder(**kwargs):
        received.update(kwargs)
        return "Current stock is 12.", {"last_product_sku": "SKU-12"}

    result = orchestrate_copilot_request(
        session=session,
        question="  What is the stock?  ",
        context={"last_intent": "product_info"},
        execution_context=execution_context,
        responder=responder,
    )

    assert result == CopilotResponse(
        answer="Current stock is 12.",
        context={"last_product_sku": "SKU-12"},
    )
    assert received["session"] is session
    assert received["execution_context"] is execution_context
    assert received["prompt"] == "What is the stock?"
    assert received["context"] == {"last_intent": "product_info"}


def test_input_context_is_not_mutated_by_responder():
    original = {"last_product_sku": "SKU-1"}

    def responder(**kwargs):
        kwargs["context"]["temporary"] = True
        return "Answer", kwargs["context"]

    CopilotOrchestrator(responder).run(
        CopilotRequest(session=object(), question="question", context=original)
    )

    assert original == {"last_product_sku": "SKU-1"}


def test_responder_exception_returns_safe_error_and_original_context():
    context = {"last_product_sku": "SKU-2"}

    def responder(**kwargs):
        raise RuntimeError("sensitive internal detail")

    result = CopilotOrchestrator(responder).run(
        CopilotRequest(session=object(), question="question", context=context)
    )

    assert result.status == "error"
    assert result.error_code == "COPILOT_EXECUTION_FAILED"
    assert "sensitive internal detail" not in result.answer
    assert result.context == context


def test_invalid_response_shape_fails_closed():
    result = CopilotOrchestrator(lambda **kwargs: "not-a-tuple").run(
        CopilotRequest(session=object(), question="question")
    )

    assert result.status == "error"
    assert result.error_code == "INVALID_COPILOT_RESPONSE"


def test_empty_answer_fails_closed():
    result = CopilotOrchestrator(lambda **kwargs: ("  ", {})).run(
        CopilotRequest(session=object(), question="question")
    )

    assert result.status == "error"
    assert result.error_code == "EMPTY_COPILOT_RESPONSE"


def test_returned_context_is_defensively_copied():
    updated = {"last_product_sku": "SKU-3"}
    result = CopilotOrchestrator(lambda **kwargs: ("Answer", updated)).run(
        CopilotRequest(session=object(), question="question")
    )

    assert result.context == updated
    assert result.context is not updated


def test_legacy_tuple_adapter_returns_expected_shape():
    result = CopilotOrchestrator(lambda **kwargs: ("Answer", {"x": 1})).run(
        CopilotRequest(session=object(), question="question")
    )

    answer, context = result.as_legacy_tuple()
    assert answer == "Answer"
    assert context == {"x": 1}
    assert context is not result.context
