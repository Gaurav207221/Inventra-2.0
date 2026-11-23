from assistant.graph_state_contracts import (
    GraphOutcome,
    GraphRequest,
    build_inventory_agent_state,
    build_ollama_agent_state,
    build_refinement_state,
    normalize_graph_outcome,
    normalize_refinement_outcome,
)


class Sentinel:
    pass


def test_request_normalizes_question_and_copies_context():
    source = {"last_product_sku": "SKU-1"}
    request = GraphRequest("  show stock  ", context=source)
    copied = request.copied_context()
    copied["new"] = True
    assert request.normalized_question == "show stock"
    assert "new" not in source


def test_request_rejects_empty_question():
    try:
        GraphRequest("  ")
    except ValueError as exc:
        assert "question" in str(exc)
    else:
        raise AssertionError("empty question should be rejected")


def test_request_rejects_non_mapping_context():
    try:
        GraphRequest("show stock", context=[])  # type: ignore[arg-type]
    except TypeError as exc:
        assert "context" in str(exc)
    else:
        raise AssertionError("invalid context should be rejected")


def test_inventory_adapter_preserves_context_understanding_and_trusted_objects():
    session, execution = Sentinel(), Sentinel()
    source_context = {"last_product_sku": "SKU-1"}
    understanding = {"status": "understood", "intents": ["low_stock"]}
    state = build_inventory_agent_state(
        GraphRequest(
            " show stock ",
            session,
            source_context,
            execution,
            understanding,
        )
    )
    assert state["question"] == "show stock"
    assert state["context"] == source_context
    assert state["context"] is not source_context
    assert state["understanding_result"] is understanding
    assert state["session"] is session
    assert state["execution_context"] is execution
    assert state["use_llm"] is False
    assert state["attempt_count"] == 0


def test_inventory_adapter_requires_session_and_execution_context():
    for request in (GraphRequest("q"), GraphRequest("q", session=Sentinel())):
        try:
            build_inventory_agent_state(request)
        except ValueError:
            pass
        else:
            raise AssertionError("missing trusted dependency should be rejected")


def test_ollama_adapter_builds_existing_state_shape_without_mutating_context():
    session, execution, model = Sentinel(), Sentinel(), Sentinel()
    context = {"last_product_sku": "SKU-2"}
    messages = ["hello"]
    state = build_ollama_agent_state(
        GraphRequest(" risk? ", session, context, execution),
        messages=messages,
        bound_model=model,
        tool_map={"lookup": Sentinel()},
        max_iterations=3,
    )
    assert state["question"] == "risk?"
    assert state["context"] == context and state["context"] is not context
    assert state["messages"] == messages and state["messages"] is not messages
    assert state["bound_model"] is model
    assert state["max_iterations"] == 3
    assert state["iteration_count"] == 0
    assert state["status"] == "running"


def test_ollama_adapter_rejects_invalid_iteration_limit():
    try:
        build_ollama_agent_state(
            GraphRequest("q", Sentinel(), {}, Sentinel()),
            messages=[], bound_model=Sentinel(), tool_map={}, max_iterations=9,
        )
    except ValueError as exc:
        assert "max_iterations" in str(exc)
    else:
        raise AssertionError("invalid iteration limit should be rejected")


def test_refinement_adapter_matches_existing_graph_contract():
    assert build_refinement_state(" q ", " verified ") == {
        "question": "q", "verified_answer": "verified"
    }


def test_normalize_deterministic_success_and_context():
    outcome = normalize_graph_outcome({
        "status": "success", "final_answer": "Stock is 5.",
        "context": {"last_product_sku": "SKU-3"},
    })
    assert isinstance(outcome, GraphOutcome)
    assert outcome.ok is True
    assert outcome.answer == "Stock is 5."
    assert outcome.context["last_product_sku"] == "SKU-3"


def test_normalize_ollama_prefers_updated_context():
    outcome = normalize_graph_outcome({
        "status": "success", "final_answer": "Done.",
        "context": {"old": 1}, "updated_context": {"new": 2},
    })
    assert outcome.context == {"new": 2}


def test_normalize_partial_and_blocked_statuses():
    assert normalize_graph_outcome({"status": "partial", "final_answer": "Partial"}).ok
    blocked = normalize_graph_outcome({"status": "blocked", "error_message": "No."})
    assert blocked.status == "blocked"
    assert blocked.ok is False


def test_normalize_unknown_or_malformed_state_fails_closed():
    assert normalize_graph_outcome({"status": "unexpected"}).status == "error"
    assert normalize_graph_outcome(None).status == "error"


def test_refinement_normalizer_uses_validated_answer_fields():
    outcome = normalize_refinement_outcome({
        "verified_answer": "Verified", "generated_answer": "", "final_answer": "Final"
    })
    assert outcome.status == "success"
    assert outcome.answer == "Final"


def test_refinement_normalizer_falls_back_to_verified_answer():
    outcome = normalize_refinement_outcome({"verified_answer": "Original"})
    assert outcome.status == "success"
    assert outcome.answer == "Original"


def test_refinement_normalizer_handles_missing_answer():
    outcome = normalize_refinement_outcome({"question": "q"})
    assert outcome.status == "error"
    assert not outcome.ok

def test_normalize_preserves_needs_clarification_status_and_context():
    outcome = normalize_graph_outcome({
        "status": "needs_clarification",
        "final_answer": "Which product do you mean?",
        "context": {"last_product_sku": "SKU-1"},
    })

    assert outcome.status == "needs_clarification"
    assert outcome.answer == "Which product do you mean?"
    assert outcome.context["last_product_sku"] == "SKU-1"
    assert outcome.ok is False