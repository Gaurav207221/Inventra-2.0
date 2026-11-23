from unittest.mock import Mock

from assistant.nlp.schemas import UnderstandingResult
from assistant.copilot_graph import (
    understand_inventory_request,
    route_after_understanding,
    _agent_clarification_response,
    build_inventory_agent_graph,
    run_inventory_agent,
)


def understood_result(*, intents=None, entities=None):
    return UnderstandingResult(
        status="understood",
        intents=list(intents or ["low_stock"]),
        entities=dict(entities or {}),
        requires_clarification=False,
        clarification_question=None,
        confidence=0.91,
    )


def test_empty_question_is_rejected_without_running_engine(monkeypatch):
    engine = Mock()
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    result = understand_inventory_request({"question": "   "})

    engine.understand.assert_not_called()
    assert result["request_valid"] is False
    assert result["status"] == "error"
    assert result["intent"] == "unsupported"


def test_graph_uses_understanding_engine_and_stores_structured_result(monkeypatch):
    understanding = understood_result(
        intents=["low_stock", "inventory_recommendations"],
        entities={"category": "drinks"},
    )
    engine = Mock()
    engine.understand.return_value = understanding
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    context = {"last_product_sku": "SKU-1"}
    result = understand_inventory_request({
        "question": "Show low stock drinks and recommend restocking",
        "context": context,
    })

    engine.understand.assert_called_once_with(
        "Show low stock drinks and recommend restocking",
        context=context,
    )
    assert result["request_valid"] is True
    assert result["status"] == "understood"
    assert result["intent"] == "low_stock"
    assert result["classification"]["intents"] == [
        "low_stock", "inventory_recommendations"
    ]
    assert result["understanding_result"].entities["category"] == "drinks"


def test_precomputed_understanding_result_is_reused_without_second_interpretation(monkeypatch):
    understanding = understood_result(
        intents=["low_stock", "sales_summary"],
    )
    engine = Mock()
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    result = understand_inventory_request({
        "question": "Show low stock and sales summary",
        "context": {"last_intent": "sales_summary"},
        "understanding_result": understanding,
    })

    engine.understand.assert_not_called()
    assert result["understanding_result"].intents == ["low_stock", "sales_summary"]
    assert result["status"] == "understood"


def test_dictionary_understanding_result_is_validated_and_reused(monkeypatch):
    engine = Mock()
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)
    payload = {
        "status": "understood",
        "intents": ["low_stock"],
        "entities": {"product": "Tea"},
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 0.88,
    }

    result = understand_inventory_request({
        "question": "Show low stock Tea",
        "understanding_result": payload,
    })

    engine.understand.assert_not_called()
    assert result["entity"] == "Tea"
    assert result["understanding_result"].confidence == 0.88


def test_needs_clarification_is_preserved(monkeypatch):
    understanding = UnderstandingResult(
        status="needs_clarification",
        intents=[],
        entities={},
        requires_clarification=True,
        clarification_question="Which product do you mean?",
        confidence=0.42,
    )
    engine = Mock()
    engine.understand.return_value = understanding
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    result = understand_inventory_request({"question": "Check its risk"})

    assert result["status"] == "needs_clarification"
    assert route_after_understanding(result) == "clarification_response"


def test_unsupported_result_continues_to_approved_planner(monkeypatch):
    understanding = UnderstandingResult(
        status="unsupported",
        intents=[],
        entities={},
        requires_clarification=False,
        clarification_question=None,
        confidence=0.0,
    )
    engine = Mock()
    engine.understand.return_value = understanding
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    result = understand_inventory_request({"question": "Tell me a joke"})

    assert result["status"] == "unsupported"
    assert route_after_understanding(result) == "tool_planning"


def test_engine_exception_is_handled_without_exposing_details(monkeypatch):
    engine = Mock()
    engine.understand.side_effect = RuntimeError("internal classification failure")
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)

    result = understand_inventory_request({"question": "Show my inventory"})

    assert result["request_valid"] is True
    assert result["status"] == "classification_error"
    assert "internal classification failure" not in result["error_message"]


def test_invalid_request_routes_to_error_node():
    assert route_after_understanding({
        "request_valid": False, "status": "error", "intent": "unsupported"
    }) == "invalid_request"


def test_understood_request_routes_to_planning():
    assert route_after_understanding({
        "request_valid": True, "status": "understood", "intent": "low_stock"
    }) == "tool_planning"


def test_help_request_routes_to_help_response():
    assert route_after_understanding({
        "request_valid": True, "status": "understood", "intent": "help"
    }) == "help_response"


def test_clarification_response_uses_engine_question():
    understanding = UnderstandingResult(
        status="needs_clarification",
        intents=[],
        entities={},
        requires_clarification=True,
        clarification_question="Which product do you mean?",
        confidence=0.4,
    )

    result = _agent_clarification_response({
        "understanding_result": understanding,
    })

    assert result["status"] == "needs_clarification"
    assert result["final_answer"] == "Which product do you mean?"


def test_compiled_graph_clarification_ends_without_planning_or_execution(monkeypatch):
    understanding = UnderstandingResult(
        status="needs_clarification",
        intents=[],
        entities={},
        requires_clarification=True,
        clarification_question="Which product do you mean?",
        confidence=0.4,
    )
    engine = Mock()
    engine.understand.return_value = understanding
    monkeypatch.setattr("assistant.copilot_graph.UnderstandingEngine", lambda: engine)
    planner = Mock(side_effect=AssertionError("planner must not run"))
    executor = Mock(side_effect=AssertionError("executor must not run"))
    monkeypatch.setattr("assistant.copilot_graph.build_tool_plan", planner)
    monkeypatch.setattr(
        "assistant.copilot_graph.execute_validated_tool_plan", executor
    )

    result = build_inventory_agent_graph().invoke({
        "question": "Check its risk",
        "context": {"last_product_sku": "SKU-1"},
    })

    assert result["status"] == "needs_clarification"
    assert result["final_answer"] == "Which product do you mean?"
    planner.assert_not_called()
    executor.assert_not_called()


def test_run_inventory_agent_uses_shared_request_contract(monkeypatch):
    import assistant.copilot_graph as graph_module

    class FakeExecutionContext:
        pass

    captured = {}

    class FakeGraph:
        def invoke(self, state):
            captured.update(state)
            return {"status": "success", "final_answer": "Inventory checked."}

    monkeypatch.setattr(graph_module, "ExecutionContext", FakeExecutionContext)
    monkeypatch.setattr(
        graph_module, "build_inventory_agent_graph", lambda: FakeGraph()
    )
    context = {"last_product_sku": "SKU-1"}
    understanding = understood_result(intents=["low_stock", "sales_summary"])

    result = run_inventory_agent(
        question="Show low stock and sales summary",
        session=object(),
        execution_context=FakeExecutionContext(),
        context=context,
        understanding_result=understanding,
    )

    assert result["status"] == "success"
    assert captured["context"] == context
    assert captured["context"] is not context
    assert captured["understanding_result"] is understanding
    assert captured["use_llm"] is False
