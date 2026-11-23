from unittest.mock import Mock

from assistant import copilot_service, tool_router
from assistant.nlp.schemas import UnderstandingResult


def test_compound_request_returns_specific_clarification_without_tool_execution(monkeypatch):
    clarification = UnderstandingResult(
        status="needs_clarification",
        intents=[],
        entities={},
        requires_clarification=True,
        clarification_question="Which product should I use for this comparison?",
        confidence=0.35,
    )
    engine = Mock()
    engine.understand.return_value = clarification
    monkeypatch.setattr(copilot_service, "_should_use_multi_tool_path", lambda _q: True)
    monkeypatch.setattr(copilot_service, "UnderstandingEngine", lambda: engine)
    monkeypatch.setenv("INVENTRA_USE_OLLAMA_TOOL_AGENT", "0")
    monkeypatch.setenv("INVENTRA_USE_INVENTORY_AGENT_GRAPH", "1")
    planner = Mock(side_effect=AssertionError("tools must not be planned"))
    monkeypatch.setattr(tool_router, "build_tool_plan", planner)

    answer, updated_context = copilot_service.answer_question(
        session=object(),
        prompt="Compare low stock and sales for that product",
        context={"last_product_sku": "SKU-1"},
    )

    assert answer == clarification.clarification_question
    assert updated_context["last_product_sku"] == "SKU-1"
    engine.understand.assert_called_once()
    planner.assert_not_called()


def test_service_reuses_same_understanding_result_in_optional_graph(monkeypatch):
    understanding = UnderstandingResult(
        status="understood",
        intents=["low_stock", "sales_summary"],
        entities={"category": "drinks"},
        requires_clarification=False,
        clarification_question=None,
        confidence=0.9,
    )
    engine = Mock()
    engine.understand.return_value = understanding
    graph_runner = Mock(return_value={
        "status": "success",
        "final_answer": "Verified combined inventory answer.",
    })
    monkeypatch.setattr(copilot_service, "_should_use_multi_tool_path", lambda _q: True)
    monkeypatch.setattr(copilot_service, "UnderstandingEngine", lambda: engine)
    monkeypatch.setattr("assistant.copilot_graph.run_inventory_agent", graph_runner)
    monkeypatch.setenv("INVENTRA_USE_OLLAMA_TOOL_AGENT", "0")
    monkeypatch.setenv("INVENTRA_USE_INVENTORY_AGENT_GRAPH", "1")
    context = {"last_product_sku": "SKU-2"}

    answer, updated_context = copilot_service.answer_question(
        session=object(),
        prompt="Show low stock and sales summary",
        context=context,
    )

    assert answer == "Verified combined inventory answer."
    assert updated_context["last_product_sku"] == "SKU-2"
    engine.understand.assert_called_once()
    graph_runner.assert_called_once()
    assert graph_runner.call_args.kwargs["understanding_result"] is understanding
    assert graph_runner.call_args.kwargs["context"]["last_product_sku"] == "SKU-2"


def test_optional_graph_error_falls_back_to_controlled_tool_path(monkeypatch):
    understanding = UnderstandingResult(
        status="understood",
        intents=["low_stock", "sales_summary"],
        entities={},
        requires_clarification=False,
        clarification_question=None,
        confidence=0.9,
    )
    engine = Mock()
    engine.understand.return_value = understanding
    graph_runner = Mock(return_value={
        "status": "error",
        "final_answer": "The graph failed safely.",
    })
    plan = [
        {"tool_name": "list_low_stock", "arguments": {}},
        {"tool_name": "get_sales_summary", "arguments": {}},
    ]
    plan_builder = Mock(return_value={"status": "success", "plan": plan})
    executor = Mock(return_value={
        "status": "success",
        "results": [
            {"tool_name": step["tool_name"], "status": "success", "result": {}}
            for step in plan
        ],
    })
    aggregator = Mock(return_value={
        "sections": [{"tool_name": step["tool_name"]} for step in plan]
    })
    monkeypatch.setattr(copilot_service, "_should_use_multi_tool_path", lambda _q: True)
    monkeypatch.setattr(copilot_service, "UnderstandingEngine", lambda: engine)
    monkeypatch.setattr("assistant.copilot_graph.run_inventory_agent", graph_runner)
    monkeypatch.setattr(tool_router, "build_tool_plan", plan_builder)
    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", executor)
    monkeypatch.setattr(tool_router, "aggregate_tool_results", aggregator)
    monkeypatch.setattr(
        copilot_service, "_format_multi_tool_answer",
        lambda _data: "Controlled multi-tool fallback answer.",
    )
    monkeypatch.setenv("INVENTRA_USE_OLLAMA_TOOL_AGENT", "0")
    monkeypatch.setenv("INVENTRA_USE_INVENTORY_AGENT_GRAPH", "1")

    answer, _context = copilot_service.answer_question(
        session=object(),
        prompt="Show low stock and sales summary",
        context={},
    )

    assert answer == "Controlled multi-tool fallback answer."
    graph_runner.assert_called_once()
    plan_builder.assert_called_once()
    executor.assert_called_once()
    aggregator.assert_called_once()
