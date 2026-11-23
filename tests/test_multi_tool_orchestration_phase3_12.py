"""Phase 3.12 end-to-end multi-tool orchestration tests.

These tests exercise the real planner, executor, aggregator, and Copilot
multi-tool integration while mocking only the approved tool registry.
No live database or external LLM is required.
"""
from unittest.mock import Mock

import pytest

from assistant import copilot_service as copilot
from assistant import tool_router


@pytest.fixture
def allow_authorized_tool_invocation(monkeypatch):
    """Isolate orchestration tests from the separately tested auth boundary."""
    def invoke(*, session, context, tool_name, tool, arguments):
        return tool.invoke(arguments)

    monkeypatch.setattr(tool_router, "invoke_authorized_tool", invoke)


MULTI_TOOL_QUESTION = (
    "Show inventory summary, low-stock products, and sales summary"
)


def _mock_registry():
    inventory_summary = Mock()
    inventory_summary.invoke.return_value = {
        "active_products": 21,
        "total_units": 340,
    }

    low_stock = Mock()
    low_stock.invoke.return_value = [
        {"name": "Pepsi 2L", "stock": 2},
        {"name": "Mineral Water 1L", "stock": 0},
    ]

    sales_summary = Mock()
    sales_summary.invoke.return_value = {
        "completed_sales": 12,
        "revenue": 5400.0,
    }

    return {
        "get_inventory_summary": inventory_summary,
        "list_low_stock": low_stock,
        "get_sales_summary": sales_summary,
    }


def test_planner_builds_three_tool_plan_in_stable_order():
    result = tool_router.build_tool_plan(MULTI_TOOL_QUESTION)

    assert result["status"] == "success"
    assert [item["tool_name"] for item in result["plan"]] == [
        "get_inventory_summary",
        "list_low_stock",
        "get_sales_summary",
    ]
    assert all(item["arguments"] == {} for item in result["plan"])


def test_planner_rejects_plan_that_exceeds_tool_call_limit():
    result = tool_router.build_tool_plan(
        MULTI_TOOL_QUESTION,
        max_tool_calls=2,
    )

    assert result["status"] == "error"
    assert result["plan"] == []
    assert "exceeding the limit of 2" in result["message"].lower()


def test_real_executor_and_aggregator_preserve_all_tool_results(
    monkeypatch, allow_authorized_tool_invocation
):
    registry = _mock_registry()
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: registry,
    )

    execution = tool_router.execute_tool_plan(
        object(),
        MULTI_TOOL_QUESTION,
    )
    aggregated = tool_router.aggregate_tool_results(execution)

    assert execution["status"] == "success"
    assert execution["summary"] == {
        "total_tools": 3,
        "successful_tools": 3,
        "failed_tools": 0,
    }
    assert aggregated["status"] == "success"
    assert [section["tool_name"] for section in aggregated["sections"]] == [
        "get_inventory_summary",
        "list_low_stock",
        "get_sales_summary",
    ]
    assert aggregated["sections"][0]["data"]["total_units"] == 340
    assert aggregated["sections"][1]["data"][0]["name"] == "Pepsi 2L"
    assert aggregated["sections"][2]["data"]["revenue"] == 5400.0

    for tool in registry.values():
        tool.invoke.assert_called_once_with({})


def test_failed_tool_does_not_prevent_later_tools_from_running(
    monkeypatch, allow_authorized_tool_invocation
):
    registry = _mock_registry()
    registry["list_low_stock"].invoke.side_effect = RuntimeError(
        "internal database details must not escape"
    )
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: registry,
    )

    execution = tool_router.execute_tool_plan(
        object(),
        MULTI_TOOL_QUESTION,
    )
    aggregated = tool_router.aggregate_tool_results(execution)

    assert execution["status"] == "partial"
    assert execution["summary"] == {
        "total_tools": 3,
        "successful_tools": 2,
        "failed_tools": 1,
    }
    assert aggregated["status"] == "partial"
    assert [section["status"] for section in aggregated["sections"]] == [
        "success",
        "error",
        "success",
    ]
    assert "internal database details" not in str(execution)
    registry["get_sales_summary"].invoke.assert_called_once_with({})


def test_all_tool_failures_are_reported_as_error_without_leaking_details(
    monkeypatch, allow_authorized_tool_invocation
):
    registry = _mock_registry()
    for tool in registry.values():
        tool.invoke.side_effect = RuntimeError("private SQL credentials")
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: registry,
    )

    execution = tool_router.execute_tool_plan(
        object(),
        MULTI_TOOL_QUESTION,
    )
    aggregated = tool_router.aggregate_tool_results(execution)

    assert execution["status"] == "error"
    assert execution["summary"]["successful_tools"] == 0
    assert execution["summary"]["failed_tools"] == 3
    assert aggregated["status"] == "error"
    assert all(section["status"] == "error" for section in aggregated["sections"])
    assert "private SQL credentials" not in str(execution)


def test_copilot_end_to_end_formats_three_verified_tool_results(
    monkeypatch, allow_authorized_tool_invocation
):
    from datetime import datetime

    registry = _mock_registry()
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: registry,
    )

    fallback = Mock(
        return_value=("Deterministic fallback should not be used.", {})
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fallback,
    )
    monkeypatch.setattr(copilot, "get_llm_provider", lambda: None)

    answer, context = copilot.answer_question(
        object(),
        MULTI_TOOL_QUESTION,
        context={"last_product_sku": "BEV-001"},
    )

    assert "Combined Results" in answer
    assert "Inventory Summary" in answer
    assert "Low-Stock Products" in answer
    assert "Sales Summary" in answer
    assert "Pepsi 2L" in answer
    assert "340" in answer
    assert "5400.0" in answer
    assert "Deterministic fallback should not be used" not in answer
    fallback.assert_not_called()

    # Verify structured conversation memory
    assert context["last_product_sku"] == "BEV-001"
    assert context["memory_version"] == 1
    assert context["last_intent"] == "multi_tool_summary"
    assert {"type": "multi_tool_summary"} in context["previous_results"]
    assert context["last_product"] is None
    assert context["previous_results"] == [
    {"type": "multi_tool_summary"}
    ]

    # Verify activity timestamp
    assert "last_activity_at" in context
    datetime.fromisoformat(context["last_activity_at"])

def test_duplicate_intents_are_not_executed_twice():
    result = tool_router.build_tool_plan(
        "Show inventory summary and inventory summary and sales summary"
    )

    assert result["status"] == "success"
    names = [item["tool_name"] for item in result["plan"]]
    assert names == ["get_inventory_summary", "get_sales_summary"]

def test_product_name_containing_and_is_preserved():
    result = tool_router.build_tool_plan(
        "Show me Bread and Butter"
    )

    assert result["status"] == "success"
    assert result["plan"] == [
        {
            "tool_name": "find_product",
            "arguments": {"query": "Bread and Butter"},
        }
    ]


def test_product_name_and_another_intent_are_separated():
    result = tool_router.build_tool_plan(
        "Tell me about Bread and Butter and show low-stock products"
    )

    assert result["status"] == "success"

    assert result["plan"] == [
        {
            "tool_name": "find_product",
            "arguments": {"query": "Bread and Butter"},
        },
        {
            "tool_name": "list_low_stock",
            "arguments": {},
        },
    ]


def test_question_marks_separate_multiple_requests():
    result = tool_router.build_tool_plan(
        "Show inventory summary? Show low stock products?"
    )

    assert result["status"] == "success"

    assert [
        item["tool_name"] for item in result["plan"]
    ] == [
        "get_inventory_summary",
        "list_low_stock",
    ]


def test_product_risk_and_inventory_summary_are_both_recognized():
    result = tool_router.build_tool_plan(
        "Show stock risk for Cola 2L and show inventory summary"
    )

    assert result["status"] == "success"

    assert [
        item["tool_name"] for item in result["plan"]
    ] == [
        "get_product_stock_risk",
        "get_inventory_summary",
    ]

def test_copilot_understands_three_intents_before_multi_tool_execution(
    monkeypatch,
    allow_authorized_tool_invocation,
):
    from assistant.nlp.understanding_engine import UnderstandingEngine

    question = MULTI_TOOL_QUESTION

    result = UnderstandingEngine().understand(question)

    assert result.status == "understood"
    assert result.intents == [
        "inventory_summary",
        "low_stock",
        "sales_summary",
    ]
    assert result.requires_clarification is False

def test_copilot_rejects_compound_request_with_unsupported_fragment():
    from assistant.nlp.understanding_engine import UnderstandingEngine

    question = (
        "Show inventory summary, "
        "list low-stock products, "
        "and tell me a joke."
    )

    result = UnderstandingEngine().understand(question)

    assert result.status == "unsupported"

def test_copilot_rejects_unsupported_compound_request_before_tool_planning(
    monkeypatch,
):
    question = (
        "Show inventory summary, "
        "list low-stock products, "
        "and tell me a joke."
    )

    planner = Mock(
        return_value={
            "status": "success",
            "plan": [
                {"tool_name": "get_inventory_summary", "arguments": {}},
                {"tool_name": "list_low_stock", "arguments": {}},
            ],
        }
    )
    executor = Mock()

    monkeypatch.setattr(
        tool_router, "build_tool_plan", planner
    )
    monkeypatch.setattr(
        tool_router, "execute_tool_plan", executor
    )
    monkeypatch.setattr(
        copilot, "get_llm_provider", lambda: None
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        Mock(return_value=("DETERMINISTIC_FALLBACK_REACHED", {})),
    )

    answer, _ = copilot.answer_question(
        object(),
        question,
    )

    planner.assert_not_called()
    executor.assert_not_called()
    assert "couldn't confidently map" in answer.lower()

def test_copilot_executes_two_supported_intents(
    monkeypatch, allow_authorized_tool_invocation
):
    registry = _mock_registry()

    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: registry,
    )
    monkeypatch.setattr(copilot, "get_llm_provider", lambda: None)

    fallback = Mock(return_value=("Fallback used.", {}))
    monkeypatch.setattr(
        copilot, "_answer_question_deterministic", fallback
    )

    answer, _ = copilot.answer_question(
        object(),
        "Show inventory summary and sales summary",
    )

    assert "Inventory Summary" in answer
    assert "Sales Summary" in answer
    assert "Low-Stock Products" not in answer

    registry["get_inventory_summary"].invoke.assert_called_once()
    registry["get_sales_summary"].invoke.assert_called_once()
    registry["list_low_stock"].invoke.assert_not_called()
    fallback.assert_not_called()