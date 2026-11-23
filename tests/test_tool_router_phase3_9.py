"""Focused Phase 3.9 tests for safe tool error handling."""
from unittest.mock import Mock

import pytest

from assistant import tool_router


@pytest.mark.parametrize("entry_point", ["build_tool_plan", "route_and_execute_tool"])
def test_non_text_question_returns_controlled_error(entry_point):
    function = getattr(tool_router, entry_point)
    result = function(123) if entry_point == "build_tool_plan" else function(object(), 123)

    assert result["status"] == "error"
    assert "text" in result["message"].lower()


def test_planning_failure_returns_safe_error(monkeypatch):
    def fail(_question):
        raise RuntimeError("database credentials must not leak")

    monkeypatch.setattr(tool_router, "_select_tools", fail)
    result = tool_router.build_tool_plan("show inventory summary")

    assert result["status"] == "error"
    assert "could not be routed safely" in result["message"].lower()
    assert "credentials" not in result["message"].lower()


def test_execute_plan_handles_registry_factory_exception(monkeypatch):
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda question, max_tool_calls=7: {
            "status": "success",
            "plan": [{"tool_name": "get_inventory_summary", "arguments": {}}],
            "message": None,
        },
    )

    def fail(_session):
        raise RuntimeError("sensitive database details")

    monkeypatch.setattr(tool_router, "get_inventory_tool_map", fail)
    result = tool_router.execute_tool_plan(object(), "show inventory summary")

    assert result["status"] == "error"
    assert result["results"] == []
    assert "could not be loaded" in result["message"].lower()
    assert "sensitive" not in result["message"].lower()


def test_execute_plan_rejects_malformed_registry(monkeypatch):
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda question, max_tool_calls=7: {
            "status": "success",
            "plan": [{"tool_name": "get_inventory_summary", "arguments": {}}],
            "message": None,
        },
    )
    monkeypatch.setattr(tool_router, "get_inventory_tool_map", lambda _session, execution_context=None: None)

    result = tool_router.execute_tool_plan(object(), "show inventory summary")

    assert result["status"] == "error"
    assert result["results"] == []
    assert "invalid structure" in result["message"].lower()


def test_execute_plan_rejects_malformed_plan(monkeypatch):
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda question, max_tool_calls=7: {
            "status": "success",
            "plan": ["not a plan entry"],
            "message": None,
        },
    )

    result = tool_router.execute_tool_plan(object(), "show inventory summary")

    assert result["status"] == "error"
    assert result["results"] == []
    assert "invalid entries" in result["message"].lower()


def test_tool_exception_is_sanitized_and_later_tool_still_runs(monkeypatch):
    # This test targets orchestration/error sanitization. The database-backed
    # authorization boundary is covered by dedicated security tests.
    monkeypatch.setattr(
        tool_router,
        "invoke_authorized_tool",
        lambda *, session, context, tool_name, tool, arguments: tool.invoke(arguments),
    )
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda question, max_tool_calls=7: {
            "status": "success",
            "plan": [
                {"tool_name": "get_inventory_summary", "arguments": {}},
                {"tool_name": "list_low_stock", "arguments": {}},
            ],
            "message": None,
        },
    )
    broken_tool = Mock()
    broken_tool.invoke.side_effect = RuntimeError("private SQL and credentials")
    working_tool = Mock()
    working_tool.invoke.return_value = [{"name": "Example", "stock": 0}]
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session, execution_context=None: {
            "get_inventory_summary": broken_tool,
            "list_low_stock": working_tool,
        },
    )

    result = tool_router.execute_tool_plan(object(), "summary and low stock")

    assert result["status"] == "partial"
    assert result["summary"] == {
        "total_tools": 2,
        "successful_tools": 1,
        "failed_tools": 1,
    }
    assert result["results"][0]["status"] == "error"
    assert "could not complete" in result["results"][0]["message"].lower()
    assert "credentials" not in result["results"][0]["message"].lower()
    assert result["results"][1]["status"] == "success"
    broken_tool.invoke.assert_called_once_with({})
    working_tool.invoke.assert_called_once_with({})


def test_single_tool_exception_is_sanitized(monkeypatch):
    monkeypatch.setattr(
        tool_router,
        "_select_tool",
        lambda _question: ("get_inventory_summary", {}),
    )
    broken_tool = Mock()
    broken_tool.invoke.side_effect = RuntimeError("sensitive exception")
    monkeypatch.setattr(
        tool_router,
        "get_inventory_tool_map",
        lambda _session: {"get_inventory_summary": broken_tool},
    )

    result = tool_router.route_and_execute_tool(object(), "show inventory summary")

    assert result["status"] == "error"
    assert result["result"] is None
    assert "could not complete" in result["message"].lower()
    assert "sensitive" not in result["message"].lower()


def test_single_tool_router_handles_selector_exception(monkeypatch):
    def fail(_question):
        raise RuntimeError("internal error")

    monkeypatch.setattr(tool_router, "_select_tool", fail)
    result = tool_router.route_and_execute_tool(object(), "show inventory summary")

    assert result["status"] == "error"
    assert "could not be routed safely" in result["message"].lower()

def test_build_tool_plan_recognizes_three_independent_requests():
    question = (
        "Show inventory summary, "
        "list low-stock products, "
        "and give me sales summary."
    )

    result = tool_router.build_tool_plan(question)

    assert result["status"] == "success"

    tool_names = [
        item["tool_name"]
        for item in result["plan"]
    ]

    assert tool_names == [
        "get_inventory_summary",
        "list_low_stock",
        "get_sales_summary",
    ]

def test_build_tool_plan_does_not_silently_ignore_unsupported_request():
    question = (
        "Show inventory summary "
        "and list low-stock products "
        "and tell me a joke."
    )

    result = tool_router.build_tool_plan(question)

    assert result["status"] != "success"

def test_build_tool_plan_blocks_compound_mutation_request():
    question = (
        "Show inventory summary "
        "and update the stock of Coca-Cola 2L to 50."
    )

    result = tool_router.build_tool_plan(question)

    assert result["status"] == "blocked"
    assert result["plan"] == []