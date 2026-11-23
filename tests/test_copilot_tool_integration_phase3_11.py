"""Phase 3.11 integration tests for Copilot-to-tool routing."""
from unittest.mock import Mock

import pytest

from assistant import copilot_service as copilot
from assistant import tool_router


@pytest.fixture
def deterministic_fallback(monkeypatch):
    calls = []

    def fallback(session, prompt, context=None):
        calls.append((session, prompt, dict(context or {})))
        return "Verified deterministic fallback.", dict(context or {})

    monkeypatch.setattr(copilot, "_answer_question_deterministic", fallback)
    monkeypatch.setattr(copilot, "get_llm_provider", lambda: None)
    return calls


def _multi_plan():
    return {
        "status": "success",
        "plan": [
            {"tool_name": "get_inventory_summary", "arguments": {}},
            {"tool_name": "list_low_stock", "arguments": {}},
        ],
        "message": None,
    }


def _execution_result():
    return {
        "status": "success",
        "question": "Show inventory summary and low-stock products",
        "results": [
            {
                "tool_name": "get_inventory_summary",
                "arguments": {},
                "status": "success",
                "result": {"active_products": 21, "total_units": 340},
                "message": None,
            },
            {
                "tool_name": "list_low_stock",
                "arguments": {},
                "status": "success",
                "result": [{"name": "Pepsi 2L", "stock": 2}],
                "message": None,
            },
        ],
        "summary": {"total_tools": 2, "successful_tools": 2, "failed_tools": 0},
        "message": None,
    }

def test_multi_tool_request_uses_verified_tool_results_once(monkeypatch, deterministic_fallback):
    from datetime import datetime

    session = object()
    context = {"last_product_sku": "BEV-001"}
    plan_builder = Mock(return_value=_multi_plan())
    executor = Mock(return_value=_execution_result())
    monkeypatch.setattr(tool_router, "build_tool_plan", plan_builder)
    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", executor)

    answer, returned_context = copilot.answer_question(
        session, "Show inventory summary and low-stock products", context=context
    )

    assert "Combined Results" in answer
    assert "Inventory Summary" in answer
    assert "Low-Stock Products" in answer
    assert "Pepsi 2L" in answer
    assert "340" in answer

    plan_builder.assert_called_once_with(
        "Show inventory summary and low-stock products"
    )
    executor.assert_called_once_with(
        session=session,
        question="Show inventory summary and low-stock products",
        plan=_multi_plan()["plan"],
        execution_context=None,
    )

    assert deterministic_fallback == []

    assert returned_context["last_product_sku"] == "BEV-001"
    assert returned_context["memory_version"] == 1
    assert returned_context["last_intent"] == "multi_tool_summary"
    assert {"type": "multi_tool_summary"} in returned_context["previous_results"]
    assert returned_context["last_product"] is None
    assert returned_context["previous_results"] == [
    {"type": "multi_tool_summary"}
    ]

    assert "last_activity_at" in returned_context
    datetime.fromisoformat(returned_context["last_activity_at"])

def test_partial_multi_tool_failure_is_presented_without_discarding_success(
    monkeypatch, deterministic_fallback
):
    execution = _execution_result()
    execution["status"] = "partial"
    execution["results"][1].update(
        status="error", result=None, message="This tool could not complete its request."
    )
    monkeypatch.setattr(tool_router, "build_tool_plan", lambda _question: _multi_plan())
    executor = Mock(return_value=execution)
    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", executor)

    answer, _ = copilot.answer_question(
        object(), "Show inventory summary and low-stock products"
    )

    assert "Inventory Summary" in answer
    assert "340" in answer
    assert "could not complete its request" in answer
    assert "Successful: 1" in answer
    assert deterministic_fallback == []
    executor.assert_called_once()


def test_single_tool_plan_keeps_existing_deterministic_path(
    monkeypatch, deterministic_fallback
):
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda _question: {
            "status": "success",
            "plan": [{"tool_name": "get_inventory_summary", "arguments": {}}],
            "message": None,
        },
    )
    executor = Mock()
    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", executor)

    answer, _ = copilot.answer_question(object(), "Show inventory summary")

    assert answer == "Verified deterministic fallback."
    executor.assert_not_called()
    assert len(deterministic_fallback) == 1


def test_unsupported_plan_keeps_existing_deterministic_path(
    monkeypatch, deterministic_fallback
):
    monkeypatch.setattr(
        tool_router,
        "build_tool_plan",
        lambda _question: {"status": "unsupported", "plan": [], "message": "unsupported"},
    )
    executor = Mock()
    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", executor)

    answer, _ = copilot.answer_question(object(), "Explain the weather on Mars")

    assert answer == "Verified deterministic fallback."
    executor.assert_not_called()
    assert len(deterministic_fallback) == 1


@pytest.mark.parametrize(
    "bad_execution",
    [
        None,
        {"results": "not-a-list"},
        {"results": [{"tool_name": "get_inventory_summary", "status": "success"}]},
        {"results": ["malformed result"]},
        {"results": []},
    ],
)
def test_malformed_or_empty_execution_result_falls_back_safely(
    monkeypatch, deterministic_fallback, bad_execution
):
    monkeypatch.setattr(tool_router, "build_tool_plan", lambda _question: _multi_plan())
    monkeypatch.setattr(
        tool_router,
        "execute_validated_tool_plan",
        lambda **_kwargs: bad_execution,
    )

    answer, _ = copilot.answer_question(
        object(), "Show inventory summary and low-stock products"
    )

    assert answer == "Verified deterministic fallback."
    assert len(deterministic_fallback) == 1


def test_planning_exception_falls_back_to_existing_copilot(
    monkeypatch, deterministic_fallback
):
    def fail(_question):
        raise RuntimeError("internal details must not escape")

    monkeypatch.setattr(tool_router, "build_tool_plan", fail)

    answer, _ = copilot.answer_question(object(), "Show inventory summary")

    assert answer == "Verified deterministic fallback."
    assert len(deterministic_fallback) == 1


def test_execution_exception_falls_back_to_existing_copilot(
    monkeypatch, deterministic_fallback
):
    monkeypatch.setattr(tool_router, "build_tool_plan", lambda _question: _multi_plan())

    def fail(**_kwargs):
        raise RuntimeError("database credentials must not escape")

    monkeypatch.setattr(tool_router, "execute_validated_tool_plan", fail)

    answer, _ = copilot.answer_question(
        object(), "Show inventory summary and low-stock products"
    )

    assert answer == "Verified deterministic fallback."
    assert "credentials" not in answer.lower()
    assert len(deterministic_fallback) == 1


def test_mutation_request_is_blocked_before_tool_planning(monkeypatch):
    planner = Mock(side_effect=AssertionError("planner must not run"))
    monkeypatch.setattr(tool_router, "build_tool_plan", planner)

    answer, _ = copilot.answer_question(object(), "Update inventory quantity to 50")

    assert "can't change inventory" in answer.lower()
    planner.assert_not_called()
