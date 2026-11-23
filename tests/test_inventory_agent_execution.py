from unittest.mock import Mock, patch

from assistant.copilot_graph import execute_inventory_tools
from assistant.Security.execution_context import ExecutionContext


def valid_state():
    execution_context = ExecutionContext.create(
        user_id=1,
        organization_id=1,
        username="test-user",
        role="Staff",
        conversation_id="inventory-graph-execution-test",
    )
    return {
        "question": "Summarize my inventory",
        "status": "planned",
        "plan_result": {
            "status": "success",
            "plan": [
                {
                    "tool_name": "get_inventory_summary",
                    "arguments": {},
                }
            ],
        },
        "tool_plan": [
            {
                "tool_name": "get_inventory_summary",
                "arguments": {},
            }
        ],
        "session": Mock(),
        "execution_context": execution_context,
    }


def test_execution_rejects_missing_execution_context():
    state = valid_state()
    state.pop("execution_context")

    with patch(
        "assistant.copilot_graph.execute_validated_tool_plan"
    ) as executor:
        result = execute_inventory_tools(state)

    executor.assert_not_called()
    assert result["status"] == "error"
    assert "trusted execution context" in result["error_message"].lower()


def test_execution_rejects_missing_session():
    state = valid_state()
    state["session"] = None

    with patch(
        "assistant.copilot_graph.execute_validated_tool_plan"
    ) as executor:
        result = execute_inventory_tools(state)

    executor.assert_not_called()
    assert result["status"] == "error"
    assert result["aggregated_result"] == {}


def test_execution_rejects_unapproved_plan_state():
    state = valid_state()
    state["status"] = "blocked"

    with patch(
        "assistant.copilot_graph.execute_validated_tool_plan"
    ) as executor:
        result = execute_inventory_tools(state)

    executor.assert_not_called()
    assert result["status"] == "error"


def test_execution_rejects_malformed_plan():
    state = valid_state()
    state["tool_plan"] = [{"unexpected": "value"}]

    with patch(
        "assistant.copilot_graph.execute_validated_tool_plan"
    ) as executor:
        result = execute_inventory_tools(state)

    executor.assert_not_called()
    assert result["status"] == "error"


def test_execution_stores_successful_results():
    state = valid_state()

    execution = {
        "status": "success",
        "question": state["question"],
        "results": [
            {
                "tool_name": "get_inventory_summary",
                "status": "success",
                "result": {"total_products": 10},
                "message": None,
            }
        ],
        "message": None,
    }

    aggregated = {
        "status": "success",
        "sections": [
            {
                "tool_name": "get_inventory_summary",
                "status": "success",
                "data": {"total_products": 10},
                "message": None,
            }
        ],
    }

    with (
        patch(
            "assistant.copilot_graph.execute_validated_tool_plan",
            return_value=execution,
        ) as executor,
        patch(
            "assistant.copilot_graph.aggregate_tool_results",
            return_value=aggregated,
        ),
    ):
        result = execute_inventory_tools(state)

    executor.assert_called_once_with(
        session=state["session"],
        question=state["question"],
        plan=state["tool_plan"],
        execution_context=state["execution_context"],
    )
    assert result["status"] == "success"
    assert result["execution_result"] == execution
    assert result["aggregated_result"] == aggregated


def test_execution_handles_executor_exception():
    state = valid_state()

    with patch(
        "assistant.copilot_graph.execute_validated_tool_plan",
        side_effect=RuntimeError("internal error"),
    ):
        result = execute_inventory_tools(state)

    assert result["status"] == "error"
    assert result["execution_result"]["results"] == []


def test_execution_handles_partial_results():
    state = valid_state()

    execution = {
        "status": "partial",
        "question": state["question"],
        "results": [
            {
                "tool_name": "get_inventory_summary",
                "status": "success",
                "result": {"total_products": 10},
                "message": None,
            },
            {
                "tool_name": "get_sales_summary",
                "status": "error",
                "result": None,
                "message": "Tool failed.",
            },
        ],
        "message": None,
    }

    with (
        patch(
            "assistant.copilot_graph.execute_validated_tool_plan",
            return_value=execution,
        ),
        patch(
            "assistant.copilot_graph.aggregate_tool_results",
            return_value={"status": "partial", "sections": []},
        ),
    ):
        result = execute_inventory_tools(state)

    assert result["status"] == "partial"
    assert result["execution_result"] == execution
