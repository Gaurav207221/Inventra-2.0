from unittest.mock import patch

from assistant.copilot_graph import plan_inventory_tools


def test_planning_rejects_empty_question():
    state = {"question": "   "}

    with patch(
        "assistant.copilot_graph.build_tool_plan"
    ) as planner:
        result = plan_inventory_tools(state)

    planner.assert_not_called()

    assert result["status"] == "error"
    assert result["tool_plan"] == []
    assert result["plan_result"]["status"] == "error"


def test_planning_stores_successful_plan():
    plan = [
        {
            "tool_name": "get_inventory_summary",
            "arguments": {},
        }
    ]

    planner_result = {
        "status": "success",
        "plan": plan,
        "message": "Plan created.",
    }

    with patch(
        "assistant.copilot_graph.build_tool_plan",
        return_value=planner_result,
    ):
        result = plan_inventory_tools(
            {"question": "Summarize my inventory"}
        )

    assert result["status"] == "planned"
    assert result["tool_plan"] == plan
    assert result["plan_result"] == planner_result


def test_planning_preserves_blocked_status():
    planner_result = {
        "status": "blocked",
        "plan": [],
        "message": "Mutation requests are not allowed.",
    }

    with patch(
        "assistant.copilot_graph.build_tool_plan",
        return_value=planner_result,
    ):
        result = plan_inventory_tools(
            {"question": "Delete all inventory records"}
        )

    assert result["status"] == "blocked"
    assert result["tool_plan"] == []
    assert "not allowed" in result["error_message"]


def test_planning_preserves_unsupported_status():
    planner_result = {
        "status": "unsupported",
        "plan": [],
        "message": "This request is not supported.",
    }

    with patch(
        "assistant.copilot_graph.build_tool_plan",
        return_value=planner_result,
    ):
        result = plan_inventory_tools(
            {"question": "Tell me a joke"}
        )

    assert result["status"] == "unsupported"
    assert result["tool_plan"] == []


def test_planning_rejects_malformed_successful_plan():
    planner_result = {
        "status": "success",
        "plan": [{"unexpected_field": "invalid"}],
        "message": "Plan created.",
    }

    with patch(
        "assistant.copilot_graph.build_tool_plan",
        return_value=planner_result,
    ):
        result = plan_inventory_tools(
            {"question": "Summarize my inventory"}
        )

    assert result["status"] == "error"
    assert result["tool_plan"] == []


def test_planning_handles_planner_exception():
    with patch(
        "assistant.copilot_graph.build_tool_plan",
        side_effect=RuntimeError("internal test error"),
    ):
        result = plan_inventory_tools(
            {"question": "Summarize my inventory"}
        )

    assert result["status"] == "error"
    assert result["tool_plan"] == []
    assert "Unable to create a tool plan" in result["error_message"]


def test_planning_rejects_unknown_planner_status():
    planner_result = {
        "status": "unexpected",
        "plan": [],
        "message": "Unknown status.",
    }

    with patch(
        "assistant.copilot_graph.build_tool_plan",
        return_value=planner_result,
    ):
        result = plan_inventory_tools(
            {"question": "Summarize my inventory"}
        )

    assert result["status"] == "error"
    assert result["tool_plan"] == []