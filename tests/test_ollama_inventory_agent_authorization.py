from unittest.mock import Mock, patch

from assistant.ollama_inventory_agent import _execute_tools
from assistant.Security.execution_context import ExecutionContext


def _state(execution_context=None):
    tool = Mock()
    tool.name = "get_inventory_summary"
    message = Mock()
    message.tool_calls = [
        {"id": "call-1", "name": "get_inventory_summary", "args": {}}
    ]
    return {
        "messages": [message],
        "tool_map": {"get_inventory_summary": tool},
        "session": Mock(),
        "execution_context": execution_context,
        "tool_results": [],
        "iteration_count": 0,
        "tool_call_count": 0,
    }, tool


def test_ollama_tool_execution_fails_closed_without_execution_context():
    state, tool = _state()

    with patch("assistant.ollama_inventory_agent.invoke_authorized_tool") as authorized:
        result = _execute_tools(state)

    authorized.assert_not_called()
    tool.invoke.assert_not_called()
    assert result["status"] == "error"
    assert "trusted execution context" in result["error_message"]


def test_ollama_tool_execution_uses_authorized_wrapper():
    context = ExecutionContext.create(
        user_id=1,
        organization_id=1,
        username="test-user",
        role="Staff",
        conversation_id="test-conversation",
    )
    state, tool = _state(context)

    with patch(
        "assistant.ollama_inventory_agent.invoke_authorized_tool",
        return_value={"total_products": 12},
    ) as authorized:
        result = _execute_tools(state)

    authorized.assert_called_once_with(
        session=state["session"],
        context=context,
        tool_name="get_inventory_summary",
        tool=tool,
        arguments={},
    )
    tool.invoke.assert_not_called()
    assert result["tool_results"] == [
        {"tool_name": "get_inventory_summary", "result": {"total_products": 12}}
    ]
    assert result["status"] == "running"


def test_ollama_authorization_denial_is_a_terminal_security_block():
    context = ExecutionContext.create(
        user_id=1,
        organization_id=1,
        username="test-user",
        role="Staff",
        conversation_id="test-conversation",
    )
    state, tool = _state(context)

    with patch(
        "assistant.ollama_inventory_agent.invoke_authorized_tool",
        side_effect=PermissionError("private authorization detail"),
    ) as authorized:
        result = _execute_tools(state)

    authorized.assert_called_once()
    tool.invoke.assert_not_called()
    assert result["status"] == "blocked"
    assert result["error_code"] == "authorization_denied"
    assert result["error_message"] == "Inventory tool authorization failed."
    assert "private authorization detail" not in str(result)
