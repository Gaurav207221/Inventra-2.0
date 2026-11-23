from unittest.mock import Mock, patch

from assistant.tool_router import execute_validated_tool_plan


def make_plan():
    return [{"tool_name": "get_inventory_summary", "arguments": {}}]


def test_executes_the_supplied_plan(monkeypatch):
    # Isolate plan validation/execution; authorization is tested separately.
    from assistant import tool_router

    monkeypatch.setattr(
        tool_router,
        "invoke_authorized_tool",
        lambda *, session, context, tool_name, tool, arguments: tool.invoke(arguments),
    )
    session = Mock()
    tool = Mock()
    tool.invoke.return_value = {"total_products": 10}

    with patch(
        "assistant.tool_router.get_inventory_tool_map",
        return_value={"get_inventory_summary": tool},
    ):
        result = execute_validated_tool_plan(
            session, "Summarize my inventory", make_plan()
        )

    tool.invoke.assert_called_once_with({})
    assert result["status"] == "success"
    assert result["results"][0]["result"] == {"total_products": 10}


def test_rejects_unknown_tool_before_execution():
    session, tool = Mock(), Mock()
    with patch(
        "assistant.tool_router.get_inventory_tool_map",
        return_value={"another_tool": tool},
    ):
        result = execute_validated_tool_plan(
            session, "Summarize my inventory", make_plan()
        )
    tool.invoke.assert_not_called()
    assert result["status"] == "error"
    assert result["results"] == []


def test_rejects_invalid_plan_before_execution():
    session, tool = Mock(), Mock()
    with patch(
        "assistant.tool_router.get_inventory_tool_map",
        return_value={"get_inventory_summary": tool},
    ):
        result = execute_validated_tool_plan(
            session,
            "Summarize my inventory",
            [{"tool_name": "get_inventory_summary"}],
        )
    tool.invoke.assert_not_called()
    assert result["status"] == "error"


def test_blocks_mutation_request_before_loading_registry():
    with patch("assistant.tool_router.get_inventory_tool_map") as registry:
        result = execute_validated_tool_plan(
            Mock(), "Delete all inventory records", make_plan()
        )
    registry.assert_not_called()
    assert result["status"] == "blocked"
    assert result["results"] == []


def test_handles_tool_failure_without_leaking_exception(monkeypatch):
    from assistant import tool_router

    monkeypatch.setattr(
        tool_router,
        "invoke_authorized_tool",
        lambda *, session, context, tool_name, tool, arguments: tool.invoke(arguments),
    )
    session, tool = Mock(), Mock()
    tool.invoke.side_effect = RuntimeError("private internal details")

    with patch(
        "assistant.tool_router.get_inventory_tool_map",
        return_value={"get_inventory_summary": tool},
    ):
        result = execute_validated_tool_plan(
            session, "Summarize my inventory", make_plan()
        )

    assert result["status"] == "error"
    assert result["results"][0]["status"] == "error"
    assert "private internal details" not in str(result)


def test_rejects_empty_plan():
    result = execute_validated_tool_plan(
        Mock(), "Summarize my inventory", []
    )
    assert result["status"] == "error"
    assert result["results"] == []


def test_authorization_denial_returns_terminal_block(monkeypatch):
    from assistant import tool_router

    first_tool, second_tool = Mock(), Mock()
    registry = {
        "get_inventory_summary": first_tool,
        "list_low_stock": second_tool,
    }

    def authorized_invoke(*, session, context, tool_name, tool, arguments):
        if tool_name == "list_low_stock":
            raise PermissionError("private authorization detail")
        return tool.invoke(arguments)

    monkeypatch.setattr(tool_router, "invoke_authorized_tool", authorized_invoke)
    plan = [
        {"tool_name": "get_inventory_summary", "arguments": {}},
        {"tool_name": "list_low_stock", "arguments": {}},
    ]

    with patch("assistant.tool_router.get_inventory_tool_map", return_value=registry):
        result = execute_validated_tool_plan(
            Mock(), "Summarize inventory and list low stock", plan
        )

    first_tool.invoke.assert_called_once_with({})
    second_tool.invoke.assert_not_called()
    assert result["status"] == "blocked"
    assert result["error_code"] == "authorization_denied"
    assert result["message"] == "Inventory tool authorization failed."
    assert "private authorization detail" not in str(result)


def test_validates_entire_plan_before_any_tool_is_invoked():
    from assistant import tool_router

    first_tool = Mock()
    plan = [
        {"tool_name": "get_inventory_summary", "arguments": {}},
        {"tool_name": "get_product_movements", "arguments": {"query": "SKU-1", "limit": True}},
    ]

    with patch(
        "assistant.tool_router.get_inventory_tool_map",
        return_value={"get_inventory_summary": first_tool, "get_product_movements": Mock()},
    ) as registry:
        result = execute_validated_tool_plan(
            Mock(), "Summarize inventory and show movement history for SKU-1", plan
        )

    registry.assert_not_called()
    first_tool.invoke.assert_not_called()
    assert result["status"] == "error"
    assert result["results"] == []
