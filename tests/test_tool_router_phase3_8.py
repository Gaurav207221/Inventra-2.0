"""Focused regression tests for Inventra Phase 3.8 argument validation.

Copy into the project's tests/ directory and adjust the import only if the
router module is named differently in the project.
"""
import pytest

from assistant import tool_router


@pytest.mark.parametrize(
    "tool_name, arguments, expected_valid",
    [
        ("find_product", {"query": "Coca-Cola"}, True),
        ("find_product", {"query": "   "}, False),
        ("find_product", {"query": "x" * 151}, False),
        ("find_product", {"query": 123}, False),
        ("find_product", {"query": "Coca-Cola", "extra": True}, False),
        ("get_product_movements", {"query": "Coca-Cola", "limit": 1}, True),
        ("get_product_movements", {"query": "Coca-Cola", "limit": 20}, True),
        ("get_product_movements", {"query": "Coca-Cola", "limit": 0}, False),
        ("get_product_movements", {"query": "Coca-Cola", "limit": 21}, False),
        ("get_product_movements", {"query": "Coca-Cola", "limit": True}, False),
        ("get_product_movements", {"query": "Coca-Cola", "limit": "3"}, False),
        ("get_inventory_summary", {}, True),
        ("get_inventory_summary", {"unexpected": "value"}, False),
        ("unregistered_tool", {}, False),
    ],
)
def test_tool_argument_validation(tool_name, arguments, expected_valid):
    valid, message = tool_router._validate_tool_arguments(tool_name, arguments)
    assert valid is expected_valid
    assert (message is None) is expected_valid


def test_movement_limit_is_not_silently_clamped():
    result = tool_router.build_tool_plan(
        "Show stock movement history for Coca-Cola limit 0"
    )
    assert result["status"] == "error"
    assert "limit" in result["message"].lower()


def test_valid_movement_limit_is_not_part_of_product_query():
    result = tool_router.build_tool_plan(
        "Show stock movement history for Coca-Cola limit 3"
    )
    assert result["status"] == "success"
    assert result["plan"][0]["arguments"] == {"query": "Coca-Cola", "limit": 3}


def test_invalid_arguments_are_rejected_before_registry_or_tool_execution(monkeypatch):
    calls = {"registry": 0, "tool": 0}

    def fake_selection(_question):
        return "get_product_movements", {"query": "Coca-Cola", "limit": 0}

    def fake_registry(_session):
        calls["registry"] += 1
        return {"get_product_movements": object()}

    monkeypatch.setattr(tool_router, "_select_tool", fake_selection)
    monkeypatch.setattr(tool_router, "get_inventory_tool_map", fake_registry)

    result = tool_router.route_and_execute_tool(object(), "movement history")

    assert result["status"] == "error"
    assert calls["registry"] == 0
    assert calls["tool"] == 0
