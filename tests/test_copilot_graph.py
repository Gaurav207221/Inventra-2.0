import pytest

from assistant.copilot_graph import run_copilot_graph
from unittest.mock import Mock
from assistant.copilot_graph import _build_intent_router_graph

def test_graph_returns_verified_answer_when_generator_fails():
    def failing_generator(messages):
        raise RuntimeError("Simulated provider failure")

    answer = run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: True,
        generator=failing_generator,
    )

    assert answer is None


def test_graph_returns_none_for_empty_question():
    answer = run_copilot_graph(
        question=" ",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: True,
        generator=lambda messages: "Stock is 7 units.",
    )

    assert answer is None


def test_graph_returns_none_for_empty_verified_answer():
    answer = run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="",
        validator=lambda original, generated: True,
        generator=lambda messages: "Stock is 7 units.",
    )

    assert answer is None


def test_graph_accepts_validated_generated_answer():
    answer = run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: (
            original == "Current stock is 7 units."
            and generated == "The current stock is 7 units."
        ),
        generator=lambda messages: "The current stock is 7 units.",
    )

    assert answer == "The current stock is 7 units."


def test_graph_rejects_unvalidated_generated_answer():
    answer = run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: False,
        generator=lambda messages: "The current stock is 700 units.",
    )

    assert answer is None

from assistant.copilot_graph import route_copilot_intent


def test_intent_router_dispatches_product_analysis():
    answer = route_copilot_intent(
        "product_info",
        lambda: "Coca-Cola 2L has 12 units.",
    )

    assert answer == "Coca-Cola 2L has 12 units."


def test_intent_router_dispatches_sales_analysis():
    answer = route_copilot_intent(
        "sales_summary",
        lambda: "Total sales: 25 transactions.",
    )

    assert answer == "Total sales: 25 transactions."


def test_intent_router_rejects_unsupported_intent():
    answer = route_copilot_intent(
        "unsupported",
        lambda: "This should not execute.",
    )

    assert answer is None


def test_intent_router_falls_back_when_handler_fails():
    def failing_handler():
        raise RuntimeError("Simulated handler failure")

    answer = route_copilot_intent(
        "inventory_summary",
        failing_handler,
    )

    assert answer is None


def test_intent_router_rejects_empty_handler_result():
    answer = route_copilot_intent(
        "low_stock",
        lambda: " ",
    )

    assert answer is None

def test_intent_router_dispatches_inventory_analysis():
    answer = route_copilot_intent(
        "inventory_summary",
        lambda: "Inventory summary: 21 products.",
    )

    assert answer == "Inventory summary: 21 products."


def test_intent_router_dispatches_purchase_order_analysis():
    answer = route_copilot_intent(
        "purchase_order_summary",
        lambda: "Purchase orders: 3 pending.",
    )

    assert answer == "Purchase orders: 3 pending."


def test_intent_router_executes_handler_exactly_once():
    calls = []

    def handler():
        calls.append("executed")
        return "Inventory summary: 21 products."

    answer = route_copilot_intent(
        "inventory_summary",
        handler,
    )

    assert answer == "Inventory summary: 21 products."
    assert calls == ["executed"]


def test_intent_router_preserves_tuple_and_context():
    expected_context = {
        "last_product_query": "Coca-Cola 2L",
        "last_product_sku": "BEV-001",
    }
    expected_result = (
        "Coca-Cola 2L has 12 units.",
        expected_context,
    )

    answer = route_copilot_intent(
        "product_info",
        lambda: expected_result,
    )

    assert answer == expected_result
    assert answer[1] == expected_context


def test_intent_router_rejects_non_string_intent():
    calls = []

    def handler():
        calls.append("executed")
        return "Should not execute."

    answer = route_copilot_intent(
        None,
        handler,
    )

    assert answer is None
    assert calls == []


def test_intent_router_rejects_non_callable_handler():
    answer = route_copilot_intent(
        "inventory_summary",
        None,
    )

    assert answer is None

@pytest.mark.parametrize(
    ("intent", "expected_node"),
    [
        ("product_info", "product_analysis"),
        ("inventory_summary", "inventory_analysis"),
        ("sales_summary", "sales_orders_analysis"),
    ],
)
def test_graph_executes_expected_domain_node(intent, expected_node):
    graph = _build_intent_router_graph(
        lambda: "Verified result",
    )

    result = graph.invoke(
        {"intent": intent},
        config={"recursion_limit": 10},
    )

    assert result["route"] == expected_node
    assert result["handler_result"] == "Verified result"
    assert result["error"] is False


def test_graph_executes_handler_exactly_once():
    handler = Mock(return_value="Inventory summary")

    graph = _build_intent_router_graph(handler)

    result = graph.invoke({"intent": "inventory_summary"})

    handler.assert_called_once_with()
    assert result["handler_result"] == "Inventory summary"


def test_graph_rejects_unsupported_intent_without_handler_execution():
    handler = Mock(return_value="Should not execute")

    graph = _build_intent_router_graph(handler)

    result = graph.invoke({"intent": "unsupported"})

    handler.assert_not_called()
    assert result["error"] is True
    assert result.get("handler_result") is None

from unittest.mock import Mock

import assistant.copilot_graph as copilot_graph


def test_graph_uses_centralized_provider_when_generator_is_missing(
    monkeypatch,
):
    provider = Mock()
    provider.generate.return_value = "The current stock is 7 units."

    monkeypatch.setattr(
        copilot_graph,
        "get_llm_provider",
        lambda: provider,
    )

    answer = copilot_graph.run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: (
            original == "Current stock is 7 units."
            and generated == "The current stock is 7 units."
        ),
    )

    assert answer == "The current stock is 7 units."
    provider.generate.assert_called_once()


def test_graph_returns_none_in_deterministic_mode(monkeypatch):
    monkeypatch.setattr(
        copilot_graph,
        "get_llm_provider",
        lambda: None,
    )

    answer = copilot_graph.run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: True,
    )

    assert answer is None


def test_graph_returns_none_when_provider_initialization_fails(
    monkeypatch,
):
    def fail_provider():
        raise RuntimeError("Provider initialization failed")

    monkeypatch.setattr(
        copilot_graph,
        "get_llm_provider",
        fail_provider,
    )

    answer = copilot_graph.run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: True,
    )

    assert answer is None


def test_graph_falls_back_when_validator_raises():
    answer = copilot_graph.run_copilot_graph(
        question="How much stock do we have?",
        verified_answer="Current stock is 7 units.",
        validator=lambda original, generated: (
            _raise_validator_error()
        ),
        generator=lambda messages: "The current stock is 7 units.",
    )

    assert answer is None


def _raise_validator_error():
    raise RuntimeError("Simulated validator failure")