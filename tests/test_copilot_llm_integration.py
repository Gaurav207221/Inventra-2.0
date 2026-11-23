from unittest.mock import Mock

import assistant.copilot_service as copilot
from assistant.llm_provider import LLMProviderUnavailable


def test_deterministic_mode_preserves_existing_answer(monkeypatch):
    """The default configuration must keep the existing Copilot behavior."""

    monkeypatch.setattr(
        copilot,
        "get_llm_provider",
        lambda config=None: None,
        raising=False,
    )

    answer, context = copilot.answer_question(
        session=object(),
        prompt="help",
    )

    assert "inventory summary" in answer.lower()
    assert "low-stock" in answer.lower()
    assert isinstance(context, dict)


def test_configured_provider_receives_grounded_inventory_result(monkeypatch):
    """The LLM should receive the deterministic result, not raw DB access."""

    grounded_result = {
        "active_products": 3,
        "total_units": 25,
        "estimated_stock_cost_value": 500.0,
        "low_stock_count": 1,
        "out_of_stock_count": 0,
    }

    monkeypatch.setattr(
        copilot.tools,
        "get_inventory_summary",
        lambda session: grounded_result,
    )

    provider = Mock()
    provider.generate.return_value = (
        "There are 3 active products and 25 units in stock."
    )

    monkeypatch.setattr(
        copilot,
        "get_llm_provider",
        lambda config=None: provider,
        raising=False,
    )

    answer, _ = copilot.answer_question(
        session=object(),
        prompt="What is the inventory summary?",
    )

    assert answer == (
        "There are 3 active products and 25 units in stock."
    )

    provider.generate.assert_called_once()
    messages = provider.generate.call_args.args[0]

    assert isinstance(messages, list)
    assert any(
        "25" in str(message.get("content", ""))
        for message in messages
    )


def test_provider_failure_falls_back_to_deterministic_answer(monkeypatch):
    """A provider outage must not prevent the existing Copilot from answering."""

    grounded_result = {
        "active_products": 2,
        "total_units": 12,
        "estimated_stock_cost_value": 300.0,
        "low_stock_count": 0,
        "out_of_stock_count": 0,
    }

    monkeypatch.setattr(
        copilot.tools,
        "get_inventory_summary",
        lambda session: grounded_result,
    )

    provider = Mock()
    provider.generate.side_effect = LLMProviderUnavailable(
        "Provider unavailable"
    )

    monkeypatch.setattr(
        copilot,
        "get_llm_provider",
        lambda config=None: provider,
        raising=False,
    )

    answer, _ = copilot.answer_question(
        session=object(),
        prompt="What is the inventory summary?",
    )

    assert "Inventory summary" in answer
    assert "Active products: **2**" in answer
    assert "Total units in stock: **12**" in answer


def test_unknown_question_does_not_use_llm_to_invent_inventory_data(
    monkeypatch,
):
    """Unsupported questions should retain the safe deterministic response."""

    provider = Mock()

    monkeypatch.setattr(
        copilot,
        "get_llm_provider",
        lambda config=None: provider,
        raising=False,
    )

    answer, _ = copilot.answer_question(
        session=object(),
        prompt="Explain the weather on Mars",
    )

    assert "couldn't confidently map" in answer.lower()
    provider.generate.assert_not_called()


def test_empty_question_does_not_call_provider(monkeypatch):
    provider = Mock()

    monkeypatch.setattr(
        copilot,
        "get_llm_provider",
        lambda config=None: provider,
        raising=False,
    )

    answer, _ = copilot.answer_question(
        session=object(),
        prompt="",
    )

    assert answer == "Please enter a question."
    provider.generate.assert_not_called()