"""Regression tests for LLM-assisted intent classification fallback."""
from unittest.mock import Mock

import assistant.copilot_service as copilot


def test_domain_related_unrecognized_question_uses_provider_for_classification(monkeypatch):
    provider = Mock()
    provider.generate.return_value = (
        '{"intent":"inventory_summary","entity":null,"confidence":0.91}'
    )
    monkeypatch.setattr(copilot, "get_llm_provider", lambda: provider)
    monkeypatch.setattr(
        copilot, "_answer_question_deterministic",
        lambda session, prompt, context=None: (
            "Inventory summary: 21 products.", dict(context or {})
        ),
    )
    received = {}

    def fake_classify_intent(question, provider=None):
        received["question"] = question
        received["provider"] = provider
        return {
            "intent": "inventory_summary",
            "entity": None,
            "confidence": 0.91,
        }

    monkeypatch.setattr(copilot, "classify_intent", fake_classify_intent)

    answer, _ = copilot._answer_using_classified_intent(
        object(), "Give me a quick overview of the items we have", {}
    )

    assert answer == "Inventory summary: 21 products."
    assert received["provider"] is provider
    assert received["question"] == "Give me a quick overview of the items we have"


def test_off_domain_question_does_not_call_provider_for_classification(monkeypatch):
    provider = Mock()
    monkeypatch.setattr(copilot, "get_llm_provider", lambda: provider)

    answer, _ = copilot._answer_using_classified_intent(
        object(), "Explain the weather on Mars", {}
    )

    assert answer is None
    provider.generate.assert_not_called()
