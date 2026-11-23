"""Regression tests for Phase 4 Copilot intent-routing fallback.

These tests isolate answer_question's routing decision and do not require a
live database, Ollama, or an external LLM.
"""
from assistant import copilot_service as copilot


def test_product_lookup_miss_retries_original_question_through_classifier(monkeypatch):
    original_answer = (
        "I couldn't find an active product matching "
        "**how inventory is performing**. Try its exact SKU, barcode, or part "
        "of its product name."
    )
    classified_answer = "**Inventory summary**\\n\\n- Active products: **21**"
    calls = []

    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        lambda session, prompt, context=None: (original_answer, dict(context or {})),
    )

    def fake_classified(session, question, context=None):
        calls.append(question)
        return classified_answer, dict(context or {})

    monkeypatch.setattr(copilot, "_answer_using_classified_intent", fake_classified)

    answer, _ = copilot.answer_question(object(), "show me how inventory is performing")

    assert answer == classified_answer
    assert calls == ["show me how inventory is performing"]


def test_product_lookup_miss_keeps_original_answer_when_classifier_cannot_map(monkeypatch):
    original_answer = (
        "I couldn't find an active product matching **unknown item**. "
        "Try its exact SKU, barcode, or part of its product name."
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        lambda session, prompt, context=None: (original_answer, dict(context or {})),
    )
    monkeypatch.setattr(
        copilot,
        "_answer_using_classified_intent",
        lambda session, question, context=None: (None, dict(context or {})),
    )

    answer, _ = copilot.answer_question(object(), "show me unknown item")

    assert answer == original_answer


def test_mutation_request_is_blocked_before_any_classification(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("classifier must not run for mutation requests")

    monkeypatch.setattr(copilot, "_answer_using_classified_intent", unexpected)

    answer, _ = copilot.answer_question(object(), "update inventory quantity to 50")

    assert "can't change inventory" in answer


def test_unsupported_question_still_uses_classifier(monkeypatch):
    classified_answer = "**Low-stock products:**\\n- Example item"
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        lambda session, prompt, context=None: (
            "I couldn't confidently map that question to a supported tool yet.",
            dict(context or {}),
        ),
    )
    monkeypatch.setattr(
        copilot,
        "_answer_using_classified_intent",
        lambda session, question, context=None: (classified_answer, dict(context or {})),
    )

    answer, _ = copilot.answer_question(object(), "which items are running low")

    assert answer == classified_answer
