import pytest

from assistant.nlp import (
    UnderstandingEngine,
    understand_question,
)


def test_understands_inventory_question():
    result = understand_question(
        "Show me the low stock products"
    )

    assert result.status == "understood"
    assert "low_stock" in result.intents
    assert result.requires_clarification is False


def test_extracts_product_entity():
    result = understand_question(
        "Show me the stock of Coca-Cola 2L"
    )

    assert result.status == "understood"
    assert result.entities.get("product") == "Coca-Cola 2L"


def test_empty_question_needs_clarification():
    result = understand_question("")

    assert result.status == "needs_clarification"
    assert result.requires_clarification is True
    assert result.clarification_question is not None


def test_whitespace_question_needs_clarification():
    result = understand_question("   ")

    assert result.status == "needs_clarification"
    assert result.requires_clarification is True


def test_unsupported_question_is_rejected():
    result = understand_question(
        "Tell me a joke about cricket"
    )

    assert result.status == "unsupported"
    assert result.intents == []


def test_result_is_structured():
    result = understand_question(
        "Give me an inventory summary"
    )

    data = result.to_dict()

    assert isinstance(data, dict)
    assert "status" in data
    assert "intents" in data
    assert "entities" in data
    assert "confidence" in data


def test_engine_can_be_initialized_without_provider():
    engine = UnderstandingEngine()

    result = engine.understand(
        "Show me out of stock products"
    )

    assert result.status == "understood"
    assert "out_of_stock" in result.intents