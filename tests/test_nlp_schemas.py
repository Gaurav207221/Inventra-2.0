import pytest

from assistant.nlp.schemas import (
    UnderstandingResult,
    validate_understanding_result,
)


def test_valid_understanding_result():
    data = {
        "status": "understood",
        "intents": ["low_stock", "inventory_recommendations"],
        "entities": {
            "category": "drinks",
            "products": [],
        },
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 0.94,
    }

    result = validate_understanding_result(data)

    assert isinstance(result, UnderstandingResult)
    assert result.intents == [
        "low_stock",
        "inventory_recommendations",
    ]
    assert result.entities["category"] == "drinks"


def test_result_can_be_converted_to_dictionary():
    result = UnderstandingResult(
        status="understood",
        intents=["inventory_summary"],
        confidence=0.90,
    )

    assert result.to_dict()["status"] == "understood"


def test_invalid_status_is_rejected():
    data = {
        "status": "completed",
        "intents": [],
        "entities": {},
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 0.9,
    }

    with pytest.raises(ValueError):
        validate_understanding_result(data)


def test_unsupported_intent_is_rejected():
    data = {
        "status": "understood",
        "intents": ["delete_inventory"],
        "entities": {},
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 0.9,
    }

    with pytest.raises(ValueError):
        validate_understanding_result(data)


def test_clarification_requires_question():
    data = {
        "status": "needs_clarification",
        "intents": [],
        "entities": {},
        "requires_clarification": True,
        "clarification_question": None,
        "confidence": 0.5,
    }

    with pytest.raises(ValueError):
        validate_understanding_result(data)


def test_confidence_outside_range_is_rejected():
    data = {
        "status": "understood",
        "intents": ["low_stock"],
        "entities": {},
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 1.5,
    }

    with pytest.raises(ValueError):
        validate_understanding_result(data)


def test_unsupported_result_cannot_contain_intents():
    data = {
        "status": "unsupported",
        "intents": ["low_stock"],
        "entities": {},
        "requires_clarification": False,
        "clarification_question": None,
        "confidence": 0.0,
    }

    with pytest.raises(ValueError):
        validate_understanding_result(data)