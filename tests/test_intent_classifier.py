import pytest

from assistant.intent_classifier import (
    classify_deterministically,
    classify_intent,
    validate_classification,
)


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("Which products are running low?", "low_stock"),
        ("Show sales summary", "sales_summary"),
        ("Show inventory summary", "inventory_summary"),
        ("Which products are out of stock?", "out_of_stock"),
        ("Show purchase order status", "purchase_order_summary"),
        ("Give me inventory recommendations", "inventory_recommendations"),
        ("What can you do?", "help"),
    ],
)
def test_deterministic_intent_classification(question, expected_intent):
    result = classify_deterministically(question)

    assert result["intent"] == expected_intent
    assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.parametrize(
    "question",
    [
        "Increase stock for Cola 2L",
        "Delete product Cola 2L",
        "Update inventory quantity",
        "Create a purchase order",
        "Remove stock from Cola 2L",
    ],
)
def test_inventory_mutations_are_not_supported(question):
    result = classify_intent(question)

    assert result["intent"] == "unsupported"


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {"intent": "unknown", "entity": None, "confidence": 0.9},
        {"intent": "low_stock", "entity": None, "confidence": 1.5},
        {"intent": "low_stock", "entity": None, "confidence": True},
        {"intent": "low_stock", "entity": 123, "confidence": 0.8},
        {"intent": "low_stock", "entity": "x" * 151, "confidence": 0.8},
    ],
)
def test_invalid_classification_returns_safe_fallback(result):
    validated = validate_classification(result)

    assert validated == {
        "intent": "unsupported",
        "entity": None,
        "confidence": 0.0,
    }

@pytest.mark.parametrize(
    ("question", "expected_intent", "expected_entity"),
    [
        (
            "Tell me more about Cola 2L",
            "product_info",
            "Cola 2L",
        ),
        (
            "How much stock do we have for Pepsi?",
            "product_info",
            "Pepsi",
        ),
        (
            "Show movement history for Chocolate Bar 40g",
            "stock_movements",
            "Chocolate Bar 40g",
        ),
        (
            "What is the stock risk for Toothpaste 150g?",
            "product_stock_risk",
            "Toothpaste 150g",
        ),
    ],
)
def test_product_questions_extract_intent_and_entity(
    question,
    expected_intent,
    expected_entity,
):
    result = classify_intent(question)

    assert result["intent"] == expected_intent
    assert result["entity"] == expected_entity


@pytest.mark.parametrize(
    "question",
    [
        "Increase stock for Cola 2L",
        "Delete product Cola 2L",
        "Update inventory quantity",
        "Create a purchase order",
        "Remove stock from Cola 2L",
    ],
)
def test_mutation_requests_remain_unsupported(question):
    result = classify_intent(question)

    assert result["intent"] == "unsupported"
    assert result["entity"] is None

class FakeProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0

    def generate(self, messages):
        self.calls += 1

        if self.error:
            raise self.error

        return self.response


def test_provider_exception_uses_deterministic_fallback():
    provider = FakeProvider(error=RuntimeError("Provider unavailable"))

    result = classify_intent(
        "Tell me more about Cola 2L",
        provider=provider,
    )

    assert result["intent"] == "product_info"
    assert result["entity"] == "Cola 2L"


def test_malformed_provider_response_fails_safely():
    provider = FakeProvider(response="This is not JSON")

    result = classify_intent(
        "Explain an unfamiliar inventory question",
        provider=provider,
    )

    assert result["intent"] == "unsupported"
    assert result["entity"] is None


def test_empty_provider_response_fails_safely():
    provider = FakeProvider(response="")

    result = classify_intent(
        "Explain an unfamiliar inventory question",
        provider=provider,
    )

    assert result["intent"] == "unsupported"


def test_provider_is_not_called_for_mutation_request():
    provider = FakeProvider(
        response='{"intent":"product_info","entity":"Cola 2L","confidence":0.99}'
    )

    result = classify_intent(
        "Increase stock for Cola 2L",
        provider=provider,
    )

    assert result["intent"] == "unsupported"
    assert provider.calls == 0


def test_provider_is_not_needed_for_known_supported_question():
    provider = FakeProvider(response="invalid")

    result = classify_intent(
        "Which products are running low?",
        provider=provider,
    )

    assert result["intent"] == "low_stock"
    assert provider.calls == 0


def test_empty_question_is_unsupported():
    result = classify_intent("")

    assert result["intent"] == "unsupported"
    assert result["entity"] is None

def test_model_cannot_override_mutation_safety():
    provider = FakeProvider(
        response=(
            '{"intent":"product_info",'
            '"entity":"Cola 2L",'
            '"confidence":0.99}'
        )
    )

    result = classify_intent(
        "Please increase the quantity of Cola 2L",
        provider=provider,
    )

    assert result["intent"] == "unsupported"
    assert provider.calls == 0

@pytest.mark.parametrize(
    ("question", "expected_entity"),
    [
        (
            "Tell me more about Cola 2L and check its risk.",
            "Cola 2L",
        ),
        (
            "Show me Pepsi 2L and compare its stock.",
            "Pepsi 2L",
        ),
        (
            "Explain the stock status of Coca-Cola 2L and recommend an action.",
            "Coca-Cola 2L",
        ),
        (
            "What is the stock risk for Coca-Cola 2L and recommend an action?",
            "Coca-Cola 2L",
        ),
        (
            "Tell me about Bread and Butter.",
            "Bread and Butter",
        ),
    ],
)
def test_compound_questions_extract_correct_product_entity(
    question,
    expected_entity,
):
    result = classify_deterministically(question)

    assert result["entity"] == expected_entity


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("How many items do we have?", "inventory_summary"),
        ("Give me a quick stock overview.", "inventory_summary"),
        ("Which products are almost finished?", "low_stock"),
        ("What items have completely run out?", "out_of_stock"),
        ("Which product has the most units?", "highest_stock"),
        ("Is Cola 2L likely to run out?", "product_stock_risk"),
        ("Show me recent stock activity.", "stock_movements"),
    ],
)
def test_natural_language_inventory_questions(
    question,
    expected_intent,
):
    result = classify_deterministically(question)

    assert result["intent"] == expected_intent