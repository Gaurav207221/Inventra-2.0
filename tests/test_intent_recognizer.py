from assistant.nlp.intent_recognizer import (
    split_requests,
    recognize_intents,
)


def test_splits_two_independent_requests():
    parts = split_requests(
        "Show low stock products and give me inventory summary"
    )

    assert parts == [
        "Show low stock products",
        "give me inventory summary",
    ]


def test_splits_comma_separated_requests():
    parts = split_requests(
        "Show low stock products, show out of stock products"
    )

    assert len(parts) == 2


def test_does_not_break_product_name():
    parts = split_requests(
        "Show me Bread and Butter"
    )

    assert parts == ["Show me Bread and Butter"]


def test_recognizes_multiple_intents():
    result = recognize_intents(
        "Show low stock products and give me inventory summary"
    )

    assert result.status == "understood"
    assert "low_stock" in result.intents
    assert "inventory_summary" in result.intents


def test_removes_duplicate_intents():
    result = recognize_intents(
        "Show low stock products and list low stock products"
    )

    assert result.intents.count("low_stock") == 1


def test_unsupported_compound_request_is_not_partially_accepted():
    result = recognize_intents(
        "Show low stock products and tell me a joke"
    )

    assert result.status == "unsupported"
    assert result.intents == []


def test_empty_question_needs_clarification():
    result = recognize_intents("")

    assert result.status == "needs_clarification"
    assert result.requires_clarification is True