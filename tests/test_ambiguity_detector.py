import pytest

from assistant.nlp.schemas import UnderstandingResult
from assistant.nlp.ambiguity_detector import detect_ambiguity


def make_result(
    intents=None,
    entities=None,
    status="understood",
):
    return UnderstandingResult(
        status=status,
        intents=intents or [],
        entities=entities or {},
        requires_clarification=False,
        clarification_question=None,
        confidence=0.9,
    )


def test_product_intent_without_product_requires_clarification():
    result = make_result(intents=["product_stock_risk"])

    detected = detect_ambiguity(result)

    assert detected.status == "needs_clarification"
    assert detected.requires_clarification is True
    assert detected.clarification_question


def test_product_intent_with_product_does_not_require_clarification():
    result = make_result(
        intents=["product_stock_risk"],
        entities={"product": "Cola 2L"},
    )

    detected = detect_ambiguity(result)

    assert detected.status == "understood"
    assert detected.requires_clarification is False


def test_product_intent_with_sku_does_not_require_clarification():
    result = make_result(
        intents=["product_info"],
        entities={"sku": "COLA-2L"},
    )

    detected = detect_ambiguity(result)

    assert detected.status == "understood"
    assert detected.requires_clarification is False


def test_unresolved_context_requires_clarification():
    result = make_result(
        intents=["product_stock_risk"],
        entities={"context_resolution": {"status": "unresolved"}},
    )

    detected = detect_ambiguity(result)

    assert detected.status == "needs_clarification"
    assert detected.requires_clarification is True


def test_ambiguous_context_requests_product_selection():
    result = make_result(
        intents=["product_info"],
        entities={
            "context_resolution": {
                "status": "ambiguous",
                "matches": [
                    {"name": "Cola 2L", "sku": "COLA-2L"},
                    {"name": "Cola 500ml", "sku": "COLA-500"},
                ],
            }
        },
    )

    detected = detect_ambiguity(result)

    assert detected.status == "needs_clarification"
    assert detected.requires_clarification is True
    assert "COLA-2L" in detected.clarification_question
    assert "COLA-500" in detected.clarification_question


def test_general_inventory_summary_does_not_require_product():
    result = make_result(intents=["inventory_summary"])

    detected = detect_ambiguity(result)

    assert detected.status == "understood"
    assert detected.requires_clarification is False

def test_resolved_context_does_not_require_clarification():
    result = make_result(
        intents=["product_stock_risk"],
        entities={
            "context_resolution": {
                "status": "resolved",
                "product": "Cola 2L",
                "sku": "COLA-2L",
            }
        },
    )

    detected = detect_ambiguity(result)

    assert detected.status == "understood"
    assert detected.requires_clarification is False