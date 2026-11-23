"""Focused tests for Phase 3 conversation intent/result tracking."""

from assistant.copilot_service import (
    _infer_conversation_intent,
    _record_conversation_result,
)


def test_infers_inventory_and_sales_intents():
    assert _infer_conversation_intent("Show me low-stock products") == "low_stock"
    assert _infer_conversation_intent("Give me the sales summary") == "sales_summary"
    assert _infer_conversation_intent("Show purchase order status") == "purchase_order_summary"


def test_records_non_product_result_reference():
    context = {"previous_results": []}
    updated = _record_conversation_result(
        context, "sales_summary", "Sales total: 5400"
    )

    assert updated["last_intent"] == "sales_summary"
    assert updated["previous_results"] == [{"type": "sales_summary"}]
    assert context == {"previous_results": []}


def test_does_not_overwrite_existing_product_reference():
    product_reference = {
        "type": "product", "name": "Cola 2L", "sku": "COLA-2L"
    }
    context = {
        "last_product": {"name": "Cola 2L", "sku": "COLA-2L"},
        "previous_results": [product_reference],
    }

    updated = _record_conversation_result(
        context, "product_stock_risk", "Cola 2L is at risk"
    )

    assert updated["last_intent"] == "product_stock_risk"
    assert updated["last_product"] == context["last_product"]
    assert updated["previous_results"] == [product_reference]


def test_does_not_record_unsupported_response():
    context = {"last_intent": "sales_summary", "previous_results": []}
    updated = _record_conversation_result(
        context, "low_stock", "I couldn't confidently map that question."
    )
    assert updated == context
