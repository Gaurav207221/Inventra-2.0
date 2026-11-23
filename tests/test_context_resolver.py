import pytest

from assistant.nlp.context_resolver import resolve_product_context


def test_detects_product_followup_reference():
    result = resolve_product_context(
        "What about its risk?",
        {
            "last_product_query": "Cola 2L",
            "last_product_sku": "COLA-2L",
        },
    )

    assert result["status"] == "resolved"
    assert result["product"] == "Cola 2L"
    assert result["sku"] == "COLA-2L"


@pytest.mark.parametrize(
    "question",
    [
        "What about it?",
        "What about its stock?",
        "And its risk?",
        "How about that product?",
        "Tell me about the same product",
    ],
)
def test_detects_different_followup_references(question):
    result = resolve_product_context(
        question,
        {
            "last_product_query": "Cola 2L",
            "last_product_sku": "COLA-2L",
        },
    )

    assert result["status"] == "resolved"
    assert result["sku"] == "COLA-2L"


def test_returns_unresolved_when_context_is_missing():
    result = resolve_product_context(
        "What about its risk?",
        {},
    )

    assert result["status"] == "unresolved"
    assert result["product"] is None
    assert result["sku"] is None


def test_pending_ambiguity_takes_priority_over_previous_product():
    context = {
        "last_product_query": "Cola 2L",
        "last_product_sku": "COLA-2L",
        "pending_product_query": "Coca-Cola",
        "pending_product_matches": [
            {"name": "Coca-Cola 2L", "sku": "BEV-001"},
            {"name": "Coca-Cola 2L", "sku": "COKE-2L-001"},
        ],
    }

    result = resolve_product_context(
        "What about its risk?",
        context,
    )

    assert result["status"] == "ambiguous"
    assert result["product"] is None
    assert result["sku"] is None
    assert len(result["matches"]) == 2


def test_does_not_resolve_context_for_unrelated_question():
    result = resolve_product_context(
        "Show me the inventory summary",
        {
            "last_product_query": "Cola 2L",
            "last_product_sku": "COLA-2L",
        },
    )

    assert result["status"] == "not_needed"
    assert result["product"] is None
    assert result["sku"] is None


def test_does_not_resolve_when_only_product_name_is_missing():
    result = resolve_product_context(
        "What about its stock?",
        {
            "last_product_sku": "COLA-2L",
        },
    )

    assert result["status"] == "unresolved"


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("What about its sales?", "product_sales_history"),
        ("How about its revenue?", "product_sales_history"),
        ("What about its stock risk?", "product_stock_risk"),
        ("And its movement history?", "stock_movements"),
        ("What about its stock?", "product_info"),
    ],
)
def test_resolves_cross_domain_product_followup_intent(question, expected_intent):
    result = resolve_product_context(
        question,
        {
            "last_product_query": "Pepsi 2L",
            "last_product_sku": "BEV-002",
        },
    )

    assert result["status"] == "resolved"
    assert result["product"] == "Pepsi 2L"
    assert result["sku"] == "BEV-002"
    assert result["followup_intent"] == expected_intent


def test_preserves_requested_intent_when_product_context_is_missing():
    result = resolve_product_context("What about its sales?", {})

    assert result["status"] == "unresolved"
    assert result["followup_intent"] == "product_sales_history"


def test_preserves_pending_ambiguity_for_cross_domain_followup():
    result = resolve_product_context(
        "What about its sales?",
        {
            "last_product_query": "Pepsi 2L",
            "last_product_sku": "BEV-002",
            "pending_product_matches": [
                {"name": "Cola 2L", "sku": "BEV-001"},
                {"name": "Cola 2L", "sku": "COKE-2L-001"},
            ],
        },
    )

    assert result["status"] == "ambiguous"
    assert result["followup_intent"] == "product_sales_history"
    assert len(result["matches"]) == 2


def test_unrelated_question_does_not_receive_followup_intent():
    result = resolve_product_context(
        "Show me the overall inventory summary",
        {
            "last_product_query": "Pepsi 2L",
            "last_product_sku": "BEV-002",
        },
    )

    assert result["status"] == "not_needed"
    assert result["followup_intent"] is None
