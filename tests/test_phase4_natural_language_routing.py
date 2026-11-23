"""Regression tests for Phase 4 natural-language intent routing."""
from assistant import copilot_service as copilot
from assistant.intent_classifier import classify_deterministically


def test_how_much_of_product_extracts_original_name():
    assert copilot._product_phrase("How much of Coca-Cola 2L do we have?") == "Coca-Cola 2L"


def test_how_much_of_product_classifies_as_product_info_with_exact_entity():
    result = classify_deterministically("How much of Coca-Cola 2L do we have?")
    assert result["intent"] == "product_info"
    assert result["entity"] == "Coca-Cola 2L"
    assert result["confidence"] >= 0.75


def test_product_specific_at_risk_question_classifies_as_risk():
    result = classify_deterministically("Is Coca-Cola 2L at risk of running out?")
    assert result["intent"] == "product_stock_risk"
    assert result["entity"] == "Coca-Cola 2L"
    assert result["confidence"] >= 0.75


def test_zero_units_left_classifies_as_out_of_stock_not_low_stock():
    result = classify_deterministically("What products have zero units left?")
    assert result["intent"] == "out_of_stock"


def test_zero_units_left_returns_only_zero_stock_products(monkeypatch):
    rows = [
        {"name": "Mineral Water 1L", "sku": "BEV-003", "stock": 0, "unit": "bottle", "minimum": 20, "status": "OUT OF STOCK"},
        {"name": "Pepsi 2L", "sku": "BEV-002", "stock": 2, "unit": "bottle", "minimum": 10, "status": "LOW STOCK"},
        {"name": "Toothpaste 150g", "sku": "PER-002", "stock": 0, "unit": "tube", "minimum": 12, "status": "OUT OF STOCK"},
    ]
    monkeypatch.setattr(copilot.tools, "list_low_stock", lambda session: rows)
    answer, _ = copilot._answer_question_deterministic(object(), "What products have zero units left?")
    assert "Mineral Water 1L" in answer
    assert "Toothpaste 150g" in answer
    assert "Pepsi 2L" not in answer


def test_product_specific_risk_question_does_not_return_generic_low_stock_list(monkeypatch):
    rows = [
        {"name": "Coca-Cola 2L", "sku": "BEV-001"},
        {"name": "Coca-Cola 2L", "sku": "COKE-2L-001"},
    ]
    monkeypatch.setattr(
        copilot.tools,
        "find_product",
        lambda session, query: {"ambiguous": True, "matches": rows},
    )
    monkeypatch.setattr(
        copilot.tools,
        "list_low_stock",
        lambda session: (_ for _ in ()).throw(AssertionError("generic low-stock handler must not run")),
    )
    answer, _ = copilot._answer_question_deterministic(
        object(), "Is Coca-Cola 2L at risk of running out?"
    )
    assert "multiple products matching" in answer
    assert "BEV-001" in answer
    assert "COKE-2L-001" in answer
    assert "Products at or below minimum stock" not in answer


def test_composite_product_question_extracts_product_not_trailing_action_clause():
    question = (
        "What is the current stock status of Pepsi 2L? Explain its stock risk, "
        "compare its stock with the minimum threshold, and tell me what action "
        "I should consider."
    )
    assert copilot._product_phrase(question) == "Pepsi 2L"


def test_composite_product_question_classifies_exact_product_entity():
    question = (
        "What is the current stock status of Pepsi 2L? Explain its stock risk, "
        "compare its stock with the minimum threshold, and tell me what action "
        "I should consider."
    )
    result = classify_deterministically(question)
    assert result["intent"] == "product_stock_risk"
    assert result["entity"] == "Pepsi 2L"
    assert result["confidence"] >= 0.75


def test_and_clause_is_not_extracted_as_a_product_name():
    question = (
        "What is the current stock status of Pepsi 2L? "
        "And tell me what action I should consider."
    )
    assert copilot._product_phrase(question) == "Pepsi 2L"


def test_stock_status_question_without_risk_word_classifies_as_product_info():
    result = classify_deterministically(
        "What is the current stock status of Pepsi 2L? And tell me what action I should consider."
    )
    assert result["intent"] == "product_info"
    assert result["entity"] == "Pepsi 2L"
    assert result["confidence"] >= 0.75
