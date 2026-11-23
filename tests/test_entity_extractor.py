from assistant.nlp.entity_extractor import extract_entities


def test_extracts_product_name():
    result = extract_entities(
        "Show me the stock of Coca-Cola 2L"
    )

    assert result["product"] == "Coca-Cola 2L"


def test_preserves_product_capitalization():
    result = extract_entities(
        "Tell me more about Chocolate Bar 40g"
    )

    assert result["product"] == "Chocolate Bar 40g"


def test_extracts_sku():
    result = extract_entities(
        "Show product information for SKU: BEV-001"
    )

    assert result["sku"] == "BEV-001"


def test_extracts_barcode():
    result = extract_entities(
        "Find product with barcode: 8901234567890"
    )

    assert result["barcode"] == "8901234567890"


def test_extracts_multiple_skus():
    result = extract_entities(
        "Compare SKU: BEV-001 and SKU: SNK-002"
    )

    assert result["skus"] == ["BEV-001", "SNK-002"]


def test_empty_question_returns_empty_entities():
    assert extract_entities("") == {}


def test_unrecognized_question_does_not_invent_product():
    result = extract_entities(
        "Tell me a joke about cricket"
    )

    assert result == {}