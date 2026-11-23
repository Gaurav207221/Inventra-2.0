from assistant.nlp.understanding_engine import UnderstandingEngine


def test_engine_resolves_previous_product_context():
    engine = UnderstandingEngine()

    result = engine.understand(
        "What about its risk?",
        context={
            "last_product_query": "Cola 2L",
            "last_product_sku": "COLA-2L",
        },
    )

    resolution = result.entities["context_resolution"]

    assert resolution["status"] == "resolved"
    assert resolution["product"] == "Cola 2L"
    assert resolution["sku"] == "COLA-2L"


def test_engine_preserves_pending_ambiguity():
    engine = UnderstandingEngine()

    result = engine.understand(
        "What about its risk?",
        context={
            "last_product_query": "Cola 2L",
            "last_product_sku": "COLA-2L",
            "pending_product_matches": [
                {"name": "Coca-Cola 2L", "sku": "BEV-001"},
                {"name": "Coca-Cola 2L", "sku": "COKE-2L-001"},
            ],
        },
    )

    resolution = result.entities["context_resolution"]

    assert resolution["status"] == "ambiguous"
    assert len(resolution["matches"]) == 2
    assert result.status == "needs_clarification"
    assert result.requires_clarification is True
    assert "BEV-001" in result.clarification_question
    assert "COKE-2L-001" in result.clarification_question


def test_engine_does_not_require_context():
    engine = UnderstandingEngine()

    result = engine.understand("Show inventory summary")

    assert result.status == "understood"
    assert "context_resolution" not in result.entities

def test_engine_requests_clarification_for_unresolved_followup():
    engine = UnderstandingEngine()

    result = engine.understand("What about its risk?")

    assert result.status == "needs_clarification"
    assert result.requires_clarification is True
    assert result.clarification_question