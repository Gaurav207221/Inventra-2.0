import pytest

from test_copilot_service import session, sample_product
from assistant.copilot_service import answer_question
from assistant.nlp.understanding_engine import UnderstandingEngine

@pytest.mark.parametrize(
    "question",
    [
        "Tell me about Cola 2L",
        "Tell me more about Cola 2L",
        "Could you give me details on Cola 2L?",
        "What information do you have about Cola 2L?",
        "Explain the current situation of Cola 2L",
        "How is Cola 2L doing in terms of stock?",
    ],
)
def test_product_information_natural_language(
    session,
    sample_product,
    question,
):
    answer, context = answer_question(session, question)

    assert isinstance(answer, str)
    assert answer.strip()

    # The response should identify the product.
    assert "Cola 2L" in answer

    # The response should include its verified stock quantity.
    assert "7 bottle" in answer

def test_composite_product_question_preserves_named_product_entity(
    session,
    sample_product,
):
    question = (
        "What is the current stock status of Cola 2L? Explain its stock risk, "
        "compare its stock with the minimum threshold, and tell me what action "
        "I should consider."
    )
    answer, _context = answer_question(session, question)

    assert "**Stock risk — Cola 2L**" in answer
    assert "7 bottle" in answer
    assert "Risk: **HIGH**" in answer
    assert "**Stock status:** BELOW MINIMUM" in answer
    assert "**Minimum-threshold comparison:**" in answer
    assert "3 bottle below the minimum" in answer
    assert "**Recommended action:**" in answer
    assert "supplier availability and lead time" in answer
    assert "couldn't find an active product" not in answer.lower()
    assert "tell me what action i should consider" not in answer.lower()

def test_understanding_engine_recognizes_multiple_inventory_intents():
    question = (
        "Show inventory summary, "
        "list low-stock products, "
        "and summarize recent sales."
    )

    result = UnderstandingEngine().understand(question)

    assert result.status == "understood"

    assert result.intents == [
        "inventory_summary",
        "low_stock",
        "sales_summary",
    ]

    assert result.requires_clarification is False

def test_understanding_engine_rejects_unsupported_fragment():
    question = (
        "Show inventory summary "
        "and tell me a joke."
    )

    result = UnderstandingEngine().understand(question)

    assert result.status == "unsupported"