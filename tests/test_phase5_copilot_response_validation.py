"""Phase 5 regression tests for semantic grounding of LLM paraphrases."""

import pytest

from assistant.copilot_service import _llm_answer_preserves_verified_facts


VERIFIED_HIGH_RISK = (
    "**Stock risk — Cola 2L**\\n\\n"
    "- SKU: `COLA-2L`\\n"
    "- Current stock: **7 bottle**\\n"
    "- Minimum / maximum: **10 / 100**\\n"
    "- Stock above minimum: **-3 bottle**\\n"
    "- Risk: **HIGH**\\n"
    "- Reason: Current stock is at or below the configured minimum.\\n"
    "- Suggested next step: Review replenishment."
)


def test_accepts_grounded_stock_risk_paraphrase():
    generated = (
        "Cola 2L (SKU `COLA-2L`) has 7 bottles, below its minimum of 10. "
        "Its risk is HIGH, so review replenishment."
    )
    assert _llm_answer_preserves_verified_facts(VERIFIED_HIGH_RISK, generated)


def test_rejects_changed_stock_risk_label():
    generated = (
        "Cola 2L (SKU `COLA-2L`) has 7 bottles and its risk is NORMAL."
    )
    assert not _llm_answer_preserves_verified_facts(VERIFIED_HIGH_RISK, generated)


def test_rejects_semantically_contradictory_healthy_stock_claim():
    generated = (
        "Cola 2L (SKU `COLA-2L`) has 7 bottles. Risk is HIGH, "
        "but it has a healthy stock position and no restocking is needed."
    )
    assert not _llm_answer_preserves_verified_facts(VERIFIED_HIGH_RISK, generated)


def test_rejects_changed_product_name_even_when_sku_is_preserved():
    generated = (
        "Pepsi 2L (SKU `COLA-2L`) has 7 bottles and HIGH risk."
    )
    assert not _llm_answer_preserves_verified_facts(VERIFIED_HIGH_RISK, generated)


def test_rejects_omitted_risk_label():
    generated = "Cola 2L (SKU `COLA-2L`) has 7 bottles and needs replenishment."
    assert not _llm_answer_preserves_verified_facts(VERIFIED_HIGH_RISK, generated)


@pytest.mark.parametrize("risk_label", ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL", "EXCESS"])
def test_risk_label_matching_is_case_insensitive(risk_label):
    verified = f"Stock risk — Sample\\n- Risk: **{risk_label}**"
    generated = f"Sample has {risk_label.lower()} risk."
    assert _llm_answer_preserves_verified_facts(verified, generated)
