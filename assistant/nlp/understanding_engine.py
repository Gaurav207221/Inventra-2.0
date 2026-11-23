"""This is the main NLP understanding engine of Inventra.
It reads the user's text and finds out what the user wants to do."""
import re

from .schemas import validate_understanding_result
from typing import Any

from .intent_recognizer import recognize_intents
from .context_resolver import resolve_product_context
from .ambiguity_detector import detect_ambiguity

class UnderstandingEngine:
    """This function converts the user's normal text request into a structured format.
    Other parts of the app can then use this result easily."""

    def __init__(self, provider: Any = None) -> None:
        self.provider = provider

    def understand(
        self,
        question: str,
        context: dict[str, Any] | None = None,
    ):
        """understand user request + handle unclear meaning (ambiguity)"""

        result = recognize_intents(
            question,
            provider=self.provider,
        )

        context_resolution = resolve_product_context(
            question,
            context,
        )
        #  handle follow-up question using old chat context (when product is clear)
        if (
            result.status == "unsupported"
            and context_resolution["status"] == "resolved"
        ):
            # resolver finds which product domain user is asking about.
            # we use that intent here, so follow-ups from other domains (like sales)
            # also get the same product context.
            followup_intent = context_resolution.get("followup_intent")

            if followup_intent in {
                "product_info",
                "product_stock_risk",
                "stock_movements",
                "product_sales_history",
            }:
                result = validate_understanding_result({
                    "status": "understood",
                    "intents": [followup_intent],
                    "entities": {},
                    "requires_clarification": False,
                    "clarification_question": None,
                    "confidence": 0.85,
                })

        if context is not None or context_resolution["status"] != "not_needed":
            result.entities["context_resolution"] = context_resolution

        result = detect_ambiguity(
            result,
            context_resolution=context_resolution,
        )

        return result

def understand_question(
    question: str,
    provider: Any = None,
    context: dict[str, Any] | None = None,
):
    """This is a small helper function to understand the user's question.
    It makes the call easy, so we don't need to write the full setup every time."""

    engine = UnderstandingEngine(provider=provider)

    return engine.understand(
        question,
        context=context,
    )