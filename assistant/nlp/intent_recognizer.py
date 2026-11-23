"""Multi-intent recognition for Inventra NLP."""

from __future__ import annotations

import re
from typing import Any

from ..intent_classifier import classify_intent
from .schemas import validate_understanding_result
from .entity_extractor import extract_entities
from .request_splitter import split_requests


class IntentRecognizer:
    """Recognize one or more supported intents in a user request."""

    def __init__(self, provider: Any = None) -> None:
        self.provider = provider

    def recognize(self, question: str):
        """Return a validated multi-intent understanding result."""

        if not isinstance(question, str) or not question.strip():
            return validate_understanding_result({
                "status": "needs_clarification",
                "intents": [],
                "entities": {},
                "requires_clarification": True,
                "clarification_question": (
                    "What would you like to know about your inventory?"
                ),
                "confidence": 0.0,
            })

        parts = split_requests(question.strip())

        if not parts:
            return validate_understanding_result({
                "status": "needs_clarification",
                "intents": [],
                "entities": {},
                "requires_clarification": True,
                "clarification_question": (
                    "Could you rephrase your inventory question?"
                ),
                "confidence": 0.0,
            })

        recognized_intents = []
        products = []
        confidences = []

        for part in parts:
            try:
                classification = classify_intent(
                    part,
                    provider=self.provider,
                )
            except Exception:
                classification = {
                    "intent": "unsupported",
                    "entity": None,
                    "confidence": 0.0,
                }

            intent = classification.get("intent", "unsupported")

            # Do not silently discard an unrecognized part of a
            # compound request.
            if intent == "unsupported":
                return validate_understanding_result({
                    "status": "unsupported",
                    "intents": [],
                    "entities": {},
                    "requires_clarification": False,
                    "clarification_question": None,
                    "confidence": 0.0,
                })

            if intent not in recognized_intents:
                recognized_intents.append(intent)

            entity = classification.get("entity")

            if isinstance(entity, str) and entity.strip():
                product = entity.strip()

                if product not in products:
                    products.append(product)

            confidence = classification.get("confidence", 0.0)

            if (
                isinstance(confidence, (int, float))
                and not isinstance(confidence, bool)
                and 0.0 <= confidence <= 1.0
            ):
                confidences.append(float(confidence))

        entities = extract_entities(
            question,
            provider=self.provider,
        )
        average_confidence = (
            sum(confidences) / len(confidences)
            if confidences
            else 0.0
        )

        return validate_understanding_result({
            "status": "understood",
            "intents": recognized_intents,
            "entities": entities,
            "requires_clarification": False,
            "clarification_question": None,
            "confidence": average_confidence,
        })


def recognize_intents(
    question: str,
    provider: Any = None,
):
    """Convenience function for multi-intent recognition."""

    recognizer = IntentRecognizer(provider=provider)
    return recognizer.recognize(question)