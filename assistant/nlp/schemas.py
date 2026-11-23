"""This file has the schemas (data structure) for the NLP understanding engine of Inventra.
It defines in what format the NLP result is stored and passed to other parts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SUPPORTED_INTENTS = frozenset({
    "product_info",
    "product_stock_risk",
    "stock_movements",
    "product_sales_history",
    "inventory_summary",
    "low_stock",
    "out_of_stock",
    "inventory_by_category",
    "highest_stock",
    "sales_summary",
    "purchase_order_summary",
    "inventory_recommendations",
    "help",
})

VALID_STATUSES = frozenset({
    "understood",
    "needs_clarification",
    "unsupported",
})


@dataclass
class UnderstandingResult:
    """This class stores the final meaning of the user's request after checking it.
        It tells what the user wants, and the values are validated before use."""

    status: str
    intents: list[str] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    requires_clarification: bool = False
    clarification_question: str | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return asdict(self)


def validate_understanding_result(
    data: Any,
) -> UnderstandingResult:
    """This function checks the NLP output before the app uses it.
    If the format or values are wrong, we catch it here."""

    if not isinstance(data, dict):
        raise ValueError("Understanding result must be a dictionary.")

    status = data.get("status")
    intents = data.get("intents", [])
    entities = data.get("entities", {})
    requires_clarification = data.get(
        "requires_clarification",
        False,
    )
    clarification_question = data.get("clarification_question")
    confidence = data.get("confidence")

    if status not in VALID_STATUSES:
        raise ValueError("Invalid understanding status.")

    if not isinstance(intents, list):
        raise ValueError("Intents must be a list.")

    if any(
        not isinstance(intent, str)
        or intent not in SUPPORTED_INTENTS
        for intent in intents
    ):
        raise ValueError("One or more unsupported intents were returned.")

    if len(intents) != len(set(intents)):
        raise ValueError("Duplicate intents are not allowed.")

    if not isinstance(entities, dict):
        raise ValueError("Entities must be a dictionary.")

    if not isinstance(requires_clarification, bool):
        raise ValueError("requires_clarification must be a boolean.")

    if clarification_question is not None:
        if (
            not isinstance(clarification_question, str)
            or not clarification_question.strip()
            or len(clarification_question) > 500
        ):
            raise ValueError("Invalid clarification question.")

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= confidence <= 1.0
    ):
        raise ValueError("Confidence must be between 0 and 1.")

    if requires_clarification and not clarification_question:
        raise ValueError(
            "A clarification question is required when clarification is needed."
        )

    if status == "needs_clarification" and not requires_clarification:
        raise ValueError(
            "needs_clarification status requires clarification."
        )

    if status == "unsupported" and intents:
        raise ValueError(
            "Unsupported requests cannot contain executable intents."
        )

    return UnderstandingResult(
        status=status,
        intents=intents.copy(),
        entities=entities.copy(),
        requires_clarification=requires_clarification,
        clarification_question=clarification_question,
        confidence=float(confidence),
    )