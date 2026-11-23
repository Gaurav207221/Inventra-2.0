"""
This file is for finding ambiguity in the NLP result of Inventra.
If the system is not sure what user mean, we detect it here.
"""

from __future__ import annotations

from .schemas import (
    UnderstandingResult,
    validate_understanding_result,
)


PRODUCT_SPECIFIC_INTENTS = {
    "product_info",
    "product_stock_risk",
    "stock_movements",
    "product_sales_history",
}


def _has_product_reference(entities: dict) -> bool:
    """Check whether a product name or identifier is available."""

    if any(
        isinstance(entities.get(key), str)
        and bool(entities[key].strip())
        for key in ("product", "sku", "barcode")
    ):
        return True

    resolution = entities.get("context_resolution", {})

    if not isinstance(resolution, dict):
        return False

    if resolution.get("status") != "resolved":
        return False

    return any(
        isinstance(resolution.get(key), str)
        and bool(resolution[key].strip())
        for key in ("product", "sku")
    )


def _build_ambiguity_question(context_resolution: dict) -> str:
    """Build a clarification question from context resolution."""
    status = context_resolution.get("status")

    if status == "ambiguous":
        matches = context_resolution.get("matches", [])

        options = [
            match.get("sku")
            for match in matches
            if isinstance(match, dict) and match.get("sku")
        ]

        if options:
            return (
                "Which product do you mean? Please select a SKU: "
                + ", ".join(options)
            )

        return "Which product are you referring to? Please provide its SKU."

    return (
        "Which product are you referring to? "
        "Please provide its name or SKU."
    )


def detect_ambiguity(
    result: UnderstandingResult,
    context_resolution: dict | None = None,
) -> UnderstandingResult:
    """Detect missing or ambiguous product references."""

    if not isinstance(result, UnderstandingResult):
        raise ValueError("Expected an UnderstandingResult.")

    data = result.to_dict()
    entities = data["entities"]

    resolution = context_resolution or entities.get(
        "context_resolution",
        {},
    )

    if not isinstance(resolution, dict):
        resolution = {}

    resolution_status = resolution.get("status")

    if resolution_status in {"unresolved", "ambiguous"}:
        data["status"] = "needs_clarification"
        data["requires_clarification"] = True
        data["clarification_question"] = (
            _build_ambiguity_question(resolution)
        )

    elif (
        any(intent in PRODUCT_SPECIFIC_INTENTS for intent in data["intents"])
        and not _has_product_reference(entities)
    ):
        data["status"] = "needs_clarification"
        data["requires_clarification"] = True
        data["clarification_question"] = (
            "Which product are you referring to? "
            "Please provide its name or SKU."
        )

    return validate_understanding_result(data)