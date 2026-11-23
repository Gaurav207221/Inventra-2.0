"""This file is to find which product the user is talking about.
It uses the old messages of the Copilot conversation to understand it.
"""

import re
from typing import Any


FOLLOWUP_PATTERNS = (
    r"\bwhat about (?:it|its)\b",
    r"\bhow about (?:it|that|its)\b",
    r"\band its\b",
    r"\bits (?:risk|stock|price|details|information|sales|movement|history)\b",
    r"\bthat product\b",
    r"\bthis product\b",
    r"\bthe same product\b",
    r"\bhow about it\b",
    r"\b(?:sales|revenue|movement history) for (?:it|that product)\b",
)


_PRODUCT_FOLLOWUP_INTENTS = (
    (r"\b(?:sales|revenue|sold|selling)\b", "product_sales_history"),
    (r"\b(?:risk|reorder|restock|shortage)\b", "product_stock_risk"),
    (r"\b(?:movement|movements|stock history|history)\b", "stock_movements"),
    (r"\b(?:stock|quantity|price|details|information)\b", "product_info"),
)


def _is_product_followup(question: str) -> bool:
    """Return True when the question refers to a previously discussed product."""
    normalized = question.lower().strip()
    return any(re.search(pattern, normalized) for pattern in FOLLOWUP_PATTERNS)


def _get_product_followup_intent(question: str) -> str | None:
    """Identify the requested product domain without executing any operation."""
    normalized = question.lower().strip()
    for pattern, intent in _PRODUCT_FOLLOWUP_INTENTS:
        if re.search(pattern, normalized):
            return intent
    return None


def resolve_product_context(
    question: str,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a product reference without accessing the database.

    The optional ``followup_intent`` describes what the user is asking about;
    it does not execute a tool or authorize a database operation.
    """
    context = dict(context or {})

    result = {
        "status": "not_needed",
        "product": None,
        "sku": None,
        "matches": [],
        "followup_intent": None,
    }

    if not _is_product_followup(question):
        return result

    followup_intent = _get_product_followup_intent(question)

    # Pending ambiguity must take priority over an older product.
    pending_matches = context.get("pending_product_matches")
    if isinstance(pending_matches, list) and pending_matches:
        return {
            **result,
            "status": "ambiguous",
            "matches": pending_matches.copy(),
            "followup_intent": followup_intent,
        }

    product = context.get("last_product_query")
    sku = context.get("last_product_sku")

    if not product or not sku:
        return {
            **result,
            "status": "unresolved",
            "followup_intent": followup_intent,
        }

    return {
        **result,
        "status": "resolved",
        "product": product,
        "sku": sku,
        "followup_intent": followup_intent,
    }
