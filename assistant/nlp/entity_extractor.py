"""This file is for entity extraction in the NLP engine of Inventra.
It takes the product name, SKU and barcode out of the user's normal
text request.
Note: this file does not connect to database and does not run any tools.
"""

from __future__ import annotations

import re
from typing import Any

from ..intent_classifier import classify_intent
from .request_splitter import split_requests


IDENTIFIER_PATTERNS = {
    "sku": (
        r"\bsku\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9_-]{1,49})",
    ),
    "barcode": (
        r"\bbarcode\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9_-]{1,49})",
    ),
}


def _extract_identifiers(question: str) -> dict[str, list[str]]:
    """Extract explicitly labelled SKU and barcode values."""

    extracted = {
        "sku": [],
        "barcode": [],
    }

    for entity_type, patterns in IDENTIFIER_PATTERNS.items():
        for pattern in patterns:
            matches = re.findall(
                pattern,
                question,
                flags=re.IGNORECASE,
            )

            for value in matches:
                value = value.strip()

                if value and value not in extracted[entity_type]:
                    extracted[entity_type].append(value)

    return extracted


def extract_entities(
    question: str,
    provider: Any = None,
) -> dict[str, Any]:
    """Extract structured product entities from a question.

    Product names are obtained through the existing intent classifier.
    Explicit SKU and barcode labels are extracted independently.
    """

    if not isinstance(question, str) or not question.strip():
        return {}

    products = []

    # Split independent requests before classifying their entities.
    parts = split_requests(question.strip())

    for part in parts:
        try:
            classification = classify_intent(
                part,
                provider=provider,
            )
        except Exception:
            continue

        entity = classification.get("entity")

        if isinstance(entity, str) and entity.strip():
            product = entity.strip()

            if product not in products:
                products.append(product)

    identifiers = _extract_identifiers(question)

    entities = {}

    if len(products) == 1:
        entities["product"] = products[0]
    elif len(products) > 1:
        entities["products"] = products

    for entity_type, values in identifiers.items():
        if len(values) == 1:
            entities[entity_type] = values[0]
        elif len(values) > 1:
            entities[f"{entity_type}s"] = values

    return entities