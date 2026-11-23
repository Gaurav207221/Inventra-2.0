# safe intent classification for Inventra AI Copilot
# - check if the inventory question is supported
# - extract product name from normal text patterns
# - optionally use LLM provider for classification
# - validate model output, else fall back to deterministic classification
# - reject requests that change inventory
# no database access and no inventory operation here

from __future__ import annotations
import json
import re
from typing import Any

SUPPORTED_INTENTS = {
    "product_info",
    "product_stock_risk",
    "stock_movements",
    "inventory_summary",
    "low_stock",
    "out_of_stock",
    "inventory_by_category",
    "highest_stock",
    "sales_summary",
    "purchase_order_summary",
    "inventory_recommendations",
    "help",
    "unsupported",
}

FALLBACK_RESULT = {
    "intent": "unsupported",
    "entity": None,
    "confidence": 0.0,
}


INTENT_CLASSIFIER_PROMPT = """
You are the intent classifier for Inventra, an inventory management system.

Classify the user's request into exactly one supported intent.

Supported intents:
- product_info
- product_stock_risk
- stock_movements
- inventory_summary
- low_stock
- out_of_stock
- inventory_by_category
- highest_stock
- sales_summary
- purchase_order_summary
- inventory_recommendations
- help
- unsupported

Return only a JSON object:
{"intent": "...", "entity": null, "confidence": 0.0}

Rules:
1. Extract the product name or SKU when explicitly present.
2. Do not invent product names, SKUs, quantities, or database facts.
3. Requests to create, change, add, remove, receive, sell, or otherwise
   mutate inventory or purchase orders must be classified as unsupported.
4. Questions about an existing product's information or stock are product_info.
5. Questions about a product's stock risk are product_stock_risk.
6. Questions about stock movement history are stock_movements.
7. If the request is ambiguous or unsupported, return unsupported.
8. Confidence must be a number between 0 and 1.
"""


def _normalize(text: str) -> str:
    """Normalize text for phrase matching without removing product digits."""
    text = (text or "").lower().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def _result(
    intent: str,
    entity: str | None = None,
    confidence: float = 0.5,
) -> dict[str, Any]:
    """Create a consistently shaped classification result."""
    return {
        "intent": intent,
        "entity": entity,
        "confidence": confidence,
    }


def _is_mutation_request(question: str) -> bool:
    """Conservatively reject common inventory and purchasing mutations."""
    normalized = _normalize(question)

    # Match imperative/action phrases rather than rejecting every sentence
    # that happens to mention a word such as "create" or "update".
    mutation_patterns = (
        r"\b(?:add|increase|decrease|adjust|change|modify|update|set|"
        r"remove|delete|receive|sell|ship|dispatch|transfer|lower|"
        r"reduce|write off)\b.{0,100}\b(?:stock|inventory|quantity|"
        r"product|sku|item|units|purchase order|supplier|sale)\b",

        r"\b(?:stock|inventory|quantity|product|sku|item|units|"
        r"purchase order|supplier|sale)\b.{0,100}\b(?:add|increase|"
        r"decrease|adjust|change|modify|update|set|remove|delete|"
        r"receive|sell|ship|dispatch|transfer|lower|reduce|write off)\b",

        r"\b(?:create|place|submit|approve|cancel)\b.{0,100}\b"
        r"(?:purchase order|order|sale|shipment)\b",

        r"\b(?:create|place|submit|approve|cancel)\b.{0,100}\b"
        r"(?:for|to)\b.{0,50}\b(?:supplier|inventory|stock)\b",
    )

    return any(
        re.search(pattern, normalized)
        for pattern in mutation_patterns
    )

def _trim_instruction_suffix(entity: str) -> str:
    """Remove trailing instructions without splitting product names."""
    return re.split(
        r"\s+\band\b\s+(?="
        r"check|compare|explain|recommend|tell|show|"
        r"find|review|analyze|analyse|calculate|summarize|"
        r"summarise"
        r")\b",
        entity,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

def _extract_product_entity(question: str) -> str | None:
    """Extract a product phrase from common question patterns."""
    original = (question or "").strip()
    # Entity extraction should focus on the first question/sentence. Later
    # clauses may describe desired analysis or actions, not the product name.
    entity_question = re.split(r"[?!;]", original, maxsplit=1)[0]
    normalized = _normalize(entity_question)

    if not normalized:
        return None

    patterns = (
        # Product-specific status/risk questions may include more instructions
        # after the first sentence. Stop entity capture at punctuation.
        r"\b(?:what is|what's|whats|check|show|explain|tell me)\s+"
        r"(?:the\s+)?(?:current\s+)?(?:stock|inventory)\s+status\s+"
        r"(?:of|for)\s+(.+?)(?=[?.!,;]|$)",

        r"\b(?:what is|what's|whats)\s+(?:the\s+)?(?:current\s+)?"
        r"(?:stock|inventory)\s+(?:of|for)\s+(.+?)(?=[?.!,;]|$)",

        # "Tell me more about Cola 2L"
        r"\b(?:tell me more about|tell me about|more about|"
        r"information about|details about|details for|"
        r"info about|describe)\s+(.+)$",

        # "How much stock do we have for Pepsi?"
        r"\b(?:stock|quantity|inventory)\b"
        r"(?:\s+(?:level|do we have|do i have|is available|available))?"
        r"\s+(?:for|of)\s+(.+)$",

        r"\bhow much\s+(?:stock|quantity|inventory)\s+"
        r"(?:do we have|do i have|is available|available)\s+"
        r"(?:for|of)\s+(.+)$",

        # "Show movement history for Chocolate Bar 40g"
        r"\b(?:movement history|stock history|stock movements|"
        r"movement details)\s+(?:for|of)\s+(.+)$",

        # "Show stock risk for Toothpaste 150g"
        r"\b(?:stock risk|inventory risk|risk)\s+(?:for|of)\s+(.+)$",

        # "What is the stock risk for Toothpaste 150g?"
        r"\b(?:what is|show|check|get|find|explain)\s+"
        r"(?:the\s+)?(?:stock risk|inventory risk|risk)\s+"
        r"(?:for|of)\s+(.+)$",

        # "Find product Cola 2L"
        r"\b(?:find|search for|look up|get details for|"
        r"show details for|show me)\s+(?:the\s+)?"
        r"(?:product\s+)?(.+)$",
    )

    for pattern in patterns:
        match = re.search(pattern, normalized)

        if not match:
            continue

        entity = _trim_instruction_suffix(match.group(1).strip())
        entity = re.sub(
            r"\b(?:please|thanks|thank you)\b$",
            "",
            entity,
        ).strip()

        if entity:
            # Use the normalized entity consistently. Database tools should
            # perform authoritative product matching later.
            return entity

    return None


def _extract_entity_from_question(question: str) -> str | None:
# keep product name same as user typed (spelling and punctuation not changed)
    original = (question or "").strip()

    # These patterns operate on the original question so names such as
    # "Coca-Cola 2L" keep their hyphen and can match the database accurately.
    original_patterns = (
        r"\b(?:what is|what's|whats|show|check|get|find|explain)\s+"
        r"(?:the\s+)?(?:current\s+)?(?:stock risk|inventory risk|risk)\s+"
        r"(?:for|of)\s+(.+?)[?.!]*$",
        r"\bhow much of\s+(.+?)\s+(?:do we have|do i have|do we currently have|is available)[?.!]*$",
        r"\b(?:is|are)\s+(.+?)\s+(?:at risk of running out|at risk|likely to run out)[?.!]*$",
    )
    for pattern in original_patterns:
        match = re.search(pattern, original, flags=re.IGNORECASE)
        if match:
            entity = match.group(1).strip().strip(" ?.!,'\"")
            entity = _trim_instruction_suffix(entity)

            if entity:
                return entity
    normalized_entity = _extract_product_entity(question)

    if not normalized_entity:
        return None

    # Find the extracted phrase case-insensitively in the original question.
    normalized_pattern = re.escape(normalized_entity).replace(
        r"\ ",
        r"[\s_-]+",
    )

    match = re.search(
        normalized_pattern,
        original,
        flags=re.IGNORECASE,
    )

    if match:
        return original[match.start():match.end()].strip()

    return normalized_entity


def _extract_json_object(response: Any) -> dict[str, Any] | None:
    """Parse a JSON object without trusting its contents."""
    if not isinstance(response, str):
        return None

    try:
        parsed = json.loads(response.strip())
    except (json.JSONDecodeError, TypeError):
        return None

    return parsed if isinstance(parsed, dict) else None


def validate_classification(
    result: dict[str, Any] | None,
) -> dict[str, Any]:
# validate classifier output (structure + values), reject if wrong
    if not isinstance(result, dict):
        return dict(FALLBACK_RESULT)

    intent = result.get("intent")
    entity = result.get("entity")
    confidence = result.get("confidence")

    if not isinstance(intent, str) or intent not in SUPPORTED_INTENTS:
        return dict(FALLBACK_RESULT)

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= confidence <= 1.0
    ):
        return dict(FALLBACK_RESULT)

    if entity is not None:
        if not isinstance(entity, str) or not entity.strip():
            return dict(FALLBACK_RESULT)

        entity = entity.strip()

        if len(entity) > 150:
            return dict(FALLBACK_RESULT)

    return _result(intent, entity, float(confidence))


def _classify_question_locally(question: str) -> dict[str, Any]:
    """Classify a question using safe deterministic patterns."""
    normalized = _normalize(question)

    if not normalized or _is_mutation_request(question):
        return dict(FALLBACK_RESULT)

    entity = _extract_entity_from_question(question)

    # Product-specific intents must be checked before broad inventory intents.
    if any(term in normalized for term in (
        "movement history",
        "stock history",
        "stock movements",
        "movement details",
        "stock activity",
        "inventory activity",
        "recent stock activity",
        "recent inventory activity",
    )):
        return _result(
            "stock_movements",
            entity,
            0.85 if entity else 0.65,
        )

    if any(term in normalized for term in (
        "stock risk",
        "inventory risk",
        "risk score",
        "risk level",
    )) or (entity and any(term in normalized for term in (
        "at risk", "risk of running out", "likely to run out",
    ))):
        return _result(
            "product_stock_risk",
            entity,
            0.85 if entity else 0.65,
        )

    # Greetings take the conversational response path and do not plan tools.
    if normalized in {
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "how are you", "thanks", "thank you",
    }:
        return _result("help", confidence=0.95)

    if any(term in normalized for term in (
        "help",
        "what can you do",
        "examples",
        "how can you help",
    )):
        return _result("help", confidence=0.9)

    if any(term in normalized for term in (
        "restock first",
        "reorder first",
        "inventory action plan",
        "inventory recommendations",
        "what should i order",
        "what needs attention",
        "which items need restocking",
        "which products need restocking",
    )):
        return _result("inventory_recommendations", confidence=0.85)

    if any(term in normalized for term in (
        "out of stock",
        "zero stock",
        "no stock",
        "zero units left",
        "completely run out",
        "completely out of stock",
        "run out of stock",
        "have run out",
        "zero units",
        "no units left",
        "no units remaining",
        "zero quantity",
        "nothing left in stock",
        "which products have no stock",
        "which items have no stock",
    )):
        return _result("out_of_stock", confidence=0.85)

    if any(term in normalized for term in (
        "low stock",
        "running low",
        "almost finished",
        "nearly finished",
        "running out",
        "almost out of stock",
        "nearly out of stock",
        "below minimum",
        "need restock",
        "reorder list",
        "products are running low",
        "items need restocking",
        "items need restock",
        "products need restocking",
        "stock is low",
    )):
        return _result("low_stock", confidence=0.85)

    if any(term in normalized for term in (
        "by category",
        "category breakdown",
        "category summary",
        "inventory by category",
    )):
        return _result("inventory_by_category", confidence=0.85)

    if any(term in normalized for term in (
        "highest stock",
        "most stock",
        "highest quantity",
        "most units",
        "largest stock",
    )):
        return _result("highest_stock", confidence=0.85)

    if any(term in normalized for term in (
        "sales summary",
        "sales report",
        "summarize sales",
        "summarise sales",
        "summarize recent sales",
        "summarise recent sales",
        "recent sales",
        "sales activity",
        "sales performance",
        "total sales",
        "quantity sold",
        "completed sales",
        "revenue",
    )):
        return _result("sales_summary", confidence=0.85)

    if any(term in normalized for term in (
        "purchase order",
        "purchase orders",
        "po status",
    )):
        return _result("purchase_order_summary", confidence=0.85)

    if any(term in normalized for term in (
        "inventory summary",
        "stock summary",
        "inventory overview",
        "overall inventory",
        "stock overview",
        "quick stock overview",
        "how many items",
        "how many products",
        "total items",
        "total products",
        "item count",
        "product count",
    )):
        return _result("inventory_summary", confidence=0.85)

    # Product information is the last broad category, so it cannot
    # accidentally override a more specific intent.
    if entity and any(term in normalized for term in (
        "tell me more about",
        "tell me about",
        "more about",
        "information about",
        "details about",
        "details for",
        "info about",
        "describe",
        "how much stock",
        "how much of",
        "stock for",
        "stock of",
        "stock status",
        "inventory status",
        "current stock status",
        "current inventory status",
        "quantity for",
        "quantity of",
        "inventory for",
        "inventory of",
        "find product",
        "search for",
        "look up",
        "show me",
    )):
        return _result("product_info", entity, 0.8)

    return dict(FALLBACK_RESULT)


def classify_deterministically(question: str) -> dict[str, Any]:
    """Public offline classifier used when no model is available."""
    return _classify_question_locally(question)


def classify_with_model(
    question: str,
    provider: Any,
) -> dict[str, Any]:
    """Classify with a provider, validating its result and failing safely."""
    question = (question or "").strip()

    if not question or _is_mutation_request(question):
        return dict(FALLBACK_RESULT)

    local_result = classify_deterministically(question)

    if provider is None:
        return local_result

    # When the local classifier already recognizes a mutation or a clear
    # supported intent, prefer the deterministic result for predictable
    # behavior. Use the model only for locally unsupported questions.
    if local_result["intent"] != "unsupported":
        return local_result

    messages = [
        {"role": "system", "content": INTENT_CLASSIFIER_PROMPT},
        {"role": "user", "content": question},
    ]

    try:
        response = provider.generate(messages)
        parsed = _extract_json_object(response)
        result = validate_classification(parsed)

        # A model may not turn an unrecognized question into a supported
        # intent unless its response is structurally valid.
        if result["intent"] == "unsupported":
            return dict(FALLBACK_RESULT)

        return result

    except Exception:
        return local_result


def classify_intent(
    question: str,
    provider: Any = None,
) -> dict[str, Any]:
    """Public entry point for intent classification."""
    return classify_with_model(question, provider)