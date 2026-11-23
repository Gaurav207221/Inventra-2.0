# single-pass request interpretation for Inventra inventory graph (additive, nothing old is changed)
# approved tool planner is the main authority for executable requests
# intent and entity data come from its validated plan (no second interpretation)
# intent classification is only a fallback for non-executable requests (like help)
# existing graph nodes not changed, integration will be a separate change
from __future__ import annotations
from typing import Any, Callable

_TOOL_INTENTS = {
    "find_product": "product_info",
    "get_product_stock_risk": "product_stock_risk",
    "get_product_movements": "stock_movements",
    "get_product_sales_history": "product_sales_history",
    "get_sales_summary": "sales_summary",
    "get_purchase_order_summary": "purchase_order_summary",
    "get_inventory_summary": "inventory_summary",
    "list_low_stock": "low_stock",
}

def _classification_from_plan(plan: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive safe, descriptive metadata from an already validated tool plan."""
    first = plan[0]
    tool_name = first["tool_name"]
    arguments = first["arguments"]
    entity = arguments.get("query") if isinstance(arguments, dict) else None
    if not isinstance(entity, str) or not entity.strip():
        entity = None
    return {
        "intent": _TOOL_INTENTS.get(tool_name, "inventory_query"),
        "entity": entity.strip() if entity else None,
        "confidence": 1.0,
        "source": "approved_tool_plan",
    }

def interpret_inventory_request_once(
    state: dict[str, Any],
    *,
    build_tool_plan: Callable[[str], dict[str, Any]],
    classify_intent: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
# interpret once for executable requests, return graph-compatible state
# successful plan is stored directly (next step doesn't call planner again)
# classifier fallback only when planner found no executable tool (mostly help)
# blocked or planner-error result is never overridden by classification
    question = state.get("question")
    if not isinstance(question, str) or not question.strip():
        message = "Please enter a valid question."
        return {
            "request_valid": False,
            "classification": {"intent": "unsupported", "entity": None, "confidence": 0.0},
            "intent": "unsupported", "entity": None, "confidence": 0.0,
            "plan_result": {"status": "error", "plan": [], "message": message},
            "tool_plan": [], "status": "error", "error_message": message,
        }

    question = question.strip()
    try:
        plan_result = build_tool_plan(question)
    except Exception:
        plan_result = None

    if not isinstance(plan_result, dict):
        message = "The request could not be interpreted safely. Please try rephrasing it."
        return {
            "request_valid": True,
            "classification": {"intent": "unsupported", "entity": None, "confidence": 0.0},
            "intent": "unsupported", "entity": None, "confidence": 0.0,
            "plan_result": {"status": "error", "plan": [], "message": message},
            "tool_plan": [], "status": "error", "error_message": message,
        }

    planner_status = plan_result.get("status")
    if planner_status == "success":
        plan = plan_result.get("plan")
        valid = (
            isinstance(plan, list) and bool(plan)
            and all(
                isinstance(step, dict)
                and isinstance(step.get("tool_name"), str)
                and bool(step["tool_name"].strip())
                and isinstance(step.get("arguments"), dict)
                for step in plan
            )
        )
        if not valid:
            message = "The approved tool planner returned an invalid plan."
            return {
                "request_valid": True,
                "classification": {"intent": "unsupported", "entity": None, "confidence": 0.0},
                "intent": "unsupported", "entity": None, "confidence": 0.0,
                "plan_result": {"status": "error", "plan": [], "message": message},
                "tool_plan": [], "status": "error", "error_message": message,
            }
        classification = _classification_from_plan(plan)
        return {
            "request_valid": True,
            "classification": classification,
            "intent": classification["intent"],
            "entity": classification["entity"],
            "confidence": classification["confidence"],
            "plan_result": plan_result,
            "tool_plan": plan,
            "status": "planned",
            "error_message": None,
        }

    # Preserve security outcomes. A classifier must never turn a blocked
    # mutation request or planner failure into an executable request.
    if planner_status in {"blocked", "error"}:
        message = plan_result.get("message")
        return {
            "request_valid": True,
            "classification": {"intent": "unsupported", "entity": None, "confidence": 0.0},
            "intent": "unsupported", "entity": None, "confidence": 0.0,
            "plan_result": {"status": planner_status, "plan": [], "message": message},
            "tool_plan": [], "status": planner_status,
            "error_message": message if isinstance(message, str) else "The request could not be routed.",
        }

    try:
        classified = classify_intent(question)
    except Exception:
        classified = {}
    if not isinstance(classified, dict):
        classified = {}
    intent = classified.get("intent", "unsupported")
    entity = classified.get("entity")
    confidence = classified.get("confidence", 0.0)
    if not isinstance(intent, str):
        intent = "unsupported"
    if not isinstance(entity, str) or not entity.strip():
        entity = None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        confidence = 0.0
    classification = {
        "intent": intent,
        "entity": entity.strip() if entity else None,
        "confidence": float(confidence),
        "source": "classifier_fallback",
    }
    return {
        "request_valid": True,
        "classification": classification,
        "intent": intent,
        "entity": classification["entity"],
        "confidence": classification["confidence"],
        "plan_result": plan_result,
        "tool_plan": [],
        "status": "help" if intent == "help" else "unsupported",
        "error_message": plan_result.get("message") if isinstance(plan_result.get("message"), str) else None,
    }
