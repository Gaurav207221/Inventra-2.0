# controlled read-only tool routing for Inventra Copilot
# - map supported inventory questions to approved LangChain tools
# - extract + validate basic product-query arguments
# - run tools only through approved registry
# - return structured result for response formatting
# no arbitrary SQL, no inventory changes

import re
from typing import Any
from assistant.Security.tool_execution import invoke_authorized_tool
from assistant.tool_registry import get_inventory_tool_map
from assistant.graph_execution_policy import MAX_TOOL_CALLS_PER_REQUEST
from assistant.tool_policy import validate_tool_arguments as _shared_validate_tool_arguments

# 1. Normalize user questions
def _normalize(text: str) -> str:
    """Normalize text for predictable intent matching."""
    text = (text or "").lower().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()

# 2. Safety guard
def _is_mutation_request(question: str) -> bool:
    """Reject obvious requests to change operational records."""

    text = _normalize(question)

    phrases = (
        "receive stock",
        "receive inventory",
        "adjust stock",
        "adjust inventory",
        "update stock",
        "change stock",
        "increase stock",
        "decrease stock",
        "add stock",
        "remove stock",
        "delete product",
        "create product",
        "add product",
        "create purchase order",
        "place purchase order",
        "approve purchase order",
        "cancel purchase order",
        "record sale",
        "complete sale",
        "transfer stock",
        "transfer inventory",
        "write off stock",
    )

    if any(phrase in text for phrase in phrases):
        return True

    mutation_verbs = (
        "change",
        "update",
        "adjust",
        "increase",
        "decrease",
        "add",
        "remove",
        "delete",
        "create",
        "receive",
        "transfer",
        "approve",
        "cancel",
        "record",
    )

    operational_terms = (
        "stock",
        "inventory",
        "product",
        "quantity",
        "purchase order",
        "supplier",
        "sale",
    )

    has_verb = any(
        re.search(rf"\b{re.escape(word)}\b", text)
        for word in mutation_verbs
    )

    has_target = any(
        term in text for term in operational_terms
    )

    return has_verb and has_target

# 3. Extract product identifiers
def _extract_product_query(question: str) -> str | None:
    """Extract a product name, SKU, or barcode from common questions."""

    text = (question or "").strip().rstrip(" ?.!,'\"")

    patterns = (
        # Movement history questions
        r"(?:show|get|display)\s+(?:the\s+)?"
        r"(?:recent\s+)?(?:stock\s+)?movement\s+history\s+"
        r"(?:for|of)\s+(.+)",

        r"(?:show|get|display)\s+(?:the\s+)?"
        r"(?:recent\s+)?movements\s+(?:for|of)\s+(.+)",

        r"(?:show|get|display)\s+(?:the\s+)?"
        r"stock\s+history\s+(?:for|of)\s+(.+)",

        # Product-specific stock-risk questions.
        r"(?:what\s+is|what's|whats|check|show|get|find|explain)\s+"
        r"(?:the\s+)?(?:current\s+)?"
        r"(?:stock\s+risk|inventory\s+risk|risk)\s+(?:of|for)\s+(.+)",

        # Stock questions
        r"(?:what\s+is|what's|whats|check|show)\s+"
        r"(?:the\s+)?(?:current\s+)?"
        r"(?:stock|inventory|quantity)\s+(?:of|for)\s+(.+)",

        r"how\s+much\s+of\s+(.+?)\s+"
        r"(?:do\s+we\s+have|do\s+i\s+have|is\s+available)",

        # Explicit product lookup
        r"(?:find|search\s+for|look\s+up|show\s+me)\s+"
        r"(?:the\s+)?(?:product\s+)?(.+)",

        r"(?:tell\s+me\s+everything\s+about|tell\s+me\s+all\s+about|"
        r"tell\s+me\s+about|give\s+me\s+details\s+on|"
        r"provide\s+details\s+on)\s+(.+)",

        # Explicit SKU or barcode
        r"(?:sku|barcode)\s*[:#]?\s*(.+)",
    )

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)

        if match:
            query = match.group(1).strip(" ?.!,'\"")

            # Prevent an empty or excessively long model/tool argument.
            if query and len(query) <= 150:
                return query

    return None


def _validate_tool_arguments(tool_name: str, arguments: Any) -> tuple[bool, str | None]:
    """Compatibility wrapper around the centralized tool policy."""
    return _shared_validate_tool_arguments(tool_name, arguments)


def _split_compound_question(question: str) -> list[str]:
    """Split independent requests without breaking product names."""

    # Split clear punctuation-based boundaries first.
    punctuation_parts = re.split(r"[;,]+|\?(?=\s|$)", question)

    # Split 'and' only when followed by a recognizable new request.
    request_start = (
        r"show|check|compare|explain|tell me|find|search|"
        r"get|list|give me|summarize|summarise|"
        r"low[\s-]+stock|out of stock|"
        r"sales summary|sales report|"
        r"inventory summary|stock summary|"
        r"inventory overview|stock overview|"
        r"purchase orders?|stock risk|inventory risk"
    )

    parts = []

    for part in punctuation_parts:
        parts.extend(
            re.split(
                rf"\band\b(?=\s+(?:{request_start})\b)",
                part,
                flags=re.IGNORECASE,
            )
        )

    return [
        part.strip(" ,;:.!?")
        for part in parts
        if part.strip(" ,;:.!?")
    ]

# 4. Determine the approved tool
def _select_tool(question: str) -> tuple[str, dict[str, Any]] | None:
    """Return a registered tool name and arguments, without executing it."""

    text = _normalize(question)

    if not text:
        return None

    # Movement history needs a product identifier.
    asks_movements = any(
        term in text
        for term in (
            "movement history",
            "stock history",
            "stock movements",
            "recent movements",
            "inventory movements",
        )
    )

    if asks_movements:
        query = _extract_product_query(question)

        if query:
            limit_match = re.search(r"\b(?:limit|last|top)\s+(-?\d+)\b", text)
            limit = int(limit_match.group(1)) if limit_match else 8

            # Do not accidentally include the limit instruction in the product
            # identifier (e.g. "Coca-Cola limit 3").
            if limit_match:
                query = re.sub(
                    r"\s+\b(?:limit|last|top)\s+-?\d+\b.*$",
                    "",
                    query,
                    flags=re.IGNORECASE,
                ).strip(" ?.!,'\"")

            return "get_product_movements", {
                "query": query,
                "limit": limit,
            }

        return None

    # Product-specific sales history
    product_sales_patterns = (
        r"(?:show|get|find|display|tell me)\s+"
        r"(?:the\s+)?(?:recent\s+)?sales\s+(?:for|of)\s+(.+)",

        r"(?:recent\s+)?sales\s+(?:for|of)\s+(.+)",

        r"(?:show|get|find|display)\s+"
        r"(?:the\s+)?(?:sales\s+)?history\s+(?:for|of)\s+(.+)",
    )

    for pattern in product_sales_patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)

        if match:
            query = match.group(1).strip(" ?.!,'\"")
            limit_match = re.search(
                r"\b(?:limit|last|top)\s+(\d+)\b",
                query,
                flags=re.IGNORECASE,
            )

            limit = int(limit_match.group(1)) if limit_match else 5

            if limit_match:
                query = re.sub(
                    r"\s+\b(?:limit|last|top)\s+\d+\b.*$",
                    "",
                    query,
                    flags=re.IGNORECASE,
                ).strip(" ?.!,'\"")

            return "get_product_sales_history", {
                "query": query,
                "limit": limit,
            }

    # Sales summary
    if any(
        term in text
        for term in (
            "sales summary",
            "sales report",
            "summarize sales",
            "recent sales",
            "summarize their sales",
            "sales activity",
            "sales performance",
            "total sales",
            "revenue",
            "quantity sold",
            "completed sales",
        )
    ):
        return "get_sales_summary", {}

    # Purchase order summary
    if any(
        term in text
        for term in (
            "purchase order",
            "purchase orders",
            "po status",
            "supplier order status",
        )
    ):
        return "get_purchase_order_summary", {}

    # Out-of-stock questions use the inventory summary tool as the single
    # source of truth. It includes product names and treats a missing inventory
    # row as zero stock.
    if any(term in text for term in (
        "out of stock", "zero stock", "no stock", "zero units",
        "no units left", "no units remaining", "zero quantity",
        "nothing left in stock", "stock is zero",
    )):
        return "get_inventory_summary", {}

    # Inventory summary
    if any(
        term in text
        for term in (
            "inventory summary",
            "stock summary",
            "inventory overview",
            "summary of the current inventory",
            "summarize my inventory",
            "overall inventory",
            "total stock value",
        )
    ):
        return "get_inventory_summary", {}


    # Low-stock list
    low_stock_phrases = (
        "low stock",
        "below minimum",
        "below their minimum",
        "products running low",
        "items running low",
        "need restocking",
        "need restock",
        "reorder list",
        "running low on stock",
        "running low on inventory",
        "stock is low",
        "stock levels are low",
        "products are low on stock",
        "items are low on stock",
        "which products are low",
        "which items are low",
        "low inventory",
        "below their configured minimum",
        "configured minimum stock levels",
        "below minimum stock levels",
        "at or below minimum",
        "need replenishment",
    )

    if any(phrase in text for phrase in low_stock_phrases):
        return "list_low_stock", {}



    # Inventory-wide stock risk
    asks_inventory_risk = any(
        term in text
        for term in (
            "inventory risk",
            "stock risk",
            "risky products",
            "products at risk",
            "which products are at risk",
            "risk across inventory",
        )
    )

    if asks_inventory_risk:
        product_query = _extract_product_query(question)
        if product_query:
            return "get_product_stock_risk", {"query": product_query}
        return "get_product_stock_risk", {}

    # General product lookup
    query = _extract_product_query(question)

    if query:
        return "find_product", {"query": query}

    # No confident match: caller may use existing deterministic routing.
    return None

def build_tool_plan(
    question: str,
    max_tool_calls: int = 7,
) -> dict[str, Any]:
    """
    Build a plan from approved tool selections.

    Planning does not execute tools or modify inventory.
    """

    if question is None:
        question = ""
    elif not isinstance(question, str):
        return {
            "status": "error",
            "plan": [],
            "message": "Question must be provided as text.",
        }
    else:
        question = question.strip()

    if not question:
        return {
            "status": "unsupported",
            "plan": [],
            "message": "Please enter a question.",
        }

    if _is_mutation_request(question):
        return {
            "status": "blocked",
            "plan": [],
            "message": (
                "Inventory changes are not permitted through "
                "the read-only tool router."
            ),
        }

    if (
        not isinstance(max_tool_calls, int)
        or isinstance(max_tool_calls, bool)
        or not 1 <= max_tool_calls <= 7
    ):
        return {
            "status": "error",
            "plan": [],
            "message": "max_tool_calls must be between 1 and 7.",
        }

    try:
        selections = _select_tools(question)
    except Exception:
        # Routing failures should be safe and actionable without exposing
        # implementation details or preventing the existing Copilot fallback.
        return {
            "status": "error",
            "plan": [],
            "message": "The question could not be routed safely. Please rephrase it.",
        }

    if not selections:
        normalized = _normalize(question)
        asks_movements = any(
            term in normalized
            for term in (
                "movement history", "stock history", "stock movements",
                "recent movements", "inventory movements",
            )
        )
        if asks_movements and not _extract_product_query(question):
            return {
                "status": "error",
                "plan": [],
                "message": (
                    "Please provide a product name, SKU, or barcode for movement history. "
                    "Product queries must be 150 characters or fewer."
                ),
            }
        return {
            "status": "unsupported",
            "plan": [],
            "message": (
                "No approved tool matched this question confidently."
            ),
        }

    for tool_name, arguments in selections:
        valid, validation_message = _validate_tool_arguments(tool_name, arguments)
        if not valid:
            return {
                "status": "error",
                "plan": [],
                "message": validation_message or "Tool arguments are invalid.",
            }

    if len(selections) > max_tool_calls:
        return {
            "status": "error",
            "plan": [],
            "message": (
                f"The request requires {len(selections)} tool calls, "
                f"exceeding the limit of {max_tool_calls}."
            ),
        }

    plan = [
        {
            "tool_name": tool_name,
            "arguments": arguments,
        }
        for tool_name, arguments in selections
    ]

    return {
        "status": "success",
        "plan": plan,
        "message": None,
    }

def _select_tools(question: str) -> list[tuple[str, dict[str, Any]]]:
    """
    Detect one or more approved tool intents in a question.

    Reject compound requests containing unsupported parts.
    Duplicate tool selections are removed while preserving order.
    """

    question = (question or "").strip()

    if not question:
        return []

    parts = _split_compound_question(question)

    selections: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()

    for part in parts:
        part = part.strip(" ,;:.!?")

        if not part:
            continue

        selection = _select_tool(part)

        # Do not silently ignore unsupported parts.
        if selection is None:
            return []

        tool_name, arguments = selection

        argument_key = repr(sorted(arguments.items()))
        key = (tool_name, argument_key)

        if key not in seen:
            selections.append((tool_name, arguments))
            seen.add(key)

    # Preserve whole-question matching when splitting did not
    # produce usable parts.
    if not selections:
        selection = _select_tool(question)

        if selection is not None:
            selections.append(selection)

    return selections

def execute_tool_plan(
    session,
    question: str,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_REQUEST,
    execution_context=None,
) -> dict[str, Any]:
    """
    Build and execute a controlled plan of approved read-only tools.

    Each tool result is collected independently. A failure in one
    tool does not prevent subsequent planned tools from running.
    """

    if (
        isinstance(max_tool_calls, bool)
        or not isinstance(max_tool_calls, int)
        or max_tool_calls < 1
    ):
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "The requested tool-call limit is invalid.",
        }
    max_tool_calls = min(max_tool_calls, MAX_TOOL_CALLS_PER_REQUEST)
    plan_result = build_tool_plan(
        question,
        max_tool_calls=max_tool_calls,
    )

    if not isinstance(plan_result, dict):
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "The tool plan could not be validated.",
        }

    if plan_result.get("status") != "success":
        return {
            "status": plan_result.get("status", "error"),
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": plan_result.get("message") or "The request could not be planned.",
        }

    plan = plan_result.get("plan")
    if not isinstance(plan, list) or not plan:
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "The approved tool plan is empty or malformed.",
        }
    if len(plan) > MAX_TOOL_CALLS_PER_REQUEST:
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": f"The plan exceeds the maximum of {MAX_TOOL_CALLS_PER_REQUEST} tool calls.",
        }

    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("tool_name"), str)
        or not isinstance(item.get("arguments"), dict)
        for item in plan
    ):
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "The approved tool plan contains invalid entries.",
        }

    try:
        registry = get_inventory_tool_map(session, execution_context)
    except Exception:
        return {
            "status": "error",
            "question": question,
            "results": [],
            "message": "The approved tool registry could not be loaded.",
        }

    if not isinstance(registry, dict):
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "The approved tool registry returned an invalid structure.",
        }

    results = []

    for item in plan:
        tool_name = item["tool_name"]
        arguments = item["arguments"]

        tool = registry.get(tool_name)

        if tool is None:
            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "error",
                "result": None,
                "message": "The selected tool is not registered.",
            })
            continue

        valid, validation_message = _validate_tool_arguments(tool_name, arguments)
        if not valid:
            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "error",
                "result": None,
                "message": validation_message or "Tool arguments are invalid.",
            })
            continue

        try:
            tool_result = invoke_authorized_tool(
                                session=session,
                                context=execution_context,
                                tool_name=tool_name,
                                tool=tool,
                                arguments=arguments,
                            )

            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "success",
                "result": tool_result,
                "message": None,
            })

        except PermissionError:
            # Authorization denial is terminal: do not continue the plan or
            # convert a security decision into a recoverable tool failure.
            return {
                "status": "blocked",
                "question": question,
                "results": results,
                "message": "Inventory tool authorization failed.",
                "error_code": "authorization_denied",
            }
        except Exception:
            # Keep internal database and exception details private.
            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "error",
                "result": None,
                "message": (
                    "This tool could not complete its request."
                ),
            })

    success_count = sum(
        item["status"] == "success"
        for item in results
    )

    failure_count = len(results) - success_count

    if failure_count == 0:
        overall_status = "success"
    elif success_count > 0:
        overall_status = "partial"
    else:
        overall_status = "error"

    return {
        "status": overall_status,
        "question": question,
        "results": results,
        "message": None,
        "summary": {
            "total_tools": len(results),
            "successful_tools": success_count,
            "failed_tools": failure_count,
        },
    }
def execute_validated_tool_plan(
    session,
    question: str,
    plan: list[dict[str, Any]],
    execution_context=None,
) -> dict[str, Any]:
    """
    Execute an existing plan through the approved read-only tool registry.

    The supplied plan is not trusted. Tool names and arguments are
    independently validated before any tool is invoked.
    """

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "error",
            "question": question if isinstance(question, str) else None,
            "results": [],
            "message": "Please provide a valid inventory question.",
        }

    if not isinstance(plan, list) or not plan:
        return {
            "status": "error",
            "question": question,
            "results": [],
            "message": "The approved tool plan is empty or invalid.",
        }

    if len(plan) > MAX_TOOL_CALLS_PER_REQUEST:
        return {
            "status": "error",
            "question": question,
            "results": [],
            "message": f"The plan exceeds the maximum of {MAX_TOOL_CALLS_PER_REQUEST} tool calls.",
        }

    # Recheck mutation safety even though planning should already
    # have rejected operational changes.
    if _is_mutation_request(question):
        return {
            "status": "blocked",
            "question": question,
            "results": [],
            "message": (
                "Inventory changes are not permitted through "
                "the read-only tool router."
            ),
        }

    # Validate every entry before executing any tool. This avoids
    # partially executing a plan that contains a malformed entry.
    for item in plan:
        if (
            not isinstance(item, dict)
            or set(item.keys()) != {"tool_name", "arguments"}
            or not isinstance(item.get("tool_name"), str)
            or not item["tool_name"].strip()
            or not isinstance(item.get("arguments"), dict)
        ):
            return {
                "status": "error",
                "question": question,
                "results": [],
                "message": "The approved tool plan contains invalid entries.",
            }

        valid, validation_message = _validate_tool_arguments(
            item["tool_name"],
            item["arguments"],
        )

        if not valid:
            return {
                "status": "error",
                "question": question,
                "results": [],
                "message": validation_message
                or "Tool arguments are invalid.",
            }

    try:
        registry = get_inventory_tool_map(session, execution_context)
    except Exception:
        return {
            "status": "error",
            "question": question,
            "results": [],
            "message": "The approved tool registry could not be loaded.",
        }

    if not isinstance(registry, dict):
        return {
            "status": "error",
            "question": question,
            "results": [],
            "message": "The approved tool registry is invalid.",
        }

    # Confirm every planned tool is registered before invoking any.
    for item in plan:
        if item["tool_name"] not in registry:
            return {
                "status": "error",
                "question": question,
                "results": [],
                "message": (
                    "The plan contains a tool that is not registered."
                ),
            }

    results = []

    for item in plan:
        tool_name = item["tool_name"]
        arguments = item["arguments"]
        tool = registry[tool_name]

        try:
            tool_result = invoke_authorized_tool(
                                session=session,
                                context=execution_context,
                                tool_name=tool_name,
                                tool=tool,
                                arguments=arguments,
                            )

            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "success",
                "result": tool_result,
                "message": None,
            })

        except PermissionError:
            # Authorization denial is terminal even if earlier read-only tools
            # in this plan completed successfully. Never continue after denial.
            return {
                "status": "blocked",
                "question": question,
                "results": results,
                "message": "Inventory tool authorization failed.",
                "error_code": "authorization_denied",
            }
        except Exception:
            results.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "error",
                "result": None,
                "message": "This tool could not complete its request.",
            })

    success_count = sum(
        result["status"] == "success"
        for result in results
    )
    failure_count = len(results) - success_count

    if failure_count == 0:
        overall_status = "success"
    elif success_count > 0:
        overall_status = "partial"
    else:
        overall_status = "error"

    return {
        "status": overall_status,
        "question": question,
        "results": results,
        "message": None,
        "summary": {
            "total_tools": len(results),
            "successful_tools": success_count,
            "failed_tools": failure_count,
        },
    }

# 4.1 Aggregate multiple tool results
def aggregate_tool_results(
    execution_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Organize tool execution results into a unified structure.

    Original tool outputs are preserved without recalculating
    inventory, sales, or stock-risk values.
    """

    if not isinstance(execution_result, dict):
        return {
            "status": "error",
            "sections": [],
            "summary": {
                "total_tools": 0,
                "successful_tools": 0,
                "failed_tools": 0,
            },
            "message": "Invalid execution result.",
        }

    results = execution_result.get("results", [])

    if not isinstance(results, list):
        results = []

    sections = []

    for item in results:
        if not isinstance(item, dict):
            continue

        sections.append({
            "tool_name": item.get("tool_name"),
            "status": item.get("status", "error"),
            "data": item.get("result"),
            "message": item.get("message"),
        })

    successful = sum(
        section["status"] == "success"
        for section in sections
    )

    failed = len(sections) - successful

    if failed == 0:
        status = "success"
    elif successful > 0:
        status = "partial"
    else:
        status = "error"

    return {
        "status": status,
        "question": execution_result.get("question"),
        "sections": sections,
        "summary": {
            "total_tools": len(sections),
            "successful_tools": successful,
            "failed_tools": failed,
        },
        "message": execution_result.get("message"),
    }

# 5. Execute only registered tools
def route_and_execute_tool(
    session,
    question: str,
    execution_context=None,
) -> dict[str, Any]:
    """Route and execute one approved read-only tool.

    Result format:
        {
            "status": "success" | "unsupported" | "blocked" | "error",
            "tool_name": str | None,
            "result": Any,
            "message": str | None,
        }
    """

    if question is None:
        question = ""
    elif not isinstance(question, str):
        return {
            "status": "error",
            "tool_name": None,
            "result": None,
            "message": "Question must be provided as text.",
        }
    else:
        question = question.strip()

    if not question:
        return {
            "status": "unsupported",
            "tool_name": None,
            "result": None,
            "message": "Please enter a question.",
        }

    if _is_mutation_request(question):
        return {
            "status": "blocked",
            "tool_name": None,
            "result": None,
            "message": (
                "Inventory changes are not permitted through this "
                "read-only tool router. Use Inventra's dedicated "
                "inventory-management workflow."
            ),
        }

    try:
        selection = _select_tool(question)
    except Exception:
        return {
            "status": "error",
            "tool_name": None,
            "result": None,
            "message": "The question could not be routed safely. Please rephrase it.",
        }

    if selection is None:
        return {
            "status": "unsupported",
            "tool_name": None,
            "result": None,
            "message": (
                "No approved tool matched this question confidently. "
                "Use the existing deterministic Copilot fallback."
            ),
        }

    tool_name, arguments = selection

    valid, validation_message = _validate_tool_arguments(tool_name, arguments)
    if not valid:
        return {
            "status": "error",
            "tool_name": tool_name,
            "result": None,
            "message": validation_message or "Tool arguments are invalid.",
        }

    try:
        registry = get_inventory_tool_map(session, execution_context)

        # Only execute tools explicitly present in the approved registry.
        tool = registry.get(tool_name)

        if tool is None:
            return {
                "status": "error",
                "tool_name": tool_name,
                "result": None,
                "message": "The selected tool is not registered.",
            }

        result = invoke_authorized_tool(
                session=session,
                context=execution_context,
                tool_name=tool_name,
                tool=tool,
                arguments=arguments,
            )
        return {
            "status": "success",
            "tool_name": tool_name,
            "result": result,
            "message": None,
        }

    except Exception:
        # Avoid exposing SQL, credentials, or internal exception details.
        return {
            "status": "error",
            "tool_name": tool_name,
            "result": None,
            "message": (
                "The selected inventory tool could not complete "
                "the request. The existing Copilot fallback may be used."
            ),
        }
