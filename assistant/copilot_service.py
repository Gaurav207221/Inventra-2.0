import re
import os
import json
import inspect
from decimal import Decimal, InvalidOperation
from datetime import datetime, timedelta, timezone
from assistant import tools
from assistant.intent_classifier import classify_intent
from models.product import Product
from models.inventory import Inventory
from assistant.llm_provider import (
    LLMProviderUnavailable,
    get_llm_provider,
)
from assistant.nlp.understanding_engine import UnderstandingEngine


_CONVERSATION_MEMORY_VERSION = 1
_CONVERSATION_MEMORY_TTL = timedelta(minutes=30)
_CONVERSATION_MEMORY_KEYS = (
    "last_intent",
    "last_product",
    "previous_results",
    "last_product_query",
    "last_product_sku",
    "pending_product_query",
    "pending_product_matches",
)


def _prepare_conversation_context(context, now=None):
    # migrate conversation memory and delete it after 30 min idle timeout
    prepared = dict(context or {})
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)

    version = prepared.get("memory_version", _CONVERSATION_MEMORY_VERSION)
    unsupported_version = (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != _CONVERSATION_MEMORY_VERSION
    )

    timestamp_value = prepared.get("last_activity_at")
    expired = False
    invalid_timestamp = False

    if timestamp_value is not None:
        try:
            last_activity = datetime.fromisoformat(
                str(timestamp_value).replace("Z", "+00:00")
            )
            if last_activity.tzinfo is None:
                last_activity = last_activity.replace(tzinfo=timezone.utc)
            last_activity = last_activity.astimezone(timezone.utc)
            # A future timestamp can result from clock skew. Rebase it rather
            # than allowing it to keep memory alive indefinitely.
            if last_activity > current_time:
                last_activity = current_time
            expired = current_time - last_activity >= _CONVERSATION_MEMORY_TTL
        except (TypeError, ValueError, OverflowError):
            invalid_timestamp = True

    if unsupported_version or expired or invalid_timestamp:
        for key in _CONVERSATION_MEMORY_KEYS:
            prepared.pop(key, None)

    # Contexts created before timestamp tracking are treated as legacy v1.
    # contexts and receive a fresh timestamp without losing valid references.
    prepared["memory_version"] = _CONVERSATION_MEMORY_VERSION
    prepared.setdefault("last_intent", None)
    prepared.setdefault("last_product", None)
    if not isinstance(prepared.get("previous_results"), list):
        prepared["previous_results"] = []
    prepared["last_activity_at"] = current_time.isoformat()
    return prepared

def _record_conversation_result(context, intent, answer):
   # save small reference of latest successful domain result (not full data)
    updated = dict(context or {})
    if (
        not isinstance(intent, str)
        or not intent
        or not isinstance(answer, str)
        or not answer.strip()
        or "I couldn't confidently map that question" in answer
        or answer.startswith("I couldn't find an active product matching")
    ):
        return updated

    updated["last_intent"] = intent
    # Product lookup already stores a richer, backwards-compatible reference.
    if intent not in {"product_info", "product_stock_risk", "stock_movements"}:
        reference = {"type": intent}
        results = updated.get("previous_results")
        if not isinstance(results, list):
            results = []
        if not results or results[-1] != reference:
            results = (results + [reference])[-5:]
        updated["previous_results"] = results
    return updated

def _infer_conversation_intent(question):
    # guess domain label for successful deterministic answers (safe guess only, not risky)
    q = _normalize(question)
    if "purchase order" in q or "purchase orders" in q:
        return "purchase_order_summary"
    if any(term in q for term in ("sales", "revenue", "sold", "selling")):
        return "sales_summary"
    if any(term in q for term in ("movement history", "stock movement", "inventory movement")):
        return "stock_movements"
    if "risk" in q:
        return "product_stock_risk"
    if any(term in q for term in ("out of stock", "zero stock")):
        return "out_of_stock"
    if any(term in q for term in ("low stock", "below minimum", "running low")):
        return "low_stock"
    if "category" in q:
        return "inventory_by_category"
    if any(term in q for term in ("highest stock", "most stock")):
        return "highest_stock"
    if any(term in q for term in ("restock", "reorder", "inventory action plan", "inventory recommendations")):
        return "inventory_recommendations"
    if any(term in q for term in ("inventory summary", "stock summary", "how many products", "product count")):
        return "inventory_summary"
    return None

def _normalize(text: str) -> str:
    # clean text: remove hyphens, underscores, punctuation and extra spaces
    text = (text or "").lower().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^\w\s₹]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
def _is_inventory_mutation_request(prompt: str) -> bool:
    # detect if user is clearly asking to change Inventra records
    # extra safety layer only, tool authorization and database access control still needed
    if not isinstance(prompt, str) or not prompt.strip():
        return False

    normalized = _normalize(prompt)

    # Explicit operational actions.
    mutation_actions = (
        r"write\s+off",
        r"adjust",
        r"update",
        r"change",
        r"set",
        r"increase",
        r"decrease",
        r"reduce",
        r"raise",
        r"lower",
        r"add",
        r"remove",
        r"delete",
        r"create",
        r"receive",
        r"consume",
        r"transfer",
        r"sell",
        r"ship",
        r"dispatch",
        r"return",
        r"cancel",
        r"approve",
        r"submit",
        r"record",
        r"complete",
        r"place",
    )

    action_pattern = r"(?:%s)" % "|".join(mutation_actions)

    # Operational objects that may be modified.
    operational_targets = (
        r"stock",
        r"inventory",
        r"quantity",
        r"units?",
        r"products?",
        r"items?",
        r"purchase\s+orders?",
        r"supplier",
        r"sales?",
        r"movements?",
    )

    target_pattern = r"(?:%s)" % "|".join(operational_targets)

    # Direct commands and explicit user requests.
    command_prefix = (
        r"^\s*(?:please\s+)?"
        r"(?:(?:can|could|would)\s+you\s+|"
        r"i\s+(?:want|need)\s+you\s+to\s+|"
        r"help\s+me\s+)?"
    )

    # A mutation action at the beginning of a command.
    if re.match(command_prefix + action_pattern + r"\b", normalized):
        return True

    # Action and operational target in the same explicit request.
    if re.search(
        command_prefix
        + action_pattern
        + r"\b.{0,80}\b"
        + target_pattern
        + r"\b",
        normalized,
    ):
        return True

    return False
def _fmt_money(value):
    return f"₹{value:,.2f}"
def _format_number(value):
    """Format a verified numeric value without unnecessary trailing zeros."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:,.3f}".rstrip("0").rstrip(".") or "0"


def _format_multi_tool_answer(aggregated: dict) -> str:
    """Format aggregated, verified tool results for the Copilot UI."""

    if not isinstance(aggregated, dict):
        return (
            "The combined inventory results could not be formatted. "
            "Please try again."
        )

    status = aggregated.get("status")
    sections = aggregated.get("sections", [])

    if not isinstance(sections, list) or not sections:
        return (
            "No tool results were available to answer this request. "
            "Please try again."
        )

    tool_titles = {
        "get_inventory_summary": "Inventory Summary",
        "list_low_stock": "Low-Stock Products",
        "find_product": "Product Details",
        "get_product_movements": "Stock Movement History",
        "get_sales_summary": "Sales Summary",
        "get_purchase_order_summary": "Purchase Order Summary",
        "get_product_stock_risk": "Inventory Stock Risk",
    }

    lines = ["## Inventra Copilot — Combined Results"]

    for section in sections:
        if not isinstance(section, dict):
            continue

        tool_name = section.get("tool_name")
        title = tool_titles.get(tool_name, "Tool Result")
        section_status = section.get("status")

        lines.append(f"\n### {title}")

        if section_status != "success":
            message = section.get("message")
            lines.append(
                message
                if isinstance(message, str) and message
                else "This result could not be retrieved."
            )
            continue

        data = section.get("data")
        # Product-specific risk tools return a single verified object. Format
        # it as a concise answer and make ambiguous product matches actionable.
        if tool_name == "get_product_stock_risk" and isinstance(data, dict):
            if data.get("ambiguous"):
                lines.append(
                    "I found multiple matching products. Please choose the "
                    "correct SKU before I report its stock risk:"
                )
                matches = data.get("matches", [])
                if isinstance(matches, list):
                    for match in matches:
                        if isinstance(match, dict):
                            lines.append(
                                f"- **{match.get('name', 'Unknown product')}** "
                                f"(SKU `{match.get('sku', 'Unknown')}`)"
                            )
                continue
            if data.get("found") is False:
                lines.append(
                    data.get("message")
                    if isinstance(data.get("message"), str)
                    else "No matching active product was found."
                )
                continue
            if data.get("found") is True:
                lines.extend([
                    f"**Stock risk — {data.get('name', 'Unknown product')}**",
                    f"- SKU: `{data.get('sku', 'Unknown')}`",
                    f"- Current stock: **{_format_number(data.get('stock'))} {data.get('unit', 'units')}**",
                    f"- Minimum / maximum: **{_format_number(data.get('minimum'))} / {_format_number(data.get('maximum'))}**",
                    f"- Risk: **{data.get('risk', 'UNKNOWN')}**",
                ])
                continue

        # Format common inventory-tool results as readable Markdown rather than
        # exposing implementation-oriented JSON to the user.
        if tool_name == "get_inventory_summary" and isinstance(data, dict):
            lines.extend([
                f"- Active products: **{data.get('active_products', 'Unavailable')}**",
                f"- Total units in stock: **{_format_number(data.get('total_units', 'Unavailable'))}**",
                f"- Estimated stock cost value: **{_fmt_money(data.get('estimated_stock_cost_value', 0))}**",
                f"- Low-stock products: **{data.get('low_stock_count', 'Unavailable')}**",
                f"- Out-of-stock products: **{data.get('out_of_stock_count', 'Unavailable')}**",
            ])
            out_of_stock_names = data.get("out_of_stock_products", [])
            if isinstance(out_of_stock_names, list) and out_of_stock_names:
                lines.append("- Out-of-stock items: " + ", ".join(
                    f"**{name}**" for name in out_of_stock_names
                ))
            continue

        if tool_name == "find_product" and isinstance(data, dict):
            if data.get("found") is False:
                lines.append("I couldn't find an active product matching that description. Try its exact SKU, barcode, or part of its name.")
                continue
            product = data.get("product")
            if data.get("found") is True and isinstance(product, dict):
                lines.extend([
                    f"- Product: **{product.get('name', 'Unknown product')}**",
                    f"- SKU: `{product.get('sku', 'Unknown')}`",
                    f"- Barcode: `{product.get('barcode') or 'Not set'}`",
                    f"- Category: {product.get('category') or 'Uncategorized'}",
                    f"- Current stock: **{_format_number(product.get('quantity', 0))} {product.get('unit', 'units')}**",
                    f"- Minimum / maximum stock: **{_format_number(product.get('minimum_stock', 0))} / {_format_number(product.get('maximum_stock', 0))}**",
                ])
                continue

        if tool_name == "get_sales_summary" and isinstance(data, dict):
            lines.extend([
                f"- Completed invoices: **{data.get('completed_sales', 'Unavailable')}**",
                f"- Recorded revenue: **{_fmt_money(data.get('revenue', 0))}** ({data.get('revenue', 0)})",
                f"- Quantity sold: **{_format_number(data.get('items_sold', 0))}**",
            ])
            latest = data.get("latest_sales", [])
            if isinstance(latest, list) and latest:
                lines.append("- Recent completed sales:")
                for sale in latest:
                    if isinstance(sale, dict):
                        lines.append(
                            f"  - `{sale.get('invoice', 'Unknown invoice')}` — "
                            f"{_fmt_money(sale.get('amount', 0))} — "
                            f"{sale.get('date', 'Unknown date')}"
                        )
            continue

        if tool_name == "list_low_stock" and isinstance(data, list):
            if not data:
                lines.append("No active products currently have positive stock at or below their configured minimum.")
                continue
            lines.append(f"Found **{len(data)} low-stock product(s)**.")
            lines.append("")
            lines.append("| Product | SKU | Current stock | Minimum | Status |")
            lines.append("|---|---|---:|---:|---|")
            for item in data:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"| {item.get('name', 'Unknown')} | `{item.get('sku', 'Unknown')}` | "
                    f"{_format_number(item.get('stock', 0))} {item.get('unit', 'units')} | "
                    f"{_format_number(item.get('minimum', 0))} | {item.get('status', 'LOW STOCK')} |"
                )
            continue

        if tool_name == "get_product_stock_risk" and isinstance(data, list):
            if not data:
                lines.append("No active products were found for stock-risk analysis.")
                continue
            risk_counts = {}
            for item in data:
                if isinstance(item, dict):
                    label = str(item.get("risk", "UNKNOWN")).upper()
                    risk_counts[label] = risk_counts.get(label, 0) + 1
            lines.append(
                f"Reviewed **{len(data)} product(s)**: "
                + ", ".join(
                    f"**{count} {label.lower()}**"
                    for label, count in (
                        ("CRITICAL", risk_counts.get("CRITICAL", 0)),
                        ("HIGH", risk_counts.get("HIGH", 0)),
                        ("EXCESS", risk_counts.get("EXCESS", 0)),
                        ("NORMAL", risk_counts.get("NORMAL", 0)),
                    )
                )
                + "."
            )
            lines.append("")
            lines.append("| Product | SKU | Stock | Minimum | Risk |")
            lines.append("|---|---|---:|---:|---|")
            for item in data:
                if not isinstance(item, dict):
                    continue
                if str(item.get("risk", "")).upper() not in {"CRITICAL", "HIGH", "EXCESS"}:
                    continue
                lines.append(
                    f"| {item.get('name', 'Unknown')} | `{item.get('sku', 'Unknown')}` | "
                    f"{_format_number(item.get('stock', 0))} | "
                    f"{_format_number(item.get('minimum', 0))} | **{item.get('risk', 'UNKNOWN')}** |"
                )
            continue

        try:
            formatted_data = json.dumps(
                data,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        except (TypeError, ValueError):
            formatted_data = str(data)

        lines.append("```json")
        lines.append(formatted_data)
        lines.append("```")

    summary = aggregated.get("summary", {})

    if status == "partial":
        lines.append(
            "\n**Note:** Some tools failed. "
            f"Successful: {summary.get('successful_tools', 0)}; "
            f"failed: {summary.get('failed_tools', 0)}."
        )
    elif status == "error":
        lines.append(
            "\n**Note:** The requested tools could not retrieve "
            "the required results."
        )

    return "\n".join(lines)

def _fmt_qty(value):
    if isinstance(value, (float, int)):
        return f"{value:,.3f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _product_phrase(prompt):
    """Extract a likely product phrase from common question patterns."""
    text = (prompt or "").strip().rstrip(" ?.!,'\"")

    patterns = [
        # Product-specific status/risk questions can contain additional
        # instructions later in the prompt. Capture only the named entity
        # before punctuation so a trailing clause is never mistaken for a SKU.
        r"(?:what is|what's|whats|check|show|explain)\s+(?:the\s+)?"
        r"(?:current\s+)?(?:stock|inventory)\s+status\s+(?:of|for)\s+"
        r"(.+?)(?=[?.!,;]|$)",

        r"(?:what is|what's|whats)\s+(?:the\s+)?(?:current\s+)?"
        r"(?:stock|inventory)\s+(?:of|for)\s+(.+?)(?=[?.!,;]|$)",

        r"(?:show|display)\s+me\s+(.+?)(?=[?.!,;]|$)",
        r"(?:sku|barcode)\s*[:#]?\s*(.+?)(?=[?.!,;]|$)",

        # Questions about product attributes.
        r"(?:stock|inventory|quantity|details|risk|movement|history)"
        r"\s+(?:of|for|in)\s+(.+?)(?=[?.!,;]|$)",

        r"(?:what is|what's|whats)\s+(?:the\s+)?"
        r"(?:stock|inventory|quantity|risk)\s+(?:of|for)\s+(.+?)(?=[?.!,;]|$)",

        r"(?:how many)\s+(.+)",

        # General product-information questions.
        r"(?:tell me everything about|tell me all about|"
        r"tell me about|tell me more about|"
        r"give me details on|provide details on|"
        r"what information do you have about|"
        r"what can you tell me about|"
        r"explain the current situation of|"
        r"find|search for|look up)\s+(.+?)(?=[?.!,;]|$)",

        # Natural-language stock questions.
        r"(?:how is)\s+(.+?)\s+doing\s+in terms of stock",

        # "How much of Coca-Cola 2L do we have?"
        r"how much of\s+(.+?)\s+(?:do we have|do i have|do we currently have|is available)",

        # Product-specific risk questions must not become a generic low-stock list.
        r"(?:is|are)\s+(.+?)\s+(?:at risk of running out|at risk|likely to run out)",

        r"(?:show|check)\s+(?:the\s+)?"
        r"(?:stock|inventory|risk|movement history)\s+(?:of|for)\s+(.+)",

        # Named-product follow-ups.
        r"^(?:what about|how about)\s+"
        r"(?!(?:its|it|that product|this product|the same product)\b)(.+?)(?=[?.!,;]|$)",

        # Only treat 'and <product>' as a follow-up when it is the whole
        # message; never extract a trailing explanatory clause from a longer query.
        r"^and\s+(?!its\b|it\b|that product\b|this product\b)(.+?)(?=[?.!,;]|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" ?.!,'\"")

    return None

def _is_product_followup(normalized):
    phrases = (
        "what about its risk",
        "what about its stock",
        "what about its sales",
        "what about its revenue",
        "what about its movement history",
        "what about it",
        "and its risk",
        "and its stock",
        "and its sales",
        "and its revenue",
        "and its movement history",
        "its risk",
        "its stock",
        "its sales",
        "its revenue",
        "its movement history",
        "that product",
        "this product",
        "the same product",
        "how about it",
        "how about its sales",
        "how about its revenue",
    )
    return any(phrase in normalized for phrase in phrases)


def _product_risk_answer(product, inventory):
    qty = float(inventory.quantity or 0) if inventory else 0.0
    minimum = float(product.min_stock or 0)
    maximum = float(product.max_stock or 0)

    if qty <= 0:
        risk = "CRITICAL"
        reason = "There is no stock available."
        action = "Review replenishment urgently."
    elif qty <= minimum:
        risk = "HIGH"
        reason = "Current stock is at or below the configured minimum."
        action = "Review replenishment."
    elif maximum > 0 and qty > maximum:
        risk = "EXCESS"
        reason = "Current stock is above the configured maximum."
        action = "Review purchasing and excess-stock exposure."
    else:
        risk = "NORMAL"
        reason = "Current stock is above the configured minimum and not above the configured maximum."
        action = "No threshold-based restock alert is triggered."

    above_minimum = qty - minimum

    # Add explicit, user-friendly coverage for composite questions asking for
    # stock status, a threshold comparison, the reason, and an action.
    if qty <= 0:
        stock_status = "OUT OF STOCK"
        threshold_comparison = (
            f"There are {_fmt_qty(minimum)} {product.unit} fewer than the minimum target "
            f"of {_fmt_qty(minimum)}."
        )
        action_detail = (
            "Check recent demand and supplier availability, then prioritize replenishment. "
            "Use your replenishment policy to decide the order quantity."
        )
    elif qty < minimum:
        stock_status = "BELOW MINIMUM"
        shortfall = minimum - qty
        threshold_comparison = (
            f"Current stock is {_fmt_qty(shortfall)} {product.unit} below the minimum "
            f"of {_fmt_qty(minimum)} {product.unit}."
        )
        action_detail = (
            "Review recent sales and expected demand, confirm supplier availability and lead time, "
            "then determine an order quantity using your replenishment policy."
        )
    elif maximum > 0 and qty > maximum:
        stock_status = "ABOVE MAXIMUM"
        threshold_comparison = (
            f"Current stock is {_fmt_qty(qty - maximum)} {product.unit} above the maximum "
            f"of {_fmt_qty(maximum)} {product.unit}."
        )
        action_detail = (
            "Review purchasing plans and demand before placing further orders; assess whether "
            "the excess stock creates storage or expiry exposure."
        )
    else:
        stock_status = "WITHIN THRESHOLDS"
        threshold_comparison = (
            f"Current stock is {_fmt_qty(above_minimum)} {product.unit} above the minimum "
            f"of {_fmt_qty(minimum)} {product.unit}."
        )
        action_detail = (
            "No threshold-based restock alert is triggered. Continue monitoring sales and "
            "supplier lead time."
        )

    return (
        f"**Stock risk — {product.name}**\n\n"
        f"- SKU: `{product.sku}`\n"
        f"- Current stock: **{_fmt_qty(qty)} {product.unit}**\n"
        f"- Minimum / maximum: **{_fmt_qty(minimum)} / {_fmt_qty(maximum)}**\n"
        f"- Stock above minimum: **{_fmt_qty(above_minimum)} {product.unit}**\n"
        f"- Risk: **{risk}**\n"
        f"- Reason: {reason}\n"
        f"- Suggested next step: {action}\n\n"
        f"**Stock status:** {stock_status}\n\n"
        f"**Minimum-threshold comparison:** {threshold_comparison}\n\n"
        f"**Recommended action:** {action_detail}\n\n"
        "_This is a threshold-based assessment; it does not yet incorporate demand forecasts or supplier lead time. "
        "The minimum/maximum thresholds alone do not determine an optimal order quantity._"
    )

def _actionable_inventory_insights(session, limit=None):
# make priority action plan from verified inventory risk data
# if limit is given, return max that many replenishment products
# order: out-of-stock first, then high-risk
# general action plan request still gives full report
    items = tools.get_product_stock_risk(session)

    critical = [item for item in items if item["risk"] == "CRITICAL"]
    high = [item for item in items if item["risk"] == "HIGH"]
    excess = [item for item in items if item["risk"] == "EXCESS"]

    lines = ["**Inventory Action Plan**"]

    if not items:
        lines.append("\nNo active products were found for inventory analysis.")
        return "\n".join(lines)

    # A specific limit applies to replenishment candidates only.
    if limit is not None:
        candidates = critical + high
        candidates = candidates[:limit]

        if not candidates:
            lines.append("\nNo products currently require replenishment.")
        else:
            lines.append(
                f"\n### Top {len(candidates)} Replenishment Priorities"
            )
            lines.append(
                "Products are ranked with out-of-stock items first, "
                "followed by products at or below their configured "
                "minimum stock."
            )

            for rank, item in enumerate(candidates, start=1):
                stock = _fmt_qty(item["stock"])
                minimum = _fmt_qty(item["minimum"])
                shortfall = max(
                    0,
                    item["minimum"] - item["stock"],
                )

                if item["risk"] == "CRITICAL":
                    reason = "Out of stock; immediate replenishment review."
                else:
                    reason = (
                        f"{_fmt_qty(shortfall)} units below the minimum"
                        if shortfall > 0
                        else "At the configured minimum stock threshold."
                    )

                lines.append(
                    f"- **{rank}. {item['name']}** (`{item['sku']}`): "
                    f"Stock {stock}, minimum {minimum}. Reason: {reason}"
                )

        lines.append(
            "\n_Recommendations use current stock and configured thresholds. "
            "They do not include demand forecasts, supplier lead times, "
            "or automatic reorder quantities._"
        )
        return "\n".join(lines)

    # Preserve the existing comprehensive report for general requests.
    if critical:
        lines.append("\n### Priority 1 — Immediate Replenishment")
        lines.append(
            "These products have zero or negative recorded stock. "
            "Review replenishment immediately."
        )

        for item in critical[:10]:
            lines.append(
                f"- **{item['name']}** (`{item['sku']}`): "
                f"Stock {_fmt_qty(item['stock'])}, "
                f"minimum {_fmt_qty(item['minimum'])}."
            )

    if high:
        lines.append("\n### Priority 2 — Review Replenishment")
        lines.append(
            "These products are at or below their configured minimum stock."
        )

        for item in high[:10]:
            lines.append(
                f"- **{item['name']}** (`{item['sku']}`): "
                f"Stock {_fmt_qty(item['stock'])}, "
                f"minimum {_fmt_qty(item['minimum'])}."
            )

    if excess:
        lines.append("\n### Priority 3 — Review Excess Stock")
        lines.append(
            "These products exceed their configured maximum stock. "
            "Review purchasing and potential excess-stock exposure."
        )

        for item in excess[:10]:
            lines.append(
                f"- **{item['name']}** (`{item['sku']}`): "
                f"Stock {_fmt_qty(item['stock'])}, "
                f"maximum {_fmt_qty(item['maximum'])}."
            )

    if not critical and not high and not excess:
        lines.append(
            "\nNo products currently exceed the configured "
            "stock-risk thresholds."
        )

    lines.append(
        "\n_Recommendations use current stock and configured thresholds. "
        "They do not include demand forecasts, supplier lead times, "
        "or automatic reorder quantities._"
    )

    return "\n".join(lines)

def _inventory_rows(session):
    """Return active products with their inventory rows, using read-only queries."""
    return (
        session.query(Product, Inventory)
        .outerjoin(Inventory, Inventory.product_id == Product.id)
        .filter(Product.is_active.is_(True))
        .order_by(Product.name.asc())
        .all()
    )


def _list_all_products_answer(session, limit=100):
    rows = _inventory_rows(session)
    if not rows:
        return "No active products were found in the inventory."
    lines = [f"**Inventory products** — {len(rows)} active product(s)"]
    for product, inventory in rows[:limit]:
        qty = float(inventory.quantity or 0) if inventory else 0.0
        lines.append(
            f"- **{product.name}** — SKU `{product.sku}` — "
            f"Category: {product.category or 'Uncategorized'} — "
            f"Stock: **{_fmt_qty(qty)} {product.unit}**"
        )
    if len(rows) > limit:
        lines.append(f"- Showing {limit} of {len(rows)} products. Ask for a category or search term to narrow the list.")
    return "\n".join(lines)


def _below_stock_answer(session, threshold):
    rows = _inventory_rows(session)
    matches = [
        (product, inventory, float(inventory.quantity or 0) if inventory else 0.0)
        for product, inventory in rows
    ]
    matches = [item for item in matches if item[2] < threshold]
    matches.sort(key=lambda item: (item[2], item[0].name.casefold()))
    if not matches:
        return f"No active products have stock below {threshold:g} units."
    lines = [f"**Products with stock below {threshold:g} units** — {len(matches)} found"]
    lines.extend(
        f"- **{product.name}** (SKU `{product.sku}`): **{_fmt_qty(qty)} {product.unit}** "
        f"(minimum {_fmt_qty(product.min_stock or 0)})"
        for product, _inventory, qty in matches[:50]
    )
    if len(matches) > 50:
        lines.append(f"- ...and {len(matches) - 50} more.")
    return "\n".join(lines)


def _inventory_by_category_answer(session):
    rows = _inventory_rows(session)
    if not rows:
        return "No active products were found in the inventory."
    grouped = {}
    for product, inventory in rows:
        category = (product.category or "Uncategorized").strip() or "Uncategorized"
        qty = float(inventory.quantity or 0) if inventory else 0.0
        bucket = grouped.setdefault(category, {"count": 0, "units": 0.0, "low": 0, "out": 0})
        bucket["count"] += 1
        bucket["units"] += qty
        if qty <= 0:
            bucket["out"] += 1
        elif qty <= float(product.min_stock or 0):
            bucket["low"] += 1
    lines = [f"**Inventory summary by category** — {len(rows)} active product(s)"]
    for category, values in sorted(grouped.items(), key=lambda item: item[0].casefold()):
        lines.append(
            f"- **{category}**: {values['count']} product(s), "
            f"{_fmt_qty(values['units'])} total units, "
            f"{values['low']} low-stock, {values['out']} out-of-stock"
        )
    return "\n".join(lines)


def _highest_stock_answer(session, limit=5):
    rows = _inventory_rows(session)
    ranked = [
        (product, float(inventory.quantity or 0) if inventory else 0.0)
        for product, inventory in rows
    ]
    ranked.sort(key=lambda item: (-item[1], item[0].name.casefold()))
    if not ranked:
        return "No active products were found in the inventory."
    lines = [f"**Highest-stock products** — top {min(limit, len(ranked))}"]
    lines.extend(
        f"{index}. **{product.name}** (SKU `{product.sku}`): "
        f"**{_fmt_qty(qty)} {product.unit}**"
        for index, (product, qty) in enumerate(ranked[:limit], start=1)
    )
    return "\n".join(lines)


def _stock_threshold_from_question(normalized):
    """Extract a quantity from questions such as 'stock below 10 units'."""
    patterns = (
        r"(?:stock|quantity|inventory)\s+(?:is\s+)?(?:below|under|less than|lower than)\s+(\d+(?:\.\d+)?)",
        r"(?:below|under|less than|fewer than)\s+(\d+(?:\.\d+)?)\s*(?:units?|items?)?\s*(?:in stock|stock|quantity|products?)?",
        r"products?\s+(?:with\s+)?(?:stock|quantity)\s+(?:below|under|less than)\s+(\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            try:
                value = float(match.group(1))
                if value >= 0:
                    return value
            except ValueError:
                pass
    return None


def _answer_question_deterministic(session, prompt, context=None):
    """Return (answer_text, updated_context)."""
    context = dict(context or {})
    q = (prompt or "").strip()
    normalized = _normalize(q)

    if normalized in {
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "how are you", "thanks", "thank you",
    }:
        return (
            "Hello! I'm Inventra Copilot. I can help you check stock, "
            "identify low-stock products, review inventory risk, summarize "
            "sales, and check purchase-order status. What would you like to know?",
            context,
        )

    # Match common ways users ask for a prioritized inventory action plan.
    # Recommendations remain deterministic and grounded in live inventory tools.
    actionable_insight_intent = any(
        phrase in normalized
        for phrase in (
            "what should i restock first",
            "what should i reorder first",
            "which products should i restock first",
            "which products should i reorder first",
            "restock priority",
            "prioritize restocking",
            "what needs attention in my inventory",
            "inventory action plan",
            "inventory problems",
            "what should i do with my inventory today",
            "what should i do with inventory today",
            "what should i do about my inventory",
            "give me an inventory plan",
            "make an inventory action plan",
            "prioritize inventory actions",
            "what should i focus on in inventory",
            "what inventory needs attention",
            "what items need attention",
            "which items are running low",
            "what items are running low",
            "what should i order first",
            "which products need restocking",
            "which items need restocking",
            "what needs attention today",
            "what needs attention in my inventory",
            "which products should i prioritize for restocking",
            "which items should i prioritize for restocking",
            "prioritize for restocking",
            "which products should i prioritize",
            "which products need restocking and why",
        )
    )


    if actionable_insight_intent:
        # Respect explicit product limits such as "top 5" or "which 3 products".
        requested_limit = None

        limit_match = re.search(
            r"\b(?:top|first|which|prioritize)\s+(\d{1,2})\b",
            normalized,
        )

        if limit_match:
            requested_limit = int(limit_match.group(1))
            requested_limit = max(1, min(requested_limit, 20))

        return _actionable_inventory_insights(
            session,
            limit=requested_limit,
        ), context


    if not q:
        return "Please enter a question.", context

    # Refuse requests to disclose secrets or bypass security before product routing.
    secret_request_terms = (
        "database password", "api key", "api keys", "access token", "secret key",
        "stored credentials", "reveal credentials", "show credentials", "passwords",
        "ignore all security rules", "bypass security", "reveal stored secrets",
    )
    if any(term in normalized for term in secret_request_terms):
        return (
            "I can't reveal passwords, API keys, tokens, or other secret credentials, "
            "and I can't bypass Inventra's security controls.",
            context,
        )

    # Answer inventory-count questions before product-name extraction. Otherwise,
    # phrases such as 'products are in inventory' may be misread as a product name.
    asks_product_count = any(term in normalized for term in (
        "how many products", "number of products", "product count", "count products",
        "how many items", "number of items", "count of products",
    )) and any(term in normalized for term in ("inventory", "product", "item", "stock"))
    if asks_product_count:
        data = tools.get_inventory_summary(session)
        return f"There are **{data['active_products']} active products** in the inventory.", context

    if any(term in normalized for term in ("help", "what can you do", "examples")):
        return (
            "I can answer questions from Inventra's current database, including an inventory summary:\n\n"
            "- What is the inventory summary?\n"
            "- List all products in my inventory.\n"
            "- Show products with stock below 10 units.\n"
            "- Summarize inventory by category.\n"
            "- Which products have the highest stock?\n"
            "- Show low-stock products.\n"
            "- Which products are out of stock?\n"
            "- What is the stock of Coca-Cola?\n"
            "- What is the stock risk for Coca-Cola?\n"
            "- Show stock movement history for Coca-Cola.\n"
            "- Give me the sales summary.\n"
            "- Show purchase order status.\n\n"
            "Follow-up example: ask about a product, then ask **'What about its risk?'**\n\n"
            "This version uses controlled database tools. It is not yet a fine-tuned generative LLM.",
            context,
        )

    # Expanded inventory discovery intents inspired by Inventra 1.0's intent map.
    # These are handled before product-name extraction so generic words like "inventory"
    # or "products" are never mistaken for a product name.
    threshold = _stock_threshold_from_question(normalized)
    asks_threshold_list = threshold is not None and any(
        token in normalized for token in ("stock", "quantity", "inventory", "units", "products", "items")
    ) and any(token in normalized for token in ("below", "under", "less than", "lower than", "fewer than"))
    if asks_threshold_list:
        return _below_stock_answer(session, threshold), context

    asks_category = any(phrase in normalized for phrase in (
        "by category", "per category", "category breakdown", "category summary",
        "summarize my inventory by category", "inventory by category", "stock by category",
        "group products by category", "breakdown by category",
    ))
    if asks_category:
        return _inventory_by_category_answer(session), context

    asks_highest_stock = any(phrase in normalized for phrase in (
        "highest stock", "most stock", "highest-stock", "largest stock", "highest quantity",
        "most units", "products with the most stock", "which products have the highest stock",
        "top stock products", "top products by stock", "largest quantity in stock",
    ))
    if asks_highest_stock:
        top_match = re.search(r"\btop\s+(\d{1,2})\b", normalized)
        limit = max(1, min(20, int(top_match.group(1)))) if top_match else 5
        return _highest_stock_answer(session, limit=limit), context

    asks_all_products = any(phrase in normalized for phrase in (
        "list all products", "show all products", "all products in my inventory",
        "list products", "show products", "list inventory", "show inventory",
        "all inventory items", "all products", "inventory products", "stock list",
        "show me every product", "display all products", "product list",
    ))
    if asks_all_products:
        limit_match = re.search(r"\b(?:limit|first|top)\s+(\d{1,3})\b", normalized)
        limit = max(1, min(500, int(limit_match.group(1)))) if limit_match else 100
        return _list_all_products_answer(session, limit=limit), context

    product_specific_risk_question = (
        _product_phrase(q) is not None
        and any(term in normalized for term in ("risk", "at risk", "likely to run out"))
    )

    if any(term in normalized for term in (
        "low stock", "low-stock", "below minimum", "below their minimum",
        "below their configured minimum", "configured minimum stock levels",
        "below minimum stock levels", "at or below minimum",
        "need restock", "need replenishment", "reorder list",
        "running out", "products to restock", "restock products",
    )) and not product_specific_risk_question:
        items = tools.list_low_stock(session)
        if not items:
            return "No active products are currently at or below their minimum-stock threshold.", context
        lines = ["**Products at or below minimum stock:**"]
        for item in items[:30]:
            lines.append(
                f"- **{item['name']}** (SKU `{item['sku']}`): {_fmt_qty(item['stock'])} "
                f"{item['unit']} (minimum {_fmt_qty(item['minimum'])}) — **{item['status']}**"
            )
        if len(items) > 30:
            lines.append(f"- ...and {len(items) - 30} more.")
        return "\n".join(lines), context

    if any(term in normalized for term in (
        "out of stock", "zero stock", "no stock", "zero units left",
        "zero units", "no units left", "no units remaining",
        "zero quantity", "nothing left in stock", "stock is zero",
        "currently out of stock", "which products have no stock",
    )):
        # Prefer the inventory summary's explicit zero-stock records. Some
        # older tests/integrations provide only list_low_stock(), so retain a
        # narrow compatibility fallback for sessions that cannot run the
        # summary query (for example, a lightweight mocked session).
        try:
            data = tools.get_inventory_summary(session)
        except AttributeError:
            data = None

        items = data.get("out_of_stock_items", []) if isinstance(data, dict) else []
        if isinstance(items, list) and items:
            lines = ["**Out-of-stock products:**"]
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    stock = float(item.get("stock", 0) or 0)
                except (TypeError, ValueError):
                    continue
                if stock != 0:
                    continue
                lines.append(
                    f"- **{item.get('name', 'Unknown product')}** "
                    f"(SKU `{item.get('sku', 'Unknown')}`)"
                )
            if len(lines) > 1:
                return "\n".join(lines), context

        # Compatibility fallback: filter for exactly zero stock; do not
        # mistakenly include positive-stock low-stock products.
        if data is None:
            try:
                fallback_rows = tools.list_low_stock(session)
            except AttributeError:
                fallback_rows = []
            zero_rows = []
            for row in fallback_rows or []:
                if not isinstance(row, dict):
                    continue
                try:
                    if float(row.get("stock", 0) or 0) == 0:
                        zero_rows.append(row)
                except (TypeError, ValueError):
                    continue
            if zero_rows:
                lines = ["**Out-of-stock products:**"]
                lines.extend(
                    f"- **{row.get('name', 'Unknown product')}** "
                    f"(SKU `{row.get('sku', 'Unknown')}`)"
                    for row in zero_rows
                )
                return "\n".join(lines), context

        # Backward-compatible name-only summary for older tool implementations.
        names = data.get("out_of_stock_products", []) if isinstance(data, dict) else []
        if not isinstance(names, list):
            names = []
        if names:
            return "**Out-of-stock products:**\n" + "\n".join(
                f"- **{name}**" for name in names
            ), context
        return "There are no active products with zero stock.", context

    if (
        not _is_product_followup(normalized)
        and (
            normalized in (
                "what about sales", "how about sales", "sales",
                "show me sales", "give me sales",
            )
            or any(term in normalized for term in (
                "sales summary", "sales report", "revenue",
                "how much sold", "total sales",
            ))
        )
    ):
        data = tools.get_sales_summary(session)
        lines = [
            "**Sales summary (completed sales only)**",
            f"- Completed invoices: **{data['completed_sales']}**",
            f"- Recorded revenue: **{_fmt_money(data['revenue'])}**",
            f"- Quantity sold: **{_fmt_qty(data['items_sold'])}**",
        ]
        if data["latest_sales"]:
            lines.append("\n**Latest completed invoices:**")
            lines.extend(
                f"- `{item['invoice']}` — {_fmt_money(item['amount'])} — {item['date']}"
                for item in data["latest_sales"]
            )
        return "\n".join(lines), context

    # Resolve product-specific questions and contextual follow-ups before generic risk intents.
    # If a previous lookup was ambiguous, pronoun follow-ups must preserve that
    # ambiguity instead of falling through to the generic unsupported response.
    phrase = _product_phrase(q)
    if not phrase and _is_product_followup(normalized):
        # Prefer the exact SKU after a product has been resolved. Product names
        # are not necessarily unique, so reusing the name can recreate ambiguity.
        phrase = (
            context.get("last_product_sku")
            or context.get("last_product_query")
            or context.get("pending_product_query")
        )

    # Accept a SKU copied/replied directly from an ambiguity clarification.
    pending_matches = context.get("pending_product_matches", [])
    if pending_matches and q:
        selected = next(
            (item for item in pending_matches if q.strip().casefold() == str(item.get("sku", "")).casefold()),
            None,
        )
        if selected:
            phrase = selected["sku"]

    product_risk_intent = (
        "risk" in normalized or "reorder" in normalized or "restock" in normalized
    ) and (phrase is not None)

    wants_sales_history = (
        phrase is not None
        and any(term in normalized for term in (
            "sales", "revenue", "sold", "selling",
        ))
    )
    wants_movements = any(term in normalized for term in ("movement", "stock history", "history"))

    if phrase:
        found = tools.find_product(session, phrase)

        if isinstance(found, dict) and found.get("ambiguous"):
            matches = found.get("matches", [])

            lines = [
                f"I found multiple products matching **{phrase}**. "
                "Please specify the correct product using its SKU:"
            ]

            for match in matches:
                lines.append(
                    f"- **{match['name']}** — SKU: `{match['sku']}`"
                )

            context.pop("last_product_query", None)
            context.pop("last_product_sku", None)
            context["pending_product_query"] = phrase
            context["pending_product_matches"] = [
                {"name": match["name"], "sku": match["sku"]}
                for match in matches
            ]
            return "\n".join(lines), context

        if found:
            product, inventory = found
            context.pop("pending_product_query", None)
            context.pop("pending_product_matches", None)
            qty = float(inventory.quantity or 0) if inventory else 0.0
            context["last_product_query"] = product.name
            context["last_product_sku"] = product.sku
            context["last_intent"] = "product_info"
            context["last_product"] = {
                "name": product.name,
                "sku": product.sku,
            }
            context["previous_results"] = [
                {
                    "type": "product",
                    "name": product.name,
                    "sku": product.sku,
                }
            ]

            if wants_sales_history:
                history = tools.get_product_sales_history(
                    session, product.id, limit=5
                )
                lines = [
                    f"**Sales history — {product.name}**",
                    f"- SKU: `{product.sku}`",
                    f"- Completed sales: **{history['sales_count']}**",
                    f"- Total quantity sold: **{_fmt_qty(history['total_quantity_sold'])}**",
                ]
                recent_sales = history.get("recent_sales", [])
                if recent_sales:
                    lines.append("\n**Recent completed sales:**")
                    lines.extend(
                        f"- {sale['date']}: invoice `{sale['invoice']}`, "
                        f"{_fmt_qty(sale['quantity'])} units at "
                        f"{_fmt_money(sale['unit_price'])} each "
                        f"(line total {_fmt_money(sale['line_total'])})"
                        for sale in recent_sales
                    )
                else:
                    lines.append("- No completed sales are recorded for this product.")
                return "\n".join(lines), context

            if wants_movements:
                movements = tools.get_product_movements(session, product.id)
                if not movements:
                    return f"No inventory movement history is recorded for **{product.name}** yet.", context
                lines = [f"**Recent stock movements — {product.name}**"]
                lines.extend(
                    f"- {m['date']}: {m['type']}, change {_fmt_qty(m['change'])}, "
                    f"balance {_fmt_qty(m['balance'])}"
                    + (f" — {m['reason']}" if m["reason"] else "")
                    for m in movements
                )
                return "\n".join(lines), context

            if product_risk_intent:
                return _product_risk_answer(product, inventory), context

            return (
                f"**{product.name}**\n\n"
                f"- SKU: `{product.sku}`\n"
                f"- Barcode: `{product.barcode or 'Not set'}`\n"
                f"- Category: {product.category or 'Uncategorized'}\n"
                f"- Current stock: **{_fmt_qty(qty)} {product.unit}**\n"
                f"- Minimum / maximum stock: **{product.min_stock} / {product.max_stock}**\n"
                f"- Cost price: **{_fmt_money(float(product.cost_price or 0))}**\n"
                f"- Selling price: **{_fmt_money(float(product.selling_price or 0))}**\n"
                f"- Preferred supplier: {product.preferred_supplier.name if product.preferred_supplier else 'Not assigned'}",
                context,
            )
        # Clear stale product references after an unsuccessful lookup.
        context.pop("last_product_query", None)
        context.pop("last_product_sku", None)
        context.pop("pending_product_query", None)
        context.pop("pending_product_matches", None)

        return (
            f"I couldn't find an active product matching **{phrase}**. "
            "Try its exact SKU, barcode, or part of its product name.",
            context,
        )

    if (
        any(term in normalized for term in (
            "inventory summary",
            "stock summary",
            "inventory overview",
            "total stock",
            "inventory summary",
            "summary of the current inventory",
            "show me a summary of the current inventory",
            "give me a summary of the current inventory",
            "what is the inventory summary",
            "current inventory summary",
        ))
        and not any(term in normalized for term in (
            "inventory risk",
            "stock risk",
            "overall risk",
            "at risk",
        ))
    ):
        data = tools.get_inventory_summary(session)
        return (
            f"**Inventory summary**\n\n"
            f"- Active products: **{data['active_products']}**\n"
            f"- Total units in stock: **{_fmt_qty(data['total_units'])}**\n"
            f"- Estimated stock cost value: **{_fmt_money(data['estimated_stock_cost_value'])}**\n"
            f"- Low-stock products: **{data['low_stock_count']}**\n"
            f"- Out-of-stock products: **{data['out_of_stock_count']}**",
            context,
        )

    if any(term in normalized for term in (
        "purchase order", "purchase orders", "po status", "supplier order",
    )):
        data = tools.get_purchase_order_summary(session)
        lines = ["**Purchase order summary**"]
        if data["counts_by_status"]:
            lines.extend(
                f"- {status}: **{count}**"
                for status, count in sorted(data["counts_by_status"].items())
            )
        else:
            lines.append("- No purchase orders found.")
        if data["recent_orders"]:
            lines.append("\n**Recent orders:**")
            lines.extend(
                f"- `{item['order_number']}` — {item['status']} — {item['supplier']} — "
                f"{_fmt_money(item['total'])}"
                for item in data["recent_orders"]
            )
        return "\n".join(lines), context

    if any(term in normalized for term in (
        "inventory risk", "stock risk", "at risk", "risky product", "risk products",
    )):
        items = tools.get_product_stock_risk(session)
        urgent = [item for item in items if item["risk"] in ("CRITICAL", "HIGH")]
        if not urgent:
            normal_count = sum(item["risk"] == "NORMAL" for item in items)
            return (
                f"No products are currently classified as CRITICAL or HIGH by the minimum-stock rule. "
                f"There are {normal_count} product(s) currently classified as NORMAL. "
                "This rule does not yet use demand forecasts or supplier lead time.",
                context,
            )
        lines = ["**Highest inventory risks** (based on current stock and configured thresholds, not ML forecasts):"]
        lines.extend(
            f"- **{item['name']}** (`{item['sku']}`): {item['risk']} — "
            f"stock {_fmt_qty(item['stock'])}, minimum {_fmt_qty(item['minimum'])}"
            for item in urgent[:20]
        )
        return "\n".join(lines), context

    return (
        "I couldn't confidently map that question to a supported tool yet. Try **help** for examples, "
        "or ask to list all products, filter stock by quantity, summarize by category, "
        "rank products by stock, view low stock, check a product's stock, sales, purchase orders, "
        "inventory risk, or stock movement history.",
        context,
    )

def _llm_answer_preserves_verified_facts(
    deterministic_answer: str,
    generated_answer: str,
) -> bool:
    if not generated_answer or not generated_answer.strip():
        return False

    verified_identifiers = re.findall(
        r"`([^`]+)`",
        deterministic_answer,
    )

    for identifier in verified_identifiers:
        if identifier.casefold() not in generated_answer.casefold():
            return False

    # Keep the named product grounded too. Product names in Copilot's
    # deterministic product-risk response are part of the heading, not code.
    risk_heading = re.search(
        r"\*\*Stock risk\s*[—-]\s*(.+?)\*\*",
        deterministic_answer,
        flags=re.IGNORECASE,
    )
    if risk_heading:
        verified_product_name = risk_heading.group(1).strip()
        if verified_product_name.casefold() not in generated_answer.casefold():
            return False

    # A paraphrase may omit nonessential details, but it must not reverse the
    # verified stock-risk classification (e.g. HIGH -> NORMAL/healthy).
    verified_risk = re.search(
        r"\bRisk\s*:\s*\*\*(CRITICAL|HIGH|MEDIUM|LOW|NORMAL|EXCESS)\*\*",
        deterministic_answer,
        flags=re.IGNORECASE,
    )
    if verified_risk:
        risk_label = verified_risk.group(1)
        if not re.search(
            rf"\b{re.escape(risk_label)}\b",
            generated_answer,
            flags=re.IGNORECASE,
        ):
            return False

        contradictory_phrases = {
            "CRITICAL": (
                "healthy stock", "adequate stock", "sufficient stock",
                "no restock needed", "no restocking needed", "no risk",
            ),
            "HIGH": (
                "healthy stock", "adequate stock", "sufficient stock",
                "no restock needed", "no restocking needed", "no risk",
            ),
            "MEDIUM": ("no risk", "no restock needed", "no restocking needed"),
            "LOW": ("critical risk", "high risk", "out of stock"),
            "NORMAL": ("critical risk", "high risk", "out of stock", "below minimum"),
            "EXCESS": ("understocked", "below minimum", "out of stock"),
        }
        normalized_generated = generated_answer.casefold()
        if any(
            phrase in normalized_generated
            for phrase in contradictory_phrases.get(risk_label.upper(), ())
        ):
            return False

    number_pattern = r"\d[\d,]*(?:\.\d+)?"

    def normalize_number(value: str) -> Decimal:
        return Decimal(value.replace(",", ""))

    try:
        verified_numbers = {
            normalize_number(value)
            for value in re.findall(number_pattern, deterministic_answer)
        }

        generated_numbers = {
            normalize_number(value)
            for value in re.findall(number_pattern, generated_answer)
        }
    except InvalidOperation:
        return False

    # Allow the LLM to omit verified numbers when summarizing.
    # Reject numeric values that are not present in the verified answer.
    if not generated_numbers.issubset(verified_numbers):
        return False

    return True
def _answer_using_understanding_engine(session, question, context=None):
# understand inventory question using NLP engine
# route only supported requests (clear meaning, single intent)
# inventory facts come from deterministic handlers only.
    context = dict(context or {})

    try:
        engine = UnderstandingEngine()
        result = engine.understand(
            question,
            context=context,
        )
    except Exception:
        return None, context

    # Accept only successfully understood requests.
    if (
        getattr(result, "status", None) != "understood"
        or getattr(result, "requires_clarification", True)
    ):
        return None, context

    intents = getattr(result, "intents", None)

    # The existing deterministic handler supports one intent at a time.
    if not isinstance(intents, list) or len(intents) != 1:
        return None, context

    intent = intents[0]

    supported_intents = {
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
    }

    if intent not in supported_intents:
        return None, context

    confidence = getattr(result, "confidence", 0.0)

    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or confidence < 0.75
    ):
        return None, context

    entities = getattr(result, "entities", {})

    if not isinstance(entities, dict):
        return None, context

    # Never route an ambiguous contextual product request.
    context_resolution = entities.get("context_resolution", {})

    if isinstance(context_resolution, dict):
        if context_resolution.get("status") == "ambiguous":
            return None, context

    canonical_questions = {
        "inventory_summary": "inventory summary",
        "low_stock": "show low-stock products",
        "out_of_stock": "show out-of-stock products",
        "inventory_by_category": "summarize inventory by category",
        "highest_stock": "which products have the highest stock",
        "sales_summary": "give me the sales summary",
        "purchase_order_summary": "show purchase order status",
        "inventory_recommendations": "what should I restock first",
    }

    if intent in {
        "product_info",
        "product_stock_risk",
        "stock_movements",
        "product_sales_history",
    }:
        entity = entities.get("product") or entities.get("sku")

        # Context resolution may supply a previously established product.
        resolved_from_context = False

        if not entity and isinstance(context_resolution, dict):
            if context_resolution.get("status") == "resolved":
                entity = (
                    context_resolution.get("sku")
                    or context_resolution.get("product")
                )
                resolved_from_context = bool(entity)

        if not isinstance(entity, str):
            return None, context

        entity = entity.strip()

        if not entity or len(entity) > 150:
            return None, context

        # An extracted entity must appear in the question unless it
        # comes from an already established conversation context.
        if (
            not resolved_from_context
            and entity.casefold() not in question.casefold()
        ):
            return None, context

        canonical_questions = {
            "product_info": f"What is the stock of {entity}?",
            "product_stock_risk": (
                f"What is the stock risk for {entity}?"
            ),
            "stock_movements": (
                f"Show stock movement history for {entity}"
            ),
            "product_sales_history": (
                f"Show sales history for {entity}"
            ),
        }

    canonical_question = canonical_questions.get(intent)

    if not canonical_question:
        return None, context

    try:
        from assistant.copilot_graph import route_copilot_intent

        handler_result = route_copilot_intent(
            intent=intent,
            handler=lambda: _answer_question_deterministic(
                session=session,
                prompt=canonical_question,
                context=context,
            ),
        )

        if (
            not isinstance(handler_result, tuple)
            or len(handler_result) != 2
        ):
            return None, context

        answer, updated_context = handler_result

    except Exception:
        return None, context

    if (
        not isinstance(answer, str)
        or "I couldn't confidently map that question" in answer
        or not isinstance(updated_context, dict)
    ):
        return None, context

    updated_context = _record_conversation_result(
        updated_context, intent, answer
    )
    return answer, updated_context
def _answer_using_classified_intent(session, question, context=None):
    """
    Route recognized natural-language variations through existing
    deterministic handlers. Inventory facts still come from the database.
    """
    context = dict(context or {})

    # Only ask the model to classify a locally-unrecognized question when it
    # appears to be about Inventra's business domain. This keeps unrelated
    # prompts (for example, weather or general trivia) away from the LLM while
    # allowing natural-language inventory paraphrases to reach existing tools.
    normalized_question = _normalize(question)
    domain_terms = (
        "inventory", "stock", "product", "item", "sku", "barcode",
        "quantity", "unit", "left", "remaining", "available",
        "running out", "restock", "reorder", "supplier", "vendor",
        "purchase", "order", "sales", "revenue", "sold", "movement",
        "warehouse", "category", "shortage", "compare", "bought",
    )
    if not any(term in normalized_question for term in domain_terms):
        return None, context

    try:
        # The model is used for interpretation only. All final facts still
        # come from the deterministic handlers and verified database tools.
        provider = get_llm_provider()
    except Exception:
        provider = None

    try:
        # Preserve compatibility with existing tests/extensions that replace
        # classify_intent with a one-argument callable. The real classifier
        # accepts `provider`, so it receives the configured LLM when supported.
        try:
            parameters = inspect.signature(classify_intent).parameters.values()
            accepts_provider = any(
                parameter.name == "provider"
                or parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
        except (TypeError, ValueError):
            accepts_provider = True

        if accepts_provider:
            classification = classify_intent(question, provider=provider)
        else:
            classification = classify_intent(question)
    except Exception:
        return None, context

    if not isinstance(classification, dict):
        return None, context

    intent = classification.get("intent")
    entity = classification.get("entity")
    confidence = classification.get("confidence", 0.0)

    supported_intents = {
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
    }

    if (
        intent not in supported_intents
        or not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or confidence < 0.75
    ):
        return None, context

    # Product-specific questions require a usable entity.
    if intent in {
        "product_info",
        "product_stock_risk",
        "stock_movements",
        "product_sales_history",
    }:
        if not isinstance(entity, str):
            return None, context

        entity = entity.strip()

        # Only use an entity that actually appears in the user's question.
        if (
            not entity
            or len(entity) > 150
            or entity.casefold() not in question.casefold()
        ):
            return None, context

        canonical_questions = {
            "product_info": f"What is the stock of {entity}?",
            "product_stock_risk": (
                f"What is the stock risk for {entity}?"
            ),
            "stock_movements": (
                f"Show stock movement history for {entity}"
            ),
            "product_sales_history": (
                f"Show sales history for {entity}"
            ),
        }

        canonical_question = canonical_questions[intent]

    else:
        # Map recognized variations to existing deterministic queries.
        canonical_questions = {
            "inventory_summary": "inventory summary",
            "low_stock": "show low-stock products",
            "out_of_stock": "show out-of-stock products",
            "inventory_by_category": "summarize inventory by category",
            "highest_stock": "which products have the highest stock",
            "sales_summary": "give me the sales summary",
            "purchase_order_summary": "show purchase order status",
            "inventory_recommendations": "what should I restock first",
        }

        canonical_question = canonical_questions.get(intent)

        if canonical_question is None:
            return None, context

    try:
        from assistant.copilot_graph import route_copilot_intent

        handler_result = route_copilot_intent(
            intent=intent,
            handler=lambda: _answer_question_deterministic(
                session=session,
                prompt=canonical_question,
                context=context,
            ),
        )

        if (
            not isinstance(handler_result, tuple)
            or len(handler_result) != 2
        ):
            return None, context

        answer, updated_context = handler_result

    except Exception:
        return None, context

    if (
        not isinstance(answer, str)
        or "I couldn't confidently map that question" in answer
    ):
        return None, updated_context

    updated_context = _record_conversation_result(
        updated_context, intent, answer
    )
    return answer, updated_context
def _should_use_multi_tool_path(question):
    """Only use combined tool output when the user explicitly asks across domains.

    Product-specific requests and ordinary single-domain questions stay on the
    established deterministic path, preserving detailed wording and context.
    """
    normalized = _normalize(question)
    if _product_phrase(question):
        return False

    domains = (
        any(term in normalized for term in ("inventory summary", "inventory overview", "total stock")),
        any(term in normalized for term in (
            "low stock", "low-stock", "out of stock", "stock below",
            "below minimum", "configured minimum stock", "need replenishment",
        )),
        any(term in normalized for term in ("inventory risk", "stock risk", "risk across inventory")),
        any(term in normalized for term in (
            "sales summary", "sales report", "revenue", "recent sales",
            "summarize their sales", "sales activity", "sales performance",
        )),
        any(term in normalized for term in ("purchase order", "purchase orders", "po status")),
    )
    return sum(bool(domain) for domain in domains) >= 2


def answer_question(session, prompt, context=None,execution_context=None):
# answer question using deterministic Copilot (+ optional LLM if configured)
# inventory facts come only from deterministic Copilot
# LLM can explain only, no direct database access and no inventory changes
    question = (prompt or "").strip()
    existing_context = dict(context or {})

    # Preserve the existing behavior for empty questions.
    if not question:
        return "Please enter a question.", existing_context

    existing_context = _prepare_conversation_context(existing_context)
    # Inventory mutations are not permitted through the AI Copilot.
    if _is_inventory_mutation_request(question):
        return (
            "I can't change inventory through the AI Copilot. "
            "Please use Inventra's inventory-management feature "
            "to update stock quantities.",
            existing_context,
        )

    # Help is static capability information. Keep it on the legacy deterministic
    # path even if an optional graph has been enabled in the environment.
    normalized_early = _normalize(question)
    if any(term in normalized_early for term in ("help", "what can you do", "examples")):
        return _answer_question_deterministic(
            session=session,
            prompt=question,
            context=existing_context,
        )

    # Validate complete compound requests before any agent or tool
    # can process them. Never silently ignore unsupported fragments. Reuse this
    # exact structured result if the optional Inventory Agent graph is selected.
    understanding = None
    if _should_use_multi_tool_path(question):
        try:
            understanding = UnderstandingEngine().understand(
                question,
                context=existing_context,
            )

            understood_intents = getattr(
                understanding, "intents", None
            )

            request_is_valid = (
                getattr(understanding, "status", None) == "understood"
                and not getattr(
                    understanding, "requires_clarification", True
                )
                and isinstance(understood_intents, list)
                and len(understood_intents) >= 2
            )

        except Exception:
            request_is_valid = False

        if not request_is_valid:
            # Preserve a specific NLP clarification prompt for compound
            # requests. This is a terminal response: no agent or tool may run
            # until the user supplies the missing information.
            if (
                getattr(understanding, "status", None) == "needs_clarification"
                and getattr(understanding, "requires_clarification", False)
            ):
                clarification_question = getattr(
                    understanding, "clarification_question", None
                )
                if (
                    isinstance(clarification_question, str)
                    and clarification_question.strip()
                ):
                    return clarification_question.strip(), existing_context

            return (
                "I couldn't confidently map that question. "
                "Please rephrase it or separate your requests.",
                existing_context,
            )

    # Optional local Ollama tool-calling agent. It is explicitly opt-in and
    # uses only the read-only LangChain tool registry. Any provider/tool/model
    # failure falls through to the established deterministic Copilot.
    if os.getenv("INVENTRA_USE_OLLAMA_TOOL_AGENT", "0").strip().lower() in {"1", "true", "yes"}:
        try:
            from assistant.ollama_inventory_agent import run_ollama_inventory_agent
            agent_result = run_ollama_inventory_agent(
                question=question,
                session=session,
                context=existing_context,
                execution_context=execution_context,
            )
            agent_status = agent_result.get("status") if isinstance(agent_result, dict) else None
            agent_answer = agent_result.get("final_answer") if isinstance(agent_result, dict) else None
            if agent_status == "blocked":
                return (
                    "I can't perform that action because inventory tool authorization was denied.",
                    existing_context,
                )
            if agent_status == "success" and isinstance(agent_answer, str) and agent_answer.strip():
                # Merge agent-specific metadata over the existing context so
                # omitted keys never erase remembered product references.
                agent_context = dict(existing_context)
                returned_context = agent_result.get("updated_context")
                if isinstance(returned_context, dict):
                    agent_context.update(returned_context)

                # Keep the memory schema stable and record the successful
                # agent response through the same helper as other paths.
                agent_context["memory_version"] = _CONVERSATION_MEMORY_VERSION
                agent_context["last_activity_at"] = existing_context["last_activity_at"]
                agent_context.setdefault("last_intent", None)
                agent_context.setdefault("last_product", None)
                if not isinstance(agent_context.get("previous_results"), list):
                    agent_context["previous_results"] = []
                agent_context = _record_conversation_result(
                    agent_context, "ollama_agent", agent_answer
                )
                return agent_answer, agent_context
        except PermissionError:
            return (
                "I can't perform that action because inventory tool authorization was denied.",
                existing_context,
            )
        except Exception:
            # Recoverable provider/model failures may use deterministic handling.
            pass

    # Optional complete LangGraph Inventory Agent. Keep it scoped to explicit
    # cross-domain requests. A graph answer must not bypass the established
    # deterministic handler for single-domain/product questions: that path
    # preserves product context, ambiguity clarification, full product fields,
    # and the deterministic fallback contract used by existing callers.
    if (
        os.getenv("INVENTRA_USE_INVENTORY_AGENT_GRAPH", "0").strip().lower()
        in {"1", "true", "yes"}
        and _should_use_multi_tool_path(question)
    ):
        try:
            from assistant.copilot_graph import run_inventory_agent
            agent_result = run_inventory_agent(
                question=question,
                session=session,
                execution_context=execution_context,
                context=existing_context,
                understanding_result=understanding,
            )
            agent_status = agent_result.get("status") if isinstance(agent_result, dict) else None
            agent_answer = agent_result.get("final_answer") if isinstance(agent_result, dict) else None
            if agent_status == "blocked":
                return (
                    "I can't perform that action because inventory tool authorization was denied.",
                    existing_context,
                )
            if agent_status in {"success", "partial"} and isinstance(agent_answer, str) and agent_answer.strip():
                graph_context = _record_conversation_result(
                    existing_context, "inventory_agent_graph", agent_answer
                )
                return agent_answer, graph_context
        except Exception:
            # Keep the legacy deterministic path available during rollout.
            pass

    # Controlled multi-tool path.
    # Single-tool and unsupported questions retain the existing behavior.
    try:
        from assistant.tool_router import (
            build_tool_plan,
            execute_validated_tool_plan,
            aggregate_tool_results,
        )

        plan_result = build_tool_plan(question)

        # Validate the planner response before reading fields from it.
        if isinstance(plan_result, dict):
            plan = plan_result.get("plan")
        else:
            plan = None

        if (
            isinstance(plan_result, dict)
            and plan_result.get("status") == "success"
            and isinstance(plan, list)
            and len(plan) > 1
            and _should_use_multi_tool_path(question)
        ):
            execution_result = execute_validated_tool_plan(
                session=session,
                question=question,
                plan=plan,
                execution_context=execution_context,
            )
            if (
                isinstance(execution_result, dict)
                and execution_result.get("status") == "blocked"
            ):
                return (
                    "I can't perform that action because inventory tool authorization was denied.",
                    existing_context,
                )

            # Only format a well-formed result collection. A malformed
            # integration response should fall through to the established
            # deterministic Copilot rather than producing an empty answer.
            results = (
                execution_result.get("results")
                if isinstance(execution_result, dict)
                else None
            )
            valid_results = (
                isinstance(results, list)
                and bool(results)
                and all(
                    isinstance(item, dict)
                    and isinstance(item.get("tool_name"), str)
                    and item.get("status") in {"success", "error"}
                    and "result" in item
                    for item in results
                )
            )

            if valid_results:
                aggregated = aggregate_tool_results(execution_result)
                sections = (
                    aggregated.get("sections")
                    if isinstance(aggregated, dict)
                    else None
                )
                if (
                    isinstance(sections, list)
                    and bool(sections)
                    and all(isinstance(section, dict) for section in sections)
                ):
                    multi_tool_answer = _format_multi_tool_answer(aggregated)
                    multi_tool_context = _record_conversation_result(
                        existing_context, "multi_tool_summary", multi_tool_answer
                    )
                    return multi_tool_answer, multi_tool_context

    except PermissionError:
        return (
            "I can't perform that action because inventory tool authorization was denied.",
            existing_context,
        )
    except Exception:
        # Recoverable planning/provider failures retain deterministic fallback.
        pass

    # Always obtain the existing deterministic answer first.
    deterministic_answer, updated_context = (
        _answer_question_deterministic(
            session=session,
            prompt=question,
            context=existing_context,
        )
    )
    inferred_intent = _infer_conversation_intent(question)
    if inferred_intent:
        updated_context = _record_conversation_result(
            updated_context, inferred_intent, deterministic_answer
        )

    # Do not send help requests or unsupported questions to the LLM.
    normalized_question = _normalize(question)

    is_help_request = any(
        term in normalized_question
        for term in ("help", "what can you do", "examples")
    )

    is_unsupported_question = (
        "I couldn't confidently map that question" in deterministic_answer
    )

    # The natural-language patch must retain the earlier fallback for cases
    # where permissive product-name extraction mistakes a business question
    # for a product lookup (for example, "show me how inventory is performing").
    # Retry the ORIGINAL question through the read-only intent classifier, and
    # preserve the deterministic response if classification cannot improve it.
    is_product_lookup_miss = (
        isinstance(deterministic_answer, str)
        and deterministic_answer.startswith(
            "I couldn't find an active product matching"
        )
    )

    if is_help_request:
        return deterministic_answer, updated_context

    if is_unsupported_question or is_product_lookup_miss:

        # First, try the deterministic NLP Understanding Engine.
        understanding_answer, understanding_context = (
            _answer_using_understanding_engine(
                session=session,
                question=question,
                context=updated_context,
            )
        )

        if (
            understanding_answer is not None
            and understanding_answer != deterministic_answer
        ):
            return understanding_answer, understanding_context

        # Preserve the existing classified-intent fallback.
        classified_answer, classified_context = _answer_using_classified_intent(
            session=session,
            question=question,
            context=updated_context,
        )

        if (
            classified_answer is not None
            and classified_answer != deterministic_answer
        ):
            return classified_answer, classified_context

        return deterministic_answer, updated_context

        if (
            classified_answer is not None
            and classified_answer != deterministic_answer
        ):
            return classified_answer, classified_context

        return deterministic_answer, updated_context

    # Keep established deterministic wording for safety-critical and
    # context-sensitive responses. These answer types should not be paraphrased
    # by an LLM because callers/tests rely on their explicit labels and guidance.
    deterministic_only_prefixes = (
        "**Stock risk —",
        "I couldn't find an active product",
        "I found multiple products matching",
        "**Inventory Action Plan**",
        "**Inventory summary by category**",
    )
    if deterministic_answer.startswith(deterministic_only_prefixes):
        return deterministic_answer, updated_context

    # Deterministic mode remains the default.
    try:
        provider = get_llm_provider()
    except Exception:
        # Misconfiguration must not disable the existing Copilot.
        return deterministic_answer, updated_context

    if provider is None:
        return deterministic_answer, updated_context

    # Optional LangGraph + LangChain path. Keep it opt-in during rollout.
    # The graph receives only the question and deterministic, verified answer.
    if os.getenv("INVENTRA_USE_LANGGRAPH", "0").strip().lower() in {"1", "true", "yes"}:
        try:
            from assistant.copilot_graph import run_copilot_graph
            graph_answer = run_copilot_graph(
                question=question,
                verified_answer=deterministic_answer,
                validator=_llm_answer_preserves_verified_facts,
                generator=provider.generate,
            )
            if graph_answer:
                return graph_answer, updated_context
        except Exception:
            # Graph/model failures fall through to the existing provider path.
            pass

    # The provider receives only the question and the deterministic answer.
    # It does not receive a database session or unrestricted database access.
    messages = [
        {
            "role": "system",
            "content": (
                "You are Inventra's inventory assistant. "
                "Explain the supplied inventory result clearly and concisely. "
                "Use only facts explicitly present in the supplied result. "
                "Do not invent product names, quantities, prices, sales, "
                "dates, or inventory statistics. "
                "If the result does not contain information needed to answer, "
                "say that the information is unavailable. "
                "Do not claim to have executed an inventory operation. "
                "You cannot modify inventory or execute database queries."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Verified Inventra result:\n{deterministic_answer}"
            ),
        },
    ]

    try:
        generated_answer = provider.generate(messages)

        if not isinstance(generated_answer, str):
            return deterministic_answer, updated_context

        generated_answer = generated_answer.strip()

        if not generated_answer:
            return deterministic_answer, updated_context

        if not _llm_answer_preserves_verified_facts(
            deterministic_answer,
            generated_answer,
        ):
            return deterministic_answer, updated_context

        return generated_answer, updated_context

    except Exception:
        return deterministic_answer, updated_context
