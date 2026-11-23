"""
Controlled LangChain tool registry for Inventra Copilot.

Responsibilities:
- Register approved, read-only inventory tools.
- Validate model-supplied arguments using Pydantic schemas.
- Inject the existing SQLAlchemy session internally.
- Return JSON-compatible results.
- Never expose arbitrary SQL or inventory mutation operations.
"""

from math import isfinite
from typing import Any
from assistant.tool_policy import MAX_RESULT_BYTES, MAX_RESULT_DEPTH, MAX_LIST_RECORDS
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
from models import register_models
register_models()
from models.product import Product
from models.inventory import Inventory
from assistant import tools
from assistant.tool_policy import MAX_RESULT_BYTES, MAX_RESULT_DEPTH, MAX_LIST_RECORDS


# 1. Structured input schemas
class NoArguments(BaseModel):
    """Schema for tools that require no arguments."""


class ProductQueryInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=150,
        description="Product name, SKU, or barcode.",
    )


class ProductMovementInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=150,
        description="Product name, SKU, or barcode.",
    )
    limit: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum number of recent stock movements.",
    )
class ProductSalesHistoryInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=150,
        description="Product name, SKU, or barcode.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of recent completed sales.",
    )

class StockRiskInput(BaseModel):
    """Optional product filter for stock-risk queries."""

    query: str | None = Field(
        default=None,
        min_length=1,
        max_length=150,
        description=(
            "Optional product name, SKU, or barcode. Omit it to return "
            "the stock-risk report for the full inventory."
        ),
    )

# 2. Normalize results for safe, consistent tool output
def _serialize_product_match(result: Any) -> dict:
    """Convert find_product() results into JSON-compatible data."""

    if result is None:
        return {
            "found": False,
            "message": "No matching active product was found.",
        }

    if isinstance(result, dict) and result.get("ambiguous"):
        return {
            "found": False,
            "ambiguous": True,
            "matches": result.get("matches", []),
            "matches_truncated": bool(result.get("matches_truncated", False)),
            "message": (
                "Multiple products matched. Ask the user to "
                "identify the correct product by SKU."
            ),
        }

    # SQLAlchemy may return a Row rather than a built-in tuple.
    # Accept the result when it contains exactly two objects.
    try:
        if isinstance(result, (tuple, list)):
            values = result
        else:
            values = tuple(result)

        if len(values) != 2:
            raise ValueError("Expected exactly two product lookup values.")

        product, inventory = values

    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "Unexpected product lookup result structure."
        ) from exc

    if not isinstance(product, Product):
        raise ValueError("Product lookup returned an invalid product object.")

    if inventory is not None and not isinstance(inventory, Inventory):
        raise ValueError("Product lookup returned an invalid inventory object.")

    return {
        "found": True,
        "product": {
            "id": product.id,
            "name": product.name,
            "sku": product.sku,
            "barcode": product.barcode,
            "unit": product.unit,
            "minimum_stock": float(product.min_stock or 0),
            "maximum_stock": float(product.max_stock or 0),
            "quantity": float(
                inventory.quantity if inventory else 0
            ),
        },
    }


def _validate_result(value: Any, *, _active_ids=None, _depth: int = 0) -> Any:
    """Validate and normalize a tool result to strict JSON-compatible data.

    Reject unsupported objects, non-string dictionary keys, non-finite floats,
    cyclic containers, and excessively nested values before they reach the
    Copilot formatter. The active-object set detects cycles without rejecting
    the same non-cyclic object when it appears in separate branches.
    """
    max_depth = MAX_RESULT_DEPTH
    if _depth > max_depth:
        raise ValueError("Tool result exceeds the maximum nesting depth.")

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Tool result contains a non-finite number.")
        return value

    if not isinstance(value, (list, dict)):
        raise ValueError(
            f"Unsupported tool result type: {type(value).__name__}"
        )

    if _active_ids is None:
        _active_ids = set()

    object_id = id(value)
    if object_id in _active_ids:
        raise ValueError("Tool result contains a circular reference.")

    _active_ids.add(object_id)
    try:
        if isinstance(value, list):
            if len(value) > MAX_LIST_RECORDS + 1:
                raise ValueError("Tool result exceeds the maximum collection length.")
            return [
                _validate_result(item, _active_ids=_active_ids, _depth=_depth + 1)
                for item in value
            ]

        if not all(isinstance(key, str) for key in value):
            raise ValueError("Tool result contains a non-string key.")

        if len(value) > MAX_LIST_RECORDS + 1:
            raise ValueError("Tool result exceeds the maximum object field count.")
        return {
            key: _validate_result(item, _active_ids=_active_ids, _depth=_depth + 1)
            for key, item in value.items()
        }
    finally:
        _active_ids.remove(object_id)

# 3. Build the approved registry
def build_inventory_tool_registry(session, execution_context) -> list[StructuredTool]:
# create tools bound to current SQLAlchemy session
# session is injected internally (model does not pass it)
# caller manages the session lifecycle
    from assistant.Security.execution_context import ExecutionContext
    from services.tenant_scope import bind_session_to_organization
    if not isinstance(execution_context, ExecutionContext):
        raise PermissionError("A trusted Copilot execution context is required.")
    bind_session_to_organization(session, execution_context.organization_id)

    def inventory_summary() -> dict:
        return tools.get_inventory_summary(session)

    def low_stock_products() -> list:
        return tools.list_low_stock(session)

    def product_lookup(query: str) -> dict:
        result = tools.find_product(session, query)
        return _serialize_product_match(result)

    def product_movements(query: str, limit: int = 8) -> dict:
        result = tools.find_product(session, query)
        normalized = _serialize_product_match(result)

        if not normalized.get("found"):
            return normalized

        product_id = normalized["product"]["id"]

        return {
            "product": normalized["product"],
            "movements": tools.get_product_movements(
                session,
                product_id,
                limit=limit,
            ),
        }
    def product_sales_history(query: str, limit: int = 5) -> dict:
        result = tools.find_product(session, query)
        normalized = _serialize_product_match(result)

        if not normalized.get("found"):
            return normalized

        product = normalized["product"]

        history = tools.get_product_sales_history(
            session,
            product["id"],
            limit=limit,
        )

        return {
            "product": {
                "name": product["name"],
                "sku": product["sku"],
            },
            **history,
        }

    def sales_summary() -> dict:
        return tools.get_sales_summary(session)

    def purchase_order_summary() -> dict:
        return tools.get_purchase_order_summary(session)

    def inventory_stock_risk(query: str | None = None):
        return tools.get_product_stock_risk(session, query=query)

    definitions = [
        {
            "func": inventory_summary,
            "name": "get_inventory_summary",
            "description": (
                "Get active product count, total stock units, "
                "estimated stock cost value, low-stock count, "
                "and out-of-stock count and product names."
            ),
            "args_schema": NoArguments,
        },
        {
            "func": low_stock_products,
            "name": "list_low_stock",
            "description": (
                "List active products with positive stock quantity at or "
                "below their configured minimum. Out-of-stock products are "
                "reported separately."
            ),
            "args_schema": NoArguments,
        },
        {
            "func": product_lookup,
            "name": "find_product",
            "description": (
                "Find an active product using its name, SKU, "
                "or barcode. Reports ambiguity when multiple "
                "products match."
            ),
            "args_schema": ProductQueryInput,
        },
        {
            "func": product_movements,
            "name": "get_product_movements",
            "description": (
                "Retrieve recent stock movements for a product "
                "identified by name, SKU, or barcode."
            ),
            "args_schema": ProductMovementInput,
        },
        {
            "func": product_sales_history,
            "name": "get_product_sales_history",
            "description": (
                "Retrieve recent completed sales for a specific product "
                "identified by name, SKU, or barcode. Includes total "
                "quantity sold, sales count, invoice details, and dates."
            ),
            "args_schema": ProductSalesHistoryInput,
        },
        {
            "func": sales_summary,
            "name": "get_sales_summary",
            "description": (
                "Summarize completed sales, recorded revenue, "
                "quantity sold, and recent completed invoices."
            ),
            "args_schema": NoArguments,
        },
        {
            "func": purchase_order_summary,
            "name": "get_purchase_order_summary",
            "description": (
                "Summarize purchase orders by status and "
                "show recent orders."
            ),
            "args_schema": NoArguments,
        },
        {
            "func": inventory_stock_risk,
            "name": "get_product_stock_risk",
            "description": (
                "Return stock risk for a specific product when query is "
                "provided, or list all active products when omitted. Risk is "
                "classified as CRITICAL, HIGH, EXCESS, or NORMAL using "
                "configured thresholds; this is not an ML forecast."
            ),
            "args_schema": StockRiskInput,
        },
    ]

    registry = []

    for definition in definitions:
        original_func = definition["func"]

        def safe_func(_func=original_func, **kwargs):
            result = _validate_result(_func(**kwargs))
            import json
            encoded_size = len(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
            if encoded_size > MAX_RESULT_BYTES:
                raise ValueError("Tool result exceeds the maximum serialized size.")
            return result

        registry.append(
            StructuredTool.from_function(
                func=safe_func,
                name=definition["name"],
                description=definition["description"],
                args_schema=definition["args_schema"],
            )
        )

    return registry


def get_inventory_tool_map(session, execution_context) -> dict[str, StructuredTool]:
    """Return approved tools indexed by their registered names."""

    return {
        tool.name: tool
        for tool in build_inventory_tool_registry(session, execution_context)
    }
