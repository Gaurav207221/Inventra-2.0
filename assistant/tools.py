#Read-only, controlled database tools for Inventra Copilot.
from decimal import Decimal
from sqlalchemy import func, case
from models.product import Product
from models.inventory import Inventory, InventoryMovement
from models.sales import Sale, SaleItem
from models.purchase_order import PurchaseOrder, PurchaseOrderItem


def _qty(value):
    return float(value or 0)


def _money(value):
    return float(value or 0)


def get_inventory_summary(session):
    """Return exact aggregate metrics with bounded example-name lists."""
    from assistant.tool_policy import MAX_LIST_RECORDS
    qty = func.coalesce(Inventory.quantity, 0)
    minimum = func.coalesce(Product.min_stock, 0)
    active = Product.is_active.is_(True)
    base_query = session.query(Product, Inventory).outerjoin(
        Inventory, Inventory.product_id == Product.id
    ).filter(active)
    active_count = session.query(func.count(Product.id)).filter(active).scalar() or 0
    total_units = session.query(func.coalesce(func.sum(qty), 0)).select_from(Product).outerjoin(
        Inventory, Inventory.product_id == Product.id
    ).filter(active).scalar() or 0
    stock_value = session.query(func.coalesce(func.sum(qty * func.coalesce(Product.cost_price, 0)), 0)).select_from(Product).outerjoin(
        Inventory, Inventory.product_id == Product.id
    ).filter(active).scalar() or 0
    low_count = base_query.filter(qty > 0, qty <= minimum).count()
    out_count = base_query.filter(qty <= 0).count()
    low_rows = base_query.filter(qty > 0, qty <= minimum).order_by(Product.name.asc()).limit(MAX_LIST_RECORDS + 1).all()
    out_rows = base_query.filter(qty <= 0).order_by(Product.name.asc()).limit(MAX_LIST_RECORDS + 1).all()
    low_names = [p.name for p, _ in low_rows[:MAX_LIST_RECORDS]]
    out_names = [p.name for p, _ in out_rows[:MAX_LIST_RECORDS]]
    out_items = [{"name": p.name, "sku": p.sku, "stock": _qty(i.quantity if i else 0),
                  "minimum": float(p.min_stock or 0), "unit": p.unit}
                 for p, i in out_rows[:MAX_LIST_RECORDS]]
    return {
        "active_products": int(active_count), "total_units": _qty(total_units),
        "estimated_stock_cost_value": _money(stock_value),
        "currency_code": "INR", "currency_symbol": "₹",
        "low_stock_count": int(low_count), "low_stock_products": low_names,
        "low_stock_products_truncated": low_count > MAX_LIST_RECORDS,
        "out_of_stock_count": int(out_count), "out_of_stock_products": out_names,
        "out_of_stock_items": out_items,
        "out_of_stock_products_truncated": out_count > MAX_LIST_RECORDS,
    }


def list_low_stock(session):
    from assistant.tool_policy import MAX_LIST_RECORDS
    qty = func.coalesce(Inventory.quantity, 0)
    minimum = func.coalesce(Product.min_stock, 0)
    rows = (session.query(Product, Inventory).outerjoin(
        Inventory, Inventory.product_id == Product.id
    ).filter(Product.is_active.is_(True), qty > 0, qty <= minimum)
      .order_by(Product.name.asc()).limit(MAX_LIST_RECORDS + 1).all())
    results = [{"name": p.name, "sku": p.sku,
                "stock": _qty(i.quantity if i else 0),
                "minimum": float(p.min_stock or 0), "unit": p.unit,
                "status": "LOW STOCK"} for p, i in rows[:MAX_LIST_RECORDS]]
    if len(rows) > MAX_LIST_RECORDS:
        results.append({"_meta": {"truncated": True, "limit": MAX_LIST_RECORDS}})
    return results


def find_product(session, query):
    query = (query or "").strip()
    if not query:
        return None

    # Exact SKU or barcode matches take priority.
    exact = (
        session.query(Product, Inventory)
        .outerjoin(Inventory, Inventory.product_id == Product.id)
        .filter(Product.is_active.is_(True))
        .filter(
            (Product.sku.ilike(query))
            | (Product.barcode == query)
        )
        .order_by(Product.sku.asc())
        .limit(11)
        .all()
    )

    if len(exact) == 1:
        return exact[0]

    if len(exact) > 1:
        return {
            "ambiguous": True,
            "matches": [
                {
                    "name": product.name,
                    "sku": product.sku,
                }
                for product, _ in exact[:10]
            ],
            "matches_truncated": len(exact) > 10,
        }

    # Match active products by name.
    matches = (
        session.query(Product, Inventory)
        .outerjoin(Inventory, Inventory.product_id == Product.id)
        .filter(
            Product.is_active.is_(True),
            Product.name.ilike(f"%{query}%"),
        )
        .order_by(Product.name.asc(), Product.sku.asc())
        .limit(11)
        .all()
    )

    if not matches:
        return None

    if len(matches) == 1:
        return matches[0]

    # Multiple matches: ask the user to identify the correct product.
    return {
        "ambiguous": True,
        "matches": [
            {
                "name": product.name,
                "sku": product.sku,
            }
            for product, _ in matches[:10]
        ],
        "matches_truncated": len(matches) > 10,
    }


def get_product_movements(session, product_id, limit=8):
    rows = (
        session.query(InventoryMovement)
        .filter(InventoryMovement.product_id == product_id)
        .order_by(InventoryMovement.created_at.desc(), InventoryMovement.id.desc())
        .limit(limit)
        .all()
    )
    return [{
        "type": row.movement_type,
        "change": _qty(row.quantity_delta),
        "balance": _qty(row.balance_after),
        "reason": row.reason or "",
        "date": row.created_at.strftime("%Y-%m-%d %H:%M") if row.created_at else "Unknown",
    } for row in rows]


def get_sales_summary(session):
    completed = Sale.status == "COMPLETED"
    count = session.query(func.count(Sale.id)).filter(completed).scalar() or 0
    revenue = session.query(func.coalesce(func.sum(Sale.total_amount), 0)).filter(completed).scalar() or 0
    items_sold = (
        session.query(func.coalesce(func.sum(SaleItem.quantity), 0))
        .join(Sale, Sale.id == SaleItem.sale_id)
        .filter(completed)
        .scalar()
    ) or 0
    latest = (
        session.query(Sale)
        .filter(completed)
        .order_by(Sale.created_at.desc())
        .limit(5)
        .all()
    )
    return {
        "completed_sales": int(count),
        "revenue": _money(revenue),
        "items_sold": _qty(items_sold),
        "latest_sales": [{
            "invoice": sale.invoice_number,
            "amount": _money(sale.total_amount),
            "date": sale.created_at.strftime("%Y-%m-%d %H:%M") if sale.created_at else "Unknown",
        } for sale in latest],
    }


def get_product_sales_history(session, product_id, limit=5):
    """Return recent completed sales for a specific product."""

    rows = (
        session.query(SaleItem, Sale)
        .join(Sale, Sale.id == SaleItem.sale_id)
        .filter(
            SaleItem.product_id == product_id,
            Sale.status == "COMPLETED",
        )
        .order_by(Sale.created_at.desc(), Sale.id.desc())
        .limit(limit)
        .all()
    )

    total_quantity = (
        session.query(func.coalesce(func.sum(SaleItem.quantity), 0))
        .join(Sale, Sale.id == SaleItem.sale_id)
        .filter(
            SaleItem.product_id == product_id,
            Sale.status == "COMPLETED",
        )
        .scalar()
    ) or 0

    sales_count = (
        session.query(func.count(Sale.id))
        .join(SaleItem, SaleItem.sale_id == Sale.id)
        .filter(
            SaleItem.product_id == product_id,
            Sale.status == "COMPLETED",
        )
        .scalar()
    ) or 0

    return {
        "total_quantity_sold": _qty(total_quantity),
        "sales_count": int(sales_count),
        "recent_sales": [
            {
                "invoice": sale.invoice_number,
                "quantity": _qty(item.quantity),
                "unit_price": _money(item.unit_price),
                "line_total": _money(item.line_total),
                "date": (
                    sale.created_at.strftime("%Y-%m-%d %H:%M")
                    if sale.created_at else "Unknown"
                ),
            }
            for item, sale in rows
        ],
    }


def get_purchase_order_summary(session):
    rows = session.query(PurchaseOrder.status, func.count(PurchaseOrder.id)).group_by(PurchaseOrder.status).all()
    counts = {str(status): int(count) for status, count in rows}
    recent = (
        session.query(PurchaseOrder)
        .order_by(PurchaseOrder.created_at.desc(), PurchaseOrder.id.desc())
        .limit(5)
        .all()
    )
    return {
        "counts_by_status": counts,
        "recent_orders": [{
            "order_number": po.order_number,
            "status": po.status,
            "total": _money(po.total_amount),
            "supplier": po.supplier.name if po.supplier else f"Supplier #{po.supplier_id}",
        } for po in recent],
    }


def get_product_stock_risk(session, query=None):
    """Return threshold-based risk for one product or the full inventory.

    With a query, exact SKU/barcode matches take priority. Ambiguous names
    produce a clarification result rather than combining multiple products.
    """
    if query is not None:
        match = find_product(session, query)
        if match is None:
            return {
                "found": False,
                "message": "No matching active product was found.",
            }
        if isinstance(match, dict) and match.get("ambiguous"):
            return {
                "found": False,
                "ambiguous": True,
                "matches": match.get("matches", []),
                "matches_truncated": bool(match.get("matches_truncated", False)),
                "message": (
                    "Multiple products matched. Please identify the correct "
                    "product by SKU."
                ),
            }
        product, inventory = match
        qty = _qty(inventory.quantity if inventory else 0)
        minimum = float(product.min_stock or 0)
        maximum = float(product.max_stock or 0)
        if qty <= 0:
            risk = "CRITICAL"
        elif qty <= minimum:
            risk = "HIGH"
        elif maximum > 0 and qty > maximum:
            risk = "EXCESS"
        else:
            risk = "NORMAL"
        return {
            "found": True,
            "name": product.name,
            "sku": product.sku,
            "stock": qty,
            "minimum": minimum,
            "maximum": maximum,
            "unit": product.unit,
            "risk": risk,
        }

    from assistant.tool_policy import MAX_LIST_RECORDS
    rows = (
        session.query(Product, Inventory)
        .outerjoin(Inventory, Inventory.product_id == Product.id)
        .filter(Product.is_active.is_(True))
        .order_by(Product.name.asc(), Product.sku.asc())
        .limit(MAX_LIST_RECORDS + 1)
        .all()
    )
    results = []
    for product, inventory in rows[:MAX_LIST_RECORDS]:
        qty = _qty(inventory.quantity if inventory else 0)
        minimum = float(product.min_stock or 0)
        maximum = float(product.max_stock or 0)
        if qty <= 0:
            risk = "CRITICAL"
        elif qty <= minimum:
            risk = "HIGH"
        elif maximum > 0 and qty > maximum:
            risk = "EXCESS"
        else:
            risk = "NORMAL"
        results.append({
            "name": product.name,
            "sku": product.sku,
            "stock": qty,
            "minimum": minimum,
            "maximum": maximum,
            "risk": risk,
        })
    priority = {"CRITICAL": 0, "HIGH": 1, "EXCESS": 2, "NORMAL": 3}
    ordered = sorted(results, key=lambda x: (priority[x["risk"]], x["name"].lower()))
    if len(rows) > MAX_LIST_RECORDS:
        ordered.append({"_meta": {"truncated": True, "limit": MAX_LIST_RECORDS}})
    return ordered
