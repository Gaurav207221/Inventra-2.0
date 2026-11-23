"""Read-only data-integrity diagnostics for Inventra 2.0.

This module reports inconsistencies and never repairs or mutates inventory data.
Run diagnostics before any migration or production deployment.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from models.inventory import Inventory, InventoryMovement
from models.product import Product
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.sales import Sale, SaleItem
from models.supplier import Supplier
from services.inventory_replenishment_safeguards import validate_purchase_order_data


def _issue(code: str, severity: str, message: str, **context: Any) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "context": context,
    }
def _check_movement_history(session: Session) -> list[dict[str, Any]]:
    """Detect inconsistencies between consecutive inventory movements."""
    movements = session.scalars(
        select(InventoryMovement).order_by(
            InventoryMovement.product_id,
            InventoryMovement.created_at,
            InventoryMovement.id,
        )
    ).all()

    previous_by_product = {}
    issues = []

    for movement in movements:
        product_id = movement.product_id
        previous = previous_by_product.get(product_id)

        if previous is not None:
            expected_balance = (
                Decimal(str(previous.balance_after))
                + Decimal(str(movement.quantity_delta))
            )
            actual_balance = Decimal(str(movement.balance_after))

            if actual_balance != expected_balance:
                issues.append(
                    _issue(
                        "MOVEMENT_HISTORY_MISMATCH",
                        "HIGH",
                        "Inventory movement history is inconsistent.",
                        product_id=product_id,
                        movement_id=movement.id,
                        previous_movement_id=previous.id,
                        expected_balance=str(expected_balance),
                        actual_balance=str(actual_balance),
                    )
                )

        previous_by_product[product_id] = movement

    return issues

def run_data_integrity_check(session: Session) -> dict[str, Any]:
    """Run read-only database and cross-table integrity checks.
    Returns a JSON-friendly report with ``ok``, ``checks``, ``issues`` and
    ``summary``. SQLite-specific PRAGMA checks are used only for SQLite.
    """
    issues: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}

    movement_history_issues = _check_movement_history(session)

    checks["inventory_movement_history"] = {
        "passed": not movement_history_issues,
        "violations": len(movement_history_issues),
    }

    issues.extend(movement_history_issues)

    bind = session.get_bind()
    if bind.dialect.name == "sqlite":
        integrity_rows = session.connection().exec_driver_sql(
            "PRAGMA integrity_check"
        ).scalars().all()
        integrity_ok = integrity_rows == ["ok"]
        checks["sqlite_integrity"] = {
            "passed": integrity_ok,
            "detail": integrity_rows,
        }
        if not integrity_ok:
            issues.append(_issue(
                "SQLITE_INTEGRITY_FAILURE", "CRITICAL",
                "SQLite integrity_check reported one or more problems.",
                details=integrity_rows,
            ))

        foreign_key_rows = session.connection().exec_driver_sql(
            "PRAGMA foreign_key_check"
        ).all()
        checks["foreign_keys"] = {
            "passed": not foreign_key_rows,
            "violations": len(foreign_key_rows),
        }
        for row in foreign_key_rows:
            issues.append(_issue(
                "FOREIGN_KEY_VIOLATION", "CRITICAL",
                "A database row references a missing parent record.",
                table=row[0], row_id=row[1], parent_table=row[2], foreign_key_index=row[3],
            ))
    else:
        checks["sqlite_integrity"] = {
            "passed": None,
            "detail": "Skipped: database dialect is not SQLite.",
        }
        checks["foreign_keys"] = {
            "passed": None,
            "detail": "Skipped: SQLite PRAGMA checks are not supported by this dialect.",
        }

    negative_inventory = session.scalars(
        select(Inventory).where(Inventory.quantity < 0)
    ).all()
    checks["nonnegative_inventory"] = {
        "passed": not negative_inventory,
        "violations": len(negative_inventory),
    }
    for row in negative_inventory:
        issues.append(_issue(
            "NEGATIVE_STOCK_BALANCE", "CRITICAL",
            "Current inventory quantity is negative.",
            product_id=row.product_id, quantity=str(row.quantity),
        ))

    invalid_movements = session.scalars(
        select(InventoryMovement).where(
            (InventoryMovement.quantity_delta == 0)
            | (InventoryMovement.balance_after < 0)
        )
    ).all()
    checks["inventory_movement_validity"] = {
        "passed": not invalid_movements,
        "violations": len(invalid_movements),
    }
    for row in invalid_movements:
        issues.append(_issue(
            "INVALID_INVENTORY_MOVEMENT", "HIGH",
            "Movement has a zero quantity delta or a negative resulting balance.",
            movement_id=row.id, product_id=row.product_id,
            quantity_delta=str(row.quantity_delta), balance_after=str(row.balance_after),
        ))

    # Where a movement ledger exists, its latest balance should agree with the
    # current stock row. Products without a ledger are not flagged: legacy or
    # opening stock may have been loaded before movement tracking was enabled.
    products = session.scalars(select(Product).order_by(Product.id)).all()
    ledger_mismatches = []
    for product in products:
        latest = session.scalars(
            select(InventoryMovement)
            .where(InventoryMovement.product_id == product.id)
            .order_by(InventoryMovement.created_at.desc(), InventoryMovement.id.desc())
            .limit(1)
        ).first()
        if latest is None:
            continue
        inventory = session.get(Inventory, product.id)
        current = Decimal(str(inventory.quantity)) if inventory else Decimal("0")
        ledger_balance = Decimal(str(latest.balance_after))
        if current != ledger_balance:
            ledger_mismatches.append({
                "product_id": product.id,
                "current_quantity": str(current),
                "latest_movement_balance": str(ledger_balance),
                "latest_movement_id": latest.id,
            })
            issues.append(_issue(
                "STOCK_LEDGER_MISMATCH", "CRITICAL",
                "Current inventory does not match the latest recorded movement balance.",
                **ledger_mismatches[-1],
            ))
    checks["stock_ledger_reconciliation"] = {
        "passed": not ledger_mismatches,
        "violations": len(ledger_mismatches),
    }

    invalid_sales_items = session.scalars(
        select(SaleItem).where(
            (SaleItem.quantity <= 0)
            | (SaleItem.unit_price < 0)
            | (SaleItem.line_total < 0)
        )
    ).all()
    checks["sales_line_validity"] = {
        "passed": not invalid_sales_items,
        "violations": len(invalid_sales_items),
    }
    for item in invalid_sales_items:
        issues.append(_issue(
            "INVALID_SALES_LINE", "HIGH",
            "Sales line contains a non-positive quantity or negative amount.",
            sale_item_id=item.id, sale_id=item.sale_id, product_id=item.product_id,
        ))

    invalid_po_items = session.scalars(
        select(PurchaseOrderItem).where(
            (PurchaseOrderItem.quantity <= 0)
            | (PurchaseOrderItem.received_quantity < 0)
            | (PurchaseOrderItem.received_quantity > PurchaseOrderItem.quantity)
        )
    ).all()
    checks["purchase_order_quantity_validity"] = {
        "passed": not invalid_po_items,
        "violations": len(invalid_po_items),
    }
    for item in invalid_po_items:
        issues.append(_issue(
            "INVALID_PURCHASE_ORDER_QUANTITY", "HIGH",
            "Purchase-order quantities are inconsistent.",
            item_id=item.id, purchase_order_id=item.purchase_order_id,
            product_id=item.product_id, quantity=str(item.quantity),
            received_quantity=str(item.received_quantity),
        ))

    # Reuse the existing service validator so workflow status checks stay
    # consistent with replenishment safeguards.
    po_workflow_issues = validate_purchase_order_data(session)
    checks["purchase_order_workflow"] = {
        "passed": not po_workflow_issues,
        "violations": len(po_workflow_issues),
    }
    for item in po_workflow_issues:
        issues.append(_issue(
            item.get("issue", "PURCHASE_ORDER_WORKFLOW_ISSUE"),
            "HIGH",
            item.get("message", "Purchase-order workflow data requires review."),
            order_id=item.get("order_id"),
            order_number=item.get("order_number"),
            product_id=item.get("product_id"),
        ))


    # Sales total reconciliation
    sales = session.scalars(select(Sale).order_by(Sale.id)).all()
    sales_total_mismatches = []

    for sale in sales:
        items = session.scalars(
            select(SaleItem).where(SaleItem.sale_id == sale.id)
        ).all()

        calculated_total = sum(
            (Decimal(str(item.line_total)) for item in items),
            Decimal("0.00"),
        )
        recorded_total = Decimal(str(sale.total_amount))

        if calculated_total != recorded_total:
            sales_total_mismatches.append(sale.id)
            issues.append(_issue(
                "SALES_TOTAL_MISMATCH",
                "HIGH",
                "Sale total does not match the sum of its line items.",
                sale_id=sale.id,
                invoice_number=sale.invoice_number,
                recorded_total=str(recorded_total),
                calculated_total=str(calculated_total),
            ))

    checks["sales_total_reconciliation"] = {
        "passed": not sales_total_mismatches,
        "violations": len(sales_total_mismatches),
    }

    # Purchase-order total reconciliation
    purchase_orders = session.scalars(
        select(PurchaseOrder).order_by(PurchaseOrder.id)
    ).all()

    po_total_mismatches = []

    for order in purchase_orders:
        items = session.scalars(
            select(PurchaseOrderItem).where(
                PurchaseOrderItem.purchase_order_id == order.id
            )
        ).all()

        calculated_total = sum(
            (Decimal(str(item.line_total)) for item in items),
            Decimal("0.00"),
        )
        recorded_total = Decimal(str(order.total_amount))

        if calculated_total != recorded_total:
            po_total_mismatches.append(order.id)
            issues.append(_issue(
                "PURCHASE_ORDER_TOTAL_MISMATCH",
                "HIGH",
                "Purchase-order total does not match the sum of its line items.",
                purchase_order_id=order.id,
                order_number=order.order_number,
                recorded_total=str(recorded_total),
                calculated_total=str(calculated_total),
            ))

    checks["purchase_order_total_reconciliation"] = {
        "passed": not po_total_mismatches,
        "violations": len(po_total_mismatches),
    }

    # Supplier-reference validation
    supplier_reference_issues = []

    products_with_suppliers = session.scalars(
        select(Product).where(Product.preferred_supplier_id.is_not(None))
    ).all()

    for product in products_with_suppliers:
        supplier = session.get(Supplier, product.preferred_supplier_id)

        if supplier is None:
            supplier_reference_issues.append({
                "record_type": "product",
                "record_id": product.id,
                "supplier_id": product.preferred_supplier_id,
            })

    for order in purchase_orders:
        supplier = session.get(Supplier, order.supplier_id)

        if supplier is None:
            supplier_reference_issues.append({
                "record_type": "purchase_order",
                "record_id": order.id,
                "supplier_id": order.supplier_id,
            })

    checks["supplier_reference_validity"] = {
        "passed": not supplier_reference_issues,
        "violations": len(supplier_reference_issues),
    }

    for reference in supplier_reference_issues:
        issues.append(_issue(
            "INVALID_SUPPLIER_REFERENCE",
            "HIGH",
            "A product or purchase order references a supplier that does not exist.",
            **reference,
        ))
    severity_counts = {
        severity: sum(
            issue["severity"] == severity
            for issue in issues
        )
        for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
    }

    return {
        "ok": not any(
            issue["severity"] in {"CRITICAL", "HIGH"}
            for issue in issues
        ),
        "checks": checks,
        "issues": issues,
        "summary": {
            "checks_run": len(checks),
            "issue_count": len(issues),
            "severity_counts": severity_counts,
            "products_checked": len(products),
        },
    }
