"""Integration tests for purchase-order-aware inventory replenishment."""

import importlib
import pkgutil
import unittest
from decimal import Decimal

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from database.base import Base
from services.inventory_replenishment_safeguards import _incoming_by_product
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization

def import_all_models():
    """Register all project models so relationships and foreign keys resolve."""
    import models

    for module in pkgutil.iter_modules(models.__path__):
        importlib.import_module(f"models.{module.name}")


class ReplenishmentIntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load model definitions without connecting to the production database.
        import_all_models()

    def setUp(self):
        # Each test receives a separate in-memory SQLite database.
        self.engine = create_engine("sqlite:///:memory:")

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.close()

        Base.metadata.create_all(self.engine)

        self.Session = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )
        self.session = self.Session()
        # Create an isolated organization for this test.
        test_org = Organization(
            name="Replenishment Test Organization",
            slug="replenishment-test",
            email="replenishment-test@example.test",
            phone="0000000000",
        )

        self.session.add(test_org)
        self.session.commit()
        self.session.refresh(test_org)

        bind_session_to_organization(
            self.session,
            test_org.id,
        )

        from models.product import Product
        from models.supplier import Supplier

        self.supplier = Supplier(name="Integration Test Supplier")
        self.session.add(self.supplier)
        self.session.flush()

        self.product = Product(
            name="Integration Test Product",
            sku="TEST-REPL-001",
            cost_price=Decimal("10.00"),
            selling_price=Decimal("15.00"),
            min_stock=0,
            max_stock=100,
            preferred_supplier_id=self.supplier.id,
        )
        self.session.add(self.product)
        self.session.flush()

    def tearDown(self):
        self.session.close()
        self.engine.dispose()

    def add_order(
        self,
        order_number,
        status,
        quantity,
        received_quantity=0,
    ):
        """Create a test purchase order and one associated item."""
        from models.purchase_order import PurchaseOrder, PurchaseOrderItem

        order = PurchaseOrder(
            order_number=order_number,
            supplier_id=self.supplier.id,
            status=status,
            total_amount=Decimal("100.00"),
        )
        self.session.add(order)
        self.session.flush()

        item = PurchaseOrderItem(
            purchase_order_id=order.id,
            product_id=self.product.id,
            quantity=Decimal(str(quantity)),
            received_quantity=Decimal(str(received_quantity)),
            unit_cost=Decimal("10.00"),
            line_total=Decimal(str(quantity)) * Decimal("10.00"),
        )
        self.session.add(item)
        self.session.flush()

        return order

    def test_only_eligible_orders_count_as_incoming(self):
        self.add_order("PO-TEST-001", "DRAFT", 100)
        self.add_order("PO-TEST-002", "ORDERED", 10)
        self.add_order("PO-TEST-003", "PARTIALLY_RECEIVED", 8, 5)
        self.add_order("PO-TEST-004", "RECEIVED", 50)

        incoming = _incoming_by_product(self.session)

        # ORDERED: 10 remaining
        # PARTIALLY_RECEIVED: 8 - 5 = 3 remaining
        # DRAFT and RECEIVED: excluded
        self.assertEqual(incoming[self.product.id], 13.0)

    def test_partially_received_order_counts_only_remaining_quantity(self):
        self.add_order("PO-TEST-005", "PARTIALLY_RECEIVED", 12, 7)

        incoming = _incoming_by_product(self.session)

        self.assertEqual(incoming[self.product.id], 5.0)

    def test_fully_received_quantity_does_not_count_as_incoming(self):
        self.add_order("PO-TEST-006", "PARTIALLY_RECEIVED", 10, 10)

        incoming = _incoming_by_product(self.session)

        self.assertEqual(incoming, {})

    def test_empty_purchase_orders_return_no_incoming_stock(self):
        incoming = _incoming_by_product(self.session)

        self.assertEqual(incoming, {})

    def test_multiple_orders_are_aggregated(self):
        self.add_order("PO-TEST-007", "ORDERED", 4)
        self.add_order("PO-TEST-008", "ORDERED", 6)
        self.add_order("PO-TEST-009", "PARTIALLY_RECEIVED", 10, 8)

        incoming = _incoming_by_product(self.session)

        # 4 + 6 + (10 - 8) = 12
        self.assertEqual(incoming[self.product.id], 12.0)
    def test_received_quantity_exceeds_ordered_is_flagged(self):
        from services.inventory_replenishment_safeguards import (
            validate_purchase_order_data,
        )

        self.add_order(
            "PO-TEST-010",
            "PARTIALLY_RECEIVED",
            5,
            8,
        )

        issues = validate_purchase_order_data(self.session)

        self.assertTrue(
            any(
                issue["issue"] == "RECEIVED_EXCEEDS_ORDERED"
                for issue in issues
            )
        )

    def test_unexpected_order_status_is_flagged(self):
        from services.inventory_replenishment_safeguards import (
            validate_purchase_order_data,
        )

        self.add_order("PO-TEST-011", "UNKNOWN_STATUS", 5)

        issues = validate_purchase_order_data(self.session)

        self.assertTrue(
            any(
                issue["issue"] == "UNEXPECTED_ORDER_STATUS"
                for issue in issues
            )
        )

    def test_valid_purchase_order_has_no_validation_issues(self):
        from services.inventory_replenishment_safeguards import (
            validate_purchase_order_data,
        )

        self.add_order("PO-TEST-012", "ORDERED", 10, 3)

        issues = validate_purchase_order_data(self.session)

        self.assertEqual(issues, [])

    def test_product_with_purchase_order_issue_requires_manual_review(self):
        from services.inventory_replenishment_safeguards import (
            get_inventory_intelligence_with_incoming,
        )

        self.add_order(
            "PO-TEST-014",
            "PARTIALLY_RECEIVED",
            5,
            8,
        )

        result = get_inventory_intelligence_with_incoming(self.session)

        product_rows = [
            row
            for row in result["recommendations"]
            if row.get("product_id") == self.product.id
        ]

        self.assertTrue(
            product_rows,
            "Expected the test product in inventory recommendations.",
        )

        row = product_rows[0]

        self.assertTrue(row["review_required"])
        self.assertEqual(row["adjusted_suggested_order_quantity"], 0.0)
        self.assertEqual(row["replenishment_action"], "MANUAL REVIEW")
        self.assertTrue(row["purchase_order_data_issues"])

    def test_validation_issues_are_exposed_in_intelligence_result(self):
        from services.inventory_replenishment_safeguards import (
            get_inventory_intelligence_with_incoming,
        )

        self.add_order(
            "PO-TEST-013",
            "PARTIALLY_RECEIVED",
            5,
            8,
        )

        result = get_inventory_intelligence_with_incoming(self.session)

        self.assertGreaterEqual(
            result["purchase_order_validation_issue_count"],
            1,
        )

        self.assertTrue(
            any(
                issue["issue"] == "RECEIVED_EXCEEDS_ORDERED"
                for issue in result["purchase_order_validation_issues"]
            )
        )

    def test_validation_does_not_modify_purchase_order_records(self):
        from models.purchase_order import PurchaseOrderItem
        from services.inventory_replenishment_safeguards import (
            get_inventory_intelligence_with_incoming,
        )

        order = self.add_order(
            "PO-TEST-015",
            "PARTIALLY_RECEIVED",
            5,
            8,
        )

        item = (
            self.session.query(PurchaseOrderItem)
            .filter(
                PurchaseOrderItem.purchase_order_id == order.id
            )
            .one()
        )

        original_status = order.status
        original_quantity = item.quantity
        original_received_quantity = item.received_quantity

        get_inventory_intelligence_with_incoming(self.session)

        self.session.refresh(order)
        self.session.refresh(item)

        self.assertEqual(order.status, original_status)
        self.assertEqual(item.quantity, original_quantity)
        self.assertEqual(
            item.received_quantity,
            original_received_quantity,
        )

    def test_unexpected_order_status_requires_manual_review(self):
        from services.inventory_replenishment_safeguards import (
            get_inventory_intelligence_with_incoming,
        )

        self.add_order(
            "PO-TEST-016",
            "UNKNOWN_STATUS",
            5,
        )

        result = get_inventory_intelligence_with_incoming(self.session)

        self.assertGreaterEqual(
            result["purchase_order_validation_issue_count"],
            1,
        )

        self.assertTrue(
            any(
                issue["issue"] == "UNEXPECTED_ORDER_STATUS"
                for issue in result["purchase_order_validation_issues"]
            )
        )

        product_rows = [
            row
            for row in result["recommendations"]
            if row.get("product_id") == self.product.id
        ]

        self.assertTrue(
            product_rows,
            "Expected the test product in inventory recommendations.",
        )

        for row in result["recommendations"]:
            self.assertTrue(row["review_required"])
            self.assertEqual(
                row["replenishment_action"],
                "MANUAL REVIEW",
            )
            self.assertEqual(
                row["adjusted_suggested_order_quantity"],
                0.0,
            )


if __name__ == "__main__":
    unittest.main()