import unittest
from decimal import Decimal

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import models  # Register all SQLAlchemy models
from unittest.mock import MagicMock
from database.base import Base
from models.product import Product
from models.supplier import Supplier
from models.purchase_order import PurchaseOrder, PurchaseOrderItem

from services.inventory_replenishment_safeguards import (
    _incoming_by_product,
    validate_purchase_order_data,
    get_inventory_intelligence_with_incoming,
)
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization

class PurchaseOrderDatabaseIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create an isolated in-memory SQLite database."""

        models.register_models()

        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        Base.metadata.create_all(bind=cls.engine)

        cls.SessionLocal = sessionmaker(
            bind=cls.engine,
            expire_on_commit=False,
        )

        # Create one organization for this test class.
        with cls.SessionLocal() as db:
            test_org = Organization(
                name="Purchase Order Test Organization",
                slug="purchase-order-test",
                email="purchase-order-test@example.test",
                phone="0000000000",
            )
            db.add(test_org)
            db.commit()
            db.refresh(test_org)

            cls.organization_id = test_org.id

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(bind=cls.engine)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.SessionLocal()

        bind_session_to_organization(
            self.session,
            self.organization_id,
        )

        self.supplier = Supplier(
            name="Integration Test Supplier",
        )

        self.product = Product(
            name="Integration Test Product",
            sku="TEST-PO-001",
            cost_price=Decimal("10.00"),
            selling_price=Decimal("15.00"),
            min_stock=5,
            max_stock=100,
        )

        self.session.add_all([self.supplier, self.product])
        self.session.flush()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def create_order(
        self,
        order_number,
        status,
        quantity,
        received_quantity=0,
    ):
        """Create a purchase order and item in the test database."""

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
            line_total=Decimal("100.00"),
        )

        self.session.add(item)
        self.session.flush()

        return order

    def validate_mocked_order_item(
        self,
        quantity,
        received_quantity,
    ):
        """Validate purchase-order data without database constraints."""

        order = PurchaseOrder(
            id=1,
            order_number="PO-MOCK-001",
            supplier_id=self.supplier.id,
            status="ORDERED",
            total_amount=Decimal("100.00"),
        )

        item = PurchaseOrderItem(
            purchase_order_id=1,
            product_id=self.product.id,
            quantity=Decimal(str(quantity)),
            received_quantity=Decimal(str(received_quantity)),
            unit_cost=Decimal("10.00"),
            line_total=Decimal("100.00"),
        )

        session = MagicMock()

        order_query = MagicMock()
        order_query.all.return_value = [order]

        item_query = MagicMock()
        item_query.filter.return_value.all.return_value = [item]

        session.query.side_effect = [
            order_query,
            item_query,
        ]

        return validate_purchase_order_data(session)
    def test_urgent_replenishment_with_real_incoming_purchase_order(self):
        """Urgent stock risk must remain visible when an actual PO exists."""

        from unittest.mock import patch

        self.create_order(
            "PO-URGENT-TEST",
            "ORDERED",
            quantity=5,
            received_quantity=0,
        )

        mock_intelligence = {
            "recommendations": [
                {
                    "product_id": self.product.id,
                    "product_name": self.product.name,
                    "current_stock": 4,
                    "forecast_daily_demand": 2,
                    "suggested_order_quantity": 12,
                    "review_required": False,
                }
            ]
        }

        with patch(
            "services.inventory_replenishment_safeguards"
            ".get_inventory_intelligence",
            return_value=mock_intelligence,
        ):
            result = get_inventory_intelligence_with_incoming(
                session=self.session,
                lead_time_days=7,
                safety_stock_days=3,
            )

        row = result["recommendations"][0]

        # Verify the actual purchase order is included.
        self.assertEqual(
            row["incoming_purchase_order_quantity"],
            5,
        )

        # Current stock covers only two days of demand.
        self.assertEqual(
            row["estimated_days_until_stockout"],
            2.0,
        )

        # Unknown delivery timing must not hide urgent stock risk.
        self.assertEqual(
            row["replenishment_action"],
            "URGENT REORDER REVIEW — INCOMING ETA UNCONFIRMED",
        )

        # Preserve the original recommendation for human review.
        self.assertEqual(
            row["adjusted_suggested_order_quantity"],
            12,
        )
        self.assertTrue(row["review_required"])
    def test_ordered_purchase_order_counts_remaining_quantity(self):
        self.create_order(
            "PO-TEST-001",
            "ORDERED",
            quantity=20,
            received_quantity=0,
        )

        incoming = _incoming_by_product(self.session)

        self.assertEqual(incoming[self.product.id], 20.0)

    def test_partially_received_order_counts_only_remaining_quantity(self):
        self.create_order(
            "PO-TEST-002",
            "PARTIALLY_RECEIVED",
            quantity=20,
            received_quantity=8,
        )

        incoming = _incoming_by_product(self.session)

        self.assertEqual(incoming[self.product.id], 12.0)

    def test_draft_order_is_excluded_from_incoming_stock(self):
        self.create_order(
            "PO-TEST-003",
            "DRAFT",
            quantity=20,
            received_quantity=0,
        )

        incoming = _incoming_by_product(self.session)

        self.assertNotIn(self.product.id, incoming)

    def test_fully_received_order_is_excluded_from_incoming_stock(self):
        self.create_order(
            "PO-TEST-004",
            "RECEIVED",
            quantity=20,
            received_quantity=20,
        )

        incoming = _incoming_by_product(self.session)

        self.assertNotIn(self.product.id, incoming)

    def test_multiple_orders_aggregate_remaining_quantities(self):
        self.create_order(
            "PO-TEST-005",
            "ORDERED",
            quantity=20,
            received_quantity=0,
        )

        self.create_order(
            "PO-TEST-006",
            "PARTIALLY_RECEIVED",
            quantity=15,
            received_quantity=5,
        )

        incoming = _incoming_by_product(self.session)

        # 20 outstanding + 10 outstanding = 30
        self.assertEqual(incoming[self.product.id], 30.0)

    def test_unexpected_order_status_is_reported(self):
        self.create_order(
            "PO-TEST-007",
            "UNKNOWN_STATUS",
            quantity=10,
            received_quantity=0,
        )

        issues = validate_purchase_order_data(self.session)

        matching_issues = [
            issue
            for issue in issues
            if issue["order_number"] == "PO-TEST-007"
        ]

        self.assertTrue(matching_issues)

        self.assertTrue(
            any(
                issue["issue"] == "UNEXPECTED_ORDER_STATUS"
                for issue in matching_issues
            )
        )

    def test_received_quantity_exceeding_ordered_is_reported(self):
        self.create_order(
            "PO-TEST-008",
            "PARTIALLY_RECEIVED",
            quantity=10,
            received_quantity=12,
        )

        issues = validate_purchase_order_data(self.session)

        matching_issues = [
            issue
            for issue in issues
            if issue["order_number"] == "PO-TEST-008"
        ]

        self.assertTrue(
            any(
                issue["issue"] == "RECEIVED_EXCEEDS_ORDERED"
                for issue in matching_issues
            )
        )
    def test_zero_ordered_quantity_is_reported(self):
        issues = self.validate_mocked_order_item(
            quantity=0,
            received_quantity=0,
        )

        self.assertTrue(
            any(
                issue["issue"] == "INVALID_ORDERED_QUANTITY"
                for issue in issues
            )
        )

    def test_negative_ordered_quantity_is_reported(self):
        issues = self.validate_mocked_order_item(
            quantity=-5,
            received_quantity=0,
        )

        self.assertTrue(
            any(
                issue["issue"] == "INVALID_ORDERED_QUANTITY"
                for issue in issues
            )
        )

    def test_negative_received_quantity_is_reported(self):
        issues = self.validate_mocked_order_item(
            quantity=10,
            received_quantity=-2,
        )

        self.assertTrue(
            any(
                issue["issue"] == "INVALID_RECEIVED_QUANTITY"
                for issue in issues
            )
        )
    def test_invalid_order_does_not_create_negative_incoming_quantity(self):
        self.create_order(
            "PO-TEST-009",
            "PARTIALLY_RECEIVED",
            quantity=10,
            received_quantity=12,
        )

        incoming = _incoming_by_product(self.session)

        self.assertGreaterEqual(incoming.get(self.product.id, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()