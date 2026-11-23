import unittest
import math
from services.inventory_replenishment_safeguards import _number
from unittest.mock import patch

from services.inventory_replenishment_safeguards import (
    get_inventory_intelligence_with_incoming,
)
def adjusted_quantity(suggested, incoming):
    return max(0.0, float(suggested) - float(incoming))

class ReplenishmentMathTests(unittest.TestCase):
    def test_no_incoming(self):
        self.assertEqual(adjusted_quantity(10, 0), 10)

    def test_partial_incoming(self):
        self.assertEqual(adjusted_quantity(10, 4), 6)

    def test_incoming_covers_suggestion(self):
        self.assertEqual(adjusted_quantity(10, 12), 0)

    def test_never_negative(self):
        self.assertGreaterEqual(adjusted_quantity(2, 9), 0)

    def test_decimal_number_conversion(self):
        from decimal import Decimal
        self.assertEqual(_number(Decimal("2.500")), 2.5)
    def test_nan_uses_default_value(self):
        result = _number(float("nan"), default=0.0)
        self.assertEqual(result, 0.0)

    def test_infinity_uses_default_value(self):
        self.assertEqual(_number(float("inf"), default=0.0), 0.0)
        self.assertEqual(_number(float("-inf"), default=0.0), 0.0)

    def test_invalid_input_uses_default_value(self):
        self.assertEqual(_number("invalid", default=5.0), 5.0)
        self.assertEqual(_number(None, default=2.0), 2.0)

class StockoutRiskTests(unittest.TestCase):
    """Tests for stock coverage and urgent replenishment decisions."""

    def test_stockout_within_lead_time_and_safety_window(self):
        current_stock = 20.0
        daily_demand = 2.0
        lead_time_days = 7
        safety_stock_days = 3

        days_until_stockout = current_stock / daily_demand

        urgent_stock_risk = (
            days_until_stockout
            <= lead_time_days + safety_stock_days
        )

        self.assertEqual(days_until_stockout, 10.0)
        self.assertTrue(urgent_stock_risk)

    def test_stockout_outside_lead_time_and_safety_window(self):
        current_stock = 30.0
        daily_demand = 2.0
        lead_time_days = 7
        safety_stock_days = 3

        days_until_stockout = current_stock / daily_demand

        urgent_stock_risk = (
            days_until_stockout
            <= lead_time_days + safety_stock_days
        )

        self.assertEqual(days_until_stockout, 15.0)
        self.assertFalse(urgent_stock_risk)

    def test_zero_demand_does_not_calculate_stockout_days(self):
        current_stock = 20.0
        daily_demand = 0.0

        days_until_stockout = (
            current_stock / daily_demand
            if daily_demand > 0
            else None
        )

        self.assertIsNone(days_until_stockout)

    def test_urgent_replenishment_preserves_suggested_quantity(self):
        suggested = 12.0

        # Urgent cases retain the suggested quantity for human review.
        adjusted = suggested

        self.assertEqual(adjusted, 12.0)

    def test_normal_replenishment_accounts_for_incoming_stock(self):
        suggested = 12.0
        incoming = 5.0

        adjusted = max(0.0, suggested - incoming)

        self.assertEqual(adjusted, 7.0)


class ReplenishmentServiceTests(unittest.TestCase):

    def run_replenishment_service(
        self,
        product,
        incoming_quantity=0,
        validation_issues=None,
        suggested_quantity=12,
        lead_time_days=7,
        safety_stock_days=3,
    ):
        """Run the replenishment service with controlled dependency results."""

        mock_intelligence = {
            "recommendations": [
                {
                    "product_id": 1,
                    "product_name": "Test Product",
                    "current_stock": 8,
                    "forecast_daily_demand": 2,
                    "suggested_order_quantity": suggested_quantity,
                    "review_required": False,
                    **product,
                }
            ]
        }

        with (
            patch(
                "services.inventory_replenishment_safeguards.get_inventory_intelligence",
                return_value=mock_intelligence,
            ),
            patch(
                "services.inventory_replenishment_safeguards.validate_purchase_order_data",
                return_value=validation_issues or [],
            ),
            patch(
                "services.inventory_replenishment_safeguards._incoming_by_product",
                return_value={1: incoming_quantity},
            ),
        ):
            return get_inventory_intelligence_with_incoming(
                session=object(),
                lead_time_days=lead_time_days,
                safety_stock_days=safety_stock_days,
            )

    def test_urgent_stock_risk_preserves_suggested_quantity(self):
        """Urgent risk should not subtract incoming stock from the suggested quantity."""

        result = self.run_replenishment_service(
            product={},
            incoming_quantity=10,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 4.0)
        self.assertEqual(row["adjusted_suggested_order_quantity"], 12)
        self.assertTrue(row["review_required"])
        self.assertIn("URGENT REORDER REVIEW", row["replenishment_action"])
    def test_urgent_stock_risk_with_incoming_exceeding_suggestion(self):
        """Urgent stock risk must remain visible even when incoming stock
        exceeds the suggested order quantity.
        """

        result = self.run_replenishment_service(
            product={
                "current_stock": 8,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=20,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        # Current stock covers only four days of demand.
        self.assertEqual(
            row["estimated_days_until_stockout"],
            4.0,
        )

        # Preserve the recommendation for urgent human review.
        self.assertEqual(
            row["adjusted_suggested_order_quantity"],
            12,
        )
        self.assertTrue(row["review_required"])

        # Incoming delivery timing is unknown, so the risk remains urgent.
        self.assertEqual(
            row["replenishment_action"],
            "URGENT REORDER REVIEW — INCOMING ETA UNCONFIRMED",
        )

    def test_stockout_exactly_at_lead_time_boundary_is_urgent(self):
        """Stock coverage equal to lead time plus safety stock is urgent."""
        result = self.run_replenishment_service(
            product={
                "current_stock": 20,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 10.0)
        self.assertTrue(row["review_required"])
        self.assertEqual(
            row["replenishment_action"],
            "URGENT REORDER REVIEW",
        )

    def test_stockout_just_outside_lead_time_boundary_is_not_urgent(self):
        """Stock coverage above the lead-time and safety-stock window is not urgent."""
        result = self.run_replenishment_service(
            product={
                "current_stock": 22,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 11.0)
        self.assertFalse(row["review_required"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )

    def test_zero_demand_does_not_trigger_stockout_calculation(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 20,
                "forecast_daily_demand": 0,
            },
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertIsNone(row["estimated_days_until_stockout"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )

    def test_negative_demand_does_not_trigger_stockout_calculation(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 20,
                "forecast_daily_demand": -2,
            },
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertIsNone(row["estimated_days_until_stockout"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )

    def test_invalid_demand_does_not_crash_replenishment(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 20,
                "forecast_daily_demand": "invalid",
            },
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertIsNone(row["estimated_days_until_stockout"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )

    def test_zero_lead_time_and_safety_stock(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 4,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=0,
            suggested_quantity=12,
            lead_time_days=0,
            safety_stock_days=0,
        )

        # Stockout is estimated in 2 days.
        # With zero lead time and safety stock, this is not urgent.
        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 2.0)
        self.assertFalse(row["review_required"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )

    def test_negative_lead_time_and_safety_stock_do_not_crash(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 8,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=0,
            suggested_quantity=12,
            lead_time_days=-7,
            safety_stock_days=-3,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 4.0)
        self.assertFalse(row["review_required"])
        self.assertEqual(
            row["replenishment_action"],
            "REVIEW REORDER",
        )
    def test_urgent_stockout_with_partial_incoming_preserves_suggestion(self):
        result = self.run_replenishment_service(
            product={
                "current_stock": 4,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=5,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 2.0)
        self.assertEqual(row["incoming_purchase_order_quantity"], 5)
        self.assertEqual(row["adjusted_suggested_order_quantity"], 12)
        self.assertTrue(row["review_required"])
        self.assertEqual(
            row["replenishment_action"],
            "URGENT REORDER REVIEW — INCOMING ETA UNCONFIRMED",
        )
    def test_normal_risk_subtracts_incoming_quantity(self):
        """Outside the urgent window, incoming stock reduces the adjusted quantity."""

        result = self.run_replenishment_service(
            product={
                "current_stock": 40,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=5,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["estimated_days_until_stockout"], 20.0)
        self.assertEqual(row["adjusted_suggested_order_quantity"], 7)

    def test_purchase_order_data_issue_requires_manual_review(self):
        """Invalid purchase-order data must prevent automated replenishment decisions."""

        result = self.run_replenishment_service(
            product={},
            incoming_quantity=10,
            validation_issues=[
                {
                    "product_id": 1,
                    "issue": "Test purchase-order data issue",
                }
            ],
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertTrue(row["review_required"])
        self.assertEqual(row["adjusted_suggested_order_quantity"], 0)
        self.assertEqual(row["replenishment_action"], "MANUAL REVIEW")

    def test_existing_review_requirement_is_preserved(self):
        """A recommendation already requiring review must not trigger an automatic order."""

        result = self.run_replenishment_service(
            product={"review_required": True},
            incoming_quantity=0,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertTrue(row["review_required"])
        self.assertEqual(row["adjusted_suggested_order_quantity"], 0)
        self.assertEqual(row["replenishment_action"], "MANUAL REVIEW")

    def test_order_level_issue_requires_manual_review(self):
        """An order-level inconsistency must block automated replenishment."""

        result = self.run_replenishment_service(
            product={
                "current_stock": 40,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=5,
            validation_issues=[
                {
                    "product_id": None,
                    "issue": "UNEXPECTED_ORDER_STATUS",
                }
            ],
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertTrue(row["review_required"])
        self.assertEqual(
            row["adjusted_suggested_order_quantity"],
            0,
        )
        self.assertEqual(
            row["replenishment_action"],
            "MANUAL REVIEW",
        )
    def test_order_level_issue_flags_all_products_for_review(self):
        """An order-level issue must flag every recommendation for review."""

        recommendations = [
            {
                "product_id": 1,
                "product_name": "Product A",
                "current_stock": 40,
                "forecast_daily_demand": 2,
                "suggested_order_quantity": 12,
                "review_required": False,
            },
            {
                "product_id": 2,
                "product_name": "Product B",
                "current_stock": 50,
                "forecast_daily_demand": 2,
                "suggested_order_quantity": 8,
                "review_required": False,
            },
        ]

        with (
            patch(
                "services.inventory_replenishment_safeguards.get_inventory_intelligence",
                return_value={"recommendations": recommendations},
            ),
            patch(
                "services.inventory_replenishment_safeguards.validate_purchase_order_data",
                return_value=[
                    {
                        "product_id": None,
                        "issue": "UNEXPECTED_ORDER_STATUS",
                    }
                ],
            ),
            patch(
                "services.inventory_replenishment_safeguards._incoming_by_product",
                return_value={1: 5, 2: 3},
            ),
        ):
            result = get_inventory_intelligence_with_incoming(
                session=object(),
                lead_time_days=7,
                safety_stock_days=3,
            )

        self.assertEqual(len(result["recommendations"]), 2)

        for row in result["recommendations"]:
            with self.subTest(product=row["product_name"]):
                self.assertTrue(row["review_required"])
                self.assertEqual(
                        row["adjusted_suggested_order_quantity"],
                        0,
                    )
                self.assertEqual(
                        row["replenishment_action"],
                        "MANUAL REVIEW",
                    )

    def test_incoming_stock_covers_normal_suggestion(self):
        """Sufficient incoming stock should prevent a new suggested order."""

        result = self.run_replenishment_service(
            product={
                "current_stock": 40,
                "forecast_daily_demand": 2,
            },
            incoming_quantity=15,
            suggested_quantity=12,
        )

        row = result["recommendations"][0]

        self.assertEqual(row["adjusted_suggested_order_quantity"], 0)
        self.assertEqual(
            row["replenishment_action"],
            "WAIT / VERIFY INCOMING",
        )
if __name__ == "__main__":
    unittest.main()
