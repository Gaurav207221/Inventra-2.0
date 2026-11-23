"""Edge-case tests for Inventra inventory intelligence.

These tests use a lightweight fake session and do not modify the database.
Run with: python -m pytest tests/test_inventory_intelligence_edge_cases.py -v
"""
from types import SimpleNamespace
from unittest.mock import Mock

from intelligence.inventory_intelligence import analyze_inventory


def make_row(*, product_id=1, name="Test Product", sku="TEST-001", minimum=5,
             maximum=50, quantity=10, inventory_exists=True, supplier_exists=False):
    product = SimpleNamespace(
        id=product_id, name=name, sku=sku, min_stock=minimum, max_stock=maximum,
        is_active=True, preferred_supplier_id=None,
    )
    inventory = SimpleNamespace(product_id=product_id, quantity=quantity) if inventory_exists else None
    supplier = SimpleNamespace(name="Test Supplier") if supplier_exists else None
    return product, inventory, supplier


def make_session(*rows):
    session = Mock()
    session.execute.return_value.all.return_value = list(rows)
    return session


def test_zero_demand_below_minimum_stock_still_recommends_replenishment():
    session = make_session(make_row(quantity=3, minimum=5))
    result = analyze_inventory(session, demand_by_product={1: 0})
    assert len(result) == 1
    assert result[0].current_stock == 3
    assert result[0].average_daily_demand == 0
    assert result[0].days_of_cover is None
    assert result[0].suggested_order_quantity == 2
    assert result[0].risk_level == "MEDIUM"


def test_missing_inventory_record_is_treated_as_zero_stock():
    session = make_session(make_row(minimum=4, inventory_exists=False))
    result = analyze_inventory(session)
    assert len(result) == 1
    assert result[0].current_stock == 0
    assert result[0].risk_level == "CRITICAL"
    assert result[0].suggested_order_quantity == 4


def test_valid_forecast_calculates_reorder_point_and_quantity():
    # Demand 2/day * (5 lead-time days + 2 safety days) = reorder point 14.
    session = make_session(make_row(quantity=10, minimum=5, maximum=50))
    result = analyze_inventory(
        session, demand_by_product={1: 2.0}, lead_time_days=5, safety_stock_days=2
    )
    assert result[0].average_daily_demand == 2.0
    assert result[0].reorder_point == 14.0
    assert result[0].suggested_order_quantity == 4
    assert result[0].risk_level == "HIGH"


def test_negative_demand_is_clamped_to_zero():
    session = make_session(make_row(quantity=10, minimum=5))
    result = analyze_inventory(session, demand_by_product={1: -3.0})
    assert result[0].average_daily_demand == 0
    assert result[0].days_of_cover is None
    assert result[0].suggested_order_quantity == 0


def test_non_finite_forecast_demand_is_handled_safely():
    # Desired contract: invalid forecasts must not crash or create infinite orders.
    # If this test fails, add finite-number validation in inventory_intelligence.py.
    session = make_session(make_row(quantity=10, minimum=5, maximum=50))
    result = analyze_inventory(session, demand_by_product={1: float("inf")})
    assert len(result) == 1
    assert result[0].average_daily_demand == 0
    assert result[0].reorder_point == 0
    assert result[0].suggested_order_quantity == 0


def test_contradictory_minimum_and_maximum_thresholds_are_explicitly_covered():
    # Existing behavior caps the order target at max_stock even when min_stock is higher.
    # This test documents the current behavior pending a business-rule decision.
    session = make_session(make_row(quantity=2, minimum=10, maximum=5))
    result = analyze_inventory(session)
    assert len(result) == 1
    assert result[0].suggested_order_quantity == 3
