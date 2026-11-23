import json
import logging
from unittest.mock import Mock
import pytest
from assistant.tool_policy import validate_tool_arguments, MAX_RESULT_BYTES
from assistant.tool_registry import _validate_result
from assistant.tool_tracing import safe_result_metrics, emit_tool_trace

@pytest.mark.parametrize("name,args", [
    ("find_product", {"query": "SKU-1"}),
    ("get_product_movements", {"query": "SKU-1", "limit": 20}),
    ("get_product_sales_history", {"query": "SKU-1", "limit": 5}),
    ("get_inventory_summary", {}),
])
def test_valid_arguments(name,args):
    assert validate_tool_arguments(name,args) == (True,None)

def test_bool_limit_rejected():
    ok, message = validate_tool_arguments("get_product_movements", {"query":"SKU-1", "limit":True})
    assert not ok and "whole number" in message

def test_unknown_tool_rejected():
    assert validate_tool_arguments("arbitrary_sql", {})[0] is False

def test_result_collection_limit_rejected():
    with pytest.raises(ValueError, match="collection length"):
        _validate_result([{}] * 102)

def test_trace_metrics_do_not_return_payload():
    size,count = safe_result_metrics([{"sku":"SKU-1"}])
    assert size > 0 and count == 1

def test_trace_sink_failure_is_swallowed(monkeypatch):
    import assistant.tool_tracing as tracing
    monkeypatch.setattr(tracing._LOGGER,"info",lambda *a,**k: (_ for _ in ()).throw(RuntimeError()))
    assert emit_tool_trace(trace_id="x",tool_name="find_product",status="success",duration_ms=1) is None
