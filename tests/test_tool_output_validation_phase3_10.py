"""Focused Phase 3.10 tests for strict tool-output validation."""
from decimal import Decimal
import math

import pytest

from assistant.tool_registry import _validate_result


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        0,
        123,
        12.5,
        "inventory result",
        [],
        {},
        {"stock": 12, "items": [{"name": "Cola", "quantity": 4}]},
    ],
)
def test_valid_json_compatible_values_are_preserved(value):
    assert _validate_result(value) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected(value):
    with pytest.raises(ValueError, match="non-finite"):
        _validate_result(value)


def test_non_string_dictionary_keys_are_rejected():
    with pytest.raises(ValueError, match="non-string key"):
        _validate_result({1: "invalid key"})


def test_unsupported_values_are_rejected():
    with pytest.raises(ValueError, match="Unsupported tool result type"):
        _validate_result(Decimal("1.25"))


def test_nested_unsupported_value_is_rejected():
    with pytest.raises(ValueError, match="Unsupported tool result type"):
        _validate_result({"result": ["ok", object()]})


def test_circular_list_reference_is_rejected():
    value = []
    value.append(value)
    with pytest.raises(ValueError, match="circular reference"):
        _validate_result(value)


def test_circular_dictionary_reference_is_rejected():
    value = {}
    value["self"] = value
    with pytest.raises(ValueError, match="circular reference"):
        _validate_result(value)


def test_excessively_nested_result_is_rejected():
    value = "leaf"
    for _ in range(22):
        value = [value]
    with pytest.raises(ValueError, match="maximum nesting depth"):
        _validate_result(value)


def test_shared_but_non_circular_object_is_allowed():
    shared = {"quantity": 3}
    assert _validate_result({"first": shared, "second": shared}) == {
        "first": {"quantity": 3},
        "second": {"quantity": 3},
    }
