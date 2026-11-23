# common execution limits for Inventra read-only graph workflows
from __future__ import annotations

MAX_TOOL_CALLS_PER_REQUEST = 7


def tool_call_limit_exceeded(current_count: int, requested_count: int) -> bool:
    """Return True when a requested batch would exceed the request-wide cap."""
    if (
        isinstance(current_count, bool)
        or not isinstance(current_count, int)
        or current_count < 0
        or isinstance(requested_count, bool)
        or not isinstance(requested_count, int)
        or requested_count < 0
    ):
        return True
    return current_count + requested_count > MAX_TOOL_CALLS_PER_REQUEST
