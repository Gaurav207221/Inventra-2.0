#Privacy-safe tool execution tracing for Inventra Copilot.
import logging
import secrets

_LOGGER = logging.getLogger("inventra.copilot.tools")


def new_trace_id():
    return secrets.token_hex(8)


def emit_tool_trace(*, trace_id, tool_name, status, duration_ms,
                    result_bytes=0, record_count=0, error_code=None):
    """Emit metadata only; tracing failures must never affect tool execution."""
    try:
        _LOGGER.info(
            "copilot_tool_trace",
            extra={
                "trace_id": str(trace_id),
                "tool_name": str(tool_name),
                "tool_status": str(status),
                "duration_ms": max(0, int(duration_ms)),
                "result_bytes": max(0, int(result_bytes)),
                "record_count": max(0, int(record_count)),
                "error_code": error_code,
            },
        )
    except Exception:
        # Observability must not become an execution dependency.
        return None


def safe_result_metrics(value):
    """Return only size/count metrics; never return or log the payload."""
    import json
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        count = len(value) if isinstance(value, (list, dict)) else 1
        return len(encoded), count
    except Exception:
        return 0, 0
