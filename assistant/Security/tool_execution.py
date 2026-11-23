"""This is the place where tools are called, but only if the user is allowed.
It also keeps a trace of the execution, without saving any private data."""
from time import perf_counter
from assistant.Security.authorization import authorize_tool_execution
from assistant.tool_tracing import emit_tool_trace, new_trace_id, safe_result_metrics


def invoke_authorized_tool(session, context, tool_name, tool, arguments):
    """Authorize immediately before execution and trace metadata only."""
    trace_id = new_trace_id()
    started = perf_counter()
    status = "blocked"
    error_code = "authorization_denied"
    result_bytes = record_count = 0
    try:
        authorize_tool_execution(session, context, tool_name)
        if not isinstance(arguments, dict):
            status = "error"
            error_code = "invalid_arguments"
            raise ValueError("Tool arguments must be an object.")
        result = tool.invoke(arguments)
        result_bytes, record_count = safe_result_metrics(result)
        status = "success"
        error_code = None
        return result
    except PermissionError:
        status = "blocked"
        error_code = "authorization_denied"
        raise
    except Exception:
        if status != "error":
            status = "error"
            error_code = "tool_execution_error"
        raise
    finally:
        emit_tool_trace(
            trace_id=trace_id, tool_name=tool_name, status=status,
            duration_ms=(perf_counter() - started) * 1000,
            result_bytes=result_bytes, record_count=record_count,
            error_code=error_code,
        )
