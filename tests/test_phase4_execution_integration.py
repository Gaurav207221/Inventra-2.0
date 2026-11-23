from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSISTANT = ROOT / "assistant"
sys.path.insert(0, str(ROOT))


def source(name):
    return (ASSISTANT / name).read_text(encoding="utf-8")


def tree(name):
    return ast.parse(source(name), filename=name)


def function(name, function_name):
    node = next(
        item for item in tree(name).body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == function_name
    )
    return ast.get_source_segment(source(name), node)


def test_shared_tool_call_limit_is_seven_and_rejects_invalid_counts():
    from assistant.graph_execution_policy import (
        MAX_TOOL_CALLS_PER_REQUEST,
        tool_call_limit_exceeded,
    )

    assert MAX_TOOL_CALLS_PER_REQUEST == 7
    assert tool_call_limit_exceeded(0, 7) is False
    assert tool_call_limit_exceeded(6, 1) is False
    assert tool_call_limit_exceeded(6, 2) is True
    assert tool_call_limit_exceeded(-1, 1) is True
    assert tool_call_limit_exceeded(True, 1) is True


def test_both_deterministic_executors_stop_on_authorization_denial():
    text = source("tool_router.py")
    assert text.count("except PermissionError:") >= 2
    assert text.count('"status": "blocked"') >= 2
    assert text.count('"error_code": "authorization_denied"') >= 2
    assert "MAX_TOOL_CALLS_PER_REQUEST" in function("tool_router.py", "execute_tool_plan")
    assert "MAX_TOOL_CALLS_PER_REQUEST" in function("tool_router.py", "execute_validated_tool_plan")


def test_ollama_rejects_over_limit_batches_without_truncating_calls():
    execute = function("ollama_inventory_agent.py", "_execute_tools")
    assert "tool_call_limit_exceeded" in execute
    assert "enumerate(calls):" in execute
    assert "calls[:8]" not in execute
    assert '"status": "error"' in execute
    assert '"tool_call_count": next_call_count' in execute


def test_ollama_authorization_denial_is_a_terminal_blocked_state():
    execute = function("ollama_inventory_agent.py", "_execute_tools")
    route = function("ollama_inventory_agent.py", "_route_after_tool_execution")
    graph = function("ollama_inventory_agent.py", "build_ollama_inventory_agent_graph")
    assert '"status": "blocked"' in execute
    assert '"blocked"' in route
    assert "_route_after_tool_execution" in graph
    assert '"blocked": "blocked"' in graph


def test_copilot_service_does_not_fallback_after_blocked_agent_or_tool_result():
    service = function("copilot_service.py", "answer_question")
    assert service.count('agent_status == "blocked"') >= 2
    assert 'execution_result.get("status") == "blocked"' in service
    assert "except PermissionError:" in service


def test_deterministic_graph_preserves_blocked_execution_status():
    graph = source("copilot_graph.py")
    assert 'execution_status' in graph
    assert 'else "blocked_response" if state.get("status") == "blocked"' in graph
    blocked = function("copilot_graph.py", "_agent_blocked_response")
    assert 'state.get("execution_result")' in blocked
    formatter = function("copilot_graph.py", "format_inventory_agent_result")
    assert 'if status == "blocked"' in formatter


def test_service_uses_terminal_safe_authorization_response():
    service = function("copilot_service.py", "answer_question")
    assert "inventory tool authorization was denied" in service


def test_all_integrated_modules_compile():
    for name in (
        "graph_execution_policy.py",
        "tool_router.py",
        "ollama_inventory_agent.py",
        "copilot_graph.py",
        "copilot_service.py",
    ):
        ast.parse(source(name), filename=name)


def test_validated_executor_returns_blocked_and_stops_after_authorization_denial(monkeypatch):
    # Patch the already-loaded module instead of replacing sys.modules.
    # Reloading tool_router here can leave a second module instance behind,
    # contaminating tests that imported execute_validated_tool_plan earlier.
    from assistant import tool_router as router
    monkeypatch.setattr(router, "_is_mutation_request", lambda question: False)
    monkeypatch.setattr(router, "_validate_tool_arguments", lambda name, args: (True, None))
    monkeypatch.setattr(router, "get_inventory_tool_map", lambda session, execution_context=None: {"read_a": object(),"read_b": object(),})
    invoked = []

    def invoke(**kwargs):
        invoked.append(kwargs["tool_name"])
        if kwargs["tool_name"] == "read_b":
            raise PermissionError("role changed")
        return {"ok": True}

    monkeypatch.setattr(router, "invoke_authorized_tool", invoke)
    result = router.execute_validated_tool_plan(
        session=object(),
        question="summarize inventory and sales",
        plan=[
            {"tool_name": "read_a", "arguments": {}},
            {"tool_name": "read_b", "arguments": {}},
        ],
        execution_context=object(),
    )

    assert result["status"] == "blocked"
    assert result["error_code"] == "authorization_denied"
    assert invoked == ["read_a", "read_b"]


def test_standard_executor_returns_blocked_on_authorization_denial(monkeypatch):
    # Reuse the shared module instance so patches are restored cleanly.
    from assistant import tool_router as router
    monkeypatch.setattr(
        router,
        "build_tool_plan",
        lambda question, max_tool_calls: {
            "status": "success",
            "plan": [{"tool_name": "read_a", "arguments": {}}],
        },
    )
    monkeypatch.setattr(router, "get_inventory_tool_map", lambda session, execution_context=None: {"read_a": object()})
    monkeypatch.setattr(router, "_validate_tool_arguments", lambda name, args: (True, None))
    monkeypatch.setattr(
        router,
        "invoke_authorized_tool",
        lambda **kwargs: (_ for _ in ()).throw(PermissionError("denied")),
    )

    result = router.execute_tool_plan(
        session=object(),
        question="show stock summary",
        execution_context=object(),
    )
    assert result["status"] == "blocked"
    assert result["error_code"] == "authorization_denied"
