"""Static execution/security contracts against the live Inventra package.

This test intentionally resolves production modules from the repository instead
of depending on timestamped source snapshots or backup filenames.
"""
from pathlib import Path
import ast


def _repo_root():
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "assistant").is_dir():
            return parent
    raise AssertionError("Could not locate the repository's assistant package.")


ROOT = _repo_root()
GRAPH = ROOT / "assistant" / "copilot_graph.py"
OLLAMA = ROOT / "assistant" / "ollama_inventory_agent.py"
ROUTER = ROOT / "assistant" / "tool_router.py"
AUTH = ROOT / "assistant" / "Security" / "authorization.py"
EXECUTION = ROOT / "assistant" / "Security" / "tool_execution.py"
SERVICE = ROOT / "assistant" / "copilot_service.py"


def read(path):
    assert path.is_file(), f"Required production module is missing: {path}"
    return path.read_text(encoding="utf-8")


def parse(path):
    return ast.parse(read(path), filename=str(path))


def calls_named(tree, name):
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
    ]


def test_deterministic_graph_and_ollama_use_authorized_execution_boundary():
    assert calls_named(parse(GRAPH), "execute_validated_tool_plan")
    ollama_text = read(OLLAMA)
    assert calls_named(parse(OLLAMA), "invoke_authorized_tool")
    assert "isinstance(execution_context, ExecutionContext)" in ollama_text


def test_shared_wrapper_authorizes_before_invoking_tool():
    tree = parse(EXECUTION)
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "invoke_authorized_tool"
    )
    calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
    auth_calls = [
        node for node in calls
        if isinstance(node.func, ast.Name) and node.func.id == "authorize_tool_execution"
    ]
    invoke_calls = [
        node for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == "invoke"
    ]
    assert auth_calls and invoke_calls
    assert auth_calls[0].lineno < invoke_calls[0].lineno


def test_authorizer_revalidates_user_and_approved_read_only_tool():
    text = read(AUTH)
    assert "APPROVED_READ_ONLY_TOOLS" in text
    assert "ALLOWED_ROLES" in text
    assert "session.get(User, context.user_id)" in text
    assert "user.is_active" in text
    assert "user.role != context.role" in text
    assert "user.username != context.username" in text


def test_deterministic_graph_executes_only_planned_state():
    text = read(GRAPH)
    tree = parse(GRAPH)
    assert calls_named(tree, "execute_validated_tool_plan")
    assert 'state.get("status") != "planned"' in text
    assert 'execution_status not in {"success", "partial", "error"}' in text


def test_ollama_enforces_registered_tools_and_request_wide_call_limit():
    text = read(OLLAMA)
    assert "name not in tool_map" in text
    assert "tool_call_limit_exceeded" in text
    assert "MAX_TOOL_CALLS_PER_REQUEST" in text
    assert "invoke_authorized_tool" in text


def test_validated_plan_checks_limit_and_validates_before_invoking():
    text = read(ROUTER)
    tree = parse(ROUTER)
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute_validated_tool_plan"
    )
    body = ast.get_source_segment(text, fn)
    assert "MAX_TOOL_CALLS_PER_REQUEST" in body
    assert "_validate_tool_arguments" in body
    assert "invoke_authorized_tool" in body
    assert body.index("_validate_tool_arguments") < body.index("invoke_authorized_tool")


def test_service_handles_authorization_block_and_only_accepts_successful_ollama_answer():
    text = read(SERVICE)
    start = text.index('if os.getenv("INVENTRA_USE_OLLAMA_TOOL_AGENT"')
    end = text.index("# Optional complete LangGraph Inventory Agent", start)
    branch = text[start:end]
    assert 'agent_status == "blocked"' in branch
    assert 'agent_status == "success"' in branch
    assert "except PermissionError:" in branch
    assert "except Exception:" in branch
