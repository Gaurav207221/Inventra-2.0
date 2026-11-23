from unittest.mock import Mock
import pytest
from assistant.Security import tool_execution


def test_authorized_invocation_calls_tool_and_traces(monkeypatch):
    monkeypatch.setattr(tool_execution,"authorize_tool_execution",lambda *a: True)
    traces=[]
    monkeypatch.setattr(tool_execution,"emit_tool_trace",lambda **kw: traces.append(kw))
    tool=Mock(); tool.invoke.return_value={"count":2}
    result=tool_execution.invoke_authorized_tool(Mock(),object(),"get_inventory_summary",tool,{})
    assert result == {"count":2}
    tool.invoke.assert_called_once_with({})
    assert traces[0]["status"] == "success"
    assert "result" not in traces[0]

def test_authorization_denial_never_invokes_tool(monkeypatch):
    monkeypatch.setattr(tool_execution,"authorize_tool_execution",lambda *a: (_ for _ in ()).throw(PermissionError()))
    traces=[]
    monkeypatch.setattr(tool_execution,"emit_tool_trace",lambda **kw: traces.append(kw))
    tool=Mock()
    with pytest.raises(PermissionError):
        tool_execution.invoke_authorized_tool(Mock(),object(),"get_inventory_summary",tool,{})
    tool.invoke.assert_not_called()
    assert traces[0]["status"] == "blocked"
