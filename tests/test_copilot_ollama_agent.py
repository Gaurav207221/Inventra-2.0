"""Regression tests for the optional Ollama tool-calling graph.

Run inside the full Inventra project:
    python -m pytest tests/test_copilot_ollama_agent.py -v
"""
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

import assistant.ollama_inventory_agent as agent
import assistant.Security.tool_execution as tool_execution
from assistant.Security.execution_context import ExecutionContext


class FakeTool:
    name = "get_inventory_summary"

    def invoke(self, args):
        assert args == {}
        return {
            "active_products": 3,
            "total_units": 25,
            "estimated_stock_cost_value": 500.0,
            "currency_code": "INR",
            "currency_symbol": "â‚¹",
            "low_stock_count": 1,
            "out_of_stock_count": 0,
        }


class FakeBoundModel:
    def __init__(self, final_answer="There are 3 active products and 25 units in stock."):
        self.calls = 0
        self.final_answer = final_answer

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "get_inventory_summary",
                    "args": {},
                    "id": "test-call-1",
                    "type": "tool_call",
                }],
            )
        assert any(isinstance(message, ToolMessage) for message in messages)
        return AIMessage(content=self.final_answer)


class FakeProvider:
    config = SimpleNamespace(provider="ollama")

    def __init__(self, model):
        self.model = model

    def bind_tools(self, tools, **kwargs):
        assert [tool.name for tool in tools] == ["get_inventory_summary"]
        assert kwargs.get("tool_choice") == "auto"
        return self.model


def _execution_context():
    return ExecutionContext.create(
        user_id=1,
        organization_id=1,
        username="test-user",
        role="Staff",
        conversation_id="ollama-regression-test",
    )


def _patch_tools(monkeypatch):
    monkeypatch.setattr(
        agent,
        "build_inventory_tool_registry",
        lambda session, execution_context=None: [FakeTool()],
    )
    # Keep these tests focused on agent orchestration. The separate
    # authorization tests exercise the real DB-backed authorization checks.
    # This patch still exercises the real invoke_authorized_tool wrapper.
    monkeypatch.setattr(
        tool_execution,
        "authorize_tool_execution",
        lambda session, context, tool_name: True,
    )


def test_ollama_agent_calls_approved_tool_and_updates_context(monkeypatch):
    _patch_tools(monkeypatch)
    model = FakeBoundModel()
    result = agent.run_ollama_inventory_agent(
        "What is the inventory summary?",
        session=object(),
        context={"last_product_query": "Pepsi 2L"},
        provider=FakeProvider(model),
        execution_context=_execution_context(),
    )

    assert result["status"] == "success"
    assert "3 active products" in result["final_answer"]
    assert result["updated_context"]["last_agent_question"] == "What is the inventory summary?"
    assert model.calls == 2


def test_ollama_agent_rejects_unverified_numbers(monkeypatch):
    _patch_tools(monkeypatch)
    result = agent.run_ollama_inventory_agent(
        "What is the inventory summary?",
        session=object(),
        provider=FakeProvider(FakeBoundModel("There are 3 products and 999 units.")),
        execution_context=_execution_context(),
    )
    assert result["status"] == "error"
    assert (
        "safely" in result["error_message"].lower()
        or "unverified" in result["error_message"].lower()
    )


def test_ollama_agent_blocks_inventory_mutations_before_model_call(monkeypatch):
    _patch_tools(monkeypatch)
    model = FakeBoundModel()
    result = agent.run_ollama_inventory_agent(
        "Add 20 units to Pepsi stock.",
        session=object(),
        provider=FakeProvider(model),
        # Deliberately no execution context: mutation guard should run first.
    )
    assert result["status"] == "blocked"
    assert model.calls == 0


def test_ollama_agent_rejects_non_ollama_provider(monkeypatch):
    _patch_tools(monkeypatch)
    provider = FakeProvider(FakeBoundModel())
    provider.config = SimpleNamespace(provider="deterministic")
    result = agent.run_ollama_inventory_agent(
        "What is the inventory summary?",
        session=object(),
        provider=provider,
        execution_context=_execution_context(),
    )
    assert result["status"] == "error"


def test_ollama_agent_uses_application_currency_metadata(monkeypatch):
    _patch_tools(monkeypatch)
    answer = "The estimated stock cost value is â‚¹500.00 INR."
    model = FakeBoundModel(answer)
    result = agent.run_ollama_inventory_agent(
        "What is the total stock cost value?",
        session=object(),
        provider=FakeProvider(model),
        execution_context=_execution_context(),
    )

    assert result["status"] == "success"
    assert "â‚¹500.00" in result["final_answer"]
    assert "$500.00" not in result["final_answer"]


def test_ollama_agent_rejects_missing_execution_context(monkeypatch):
    _patch_tools(monkeypatch)
    model = FakeBoundModel()
    result = agent.run_ollama_inventory_agent(
        "What is the inventory summary?",
        session=object(),
        provider=FakeProvider(model),
    )

    assert result["status"] == "error"
    assert "trusted execution context" in result["error_message"].lower()
    assert model.calls == 0
