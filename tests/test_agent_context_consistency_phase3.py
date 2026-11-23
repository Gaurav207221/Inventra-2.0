"""Regression tests for conversation memory on optional agent success paths."""
import sys
import types
from types import SimpleNamespace
from datetime import datetime, timezone
import assistant.copilot_service as copilot


def _base_context():
    return {
        "memory_version": 1,
        "last_activity_at": datetime.now(timezone.utc).isoformat(),
        "last_intent": "product_info",
        "last_product": {"name": "Pepsi 2L", "sku": "BEV-002"},
        "last_product_query": "Pepsi 2L",
        "last_product_sku": "BEV-002",
        "previous_results": [{"type": "product", "name": "Pepsi 2L", "sku": "BEV-002"}],
    }


def test_ollama_success_records_intent_and_preserves_product_memory(monkeypatch):
    monkeypatch.setattr(copilot, "_is_inventory_mutation_request", lambda question: False)
    monkeypatch.setattr(copilot, "_should_use_multi_tool_path", lambda question: False)
    fake_agent = types.ModuleType("assistant.ollama_inventory_agent")
    fake_agent.run_ollama_inventory_agent = lambda **kwargs: {
        "status": "success",
        "final_answer": "There are 3 active products.",
        "updated_context": {"last_agent_question": kwargs["question"]},
    }
    monkeypatch.setitem(sys.modules, "assistant.ollama_inventory_agent", fake_agent)
    monkeypatch.setenv("INVENTRA_USE_OLLAMA_TOOL_AGENT", "1")

    answer, context = copilot.answer_question(
        session=object(), prompt="Summarize inventory", context=_base_context()
    )

    assert "3 active products" in answer
    assert context["last_intent"] == "ollama_agent"
    assert context["last_product"]["sku"] == "BEV-002"
    assert context["last_product_sku"] == "BEV-002"
    assert context["last_agent_question"] == "Summarize inventory"
    assert context["previous_results"][-1] == {"type": "ollama_agent"}
    assert context["memory_version"] == 1
    assert context["last_activity_at"]


def test_langgraph_success_records_intent_and_preserves_product_memory(monkeypatch):
    monkeypatch.setattr(copilot, "_is_inventory_mutation_request", lambda question: False)
    monkeypatch.setattr(copilot, "_should_use_multi_tool_path", lambda question: True)

    class FakeUnderstandingEngine:
        def understand(self, question, context=None):
            return SimpleNamespace(
                status="understood",
                requires_clarification=False,
                intents=["low_stock", "sales_summary"],
            )

    monkeypatch.setattr(copilot, "UnderstandingEngine", FakeUnderstandingEngine)
    fake_graph = types.ModuleType("assistant.copilot_graph")
    fake_graph.run_inventory_agent = lambda **kwargs: {
        "status": "success",
        "final_answer": "Low-stock and sales summary completed.",
    }
    monkeypatch.setitem(sys.modules, "assistant.copilot_graph", fake_graph)
    monkeypatch.setenv("INVENTRA_USE_INVENTORY_AGENT_GRAPH", "1")

    answer, context = copilot.answer_question(
        session=object(),
        prompt="Show low stock and sales summary",
        context=_base_context(),
    )

    assert "summary completed" in answer
    assert context["last_intent"] == "inventory_agent_graph"
    assert context["last_product"]["sku"] == "BEV-002"
    assert context["last_product_sku"] == "BEV-002"
    assert context["previous_results"][-1] == {"type": "inventory_agent_graph"}
    assert context["memory_version"] == 1
    assert context["last_activity_at"]
