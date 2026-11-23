# optional read-only LangGraph agent using local Ollama tool calling
# uses only approved tools from tool_registry
# no SQL from model, no mutation operations
# deterministic Copilot is fallback and source of truth
from __future__ import annotations
import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from assistant.intent_classifier import _is_mutation_request
from assistant.llm_provider import get_llm_provider
from assistant.tool_registry import build_inventory_tool_registry
from assistant.Security.execution_context import ExecutionContext
from assistant.Security.tool_execution import invoke_authorized_tool
from assistant.graph_execution_policy import (
    MAX_TOOL_CALLS_PER_REQUEST,
    tool_call_limit_exceeded,
)


_SYSTEM_PROMPT = """You are Inventra's read-only inventory assistant.
Use approved inventory tools to retrieve all database facts needed to answer.
Never invent product names, SKUs, quantities, prices, dates, sales, or statistics.
Do not answer inventory-specific factual questions from general knowledge.
Use the conversation context to resolve follow-up references such as 'it',
'that one', or 'what about its risk'. If multiple products are plausible,
ask a concise question.
Only call tools whose purpose matches the user's request. You may call multiple
tools when necessary. Never request or claim to perform inventory mutations.
After tool results arrive, answer concisely using only facts in those results.
If a tool fails or returns ambiguous matches, explain that and ask for clarification.
For financial values, follow the currency metadata supplied by the application
or inventory tools. If currency_code is INR, use Indian rupees and the ₹ symbol.
Never assume USD or another currency. Never convert currencies.
If no currency is specified, report the numeric value without inventing a
currency symbol or currency name."""


class OllamaAgentState(TypedDict, total=False):
    question: str
    context: dict[str, Any]
    messages: list[Any]
    bound_model: Any
    tool_map: dict[str, Any]
    session: Any
    execution_context: ExecutionContext
    tool_results: list[dict[str, Any]]
    iteration_count: int
    max_iterations: int
    tool_call_count: int
    final_answer: str
    status: str
    error_code: str | None
    error_message: str | None
    updated_context: dict[str, Any]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part).strip()
    return ""


def _safe_context_text(context: dict[str, Any]) -> str:
    """Pass only a small, allow-listed summary of prior Copilot context."""
    keys = (
        "last_product_query",
        "last_product_sku",
        "pending_product_query",
        "last_agent_question",
        "last_agent_answer",
    )
    selected = {key: context[key] for key in keys if context.get(key) is not None}
    # Bound context size; the full Streamlit context should never be sent blindly.
    text = json.dumps(selected, ensure_ascii=False, default=str)
    return text[:4000]


def _agent_step(state: OllamaAgentState) -> dict[str, Any]:
    try:
        response = state["bound_model"].invoke(state.get("messages", []))
    except Exception as exc:
        return {
            "status": "error",
            "error_message": f"Ollama model invocation failed: {type(exc).__name__}",
        }
    messages = list(state.get("messages", []))
    messages.append(response)
    return {
        "messages": messages,
        "iteration_count": int(state.get("iteration_count", 0)) + 1,
        "status": "running",
    }


def _route_after_agent(state: OllamaAgentState) -> str:
    if state.get("status") == "error":
        return "error"
    messages = state.get("messages", [])
    if not messages:
        return "error"
    tool_calls = getattr(messages[-1], "tool_calls", None) or []
    if tool_calls:
        if int(state.get("iteration_count", 0)) >= int(state.get("max_iterations", 4)):
            return "iteration_limit"
        return "execute_tools"
    return "finalize"


def _route_after_tool_execution(state: OllamaAgentState) -> str:
    """Stop immediately on authorization denial or a terminal tool error."""
    status = state.get("status")
    if status == "blocked":
        return "blocked"
    if status == "error":
        return "error"
    return "continue"


def _execute_tools(state: OllamaAgentState) -> dict[str, Any]:
    messages = list(state.get("messages", []))
    if not messages:
        return {"status": "error", "error_message": "No model message was available."}

    calls = getattr(messages[-1], "tool_calls", None) or []
    tool_map = state.get("tool_map", {})
    session = state.get("session")
    execution_context = state.get("execution_context")
    if session is None or not isinstance(execution_context, ExecutionContext):
        return {
            "status": "error",
            "error_message": "A trusted execution context is required before inventory tools can run.",
        }

    tool_messages = []
    recorded_results = list(state.get("tool_results", []))
    current_call_count = state.get("tool_call_count", 0)
    if tool_call_limit_exceeded(current_call_count, len(calls)):
        return {
            "status": "error",
            "error_message": (
                f"The request exceeds Inventra's limit of "
                f"{MAX_TOOL_CALLS_PER_REQUEST} approved tool calls. "
                "Please narrow the question and try again."
            ),
        }

    # Count every requested call, including invalid tool names/arguments, so a
    # model cannot evade the request-wide cap with repeated malformed batches.
    next_call_count = current_call_count + len(calls)
    for index, call in enumerate(calls):
        call_id = call.get("id") or f"inventra-call-{state.get('iteration_count', 0)}-{index}"
        name = call.get("name")
        args = call.get("args", {})
        if not isinstance(name, str) or name not in tool_map:
            payload = {"error": "This tool is not approved for Inventra Copilot."}
        elif not isinstance(args, dict):
            payload = {"error": "Tool arguments must be a JSON object."}
        else:
            try:
                # Revalidate the authenticated user and approved tool immediately
                # before invocation; never call a registered tool directly here.
                payload = invoke_authorized_tool(
                    session=session,
                    context=execution_context,
                    tool_name=name,
                    tool=tool_map[name],
                    arguments=args,
                )
                recorded_results.append({"tool_name": name, "result": payload})
            except PermissionError:
                # Authorization denials are security blocks, never recoverable
                # provider/tool failures. The graph routes this directly to END.
                return {
                    "status": "blocked",
                    "error_code": "authorization_denied",
                    "error_message": "Inventory tool authorization failed.",
                }
            except Exception as exc:
                payload = {"error": f"The approved tool failed ({type(exc).__name__})."}
                recorded_results.append({"tool_name": name, "error": payload["error"]})
        tool_messages.append(
            ToolMessage(
                content=json.dumps(payload, ensure_ascii=False, default=str),
                tool_call_id=call_id,
            )
        )

    messages.extend(tool_messages)
    return {
        "messages": messages,
        "tool_results": recorded_results,
        "tool_call_count": next_call_count,
        "status": "running",
    }


def _numeric_values(text: str) -> set[Decimal] | None:
    try:
        return {
            Decimal(value.replace(",", ""))
            for value in re.findall(r"\d[\d,]*(?:\.\d+)?", text)
        }
    except InvalidOperation:
        return None


def _extract_products(value: Any):
    """Yield product-shaped dictionaries from nested tool results."""
    if isinstance(value, dict):
        product = value.get("product")
        if isinstance(product, dict) and (product.get("name") or product.get("sku")):
            yield product
        if value.get("found") is True and isinstance(value.get("product"), dict):
            yield value["product"]
        for nested in value.values():
            yield from _extract_products(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _extract_products(nested)


def _finalize(state: OllamaAgentState) -> dict[str, Any]:
    messages = state.get("messages", [])
    if not messages:
        return {"status": "error", "error_message": "The model returned no message."}
    answer = _message_text(getattr(messages[-1], "content", ""))
    if not answer:
        return {"status": "error", "error_message": "The model returned an empty answer."}

    tool_results = state.get("tool_results", [])
    if not tool_results:
        # Without retrieved data, allow only a greeting/help response or a
        # clarification question. Factual inventory answers must call a tool.
        normalized_question = str(state.get("question", "")).casefold().strip()
        is_greeting_or_help = normalized_question in {
            "hi", "hello", "hey", "good morning", "good afternoon",
            "good evening", "help", "what can you do", "how can you help",
        }
        if not is_greeting_or_help and "?" not in answer:
            return {
                "status": "error",
                "error_message": "The model did not retrieve approved inventory data before answering.",
            }
    if tool_results:
        source_text = json.dumps(tool_results, ensure_ascii=False, default=str)
        source_numbers = _numeric_values(source_text)
        answer_numbers = _numeric_values(answer)
        # Reject new numeric claims not present in approved tool output.
        if source_numbers is None or answer_numbers is None or not answer_numbers.issubset(source_numbers):
            return {
                "status": "error",
                "error_message": "The generated answer contained unverified numeric claims.",
            }

    context = dict(state.get("context", {}))
    context["last_agent_question"] = state.get("question", "")[:500]
    context["last_agent_answer"] = answer[:2000]
    for result in tool_results:
        for product in _extract_products(result.get("result")):
            if isinstance(product.get("name"), str) and product["name"].strip():
                context["last_product_query"] = product["name"].strip()
            if isinstance(product.get("sku"), str) and product["sku"].strip():
                context["last_product_sku"] = product["sku"].strip()
            break

    return {
        "status": "success",
        "final_answer": answer,
        "updated_context": context,
        "error_message": None,
    }


def _iteration_limit(state: OllamaAgentState) -> dict[str, Any]:
    return {
        "status": "error",
        "error_message": (
            "The local inventory agent reached its tool-call limit. "
            "Please narrow the question and try again."
        ),
    }


def build_ollama_inventory_agent_graph():
    graph = StateGraph(OllamaAgentState)
    graph.add_node("agent", _agent_step)
    graph.add_node("execute_tools", _execute_tools)
    graph.add_node("finalize", _finalize)
    graph.add_node("iteration_limit", _iteration_limit)
    graph.add_node(
        "blocked",
        lambda state: {
            "status": "blocked",
            "error_code": state.get("error_code") or "authorization_denied",
            "error_message": state.get("error_message") or "Inventory tool authorization failed.",
        },
    )
    graph.add_node(
        "error",
        lambda state: {
            "status": "error",
            "error_message": state.get("error_message") or "The local inventory agent failed safely.",
        },
    )
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {
            "execute_tools": "execute_tools",
            "finalize": "finalize",
            "iteration_limit": "iteration_limit",
            "error": "error",
        },
    )
    graph.add_conditional_edges(
        "execute_tools",
        _route_after_tool_execution,
        {"continue": "agent", "blocked": "blocked", "error": "error"},
    )
    for node in ("finalize", "iteration_limit", "blocked", "error"):
        graph.add_edge(node, END)
    return graph.compile()


def run_ollama_inventory_agent(
    question: str,
    session: Any,
    context: dict[str, Any] | None = None,
    provider: Any = None,
    max_iterations: int = 4,
    execution_context: ExecutionContext | None = None,
) -> dict[str, Any]:
    """Run the optional Ollama tool-calling agent, returning a safe result.

    The caller should fall back to the deterministic Copilot when status != success.
    """
    question = (question or "").strip()
    context = dict(context or {})
    if not question:
        return {"status": "error", "error_message": "Please enter a valid question."}
    if session is None:
        return {"status": "error", "error_message": "An inventory database session is required."}
    # Preserve the read-only mutation guard before checking authorization context.
    # Mutation requests must be rejected without initializing a model or tools.
    if _is_mutation_request(question):
        return {
            "status": "blocked",
            "error_message": "Inventory changes are not permitted through the read-only Copilot.",
        }
    if not isinstance(execution_context, ExecutionContext):
        return {
            "status": "error",
            "error_message": "A trusted execution context is required for the Ollama inventory agent.",
        }
    if not 1 <= int(max_iterations) <= 8:
        max_iterations = 4

    try:
        provider = provider or get_llm_provider()
        config = getattr(provider, "config", None)
        if provider is None or getattr(config, "provider", None) != "ollama":
            return {"status": "error", "error_message": "The Ollama provider is not configured."}
        binder = getattr(provider, "bind_tools", None)
        if not callable(binder):
            return {"status": "error", "error_message": "This Ollama provider does not support tool calling."}

        tools = build_inventory_tool_registry(session, execution_context)
        tool_map = {tool.name: tool for tool in tools}
        bound_model = binder(tools, tool_choice="auto")
        context_text = _safe_context_text(context)
        system_content = _SYSTEM_PROMPT
        if context_text != "{}":
            system_content += "\n\nRelevant prior conversation context (may be used to resolve references):\n" + context_text
        initial_messages = [SystemMessage(content=system_content), HumanMessage(content=question)]
        result = build_ollama_inventory_agent_graph().invoke({
            "question": question,
            "context": context,
            "messages": initial_messages,
            "bound_model": bound_model,
            "tool_map": tool_map,
            "session": session,
            "execution_context": execution_context,
            "tool_results": [],
            "iteration_count": 0,
            "max_iterations": max_iterations,
            "tool_call_count": 0,
            "status": "running",
        })
        if not isinstance(result, dict):
            return {"status": "error", "error_message": "The local inventory agent returned an invalid result."}
        if result.get("status") != "success" or not isinstance(result.get("final_answer"), str):
            return {
                "status": result.get("status", "error"),
                "error_message": result.get("error_message") or "The local inventory agent could not safely answer.",
            }
        return result
    except Exception as exc:
        return {
            "status": "error",
            "error_message": f"The local inventory agent failed safely ({type(exc).__name__}).",
        }
