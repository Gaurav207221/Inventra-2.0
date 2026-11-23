"""This file has the optional LangGraph workflow for Inventra Copilot.
Copilot is read-only here, so it only shows the data and does not change anything."""
from __future__ import annotations
from typing import Any, Callable, TypedDict
from langgraph.graph import END, START, StateGraph
from assistant.llm_provider import get_llm_provider
from assistant.Security.execution_context import ExecutionContext
from assistant.nlp.understanding_engine import UnderstandingEngine
from assistant.nlp.schemas import (
    UnderstandingResult,
    validate_understanding_result,
)
from assistant.tool_router import (
    aggregate_tool_results,
    build_tool_plan,
    execute_validated_tool_plan,
)
from assistant.graph_state_contracts import (
    GraphRequest,
    build_inventory_agent_state,
)
class CopilotGraphState(TypedDict, total=False):
    question: str
    verified_answer: str
    generated_answer: str
    final_answer: str
    model_error: bool

_SYSTEM_PROMPT = (
    "You are Inventra's inventory assistant. Rewrite the supplied verified "
    "inventory result into a clear, concise answer. Use only facts explicitly "
    "present in that result. Do not invent product names, identifiers, quantities, "
    "prices, dates, statistics, or numbers. Preserve product identifiers exactly. "
    "Do not claim to execute inventory operations. You cannot query or modify "
    "the database. If information is missing, say so."
)
class InventoryAgentState(TypedDict, total=False):
    # one shared state for the Inventra inventory agent (all steps use same data)

    question: str
    request_valid: bool
    context: dict[str, Any]
    understanding_result: UnderstandingResult | dict[str, Any]

    classification: dict[str, Any]
    intent: str
    entity: str | None
    confidence: float

    plan_result: dict[str, Any]
    tool_plan: list[dict[str, Any]]

    session: Any
    execution_context: ExecutionContext
    execution_result: dict[str, Any]
    aggregated_result: dict[str, Any]

    verified_answer: str
    generated_answer: str
    final_answer: str

    status: str
    error_message: str | None
    attempt_count: int

    provider_mode: str
    use_llm: bool
    model_error: bool

def understand_inventory_request(
    state: InventoryAgentState,
) -> dict[str, Any]:
    # use the given understanding result, or else understand the request once

    question = state.get("question")

    if not isinstance(question, str) or not question.strip():
        return {
            "request_valid": False,
            "classification": {
                "intent": "unsupported",
                "entity": None,
                "confidence": 0.0,
                "intents": [],
                "entities": {},
            },
            "intent": "unsupported",
            "entity": None,
            "confidence": 0.0,
            "status": "error",
            "error_message": "Please enter a valid question.",
        }

    question = question.strip()
    context = state.get("context")
    if not isinstance(context, dict):
        context = {}

    try:
        supplied_result = state.get("understanding_result")
        if isinstance(supplied_result, UnderstandingResult):
            result = validate_understanding_result(supplied_result.to_dict())
        elif isinstance(supplied_result, dict):
            result = validate_understanding_result(supplied_result)
        else:
            result = UnderstandingEngine().understand(
                question,
                context=context,
            )
            if isinstance(result, UnderstandingResult):
                result = validate_understanding_result(result.to_dict())
            elif isinstance(result, dict):
                result = validate_understanding_result(result)
            else:
                raise ValueError("Understanding engine returned an invalid result.")
    except Exception:
        return {
            "request_valid": True,
            "classification": {
                "intent": "unsupported",
                "entity": None,
                "confidence": 0.0,
                "intents": [],
                "entities": {},
            },
            "intent": "unsupported",
            "entity": None,
            "confidence": 0.0,
            "understanding_result": None,
            "status": "classification_error",
            "error_message": (
                "The request could not be understood. "
                "Please try rephrasing your question."
            ),
        }

    intents = list(result.intents)
    entities = dict(result.entities)
    intent = intents[0] if intents else "unsupported"
    entity = entities.get("product") or entities.get("sku")
    if not isinstance(entity, str) or not entity.strip():
        entity = None
    else:
        entity = entity.strip()

    classification = {
        "intent": intent,
        "entity": entity,
        "confidence": float(result.confidence),
        "intents": intents,
        "entities": entities,
    }

    if result.status == "needs_clarification" or result.requires_clarification:
        status = "needs_clarification"
    elif result.status == "unsupported":
        status = "unsupported"
    elif result.status == "understood" and intents:
        status = "understood"
    else:
        status = "classification_error"

    return {
        "request_valid": True,
        "understanding_result": result,
        "classification": classification,
        "intent": intent,
        "entity": entity,
        "confidence": float(result.confidence),
        "status": status,
        "error_message": None,
    }

def plan_inventory_tools(
    state: InventoryAgentState,
) -> dict[str, Any]:
    """ This function makes a safe and approved tool plan for the inventory question.
    It uses the existing tool router, so we have only one main source for the plan.
    Note: it only plans the tools, it does not run them.
    """
    question = state.get("question")

    # Validate the incoming question.
    if not isinstance(question, str) or not question.strip():
        message = "Please enter a valid inventory question."

        return {
            "plan_result": {
                "status": "error",
                "plan": [],
                "message": message,
            },
            "tool_plan": [],
            "status": "error",
            "error_message": message,
        }

    # Reuse the existing planner and its safety checks.
    try:
        plan_result = build_tool_plan(question)

    except Exception:
        message = "Unable to create a tool plan for this question."

        return {
            "plan_result": {
                "status": "error",
                "plan": [],
                "message": message,
            },
            "tool_plan": [],
            "status": "error",
            "error_message": message,
        }

    # Validate the planner's response.
    if not isinstance(plan_result, dict):
        message = "The tool planner returned an invalid response."

        return {
            "plan_result": {
                "status": "error",
                "plan": [],
                "message": message,
            },
            "tool_plan": [],
            "status": "error",
            "error_message": message,
        }

    planner_status = plan_result.get("status")
    planner_message = plan_result.get("message", "")

    allowed_statuses = {
        "success",
        "blocked",
        "unsupported",
        "error",
    }

    if planner_status not in allowed_statuses:
        message = "The tool planner returned an unknown status."

        return {
            "plan_result": {
                "status": "error",
                "plan": [],
                "message": message,
            },
            "tool_plan": [],
            "status": "error",
            "error_message": message,
        }

    # Never pass a failed or blocked plan to the execution stage.
    if planner_status != "success":
        return {
            "plan_result": plan_result,
            "tool_plan": [],
            "status": planner_status,
            "error_message": (
                planner_message
                if isinstance(planner_message, str)
                else ""
            ),
        }

    # A successful plan must contain approved-tool candidates
    # in the expected structure.
    plan = plan_result.get("plan")

    valid_plan = (
        isinstance(plan, list)
        and len(plan) > 0
        and all(
            isinstance(step, dict)
            and isinstance(step.get("tool_name"), str)
            and bool(step["tool_name"].strip())
            and isinstance(step.get("arguments"), dict)
            for step in plan
        )
    )

    if not valid_plan:
        message = "The tool planner returned an invalid plan."

        return {
            "plan_result": {
                "status": "error",
                "plan": [],
                "message": message,
            },
            "tool_plan": [],
            "status": "error",
            "error_message": message,
        }

    return {
        "plan_result": plan_result,
        "tool_plan": plan,
        "status": "planned",
        "error_message": "",
    }
def execute_inventory_tools(
    state: InventoryAgentState,
) -> dict[str, Any]:
    # run the planned request using approved executor only

    question = state.get("question")
    plan = state.get("tool_plan")
    plan_result = state.get("plan_result")
    session = state.get("session")
    execution_context = state.get("execution_context")

    # Validate the question.
    if not isinstance(question, str) or not question.strip():
        message = "Please enter a valid inventory question."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    # Only execute plans explicitly approved by the planning stage.
    if (
        not isinstance(plan_result, dict)
        or plan_result.get("status") != "success"
        or state.get("status") != "planned"
    ):
        message = "No approved tool plan is available for execution."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    # Validate the stored plan before invoking the executor.
    if (
        not isinstance(plan, list)
        or not plan
        or any(
            not isinstance(step, dict)
            or not isinstance(step.get("tool_name"), str)
            or not step["tool_name"].strip()
            or not isinstance(step.get("arguments"), dict)
            for step in plan
        )
    ):
        message = "The approved tool plan is invalid."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    if session is None:
        message = "An inventory database session is required."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    if not isinstance(execution_context, ExecutionContext):
        message = "A trusted execution context is required to execute inventory tools."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    try:
        #Perform the exact plan that the planning node in this graph produces. Each tool and every argument is validated independently by the executor.
        execution_result = execute_validated_tool_plan(
            session=session,
            question=question.strip(),
            plan=plan,
            execution_context=execution_context,
        )
    except Exception:
        message = "The inventory tools could not be executed."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    if not isinstance(execution_result, dict):
        message = "The inventory executor returned an invalid result."
        return {
            "execution_result": {
                "status": "error",
                "results": [],
                "message": message,
            },
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    execution_status = execution_result.get("status")

    if execution_status not in {"success", "partial", "error"}:
        message = (
            execution_result.get("message")
            if isinstance(execution_result.get("message"), str)
            else "The inventory request could not be executed."
        )
        return {
            "execution_result": execution_result,
            "aggregated_result": {},
            "status": execution_status or "error",
            "error_message": message,
        }

    try:
        aggregated_result = aggregate_tool_results(execution_result)
    except Exception:
        message = "The inventory results could not be aggregated."
        return {
            "execution_result": execution_result,
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    if not isinstance(aggregated_result, dict):
        message = "The inventory results have an invalid structure."
        return {
            "execution_result": execution_result,
            "aggregated_result": {},
            "status": "error",
            "error_message": message,
        }

    return {
        "execution_result": execution_result,
        "aggregated_result": aggregated_result,
        "status": execution_status,
        "error_message": (
            execution_result.get("message")
            if isinstance(execution_result.get("message"), str)
            else None
        ),
    }
def route_after_understanding(
    state: InventoryAgentState,
) -> str:
    """Route only validated understanding results to their next stage."""

    if not state.get("request_valid", False):
        return "invalid_request"

    status = state.get("status")
    if status == "classification_error":
        return "classification_error"
    if status == "needs_clarification":
        return "clarification_response"
    if state.get("intent") == "help":
        return "help_response"
    if status in {"understood", "unsupported"}:
        # The approved planner remains the authority for tool support and
        # mutation blocking; NLP unsupported status is not authorization.
        return "tool_planning"
    return "classification_error"

def run_copilot_graph(
    question: str,
    verified_answer: str,
    validator: Callable[[str, str], bool],
    generator: Callable[[list[dict[str, str]]], str] | None = None,
) -> str | None:
    """This function gives a checked and formatted answer, or None if something fails.
    If no generator is given, it uses the central LLM provider.
    Only the question and the verified answer are sent to the model.
    The verified answer is always the main truth, model cannot change it.
    """

    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(verified_answer, str)
        or not verified_answer.strip()
    ):
        return None

    # Resolve the provider centrally instead of creating a separate
    # ChatOllama client inside the graph.
    if generator is None:
        try:
            provider = get_llm_provider()
        except Exception:
            return None

        # Deterministic mode does not require an LLM.
        if provider is None:
            return None

        generator = provider.generate

    def format_result(state: CopilotGraphState) -> CopilotGraphState:
        user_content = (
            f"User question:\n{state['question']}\n\n"
            f"Verified Inventra result:\n{state['verified_answer']}"
        )

        messages = [
            {
                "role": "system",
                "content": _SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

        try:
            generated = generator(messages)

            if not isinstance(generated, str) or not generated.strip():
                return {
                    **state,
                    "generated_answer": "",
                    "model_error": True,
                }

            return {
                **state,
                "generated_answer": generated.strip(),
                "model_error": False,
            }

        except Exception:
            # The caller can fall back to the deterministic answer.
            return {
                **state,
                "generated_answer": "",
                "model_error": True,
            }

    def validate_result(state: CopilotGraphState) -> CopilotGraphState:
        generated = state.get("generated_answer", "").strip()

        if state.get("model_error", True) or not generated:
            return {
                **state,
                "final_answer": state["verified_answer"],
            }

        try:
            is_valid = validator(
                state["verified_answer"],
                generated,
            )
        except Exception:
            # A validator failure must never allow unverified output.
            is_valid = False

        if is_valid:
            return {
                **state,
                "final_answer": generated,
            }

        return {
            **state,
            "final_answer": state["verified_answer"],
        }

    graph = StateGraph(CopilotGraphState)

    graph.add_node("format_verified_result", format_result)
    graph.add_node("validate_answer", validate_result)

    graph.add_edge(START, "format_verified_result")
    graph.add_edge("format_verified_result", "validate_answer")
    graph.add_edge("validate_answer", END)

    try:
        result = graph.compile().invoke(
            {
                "question": question,
                "verified_answer": verified_answer,
            }
        )
    except Exception:
        return None

    answer = result.get("final_answer", "")

    # None means the graph did not produce a distinct validated answer.
    if not isinstance(answer, str) or not answer.strip():
        return None

    if answer == verified_answer:
        return None

    return answer

class IntentRouteState(TypedDict, total=False):
    """State for routing a validated Copilot intent."""

    intent: str
    route: str
    handler_result: object | None
    error: bool


INTENT_ROUTES = {
    "product_info": "product_analysis",
    "product_stock_risk": "product_analysis",
    "stock_movements": "product_analysis",
    "inventory_summary": "inventory_analysis",
    "low_stock": "inventory_analysis",
    "out_of_stock": "inventory_analysis",
    "inventory_by_category": "inventory_analysis",
    "highest_stock": "inventory_analysis",
    "inventory_recommendations": "inventory_analysis",
    "sales_summary": "sales_orders_analysis",
    "purchase_order_summary": "sales_orders_analysis",
}


def _build_intent_router_graph(
    handler: Callable[[], object],
):
    """Build a testable graph for routing validated Copilot intents."""

    def execute_handler(state: IntentRouteState) -> IntentRouteState:
        try:
            result = handler()

            if result is None:
                return {**state, "handler_result": None, "error": True}

            if isinstance(result, str) and not result.strip():
                return {**state, "handler_result": None, "error": True}

            return {
                **state,
                "handler_result": result,
                "error": False,
            }
        except Exception:
            return {**state, "handler_result": None, "error": True}

    def route_request(state: IntentRouteState) -> IntentRouteState:
        intent = state.get("intent")

        if not isinstance(intent, str):
            return {**state, "error": True}

        route = INTENT_ROUTES.get(intent)

        if route is None:
            return {**state, "error": True}

        return {**state, "route": route, "error": False}

    def domain_node(
        domain: str,
    ) -> Callable[[IntentRouteState], IntentRouteState]:
        def execute_domain(state: IntentRouteState) -> IntentRouteState:
            if state.get("route") != domain:
                return {**state, "error": True}

            return execute_handler(state)

        return execute_domain

    def choose_domain(state: IntentRouteState) -> str:
        route = state.get("route")

        if route in {
            "product_analysis",
            "inventory_analysis",
            "sales_orders_analysis",
        }:
            return route

        return "unsupported"

    graph = StateGraph(IntentRouteState)

    graph.add_node("route_request", route_request)
    graph.add_node("product_analysis", domain_node("product_analysis"))
    graph.add_node("inventory_analysis", domain_node("inventory_analysis"))
    graph.add_node(
        "sales_orders_analysis",
        domain_node("sales_orders_analysis"),
    )
    graph.add_node(
        "unsupported",
        lambda state: {**state, "error": True},
    )

    graph.add_edge(START, "route_request")

    graph.add_conditional_edges(
        "route_request",
        choose_domain,
        {
            "product_analysis": "product_analysis",
            "inventory_analysis": "inventory_analysis",
            "sales_orders_analysis": "sales_orders_analysis",
            "unsupported": "unsupported",
        },
    )

    graph.add_edge("product_analysis", END)
    graph.add_edge("inventory_analysis", END)
    graph.add_edge("sales_orders_analysis", END)
    graph.add_edge("unsupported", END)

    return graph.compile()


def route_copilot_intent(
    intent: str,
    handler: Callable[[], object],
) -> object | None:
    """Route a supported intent through its domain-specific graph node."""

    if not isinstance(intent, str) or intent not in INTENT_ROUTES:
        return None

    if not callable(handler):
        return None

    try:
        graph = _build_intent_router_graph(handler)
        result = graph.invoke({"intent": intent})
    except Exception:
        return None

    if result.get("error"):
        return None

    return result.get("handler_result")

def route_after_planning(state: InventoryAgentState) -> str:
    """Route only successful, non-empty plans to execution."""
    status = state.get("status")
    plan_result = state.get("plan_result")
    plan = state.get("tool_plan")

    if (
        status == "planned"
        and isinstance(plan_result, dict)
        and plan_result.get("status") == "success"
        and isinstance(plan, list)
        and bool(plan)
    ):
        return "execute_tools"
    if status == "blocked":
        return "blocked_response"
    if status == "unsupported":
        return "unsupported_response"
    return "error_response"


def _agent_response(state: InventoryAgentState, message: str, status: str) -> dict[str, Any]:
    return {
        "final_answer": message,
        "verified_answer": message,
        "status": status,
        "error_message": message if status in {"error", "blocked", "unsupported"} else None,
    }


def _agent_invalid_request(state: InventoryAgentState) -> dict[str, Any]:
    return _agent_response(state, "Please enter a valid inventory question.", "error")


def _agent_classification_error(state: InventoryAgentState) -> dict[str, Any]:
    return _agent_response(
        state,
        "The request could not be classified. Please try rephrasing your question.",
        "error",
    )


def _agent_clarification_response(state: InventoryAgentState) -> dict[str, Any]:
    """Return the validated clarification prompt without planning or execution."""
    result = state.get("understanding_result")
    question = (
        result.clarification_question
        if isinstance(result, UnderstandingResult)
        else None
    )
    if not isinstance(question, str) or not question.strip():
        question = "Could you clarify which inventory information you want?"
    return _agent_response(state, question, "needs_clarification")


def _agent_help_response(state: InventoryAgentState) -> dict[str, Any]:
    question = state.get("question", "")
    normalized = " ".join(
        str(question).lower().replace("-", " ").replace("_", " ").split()
    ).strip(" .!?,")
    if normalized in {
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "how are you", "thanks", "thank you",
    }:
        message = (
            "Hello! I'm Inventra Copilot. I can help you check stock, "
            "identify low-stock products, review inventory risk, summarize "
            "sales, and check purchase-order status. What would you like to know?"
        )
    else:
        message = (
            "I can help with product details, current stock, low-stock and out-of-stock items, "
            "inventory summaries, stock-risk checks, stock movement history, sales summaries, "
            "and purchase-order summaries. I can only read inventory through approved tools; "
            "I cannot change stock or create, update, or cancel records."
        )
    return _agent_response(state, message, "success")


def _agent_blocked_response(state: InventoryAgentState) -> dict[str, Any]:
    execution = state.get("execution_result")
    plan = state.get("plan_result")
    message = execution.get("message") if isinstance(execution, dict) else None
    if not isinstance(message, str) or not message:
        message = plan.get("message") if isinstance(plan, dict) else None
    return _agent_response(
        state,
        message if isinstance(message, str) and message else
        "This inventory request was blocked by the read-only authorization policy.",
        "blocked",
    )


def _agent_unsupported_response(state: InventoryAgentState) -> dict[str, Any]:
    result = state.get("plan_result")
    message = result.get("message") if isinstance(result, dict) else None
    return _agent_response(
        state,
        message if isinstance(message, str) and message else
        "I couldn't confidently map that question to an approved inventory tool. Try asking about stock, products, low-stock items, sales, or purchase orders.",
        "unsupported",
    )


def _agent_error_response(state: InventoryAgentState) -> dict[str, Any]:
    message = state.get("error_message")
    if not isinstance(message, str) or not message.strip():
        result = state.get("plan_result")
        message = result.get("message") if isinstance(result, dict) else None
    return _agent_response(
        state,
        message if isinstance(message, str) and message.strip() else
        "The inventory request could not be completed safely. Please try again.",
        "error",
    )


def format_inventory_agent_result(state: InventoryAgentState) -> dict[str, Any]:
    """Format structured approved-tool output; never derive new inventory facts."""
    execution = state.get("execution_result")
    aggregated = state.get("aggregated_result")
    status = state.get("status")

    if status == "blocked":
        execution_message = (
            execution.get("message") if isinstance(execution, dict) else None
        )
        return _agent_response(
            state,
            execution_message if isinstance(execution_message, str) and execution_message
            else "Inventory tool authorization failed. This request was blocked.",
            "blocked",
        )
    if status not in {"success", "partial"} or not isinstance(execution, dict):
        return _agent_error_response(state)
    if not isinstance(aggregated, dict):
        return _agent_response(
            state,
            "The inventory results were retrieved but could not be formatted safely. Please try again.",
            "error",
        )

    try:
        #Reuse the Copilot's established deterministic formatter.The import is local to avoid a module level cycle (the service optionally calls this graph)
        from assistant.copilot_service import _format_multi_tool_answer
        answer = _format_multi_tool_answer(aggregated)
    except Exception:
        answer = "The inventory results were retrieved but could not be formatted safely. Please try again."
        return _agent_response(state, answer, "error")

    if not isinstance(answer, str) or not answer.strip():
        return _agent_response(
            state,
            "The inventory results were retrieved but no answer could be formatted.",
            "error",
        )
    return {
        "verified_answer": answer,
        "final_answer": answer,
        "status": status,
        "error_message": None,
    }


def build_inventory_agent_graph():
    """Compile the end-to-end read-only Inventory Agent workflow."""
    graph = StateGraph(InventoryAgentState)
    graph.add_node("understand_request", understand_inventory_request)
    graph.add_node("plan_tools", plan_inventory_tools)
    graph.add_node("execute_tools", execute_inventory_tools)
    graph.add_node("format_results", format_inventory_agent_result)
    graph.add_node("invalid_request", _agent_invalid_request)
    graph.add_node("classification_error", _agent_classification_error)
    graph.add_node("clarification_response", _agent_clarification_response)
    graph.add_node("help_response", _agent_help_response)
    graph.add_node("blocked_response", _agent_blocked_response)
    graph.add_node("unsupported_response", _agent_unsupported_response)
    graph.add_node("error_response", _agent_error_response)

    graph.add_edge(START, "understand_request")
    graph.add_conditional_edges(
        "understand_request",
        route_after_understanding,
        {
            "invalid_request": "invalid_request",
            "classification_error": "classification_error",
            "clarification_response": "clarification_response",
            "unsupported_response": "unsupported_response",
            "help_response": "help_response",
            "tool_planning": "plan_tools",
        },
    )
    graph.add_conditional_edges(
        "plan_tools",
        route_after_planning,
        {
            "execute_tools": "execute_tools",
            "blocked_response": "blocked_response",
            "unsupported_response": "unsupported_response",
            "error_response": "error_response",
        },
    )
    graph.add_conditional_edges(
        "execute_tools",
        lambda state: (
            "format_results" if state.get("status") in {"success", "partial"}
            else "blocked_response" if state.get("status") == "blocked"
            else "error_response"
        ),
        {
            "format_results": "format_results",
            "blocked_response": "blocked_response",
            "error_response": "error_response",
        },
    )
    for node in (
        "format_results", "invalid_request", "classification_error", "clarification_response", "help_response",
        "blocked_response", "unsupported_response", "error_response",
    ):
        graph.add_edge(node, END)
    return graph.compile()


def run_inventory_agent(
    question: str,
    session: Any,
    execution_context: ExecutionContext | None = None,
    *,
    context: dict[str, Any] | None = None,
    understanding_result: UnderstandingResult | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete deterministic Inventory Agent; no LLM is required."""
    if not isinstance(question, str) or not question.strip():
        return {
            "status": "error",
            "final_answer": "Please enter a valid inventory question.",
            "error_message": "Please enter a valid inventory question.",
        }
    if session is None:
        return {
            "status": "error",
            "final_answer": "An inventory database session is required.",
            "error_message": "An inventory database session is required.",
        }
    if not isinstance(execution_context, ExecutionContext):
        message = "A trusted execution context is required to run the Inventory Agent."
        return {
            "status": "error",
            "final_answer": message,
            "error_message": message,
        }
    try:
        request = GraphRequest(
            question=question,
            session=session,
            context=context if context is not None else {},
            execution_context=execution_context,
            understanding_result=understanding_result,
        )
        initial_state = build_inventory_agent_state(request)
        result = build_inventory_agent_graph().invoke(initial_state)
    except Exception:
        return {
            "status": "error",
            "final_answer": "The Inventory Agent could not complete this request safely. Please try again.",
            "error_message": "Inventory Agent graph invocation failed.",
        }
    if not isinstance(result, dict):
        return {
            "status": "error",
            "final_answer": "The Inventory Agent returned an invalid response.",
            "error_message": "Invalid graph result.",
        }
    return result
