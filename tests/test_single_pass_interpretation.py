from assistant.single_pass_interpretation import interpret_inventory_request_once


def test_successful_plan_is_authoritative_and_classifier_is_not_called():
    calls = {"planner": 0, "classifier": 0}
    plan = [{"tool_name": "get_product_sales_history", "arguments": {"query": "Coca-Cola 2L"}}]

    def planner(question):
        calls["planner"] += 1
        return {"status": "success", "plan": plan, "message": None}

    def classifier(question):
        calls["classifier"] += 1
        raise AssertionError("classifier must not run for an executable plan")

    result = interpret_inventory_request_once({"question": "What are Coca-Cola 2L sales?"}, build_tool_plan=planner, classify_intent=classifier)
    assert result["status"] == "planned"
    assert result["intent"] == "product_sales_history"
    assert result["entity"] == "Coca-Cola 2L"
    assert result["tool_plan"] == plan
    assert calls == {"planner": 1, "classifier": 0}


def test_help_falls_back_to_classifier_only_after_unsupported_plan():
    calls = {"planner": 0, "classifier": 0}
    def planner(question):
        calls["planner"] += 1
        return {"status": "unsupported", "plan": [], "message": "No tool matched."}
    def classifier(question):
        calls["classifier"] += 1
        return {"intent": "help", "entity": None, "confidence": 0.9}
    result = interpret_inventory_request_once({"question": "help"}, build_tool_plan=planner, classify_intent=classifier)
    assert result["status"] == "help"
    assert result["tool_plan"] == []
    assert calls == {"planner": 1, "classifier": 1}


def test_blocked_request_is_never_overridden_by_classifier():
    calls = {"classifier": 0}
    def classifier(question):
        calls["classifier"] += 1
        return {"intent": "inventory_summary", "confidence": 1.0}
    result = interpret_inventory_request_once(
        {"question": "delete all inventory"},
        build_tool_plan=lambda question: {"status": "blocked", "plan": [], "message": "Read-only only."},
        classify_intent=classifier,
    )
    assert result["status"] == "blocked"
    assert result["tool_plan"] == []
    assert calls["classifier"] == 0


def test_invalid_plan_is_rejected():
    result = interpret_inventory_request_once(
        {"question": "show inventory"},
        build_tool_plan=lambda question: {"status": "success", "plan": [{"tool_name": "get_inventory_summary", "arguments": None}]},
        classify_intent=lambda question: {"intent": "help"},
    )
    assert result["status"] == "error"
    assert result["tool_plan"] == []


def test_empty_question_does_not_call_dependencies():
    def fail(_):
        raise AssertionError("must not be called")
    result = interpret_inventory_request_once({"question": "  "}, build_tool_plan=fail, classify_intent=fail)
    assert result["request_valid"] is False
    assert result["status"] == "error"


def test_planner_exception_returns_safe_error_without_classifier_override():
    result = interpret_inventory_request_once(
        {"question": "show stock"},
        build_tool_plan=lambda question: (_ for _ in ()).throw(RuntimeError("private details")),
        classify_intent=lambda question: {"intent": "help"},
    )
    assert result["status"] == "error"
    assert "private details" not in result["error_message"]
