from unittest.mock import Mock
import pytest
import models.supplier
from models.user import User
from assistant.Security.execution_context import ExecutionContext
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from types import SimpleNamespace
from database.base import Base
from services.product_service import create_product
from assistant.copilot_service import answer_question
from models.sales import Sale, SaleItem
from assistant.tool_router import route_and_execute_tool
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization

def create_product_sale(
    session,
    product,
    invoice_number,
    quantity,
    status="COMPLETED",
):
    sale = Sale(
        invoice_number=invoice_number,
        total_amount=quantity * 45,
        status=status,
    )
    session.add(sale)
    session.flush()

    item = SaleItem(
        sale_id=sale.id,
        product_id=product.id,
        quantity=quantity,
        unit_price=45,
        line_total=quantity * 45,
    )
    session.add(item)
    session.commit()

    return sale
@pytest.fixture
def session():
    """Create an isolated in-memory database for Copilot tests."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    with TestingSession() as db:
        test_org = Organization(
            name="Test Organization",
            slug="test-organization",
            email="test-organization@example.test",
            phone="0000000000",
        )
        db.add(test_org)
        db.commit()
        db.refresh(test_org)

        bind_session_to_organization(db, test_org.id)

        yield db

    engine.dispose()
@pytest.fixture
def sample_product(session):
    """Create a sample product with stock for Copilot tests."""
    product = create_product(
        session,
        name="Cola 2L",
        sku="COLA-2L",
        barcode="1234567890123",
        category="Beverages",
        unit="bottle",
        cost_price="30.00",
        selling_price="45.00",
        min_stock=10,
        max_stock=100,
    )

    product.inventory.quantity = 7
    session.commit()

    return product
def create_authorized_test_context(session):
    user = User(
        username="sales-history-test-user",
        password_hash="test-only-placeholder",
        role="Staff",
        is_active=True,
    )

    session.add(user)
    session.commit()
    session.refresh(user)

    return ExecutionContext.create(
        user_id=user.id,
        organization_id=user.organization_id,
        username=user.username,
        role=user.role,
        conversation_id="sales-history-test",
    )
def test_product_sales_history_returns_requested_product_sales(
    session,
    sample_product,
):
    create_product_sale(
        session,
        sample_product,
        "INV-001",
        3,
    )
    create_product_sale(
        session,
        sample_product,
        "INV-002",
        5,
    )

    execution_context = create_authorized_test_context(session)

    result = route_and_execute_tool(
        session,
        "Show recent sales for Cola 2L",
        execution_context=execution_context,
    )
    print("SALES HISTORY RESULT:", result)

    assert result["status"] == "success"
    assert result["tool_name"] == "get_product_sales_history"

    data = result["result"]

    assert data["product"]["name"] == "Cola 2L"
    assert data["product"]["sku"] == "COLA-2L"
    assert data["total_quantity_sold"] == 8
    assert data["sales_count"] == 2
    assert len(data["recent_sales"]) == 2

def test_product_sales_history_resolves_product_by_sku(
    session,
    sample_product,
):
    create_product_sale(
        session,
        sample_product,
        "INV-SKU-001",
        4,
    )

    execution_context = create_authorized_test_context(session)

    result = route_and_execute_tool(
        session,
        "Show recent sales for COLA-2L",
        execution_context=execution_context,
    )
    print("SALES HISTORY RESULT:", result)

    assert result["status"] == "success"
    assert result["result"]["product"]["sku"] == "COLA-2L"
    assert result["result"]["total_quantity_sold"] == 4


def test_empty_question_returns_prompt(session):
    answer, context = answer_question(session, "")

    assert answer == "Please enter a question."
    assert context == {}


def test_help_returns_supported_capabilities(session):
    answer, context = answer_question(session, "help")

    assert "inventory summary" in answer.lower()
    assert "low-stock products" in answer.lower()
    assert "purchase order status" in answer.lower()
    assert isinstance(context, dict)


def test_product_lookup_returns_database_values(session, sample_product):
    answer, context = answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    assert "Cola 2L" in answer
    assert "COLA-2L" in answer
    assert "7 bottle" in answer
    assert "₹30.00" in answer
    assert context["last_product_query"] == "Cola 2L"
    assert context["last_product_sku"] == "COLA-2L"


def test_product_risk_uses_configured_stock_thresholds(
    session,
    sample_product,
):
    answer, context = answer_question(
        session,
        "What is the stock risk for Cola 2L?",
    )

    assert "Stock risk — Cola 2L" in answer
    assert "Current stock: **7 bottle**" in answer
    assert "Risk: **HIGH**" in answer
    assert "configured minimum" in answer
    assert "demand forecasts or supplier lead time" in answer


@pytest.mark.parametrize("question", [
    "What about Cola 2L?",
    "How about Cola 2L?",
    "And Cola 2L?",
])
def test_named_product_followup_resolves_product(session, sample_product, question):
    answer, context = answer_question(session, question)

    assert "Cola 2L" in answer
    assert "COLA-2L" in answer
    assert context["last_product_query"] == "Cola 2L"
    assert context["last_product_sku"] == "COLA-2L"



def test_ambiguous_product_lookup_preserves_context_for_followup(session):
    first = create_product(
        session,
        name="Coca-Cola 2L",
        sku="BEV-001",
        barcode="1111111111111",
        category="Beverages",
        unit="bottle",
        cost_price="30.00",
        selling_price="45.00",
        min_stock=10,
        max_stock=100,
    )
    first.inventory.quantity = 7
    second = create_product(
        session,
        name="Coca-Cola 2L",
        sku="COKE-2L-001",
        barcode="2222222222222",
        category="Beverages",
        unit="bottle",
        cost_price="30.00",
        selling_price="45.00",
        min_stock=10,
        max_stock=100,
    )
    second.inventory.quantity = 12
    session.commit()

    answer, context = answer_question(session, "What is the stock of Cola 2L?")
    assert "pending_product_query" in context
    assert "pending_product_matches" in context
    assert "BEV-001" in answer and "COKE-2L-001" in answer
    assert context["pending_product_query"] == "Cola 2L"
    assert {item["sku"] for item in context["pending_product_matches"]} == {
        "BEV-001", "COKE-2L-001"
    }

    followup, updated_context = answer_question(
        session, "What about its risk?", context=context
    )
    assert "BEV-001" in followup
    assert "COKE-2L-001" in followup
    assert "couldn't confidently map" not in followup.lower()
    assert "BEV-001" in followup and "COKE-2L-001" in followup
    assert "couldn't confidently map" not in followup.lower()
    assert updated_context["pending_product_query"] == "Cola 2L"


def test_sku_reply_resolves_pending_ambiguous_product(session):
    first = create_product(
        session,
        name="Coca-Cola 2L",
        sku="BEV-001",
        barcode="1111111111111",
        category="Beverages",
        unit="bottle",
        cost_price="30.00",
        selling_price="45.00",
        min_stock=10,
        max_stock=100,
    )
    first.inventory.quantity = 7
    second = create_product(
        session,
        name="Coca-Cola 2L",
        sku="COKE-2L-001",
        barcode="2222222222222",
        category="Beverages",
        unit="bottle",
        cost_price="30.00",
        selling_price="45.00",
        min_stock=10,
        max_stock=100,
    )
    second.inventory.quantity = 12
    session.commit()

    _answer, context = answer_question(session, "What is the stock of Cola 2L?")
    answer, updated_context = answer_question(
        session, "COKE-2L-001", context=context
    )
    assert "COKE-2L-001" in answer
    assert "12 bottle" in answer
    assert updated_context["last_product_sku"] == "COKE-2L-001"
    assert "pending_product_matches" not in updated_context

def test_contextual_followup_uses_previous_product(
    session,
    sample_product,
):
    first_answer, context = answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    followup_answer, updated_context = answer_question(
        session,
        "What about its risk?",
        context=context,
    )

    assert "Cola 2L" in first_answer
    assert "Stock risk — Cola 2L" in followup_answer
    assert "Risk: **HIGH**" in followup_answer
    assert updated_context["last_product_query"] == "Cola 2L"


def test_unknown_product_returns_helpful_message(session):
    answer, context = answer_question(
        session,
        "What is the stock of Unknown Product?",
    )

    assert "couldn't find an active product" in answer.lower()
    assert "SKU" in answer
    assert isinstance(context, dict)


def test_unsupported_question_does_not_invent_inventory_data(session):
    answer, context = answer_question(
        session,
        "Explain quantum physics to me",
    )

    assert "couldn't confidently map that question" in answer.lower()
    assert isinstance(context, dict)

# ---------------------------------------------------------


# ---------------------------------------------------------
# Phase 13: Controlled AI action safety boundary
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question",
    [
        "Update stock for Cola 2L to 20 units",
        "Receive stock for Cola 2L",
        "Sell 3 units of Cola 2L",
        "Delete product Cola 2L",
        "Create purchase order for Cola 2L",
        "Write off 10 units from inventory",
        "Transfer stock for Cola 2L",
        "Record a sale for Cola 2L",
    ],
)
def test_inventory_mutation_requests_are_blocked_before_database_or_llm_access(
    question, monkeypatch
):
    import assistant.copilot_service as copilot_service

    provider = Mock()
    monkeypatch.setattr(
        copilot_service, "get_llm_provider", lambda: provider
    )

    class ForbiddenSession:
        def __getattr__(self, name):
            raise AssertionError(
                f"Mutation guard should return before database access: {name}"
            )

    answer, context = copilot_service.answer_question(
        session=ForbiddenSession(),
        prompt=question,
        context={"existing": "context"},
    )

    assert "can't change inventory" in answer.lower()
    assert isinstance(context, dict)
    assert context["existing"] == "context"
    provider.generate.assert_not_called()


def test_read_only_inventory_question_is_not_blocked_as_mutation(
    session, sample_product
):
    answer, _ = answer_question(session, "What is the stock of Cola 2L?")
    assert "Cola 2L" in answer
    assert "7 bottle" in answer


# Phase 10: GenAI Copilot grounding and fallback tests
# ---------------------------------------------------------

def test_llm_cannot_omit_verified_product_sku(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service

    question = "What is the stock of Cola 2L?"

    expected_answer, _ = copilot_service._answer_question_deterministic(
        session, question
    )

    class FakeProvider:
        def generate(self, messages):
            # The LLM omits the verified SKU.
            return "Cola 2L currently has 7 bottles in stock."

    monkeypatch.setattr(
        copilot_service, "get_llm_provider", lambda: FakeProvider()
    )

    answer, _ = copilot_service.answer_question(session, question)

    assert answer == expected_answer
    assert "COLA-2L" in answer


def test_llm_cannot_change_verified_stock_quantity(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service

    question = "What is the stock of Cola 2L?"

    expected_answer, _ = copilot_service._answer_question_deterministic(
        session, question
    )

    class FakeProvider:
        def generate(self, messages):
            # The LLM incorrectly changes 7 bottles to 999.
            return (
                "Cola 2L has 999 bottles in stock. "
                "Its SKU is COLA-2L."
            )

    monkeypatch.setattr(
        copilot_service, "get_llm_provider", lambda: FakeProvider()
    )

    answer, _ = copilot_service.answer_question(session, question)

    assert answer == expected_answer
    assert "7 bottle" in answer
    assert "999" not in answer


def test_empty_llm_response_uses_deterministic_fallback(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service

    question = "What is the stock of Cola 2L?"

    expected_answer, _ = copilot_service._answer_question_deterministic(
        session, question
    )

    class FakeProvider:
        def generate(self, messages):
            return "   "

    monkeypatch.setattr(
        copilot_service, "get_llm_provider", lambda: FakeProvider()
    )

    answer, _ = copilot_service.answer_question(session, question)

    assert answer == expected_answer


def test_llm_generation_failure_uses_deterministic_fallback(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service

    question = "What is the stock of Cola 2L?"

    expected_answer, _ = copilot_service._answer_question_deterministic(
        session, question
    )

    class FakeProvider:
        def generate(self, messages):
            raise RuntimeError("Simulated provider failure")

    monkeypatch.setattr(
        copilot_service, "get_llm_provider", lambda: FakeProvider()
    )

    answer, _ = copilot_service.answer_question(session, question)

    assert answer == expected_answer

def test_llm_cannot_invent_numeric_inventory_facts():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "Product SKU: `COLA-2L`\n"
        "Current stock: 7\n"
        "Selling price: 50.00"
    )

    generated_answer = (
        "Product `COLA-2L` has 7 units in stock "
        "and a selling price of 999.00."
    )

    assert not _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )


def test_llm_can_summarize_without_repeating_every_number():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "There are 3 active products and 25 units in stock. "
        "Estimated stock cost value: 500.00. "
        "Low-stock products: 1. Out-of-stock products: 0."
    )

    generated_answer = (
        "The inventory contains 3 active products "
        "with 25 units in stock."
    )

    assert _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )


def test_llm_rejects_an_invented_barcode():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "Product SKU: `COLA-2L`\n"
        "Current stock: 7"
    )

    generated_answer = (
        "Product `COLA-2L`, barcode 1234567890123, "
        "has 7 units in stock."
    )

    assert not _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )


def test_llm_rejects_omitted_verified_identifier():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "Product SKU: `COLA-2L`\n"
        "Barcode: `8901234567890`\n"
        "Current stock: 7"
    )

    generated_answer = (
        "The product has 7 units in stock."
    )

    assert not _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )
def test_llm_accepts_equivalent_decimal_quantity():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "Product SKU: `COLA-2L`\n"
        "Current stock: 7"
    )

    generated_answer = (
        "Product `COLA-2L` has 7.0 units in stock."
    )

    assert _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )


def test_llm_rejects_quantity_with_unverified_decimal():
    from assistant.copilot_service import (
        _llm_answer_preserves_verified_facts,
    )

    deterministic_answer = (
        "Product SKU: `COLA-2L`\n"
        "Current stock: 7"
    )

    generated_answer = (
        "Product `COLA-2L` has 7.5 units in stock."
    )

    assert not _llm_answer_preserves_verified_facts(
        deterministic_answer,
        generated_answer,
    )

# ---------------------------------------------------------
# Actionable inventory insights
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question",
    [
        "What should I restock first?",
        "What needs attention today?",
        "Give me an inventory action plan.",
        "What should I do with my inventory today?",
        "Which items are running low, and what should I order first?",
    ],
)
def test_action_plan_questions_return_database_grounded_priorities(
    session, sample_product, question
):
    answer, context = answer_question(session, question)

    assert "Cola 2L" in answer
    assert "COLA-2L" in answer
    assert "7" in answer
    assert "HIGH" in answer or "minimum" in answer.lower()
    assert isinstance(context, dict)


def test_action_plan_explains_recommendation_limitations(session, sample_product):
    answer, _ = answer_question(session, "What should I do with my inventory today?")

    assert "forecast" in answer.lower()
    assert "supplier" in answer.lower()
    assert "automatic" in answer.lower()

@pytest.mark.parametrize(
    "question",
    [
        "What should I restock first?",
        "What needs attention today?",
        "Give me an inventory action plan.",
        "What should I do with my inventory today?",
        "Prioritize inventory actions",
        "What needs attention in my inventory today?",
    ],
)
def test_action_plan_intent_variations(session, sample_product, question):
    answer, context = answer_question(session, question)

    assert "inventory action plan" in answer.lower()
    assert "Cola 2L" in answer
    assert isinstance(context, dict)

def test_intent_classifier_is_not_used_for_already_supported_questions(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service
    import assistant.intent_classifier as intent_classifier

    def unexpected_classifier_call(*args, **kwargs):
        raise AssertionError(
            "Intent classifier should not run for an already supported question"
        )

    monkeypatch.setattr(
        intent_classifier,
        "classify_intent",
        unexpected_classifier_call,
    )

    answer, _ = copilot_service.answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    assert "Cola 2L" in answer
    assert "7 bottle" in answer

def test_classifier_fallback_preserves_existing_response_for_unsupported_question(
    session, monkeypatch
):
    import assistant.copilot_service as copilot_service

    monkeypatch.setattr(
        copilot_service,
        "classify_intent",
        lambda question: {
            "intent": "unsupported",
            "entity": None,
            "confidence": 0.0,
        },
    )

    answer, context = copilot_service.answer_question(
        session,
        "Explain quantum physics to me",
    )

    assert "couldn't confidently map that question" in answer.lower()
    assert isinstance(context, dict)


def test_classifier_fallback_does_not_invent_answers(
    session, monkeypatch
):
    import assistant.copilot_service as copilot_service

    monkeypatch.setattr(
        copilot_service,
        "classify_intent",
        lambda question: {
            "intent": "product_info",
            "entity": "Unknown Product",
            "confidence": 0.9,
        },
    )

    answer, context = copilot_service.answer_question(
        session,
        "Tell me more about Unknown Product",
    )

    assert "couldn't find an active product" in answer.lower()
    assert isinstance(context, dict)

def test_classifier_routes_natural_language_product_stock_question(
    session, sample_product, monkeypatch
):
    import assistant.copilot_service as copilot_service

    monkeypatch.setattr(
        copilot_service,
        "classify_intent",
        lambda question: {
            "intent": "product_info",
            "entity": "Cola 2L",
            "confidence": 0.90,
        },
    )

    answer, context = copilot_service.answer_question(
        session,
        "How much stock do we have for Cola 2L?",
    )

    assert "Cola 2L" in answer
    assert "7" in answer
    assert isinstance(context, dict)

def test_classified_intent_handler_executes_once(
    session,
    monkeypatch,
):
    """The graph must invoke the deterministic handler only once."""
    import assistant.copilot_service as copilot

    calls = []

    def fake_handler(session, prompt, context=None):
        calls.append(prompt)
        return "Inventory summary: 5 products.", {
            **(context or {}),
            "routing_test": True,
        }

    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fake_handler,
    )
    monkeypatch.setattr(
        copilot,
        "classify_intent",
        lambda question: {
            "intent": "inventory_summary",
            "entity": None,
            "confidence": 0.9,
        },
    )

    answer, updated_context = copilot._answer_using_classified_intent(
        session,
        "Give me an overview of inventory",
        {"existing": True},
    )

    assert answer == "Inventory summary: 5 products."
    assert updated_context["existing"] is True
    assert updated_context["routing_test"] is True
    assert len(calls) == 1


def test_classified_intent_preserves_handler_context(
    session,
    monkeypatch,
):
    """Context returned by the deterministic handler must be preserved."""
    import assistant.copilot_service as copilot

    expected_context = {
        "last_product_query": "Cola 2L",
        "last_product_sku": "COLA-2L",
    }

    monkeypatch.setattr(
        copilot,
        "classify_intent",
        lambda question: {
            "intent": "product_info",
            "entity": "Cola 2L",
            "confidence": 0.9,
        },
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        lambda session, prompt, context=None: (
            "Cola 2L has 7 units.",
            expected_context,
        ),
    )

    answer, updated_context = copilot._answer_using_classified_intent(
        session,
        "What is the stock of Cola 2L?",
    )

    assert answer == "Cola 2L has 7 units."
    assert updated_context["last_product_query"] == "Cola 2L"
    assert updated_context["last_product_sku"] == "COLA-2L"
    assert updated_context["last_intent"] == "product_info"


def test_unsupported_classified_intent_does_not_execute_handler(
    session,
    monkeypatch,
):
    """Unsupported intents must be rejected before handler execution."""
    import assistant.copilot_service as copilot

    handler = Mock()

    monkeypatch.setattr(
        copilot,
        "classify_intent",
        lambda question: {
            "intent": "unsupported",
            "entity": None,
            "confidence": 0.95,
        },
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        handler,
    )

    answer, context = copilot._answer_using_classified_intent(
        session,
        "Explain quantum physics",
    )

    assert answer is None
    assert context == {}
    handler.assert_not_called()


def test_low_confidence_intent_does_not_execute_handler(
    session,
    monkeypatch,
):
    """Low-confidence classifications must not reach the handler."""
    import assistant.copilot_service as copilot

    handler = Mock()

    monkeypatch.setattr(
        copilot,
        "classify_intent",
        lambda question: {
            "intent": "inventory_summary",
            "entity": None,
            "confidence": 0.4,
        },
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        handler,
    )

    answer, context = copilot._answer_using_classified_intent(
        session,
        "Maybe show some inventory information",
    )

    assert answer is None
    assert context == {}
    handler.assert_not_called()

def test_ambiguous_product_clarification_bypasses_llm(session, monkeypatch):
    """LLM rewriting must not collapse a multi-product clarification to one SKU."""
    import assistant.copilot_service as copilot_service

    clarification = (
        "I found multiple products matching **Coca-Cola**. "
        "Please specify the correct product using its SKU:\\n"
        "- **Coca-Cola 2L** — SKU: `BEV-001`\\n"
        "- **Coca-Cola 2L** — SKU: `COKE-2L-001`"
    )
    updated_context = {
        "pending_product_query": "Coca-Cola",
        "pending_product_matches": [
            {"name": "Coca-Cola 2L", "sku": "BEV-001"},
            {"name": "Coca-Cola 2L", "sku": "COKE-2L-001"},
        ],
    }
    provider = Mock()
    provider.generate.return_value = "The best match is Coca-Cola 2L (BEV-001)."

    monkeypatch.setattr(
        copilot_service,
        "_answer_question_deterministic",
        lambda **kwargs: (clarification, updated_context),
    )
    monkeypatch.setattr(copilot_service, "get_llm_provider", lambda: provider)

    answer, context = copilot_service.answer_question(
        session,
        "Show me Coca-Cola stock",
        context={},
    )

    assert answer == clarification
    assert "BEV-001" in answer
    assert "COKE-2L-001" in answer
    provider.generate.assert_not_called()
    assert context["pending_product_matches"] == updated_context["pending_product_matches"]

def test_failed_product_lookup_does_not_reuse_stale_product_context(
    session,
    sample_product,
):
    # First, establish context for Cola 2L.
    _, context = answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    assert context["last_product_sku"] == "COLA-2L"

    # Then search for a product that does not exist.
    unknown_answer, context = answer_question(
        session,
        "What is the stock of Unknown Product?",
        context=context,
    )

    assert "couldn't find an active product" in unknown_answer.lower()

    # A follow-up must not silently reuse the previous product.
    followup_answer, updated_context = answer_question(
        session,
        "What about its risk?",
        context=context,
    )

    assert "Stock risk — Cola 2L" not in followup_answer
    assert "COLA-2L" not in followup_answer

def test_understanding_engine_routes_supported_single_intent(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    calls = []

    fake_result = SimpleNamespace(
        status="understood",
        intents=["product_info"],
        entities={"product": "Cola 2L"},
        confidence=0.90,
        requires_clarification=False,
        clarification_question=None,
    )

    class FakeUnderstandingEngine:
        def __init__(self, provider=None):
            pass

        def understand(self, question, context=None):
            calls.append(("understand", question))
            return fake_result

    def fake_handler(session, prompt, context=None):
        calls.append(("handler", prompt))
        return "Cola 2L has 7 bottles.", context or {}

    monkeypatch.setattr(
        copilot,
        "UnderstandingEngine",
        FakeUnderstandingEngine,
        raising=False,
    )
    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fake_handler,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "How much stock do we have for Cola 2L?",
        {},
    )

    assert answer == "Cola 2L has 7 bottles."
    assert isinstance(context, dict)
    assert calls[0][0] == "understand"
    assert calls[1][0] == "handler"


def test_understanding_engine_rejects_unsupported_request(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    class FakeUnderstandingEngine:
        def __init__(self, provider=None):
            pass

        def understand(self, question, context=None):
            return SimpleNamespace(
                status="unsupported",
                intents=[],
                entities={},
                confidence=0.0,
                requires_clarification=False,
                clarification_question=None,
            )

    monkeypatch.setattr(
        copilot,
        "UnderstandingEngine",
        FakeUnderstandingEngine,
        raising=False,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Tell me a joke",
        {},
    )

    assert answer is None
    assert isinstance(context, dict)


def test_understanding_engine_does_not_route_multiple_intents(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    class FakeUnderstandingEngine:
        def __init__(self, provider=None):
            pass

        def understand(self, question, context=None):
            return SimpleNamespace(
                status="understood",
                intents=["low_stock", "sales_summary"],
                entities={},
                confidence=0.95,
                requires_clarification=False,
                clarification_question=None,
            )

    monkeypatch.setattr(
        copilot,
        "UnderstandingEngine",
        FakeUnderstandingEngine,
        raising=False,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Show low stock and sales summary",
        {},
    )

    assert answer is None
    assert isinstance(context, dict)


def test_understanding_engine_does_not_route_clarification_request(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    class FakeUnderstandingEngine:
        def __init__(self, provider=None):
            pass

        def understand(self, question, context=None):
            return SimpleNamespace(
                status="needs_clarification",
                intents=[],
                entities={},
                confidence=0.4,
                requires_clarification=True,
                clarification_question="Which product do you mean?",
            )

    monkeypatch.setattr(
        copilot,
        "UnderstandingEngine",
        FakeUnderstandingEngine,
        raising=False,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "What about that product?",
        {},
    )

    assert answer is None
    assert isinstance(context, dict)


def test_understanding_engine_rejects_product_intent_without_entity(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    class FakeUnderstandingEngine:
        def __init__(self, provider=None):
            pass

        def understand(self, question, context=None):
            return SimpleNamespace(
                status="understood",
                intents=["product_info"],
                entities={},
                confidence=0.95,
                requires_clarification=False,
                clarification_question=None,
            )

    monkeypatch.setattr(
        copilot,
        "UnderstandingEngine",
        FakeUnderstandingEngine,
        raising=False,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Tell me about a product",
        {},
    )

    assert answer is None
    assert isinstance(context, dict)

def test_real_understanding_engine_routes_product_question(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    calls = []

    def fake_handler(session, prompt, context=None):
        calls.append(prompt)
        return "Coca-Cola 2L has 41 bottles.", context or {}

    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fake_handler,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Show me the stock of Coca-Cola 2L",
        {},
    )

    assert answer == "Coca-Cola 2L has 41 bottles."
    assert len(calls) == 1
    assert "Coca-Cola 2L" in calls[0]


def test_real_understanding_engine_routes_inventory_summary(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    calls = []

    def fake_handler(session, prompt, context=None):
        calls.append(prompt)
        return "Inventory summary generated.", context or {}

    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fake_handler,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Give me an inventory summary",
        {},
    )

    assert answer == "Inventory summary generated."
    assert len(calls) == 1


def test_real_understanding_engine_rejects_unsupported_question(
    session, monkeypatch
):
    import assistant.copilot_service as copilot

    calls = []

    def fake_handler(session, prompt, context=None):
        calls.append(prompt)
        return "Unexpected execution.", context or {}

    monkeypatch.setattr(
        copilot,
        "_answer_question_deterministic",
        fake_handler,
    )

    answer, context = copilot._answer_using_understanding_engine(
        session,
        "Tell me a joke about cricket",
        {},
    )

    assert answer is None
    assert calls == []

def test_conversation_context_preserves_existing_product_memory(
    session, sample_product
):
    initial_context = {
        "last_product_query": "Cola 2L",
        "last_product_sku": "COLA-2L",
    }

    _, updated_context = answer_question(
        session,
        "What about its risk?",
        context=initial_context,
    )

    assert updated_context["last_product_query"] == "Cola 2L"
    assert updated_context["last_product_sku"] == "COLA-2L"

def test_conversation_context_initializes_structured_memory(
    session, sample_product
):
    _, context = answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    assert context["last_product_query"] == "Cola 2L"
    assert context["last_product_sku"] == "COLA-2L"

    assert context["memory_version"] == 1
    assert context["last_intent"] == "product_info"

    assert context["last_product"] == {
        "name": "Cola 2L",
        "sku": "COLA-2L",
    }

    assert isinstance(context["previous_results"], list)

def test_conversation_memory_tracks_previous_product_result(
    session, sample_product
):
    _, context = answer_question(
        session,
        "What is the stock of Cola 2L?",
    )

    assert context["previous_results"] == [
        {
            "type": "product",
            "name": "Cola 2L",
            "sku": "COLA-2L",
        }
    ]
