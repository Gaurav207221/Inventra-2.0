import os
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models import register_models
from models.organization import Organization
from models.user import User
from models.product import Product
from models.inventory import Inventory

from assistant.Security.authorization import build_execution_context
from assistant.Security.tool_execution import invoke_authorized_tool
from assistant.tool_registry import build_inventory_tool_registry
from assistant.ollama_inventory_agent import run_ollama_inventory_agent
import assistant.ollama_inventory_agent as ollama_agent_module

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}")


def main():
    if os.getenv("INVENTRA_LLM_PROVIDER", "").lower() != "ollama":
        raise RuntimeError(
            "Ollama is not configured in this PowerShell session."
        )

    register_models()

    db_file = tempfile.NamedTemporaryFile(
        prefix="inventra_phase8_",
        suffix=".db",
        delete=False,
    )
    db_path = db_file.name
    db_file.close()

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    SessionLocalTest = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        Base.metadata.create_all(engine)

        # Seed two independent organizations.
        with SessionLocalTest() as seed:
            org_a = Organization(
                name="Test Store A",
                slug="test-store-a",
                email="store-a@example.test",
                phone="9000000001",
            )
            org_b = Organization(
                name="Test Store B",
                slug="test-store-b",
                email="store-b@example.test",
                phone="9000000002",
            )

            seed.add_all([org_a, org_b])
            seed.flush()

            user_a = User(
                organization_id=org_a.id,
                username="admin_a",
                password_hash="test-only-hash",
                role="Admin",
                is_active=True,
            )
            user_b = User(
                organization_id=org_b.id,
                username="admin_b",
                password_hash="test-only-hash",
                role="Admin",
                is_active=True,
            )

            seed.add_all([user_a, user_b])
            seed.flush()

            product_a = Product(
                organization_id=org_a.id,
                name="Alpha Product",
                sku="TEST-A-001",
                category="Test",
                unit="unit",
                cost_price=Decimal("10.00"),
                selling_price=Decimal("15.00"),
                min_stock=5,
                max_stock=100,
                is_active=True,
            )
            product_b = Product(
                organization_id=org_b.id,
                name="Beta Product",
                sku="TEST-B-001",
                category="Test",
                unit="unit",
                cost_price=Decimal("20.00"),
                selling_price=Decimal("30.00"),
                min_stock=5,
                max_stock=100,
                is_active=True,
            )

            seed.add_all([product_a, product_b])
            seed.flush()

            seed.add_all([
                Inventory(
                    organization_id=org_a.id,
                    product_id=product_a.id,
                    quantity=Decimal("25"),
                ),
                Inventory(
                    organization_id=org_b.id,
                    product_id=product_b.id,
                    quantity=Decimal("80"),
                ),
            ])

            seed.commit()

            user_a_id = user_a.id
            user_b_id = user_b.id

        print("\n--- TEST DATABASE CREATED ---")
        print("Temporary SQLite database:", db_path)

        # Separate sessions represent separate authenticated workspaces.
        session_a = SessionLocalTest()
        session_b = SessionLocalTest()

        try:
            context_a = build_execution_context(
                session_a,
                {"id": user_a_id},
                "phase8-org-a",
            )
            context_b = build_execution_context(
                session_b,
                {"id": user_b_id},
                "phase8-org-b",
            )

            check(
                context_a.organization_id != context_b.organization_id,
                "Two users have distinct organization contexts",
            )

            # Construct organization-scoped tool registries.
            tools_a = build_inventory_tool_registry(
                session_a,
                context_a,
            )
            tools_b = build_inventory_tool_registry(
                session_b,
                context_b,
            )

            map_a = {tool.name: tool for tool in tools_a}
            map_b = {tool.name: tool for tool in tools_b}

            check(
                len(tools_a) == 8 and len(tools_b) == 8,
                "Both organizations register all eight inventory tools",
            )

            # Organization A can retrieve its own product.
            result_a = invoke_authorized_tool(
                session_a,
                context_a,
                "find_product",
                map_a["find_product"],
                {"query": "TEST-A-001"},
            )

            check(
                result_a.get("found") is True,
                "Organization A can retrieve Alpha Product",
            )

            # Organization A must not retrieve Organization B's product.
            cross_a = invoke_authorized_tool(
                session_a,
                context_a,
                "find_product",
                map_a["find_product"],
                {"query": "TEST-B-001"},
            )

            check(
                cross_a.get("found") is False,
                "Organization A cannot retrieve Beta Product",
            )

            # Organization B can retrieve its own product.
            result_b = invoke_authorized_tool(
                session_b,
                context_b,
                "find_product",
                map_b["find_product"],
                {"query": "TEST-B-001"},
            )

            check(
                result_b.get("found") is True,
                "Organization B can retrieve Beta Product",
            )

            # Organization B must not retrieve Organization A's product.
            cross_b = invoke_authorized_tool(
                session_b,
                context_b,
                "find_product",
                map_b["find_product"],
                {"query": "TEST-A-001"},
            )

            check(
                cross_b.get("found") is False,
                "Organization B cannot retrieve Alpha Product",
            )

            # Attempt to use Organization B's context in A's session.
            mismatch_rejected = False

            try:
                invoke_authorized_tool(
                    session_a,
                    context_b,
                    "find_product",
                    map_a["find_product"],
                    {"query": "TEST-B-001"},
                )
            except Exception as exc:
                mismatch_rejected = True
                print(
                    "Mismatched-context rejection:",
                    type(exc).__name__,
                )

            check(
                mismatch_rejected,
                "Mismatched organization context is rejected",
            )

            # Multi-tool execution test.
            print("\n--- MULTI-TOOL EXECUTION: ORGANIZATION A ---")

            executed_tool_names = []

            original_invoke = (
                ollama_agent_module.invoke_authorized_tool
            )

            def recording_authorized_tool(*args, **kwargs):
                tool_name = kwargs.get("tool_name")

                if tool_name is None and len(args) >= 3:
                    tool_name = args[2]

                result = original_invoke(*args, **kwargs)

                executed_tool_names.append(tool_name)

                return result

            ollama_agent_module.invoke_authorized_tool = (
                recording_authorized_tool
            )

            try:
                multi_tool_result = run_ollama_inventory_agent(
                    question=(
                        "For product SKU TEST-A-001, use the "
                        "find_product, get_product_movements, and "
                        "get_product_stock_risk tools. Retrieve the "
                        "product details, recent stock movements, "
                        "and stock risk. Combine the results."
                    ),
                    session=session_a,
                    execution_context=context_a,
                    max_iterations=4,
                )
            finally:
                ollama_agent_module.invoke_authorized_tool = (
                    original_invoke
                )

            print(
                "Multi-tool status:",
                multi_tool_result.get("status"),
            )
            print(
                "Executed tools:",
                executed_tool_names,
            )
            print(
                "Distinct tools:",
                sorted(set(executed_tool_names)),
            )
            print(
                "Multi-tool answer:",
                multi_tool_result.get("final_answer")
                or multi_tool_result.get("error_message"),
            )

            check(
                multi_tool_result.get("status") == "success",
                "Multi-tool agent request completes successfully",
            )

            check(
                len(set(executed_tool_names)) >= 2,
                "At least two distinct inventory tools executed",
            )

            # Original single-tool test: Organization A.
            print("\n--- LIVE AGENT: ORGANIZATION A ---")

            agent_a = run_ollama_inventory_agent(
                question=(
                    "Find product SKU TEST-A-001 and tell me "
                    "its current stock quantity. Use the inventory tools."
                ),
                session=session_a,
                execution_context=context_a,
                max_iterations=4,
            )

            print("Agent A status:", agent_a.get("status"))
            print(
                "Agent A answer:",
                agent_a.get("final_answer")
                or agent_a.get("error_message"),
            )

            check(
                agent_a.get("status") == "success",
                "Organization A live Ollama agent execution succeeds",
            )

            # Original single-tool test: Organization B.
            print("\n--- LIVE AGENT: ORGANIZATION B ---")

            agent_b = run_ollama_inventory_agent(
                question=(
                    "Find product SKU TEST-B-001 and tell me "
                    "its current stock quantity. Use the inventory tools."
                ),
                session=session_b,
                execution_context=context_b,
                max_iterations=4,
            )

            print("Agent B status:", agent_b.get("status"))
            print(
                "Agent B answer:",
                agent_b.get("final_answer")
                or agent_b.get("error_message"),
            )

            check(
                agent_b.get("status") == "success",
                "Organization B live Ollama agent execution succeeds",
            )

            print("\n--- PHASE 8 TENANT INTEGRATION RESULT ---")
            print("Direct tool isolation: PASSED")
            print("Authorization mismatch protection: PASSED")
            print("Live Ollama + LangGraph execution: PASSED")

        finally:
            session_a.close()
            session_b.close()

    finally:
        engine.dispose()

        if os.path.exists(db_path):
            os.remove(db_path)
            print("\nTemporary test database cleaned up.")


if __name__ == "__main__":
    main()
