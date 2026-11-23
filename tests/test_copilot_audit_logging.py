import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from models.organization import Organization
from database.base import Base
from models.user import User
from models.audit_log import AuditLog


@pytest.fixture
def audit_db(monkeypatch):
    """Use an isolated in-memory database; never touch inventra.db."""
    import services.auth_service as auth_service

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    # Import model modules so SQLAlchemy registers their tables.
    import models.audit_log  # noqa: F401
    import models.user  # noqa: F401

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    monkeypatch.setattr(auth_service, "SessionLocal", TestSession)

    with TestSession() as session:
        organization = Organization(
            name="Test Organization",
            slug="test-organization",
            email="test-organization@example.test",
            phone="0000000000",
        )
        session.add(organization)
        session.flush()

        user = User(
            organization_id=organization.id,
            username="copilot_test_user",
            password_hash="test-only-hash",
            role="Admin",
            is_active=True,
        )
        session.add(user)
        session.commit()
        user_id = user.id

    yield TestSession, user_id

    engine.dispose()


def test_audit_action_persists_user_attribution(audit_db, monkeypatch):
    import services.auth_service as auth_service

    TestSession, user_id = audit_db

    monkeypatch.setattr(
        auth_service.st,
        "session_state",
        {
            "inventra_user": {
                "id": user_id,
                "username": "copilot_test_user",
                "role": "Admin",
                "organization_id": 1,
            }
        },
    )

    auth_service.audit_action(
        "COPILOT_QUESTION",
        "question_length=25",
    )

    with TestSession() as session:
        record = session.scalar(
            select(AuditLog).where(
                AuditLog.action == "COPILOT_QUESTION"
            )
        )

        assert record is not None
        assert record.user_id == user_id
        assert record.username == "copilot_test_user"
        assert record.details == "question_length=25"
        assert record.created_at is not None


def test_audit_action_supports_anonymous_events(audit_db, monkeypatch):
    import services.auth_service as auth_service

    TestSession, _ = audit_db

    monkeypatch.setattr(
        auth_service.st,
        "session_state",
        {},
    )

    auth_service.audit_action(
        "COPILOT_ERROR",
        "error_type=RuntimeError",
    )

    with TestSession() as session:
        record = session.scalar(
            select(AuditLog).where(
                AuditLog.action == "COPILOT_ERROR"
            )
        )

        assert record is not None
        assert record.user_id is None
        assert record.username == "anonymous"
        assert record.details == "error_type=RuntimeError"


def test_audit_details_do_not_require_full_question(audit_db, monkeypatch):
    import services.auth_service as auth_service

    TestSession, user_id = audit_db

    monkeypatch.setattr(
        auth_service.st,
        "session_state",
        {
            "inventra_user": {
                "id": user_id,
                "username": "copilot_test_user",
                "role": "Admin",
            }
        },
    )

    question = "Show me all current stock levels"

    auth_service.audit_action(
        "COPILOT_QUESTION",
        f"question_length={len(question)}",
    )

    with TestSession() as session:
        record = session.scalar(
            select(AuditLog).where(
                AuditLog.action == "COPILOT_QUESTION"
            )
        )

        assert record is not None
        assert question not in (record.details or "")
        assert record.details == f"question_length={len(question)}"
