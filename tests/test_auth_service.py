import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import models
models.register_models()

from database.base import Base
from models.organization import Organization
from models.user import User
from services import auth_service


@pytest.fixture
def auth_db(monkeypatch):
    """Provide an isolated temporary database for authentication tests."""

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(engine)

    TestSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    monkeypatch.setattr(auth_service, "SessionLocal", TestSessionLocal)

    yield TestSessionLocal

    engine.dispose()


def test_first_organization_registration_creates_admin(auth_db):
    account = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    assert account["role"] == "Admin"
    assert account["organization_name"] == "Alpha Store"

    with auth_db() as session:
        user = session.get(User, account["id"])
        assert user is not None
        assert user.role == "Admin"
        assert user.organization_id == account["organization_id"]


def test_second_organization_can_register(auth_db):
    first = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    second = auth_service.register_organization(
        "Beta Store",
        "beta@example.test",
        "9876543210",
        "admin",
        "StrongPassword123",
    )

    assert first["organization_id"] != second["organization_id"]
    assert first["id"] != second["id"]


def test_duplicate_organization_email_is_rejected(auth_db):
    auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    with pytest.raises(ValueError):
        auth_service.register_organization(
            "Another Store",
            "alpha@example.test",
            "9876543210",
            "admin2",
            "StrongPassword123",
        )


def test_registration_rejects_short_password(auth_db):
    with pytest.raises(ValueError, match="12 characters"):
        auth_service.register_organization(
            "Alpha Store",
            "alpha@example.test",
            "1234567890",
            "admin",
            "short",
        )


def test_organization_qualified_login_succeeds(auth_db):
    registered = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    account, error = auth_service.authenticate_in_organization(
        "alpha@example.test",
        "admin",
        "StrongPassword123",
    )

    assert error is None
    assert account["id"] == registered["id"]
    assert account["organization_id"] == registered["organization_id"]


def test_wrong_organization_email_cannot_authenticate(auth_db):
    auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    account, error = auth_service.authenticate_in_organization(
        "wrong@example.test",
        "admin",
        "StrongPassword123",
    )

    assert account is None
    assert error is not None


def test_wrong_password_cannot_authenticate(auth_db):
    auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    account, error = auth_service.authenticate_in_organization(
        "alpha@example.test",
        "admin",
        "WrongPassword123",
    )

    assert account is None
    assert error is not None


def test_same_username_can_exist_in_different_organizations(auth_db):
    first = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    second = auth_service.register_organization(
        "Beta Store",
        "beta@example.test",
        "9876543210",
        "admin",
        "StrongPassword123",
    )

    assert first["username"] == second["username"]

    with auth_db() as session:
        users = session.scalars(
            select(User).where(User.username == "admin")
        ).all()

        assert len(users) == 2

def test_admin_can_create_manager(auth_db):
    admin = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    user_id = auth_service.create_user(
        "manager1",
        "ManagerPassword123",
        "Manager",
        admin["id"],
    )

    with auth_db() as session:
        user = session.get(User, user_id)
        assert user.role == "Manager"
        assert user.organization_id == admin["organization_id"]


def test_admin_can_create_staff(auth_db):
    admin = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    user_id = auth_service.create_user(
        "staff1",
        "StaffPassword123",
        "Staff",
        admin["id"],
    )

    with auth_db() as session:
        user = session.get(User, user_id)
        assert user.role == "Staff"


def test_admin_cannot_create_another_admin(auth_db):
    admin = auth_service.register_organization(
        "Alpha Store",
        "alpha@example.test",
        "1234567890",
        "admin",
        "StrongPassword123",
    )

    with pytest.raises(ValueError, match="Only Manager and Staff"):
        auth_service.create_user(
            "admin2",
            "AnotherPassword123",
            "Admin",
            admin["id"],
        )