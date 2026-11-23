import pytest
from sqlalchemy.exc import OperationalError

import app


class DashboardStopped(Exception):
    """Simulate Streamlit stopping dashboard execution."""


def test_database_error_is_logged_without_exposing_details(monkeypatch):
    displayed_messages = []
    logged_errors = []

    monkeypatch.setattr(app, "require_auth", lambda: None)
    monkeypatch.setattr(app, "_render_sidebar", lambda: None)

    def fail_to_load():
        raise OperationalError(
            "SELECT * FROM products",
            {},
            Exception("sensitive database detail"),
        )

    monkeypatch.setattr(app, "_load_dashboard_data", fail_to_load)
    monkeypatch.setattr(
        app.st,
        "error",
        lambda message: displayed_messages.append(message),
    )
    monkeypatch.setattr(
        app.st,
        "info",
        lambda message: displayed_messages.append(message),
    )
    monkeypatch.setattr(
        app.logger,
        "exception",
        lambda message: logged_errors.append(message),
    )
    monkeypatch.setattr(
        app.st,
        "stop",
        lambda: (_ for _ in ()).throw(DashboardStopped()),
    )

    with pytest.raises(DashboardStopped):
        app.main()

    assert logged_errors
    assert any("could not load data" in message.lower()
               for message in displayed_messages)

    combined_messages = " ".join(displayed_messages)
    assert "sensitive database detail" not in combined_messages


def test_successful_startup_renders_dashboard(monkeypatch):
    expected_data = {"products": [], "sales": []}
    rendered_data = []

    monkeypatch.setattr(app, "require_auth", lambda: None)
    monkeypatch.setattr(app, "_render_sidebar", lambda: None)
    monkeypatch.setattr(
        app,
        "_load_dashboard_data",
        lambda: expected_data,
    )
    monkeypatch.setattr(
        app,
        "_render_dashboard",
        lambda data: rendered_data.append(data),
    )

    app.main()

    assert rendered_data == [expected_data]


def test_authentication_failure_prevents_dashboard_loading(monkeypatch):
    load_calls = []

    def fail_authentication():
        raise PermissionError("Authentication required")

    monkeypatch.setattr(app, "require_auth", fail_authentication)
    monkeypatch.setattr(
        app,
        "_load_dashboard_data",
        lambda: load_calls.append(True),
    )

    with pytest.raises(PermissionError):
        app.main()

    assert load_calls == []