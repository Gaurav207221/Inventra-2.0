import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database.connection import (
    DATABASE_PATH,
    SessionLocal,
    engine,
    get_db_session,
)


@pytest.fixture
def test_engine():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def configure_sqlite(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.execute("PRAGMA busy_timeout = 30000")
        finally:
            cursor.close()

    try:
        yield test_engine
    finally:
        test_engine.dispose()


def test_database_path_is_absolute():
    assert DATABASE_PATH.is_absolute()
    assert DATABASE_PATH.suffix == ".db"

def test_production_engine_has_expected_sqlite_settings():
    assert engine.dialect.name == "sqlite"
    assert engine.pool._pre_ping is True


def test_session_factory_does_not_autocommit():
    assert SessionLocal.kw.get("autocommit", False) is False
    assert SessionLocal.kw["autoflush"] is False
    assert SessionLocal.kw["expire_on_commit"] is False


def test_generator_closes_session_after_success(monkeypatch):
    sessions = []

    class FakeSession:
        closed = False

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            self.closed = True

    def fake_session_local():
        session = FakeSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(
        "database.connection.SessionLocal",
        fake_session_local,
    )

    generator = get_db_session()
    session = next(generator)

    with pytest.raises(StopIteration):
        next(generator)

    assert session is sessions[0]
    assert session.closed is True


def test_generator_rolls_back_and_closes_after_exception(monkeypatch):
    sessions = []

    class FakeSession:
        rolled_back = False
        closed = False

        def rollback(self):
            self.rolled_back = True

        def close(self):
            self.closed = True

    def fake_session_local():
        session = FakeSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(
        "database.connection.SessionLocal",
        fake_session_local,
    )

    generator = get_db_session()
    session = next(generator)

    with pytest.raises(RuntimeError, match="simulated failure"):
        generator.throw(RuntimeError("simulated failure"))

    assert session.rolled_back is True
    assert session.closed is True


def test_sqlite_foreign_keys_are_enforced(test_engine):
    with test_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE parent "
                "(id INTEGER PRIMARY KEY)"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE child "
                "(id INTEGER PRIMARY KEY, "
                "parent_id INTEGER NOT NULL, "
                "FOREIGN KEY(parent_id) REFERENCES parent(id))"
            )
        )

    with pytest.raises(Exception):
        with test_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO child (id, parent_id) "
                    "VALUES (1, 999)"
                )
            )
