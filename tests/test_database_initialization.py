"""Tests for safe and repeatable database initialization."""

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.pool import StaticPool

from database.base import Base
from database.init_db import initialize_database


@pytest.fixture
def test_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    try:
        yield engine
    finally:
        engine.dispose()


def test_initialization_creates_registered_tables(test_engine):
    result = initialize_database(target_engine=test_engine)

    actual_tables = set(inspect(test_engine).get_table_names())
    expected_tables = set(Base.metadata.tables.keys())

    assert expected_tables
    assert expected_tables.issubset(actual_tables)
    assert result["success"] is True
    assert result["table_count"] == len(actual_tables)


def test_initialization_is_repeatable(test_engine):
    first_result = initialize_database(target_engine=test_engine)
    second_result = initialize_database(target_engine=test_engine)

    assert first_result["tables"] == second_result["tables"]
    assert first_result["table_count"] == second_result["table_count"]


def test_initialization_preserves_existing_data(test_engine):
    # Create an unrelated table containing a record.
    with test_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE initialization_sentinel "
                "(id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO initialization_sentinel (id, value) "
                "VALUES (1, 'preserve-me')"
            )
        )

    initialize_database(target_engine=test_engine)

    with test_engine.connect() as connection:
        value = connection.execute(
            text(
                "SELECT value FROM initialization_sentinel WHERE id = 1"
            )
        ).scalar_one()

    assert value == "preserve-me"