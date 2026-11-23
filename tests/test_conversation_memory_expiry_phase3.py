from datetime import datetime, timedelta, timezone

from assistant.copilot_service import _prepare_conversation_context


def test_legacy_context_is_migrated_without_losing_product_reference():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    context = {
        "last_product_query": "Coca-Cola 2L",
        "last_product_sku": "BEV-001",
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["memory_version"] == 1
    assert updated["last_product_sku"] == "BEV-001"
    assert updated["last_product_query"] == "Coca-Cola 2L"
    assert updated["last_activity_at"] == now.isoformat()


def test_recent_context_is_preserved_and_activity_timestamp_is_refreshed():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    previous = now - timedelta(minutes=29)
    context = {
        "memory_version": 1,
        "last_activity_at": previous.isoformat(),
        "last_product_sku": "BEV-001",
        "last_product": {"name": "Coca-Cola 2L", "sku": "BEV-001"},
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["last_product_sku"] == "BEV-001"
    assert updated["last_product"]["sku"] == "BEV-001"
    assert updated["last_activity_at"] == now.isoformat()


def test_context_expires_after_30_minutes_of_inactivity():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    previous = now - timedelta(minutes=30, seconds=1)
    context = {
        "memory_version": 1,
        "last_activity_at": previous.isoformat(),
        "last_intent": "product_info",
        "last_product": {"name": "Coca-Cola 2L", "sku": "BEV-001"},
        "previous_results": [{"type": "product", "sku": "BEV-001"}],
        "last_product_query": "Coca-Cola 2L",
        "last_product_sku": "BEV-001",
        "pending_product_query": "Coca-Cola",
        "pending_product_matches": [{"sku": "BEV-001"}],
        "unrelated_setting": "preserve-me",
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["last_intent"] is None
    assert updated["last_product"] is None
    assert updated["previous_results"] == []
    assert "last_product_query" not in updated
    assert "last_product_sku" not in updated
    assert "pending_product_query" not in updated
    assert "pending_product_matches" not in updated
    assert updated["unrelated_setting"] == "preserve-me"
    assert updated["last_activity_at"] == now.isoformat()


def test_unsupported_memory_version_resets_conversation_references():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    context = {
        "memory_version": 99,
        "last_activity_at": now.isoformat(),
        "last_product_sku": "BEV-001",
        "previous_results": [{"sku": "BEV-001"}],
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["memory_version"] == 1
    assert updated["last_product"] is None
    assert updated["previous_results"] == []
    assert "last_product_sku" not in updated


def test_invalid_activity_timestamp_resets_conversation_references():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    context = {
        "memory_version": 1,
        "last_activity_at": "not-a-timestamp",
        "last_product_sku": "BEV-001",
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["last_product"] is None
    assert updated["previous_results"] == []
    assert "last_product_sku" not in updated
    assert updated["last_activity_at"] == now.isoformat()


def test_future_activity_timestamp_is_rebased_without_expiring_context():
    now = datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc)
    future = now + timedelta(minutes=5)
    context = {
        "memory_version": 1,
        "last_activity_at": future.isoformat(),
        "last_product_sku": "BEV-001",
    }

    updated = _prepare_conversation_context(context, now=now)

    assert updated["last_product_sku"] == "BEV-001"
    assert updated["last_activity_at"] == now.isoformat()
