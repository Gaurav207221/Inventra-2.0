import json
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

import assistant.llm_provider as llm


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self.payload


def test_deterministic_is_default_and_returns_no_provider(monkeypatch):
    monkeypatch.delenv("INVENTRA_LLM_PROVIDER", raising=False)
    config = llm.LLMConfig.from_env()
    assert config.provider == "deterministic"
    assert llm.get_llm_provider(config) is None


def test_gemini_configuration_reads_provider_specific_key(monkeypatch):
    monkeypatch.setenv("INVENTRA_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("INVENTRA_LLM_MODEL", "gemini-test-model")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    config = llm.LLMConfig.from_env()

    assert config.provider == "gemini"
    assert config.model == "gemini-test-model"
    assert config.api_key == "test-key"
    assert isinstance(llm.get_llm_provider(config), llm.GeminiProvider)


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.setenv("INVENTRA_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("INVENTRA_LLM_MODEL", "gemini-test-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    config = llm.LLMConfig.from_env()
    with pytest.raises(llm.LLMProviderUnavailable, match="GEMINI_API_KEY"):
        llm.get_llm_provider(config)


def test_config_rejects_invalid_temperature_and_retry_count(monkeypatch):
    monkeypatch.setenv("INVENTRA_LLM_TEMPERATURE", "3")
    with pytest.raises(ValueError, match="between 0 and 2"):
        llm.LLMConfig.from_env()

    monkeypatch.setenv("INVENTRA_LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("INVENTRA_LLM_MAX_RETRIES", "6")
    with pytest.raises(ValueError, match="between 0 and 5"):
        llm.LLMConfig.from_env()


def test_gemini_maps_messages_and_returns_generated_text(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse({
            "candidates": [{
                "content": {"parts": [{"text": "Verified explanation."}]}
            }]
        })

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    config = llm.LLMConfig(
        provider="gemini",
        model="gemini-test-model",
        api_key="test-key",
        timeout=7,
        temperature=0.4,
        max_output_tokens=123,
        max_retries=0,
    )

    result = llm.GeminiProvider(config).generate([
        {"role": "system", "content": "Use only verified facts."},
        {"role": "user", "content": "Summarize stock."},
        {"role": "assistant", "content": "Previous answer."},
    ])

    assert result == "Verified explanation."
    assert captured["timeout"] == 7
    request = captured["request"]
    assert isinstance(request, Request)
    assert request.full_url.startswith(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test-model:generateContent?"
    )
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["systemInstruction"]["parts"][0]["text"] == "Use only verified facts."
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Summarize stock."}]},
        {"role": "model", "parts": [{"text": "Previous answer."}]},
    ]
    assert payload["generationConfig"]["temperature"] == 0.4
    assert payload["generationConfig"]["maxOutputTokens"] == 123


def test_openai_uses_configured_parameters(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse({
            "choices": [{"message": {"content": "OpenAI response"}}]
        })

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    config = llm.LLMConfig(
        provider="openai",
        model="test-model",
        api_key="secret-test-key",
        timeout=9,
        temperature=0.6,
        max_output_tokens=256,
        max_retries=0,
    )

    result = llm.OpenAICompatibleProvider(config).generate([
        {"role": "user", "content": "Hello"}
    ])

    assert result == "OpenAI response"
    assert captured["timeout"] == 9
    request = captured["request"]
    assert request.get_header("Authorization") == "Bearer secret-test-key"
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["temperature"] == 0.6
    assert payload["max_tokens"] == 256


def test_transient_url_error_retries_then_succeeds(monkeypatch):
    calls = {"count": 0}
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise URLError("temporary outage")
        return FakeResponse({
            "choices": [{"message": {"content": "Recovered"}}]
        })

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    config = llm.LLMConfig(
        provider="openai",
        model="test-model",
        api_key="test-key",
        max_retries=1,
    )

    result = llm.OpenAICompatibleProvider(config).generate([
        {"role": "user", "content": "Hello"}
    ])

    assert result == "Recovered"
    assert calls["count"] == 2


def test_authentication_error_is_controlled_and_not_retried(monkeypatch):
    calls = {"count": 0}

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, BytesIO(b"secret detail"))

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    config = llm.LLMConfig(
        provider="openai",
        model="test-model",
        api_key="bad-key",
        max_retries=3,
    )

    with pytest.raises(llm.LLMProviderUnavailable, match="authentication failed"):
        llm.OpenAICompatibleProvider(config).generate([
            {"role": "user", "content": "Hello"}
        ])
    assert calls["count"] == 1


def test_rate_limit_retries_are_bounded(monkeypatch):
    calls = {"count": 0}
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        raise HTTPError(request.full_url, 429, "Rate limited", {}, BytesIO(b""))

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    config = llm.LLMConfig(
        provider="openai",
        model="test-model",
        api_key="test-key",
        max_retries=2,
    )

    with pytest.raises(llm.LLMProviderUnavailable, match="rate limit"):
        llm.OpenAICompatibleProvider(config).generate([
            {"role": "user", "content": "Hello"}
        ])
    assert calls["count"] == 3


def test_gemini_empty_response_is_rejected(monkeypatch):
    monkeypatch.setattr(
        llm,
        "urlopen",
        lambda request, timeout: FakeResponse({"candidates": [{"content": {"parts": []}}]}),
    )
    config = llm.LLMConfig(
        provider="gemini",
        model="gemini-test-model",
        api_key="test-key",
        max_retries=0,
    )

    with pytest.raises(llm.LLMProviderUnavailable, match="empty response"):
        llm.GeminiProvider(config).generate([
            {"role": "user", "content": "Hello"}
        ])
