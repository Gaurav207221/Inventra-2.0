import pytest

from assistant.llm_provider import (
    LLMConfig,
    LLMProviderUnavailable,
    LangChainOllamaProvider,
    OpenAICompatibleProvider,
    get_llm_provider,
)


def test_missing_openai_api_key_is_rejected():
    config = LLMConfig(
        provider="openai",
        model="test-model",
        api_key=None,
    )

    with pytest.raises(LLMProviderUnavailable):
        get_llm_provider(config)


def test_deterministic_mode_returns_no_provider():
    config = LLMConfig(provider="deterministic")

    assert get_llm_provider(config) is None


def test_ollama_provider_can_be_configured_without_api_key():
    config = LLMConfig(
        provider="ollama",
        model="test-local-model",
        base_url="http://localhost:11434",
    )

    provider = get_llm_provider(config)

    assert isinstance(provider, LangChainOllamaProvider)
    assert provider.config.provider == "ollama"
    assert provider.config.model == "test-local-model"
    assert provider.config.base_url == "http://localhost:11434"


def test_invalid_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("INVENTRA_LLM_TIMEOUT", "invalid")

    with pytest.raises(ValueError, match="must be a number"):
        LLMConfig.from_env()


def test_zero_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("INVENTRA_LLM_TIMEOUT", "0")

    with pytest.raises(ValueError, match="greater than zero"):
        LLMConfig.from_env()


def test_provider_error_message_does_not_expose_api_key():
    secret = "test-secret-key-do-not-expose"

    config = LLMConfig(
        provider="openai",
        model="test-model",
        api_key=secret,
    )

    provider = OpenAICompatibleProvider(config)

    # An invalid URL simulates a provider connection failure.
    provider.config = LLMConfig(
        provider="openai",
        model="test-model",
        base_url="http://127.0.0.1:1",
        api_key=secret,
        timeout=0.1,
    )

    with pytest.raises(LLMProviderUnavailable) as error:
        provider.generate(
            [{"role": "user", "content": "Test"}]
        )

    assert secret not in str(error.value)