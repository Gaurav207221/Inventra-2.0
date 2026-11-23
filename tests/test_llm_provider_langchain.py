"""Focused tests for the LangChain Ollama provider adapter."""
from unittest.mock import Mock

import pytest

from assistant.llm_provider import (
    LLMConfig,
    LLMProviderUnavailable,
    LangChainOllamaProvider,
    get_llm_provider,
)


def test_factory_returns_langchain_ollama_provider():
    provider = get_llm_provider(
        LLMConfig(provider="ollama", model="test-model", base_url="http://localhost:11434")
    )
    assert isinstance(provider, LangChainOllamaProvider)


def test_langchain_ollama_provider_converts_roles_and_returns_text(monkeypatch):
    from langchain_core.messages import AIMessage

    fake_llm = Mock()
    fake_llm.invoke.return_value = AIMessage(content=" Inventory looks healthy. ")

    provider = LangChainOllamaProvider(
        LLMConfig(provider="ollama", model="test-model", base_url="http://localhost:11434")
    )
    monkeypatch.setattr(provider, "_llm", fake_llm)

    result = provider.generate([
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Summarize inventory."},
    ])

    assert result == "Inventory looks healthy."
    sent_messages = fake_llm.invoke.call_args.args[0]
    assert sent_messages[0].type == "system"
    assert sent_messages[1].type == "human"


def test_langchain_ollama_provider_rejects_bad_message():
    provider = LangChainOllamaProvider(
        LLMConfig(provider="ollama", model="test-model", base_url="http://localhost:11434")
    )
    with pytest.raises(LLMProviderUnavailable, match="supported role"):
        provider.generate([{"role": "tool", "content": "not allowed"}])


def test_langchain_ollama_provider_wraps_model_failures(monkeypatch):
    provider = LangChainOllamaProvider(
        LLMConfig(provider="ollama", model="test-model", base_url="http://localhost:11434")
    )
    fake_llm = Mock()
    fake_llm.invoke.side_effect = TimeoutError("offline")
    monkeypatch.setattr(provider, "_llm", fake_llm)

    with pytest.raises(LLMProviderUnavailable, match="unavailable"):
        provider.generate([{"role": "user", "content": "Summarize inventory."}])


def test_langchain_ollama_provider_rejects_empty_response(monkeypatch):
    from langchain_core.messages import AIMessage

    provider = LangChainOllamaProvider(
        LLMConfig(provider="ollama", model="test-model", base_url="http://localhost:11434")
    )
    fake_llm = Mock()
    fake_llm.invoke.return_value = AIMessage(content="")
    monkeypatch.setattr(provider, "_llm", fake_llm)

    with pytest.raises(LLMProviderUnavailable, match="empty response"):
        provider.generate([{"role": "user", "content": "Summarize inventory."}])
