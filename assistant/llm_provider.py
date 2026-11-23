# configurable LLM providers for Inventra 2.0
# Copilot always uses same generate(list[dict]) -> str interface
# modes: deterministic, OpenAI, Google Gemini, Ollama
# no database access here
from __future__ import annotations
from dataclasses import dataclass
import json
import os
import time
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

class LLMProviderUnavailable(RuntimeError):
    """Raised when a configured LLM provider cannot be used."""


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for an optional LLM provider."""

    provider: str = "deterministic"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout: float = 30.0
    temperature: float = 0.2
    max_output_tokens: int = 1024
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = os.getenv("INVENTRA_LLM_PROVIDER", "deterministic").strip().lower()
        model = os.getenv("INVENTRA_LLM_MODEL", "").strip() or None
        base_url = os.getenv("INVENTRA_LLM_BASE_URL", "").strip() or None

        if provider == "gemini":
            api_key = (
                os.getenv("GEMINI_API_KEY", "").strip()
                or os.getenv("GOOGLE_API_KEY", "").strip()
                or None
            )
        else:
            api_key = os.getenv("OPENAI_API_KEY", "").strip() or None

        timeout_value = os.getenv("INVENTRA_LLM_TIMEOUT", "30").strip()
        temperature_value = os.getenv("INVENTRA_LLM_TEMPERATURE", "0.2").strip()
        token_value = os.getenv("INVENTRA_LLM_MAX_OUTPUT_TOKENS", "1024").strip()
        retries_value = os.getenv("INVENTRA_LLM_MAX_RETRIES", "2").strip()

        try:
            timeout = float(timeout_value)
        except ValueError as exc:
            raise ValueError("INVENTRA_LLM_TIMEOUT must be a number.") from exc
        if timeout <= 0:
            raise ValueError("INVENTRA_LLM_TIMEOUT must be greater than zero.")

        try:
            temperature = float(temperature_value)
        except ValueError as exc:
            raise ValueError("INVENTRA_LLM_TEMPERATURE must be a number.") from exc
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("INVENTRA_LLM_TEMPERATURE must be between 0 and 2.")

        try:
            max_output_tokens = int(token_value)
        except ValueError as exc:
            raise ValueError("INVENTRA_LLM_MAX_OUTPUT_TOKENS must be an integer.") from exc
        if max_output_tokens <= 0:
            raise ValueError("INVENTRA_LLM_MAX_OUTPUT_TOKENS must be greater than zero.")

        try:
            max_retries = int(retries_value)
        except ValueError as exc:
            raise ValueError("INVENTRA_LLM_MAX_RETRIES must be an integer.") from exc
        if not 0 <= max_retries <= 5:
            raise ValueError("INVENTRA_LLM_MAX_RETRIES must be between 0 and 5.")

        supported_providers = {"deterministic", "openai", "gemini", "ollama"}
        if provider not in supported_providers:
            raise ValueError(
                f"Unsupported INVENTRA_LLM_PROVIDER: {provider!r}. "
                "Choose deterministic, openai, gemini, or ollama."
            )
        if provider in {"openai", "gemini", "ollama"} and not model:
            raise ValueError(
                "INVENTRA_LLM_MODEL must be configured for "
                f"the {provider} provider."
            )
        if provider == "ollama" and not base_url:
            base_url = "http://localhost:11434"

        return cls(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_retries=max_retries,
        )


def _content_to_text(content) -> str:
    """Normalize LangChain message content to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part).strip()
    return ""


def _post_json(
    *,
    url: str,
    payload: dict,
    headers: dict[str, str],
    config: LLMConfig,
    provider_name: str,
) -> dict:
    """POST JSON with bounded retries for transient failures and safe errors."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_error = None

    for attempt in range(config.max_retries + 1):
        try:
            with urlopen(request, timeout=config.timeout) as response:
                try:
                    raw = response.read().decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise LLMProviderUnavailable(
                        f"The {provider_name} provider returned invalid text encoding."
                    ) from exc
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LLMProviderUnavailable(
                    f"The {provider_name} provider returned invalid JSON."
                ) from exc
            if not isinstance(data, dict):
                raise LLMProviderUnavailable(
                    f"The {provider_name} provider returned an unexpected response format."
                )
            return data

        except HTTPError as exc:
            exc.close()
            last_error = exc
            status = getattr(exc, "code", None)
            transient = status == 429 or status in {500, 502, 503, 504}
            if transient and attempt < config.max_retries:
                time.sleep(min(0.25 * (2 ** attempt), 1.0))
                continue
            if status in {401, 403}:
                raise LLMProviderUnavailable(
                    f"{provider_name} authentication failed; verify the API key and permissions."
                ) from exc
            if status == 429:
                raise LLMProviderUnavailable(
                    f"{provider_name} rate limit reached after bounded retries."
                ) from exc
            if status is not None and 400 <= status < 500:
                raise LLMProviderUnavailable(
                    f"{provider_name} rejected the request; verify the model and request configuration."
                ) from exc
            raise LLMProviderUnavailable(
                f"{provider_name} service is temporarily unavailable."
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < config.max_retries:
                time.sleep(min(0.25 * (2 ** attempt), 1.0))
                continue
            raise LLMProviderUnavailable(
                f"{provider_name} request failed or timed out after bounded retries."
            ) from exc

    raise LLMProviderUnavailable(
        f"{provider_name} request failed after bounded retries."
    ) from last_error


class LangChainOllamaProvider:
    """Ollama provider implemented through LangChain's ChatOllama adapter."""

    def __init__(self, config: LLMConfig):
        self.config = config
        if not config.model:
            raise LLMProviderUnavailable("INVENTRA_LLM_MODEL is not configured.")
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise LLMProviderUnavailable(
                "Ollama requires the 'langchain-ollama' package."
            ) from exc

        try:
            self._llm = ChatOllama(
                model=config.model,
                base_url=(config.base_url or "http://localhost:11434").rstrip("/"),
                temperature=config.temperature,
                num_predict=config.max_output_tokens,
                client_kwargs={"timeout": config.timeout},
            )
        except Exception as exc:
            raise LLMProviderUnavailable(
                "The Ollama LangChain client could not be initialized."
            ) from exc

    def generate(self, messages: list[dict]) -> str:
        """Generate text from role/content dictionaries used by the Copilot."""
        try:
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

            converted = []
            role_types = {
                "system": SystemMessage,
                "user": HumanMessage,
                "assistant": AIMessage,
            }
            for message in messages:
                if not isinstance(message, dict):
                    raise LLMProviderUnavailable("Messages must be dictionaries.")
                role = message.get("role")
                content = message.get("content")
                if role not in role_types or not isinstance(content, str):
                    raise LLMProviderUnavailable(
                        "Each message must have a supported role and string content."
                    )
                converted.append(role_types[role](content=content))

            if not converted:
                raise LLMProviderUnavailable("At least one message is required.")

            last_error = None
            for attempt in range(self.config.max_retries + 1):
                try:
                    response = self._llm.invoke(converted)
                    text = _content_to_text(getattr(response, "content", None))
                    if not text:
                        raise LLMProviderUnavailable(
                            "The Ollama provider returned an empty response."
                        )
                    return text
                except LLMProviderUnavailable:
                    raise
                except Exception as exc:
                    last_error = exc
                    if attempt < self.config.max_retries:
                        time.sleep(min(0.25 * (2 ** attempt), 1.0))
                        continue
            raise LLMProviderUnavailable(
                "The Ollama provider is unavailable or failed after bounded retries."
            ) from last_error
        except LLMProviderUnavailable:
            raise
        except Exception as exc:
            raise LLMProviderUnavailable(
                "The Ollama provider failed to process the request."
            ) from exc


    def bind_tools(self, tools, **kwargs):
        """Bind approved LangChain tools to the local Ollama chat model.

        The caller must pass only application-approved tools. Tool execution
        remains the caller's responsibility; this method never invokes tools.
        """
        if not isinstance(tools, (list, tuple)) or not tools:
            raise LLMProviderUnavailable("At least one approved tool is required.")
        binder = getattr(self._llm, "bind_tools", None)
        if not callable(binder):
            raise LLMProviderUnavailable(
                "The installed LangChain Ollama adapter does not support tool binding."
            )
        try:
            return binder(list(tools), **kwargs)
        except Exception as exc:
            raise LLMProviderUnavailable(
                "The Ollama model could not bind the approved inventory tools."
            ) from exc


class OpenAICompatibleProvider:
    """OpenAI chat-completions client, also supporting compatible endpoints."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def generate(self, messages: list[dict]) -> str:
        if self.config.provider == "openai":
            base_url = self.config.base_url or "https://api.openai.com/v1"
            api_key = self.config.api_key
            if not api_key:
                raise LLMProviderUnavailable("OPENAI_API_KEY is not configured.")
            provider_name = "OpenAI"
        elif self.config.provider == "ollama":
            # Legacy compatibility path; normal factory calls use LangChainOllamaProvider.
            base_url = (self.config.base_url or "http://localhost:11434").rstrip("/")
            if not base_url.endswith("/v1"):
                base_url = f"{base_url}/v1"
            api_key = None
            provider_name = "Ollama"
        else:
            raise LLMProviderUnavailable("No OpenAI-compatible provider is configured.")

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        data = _post_json(
            url=f"{base_url.rstrip('/')}/chat/completions",
            payload=payload,
            headers=headers,
            config=self.config,
            provider_name=provider_name,
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderUnavailable(
                f"{provider_name} returned an unexpected response format."
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMProviderUnavailable(f"{provider_name} returned an empty response.")
        return content.strip()


class GeminiProvider:
    """Google Gemini generateContent API provider using the Python standard library."""

    def __init__(self, config: LLMConfig):
        self.config = config
        if not config.model:
            raise LLMProviderUnavailable("INVENTRA_LLM_MODEL is not configured.")
        if not config.api_key:
            raise LLMProviderUnavailable(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured."
            )

    def generate(self, messages: list[dict]) -> str:
        if not messages:
            raise LLMProviderUnavailable("At least one message is required.")

        system_parts = []
        contents = []
        for message in messages:
            if not isinstance(message, dict):
                raise LLMProviderUnavailable("Messages must be dictionaries.")
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise LLMProviderUnavailable(
                    "Each message must have a supported role and string content."
                )
            if role == "system":
                system_parts.append({"text": content})
            else:
                contents.append({
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": content}],
                })

        if not contents:
            raise LLMProviderUnavailable("At least one user or assistant message is required.")

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_output_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        base_url = (
            self.config.base_url
            or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        url = (
            f"{base_url}/models/{self.config.model}:generateContent?"
            + urlencode({"key": self.config.api_key})
        )
        data = _post_json(
            url=url,
            payload=payload,
            headers={"Content-Type": "application/json"},
            config=self.config,
            provider_name="Gemini",
        )

        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "\n".join(
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ).strip()
        except (KeyError, IndexError, TypeError) as exc:
            # A blocked or empty candidate should be handled as a safe provider failure.
            raise LLMProviderUnavailable(
                "Gemini returned an unexpected or empty response format."
            ) from exc

        if not text:
            raise LLMProviderUnavailable("Gemini returned an empty response.")
        return text


def get_llm_provider(config: Optional[LLMConfig] = None):
    """Return the configured provider, or None in deterministic mode."""
    config = config or LLMConfig.from_env()
    if config.provider == "deterministic":
        return None
    if config.provider == "openai":
        if not config.api_key:
            raise LLMProviderUnavailable("OPENAI_API_KEY is not configured.")
        return OpenAICompatibleProvider(config)
    if config.provider == "gemini":
        if not config.api_key:
            raise LLMProviderUnavailable(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured."
            )
        return GeminiProvider(config)
    if config.provider == "ollama":
        return LangChainOllamaProvider(config)
    raise ValueError(f"Unsupported provider: {config.provider!r}")
