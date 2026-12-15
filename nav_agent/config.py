"""Environment-based configuration for the chat model provider."""

import os
from dataclasses import dataclass
from typing import Any, Mapping

PROVIDERS = ("ollama", "openai_compatible")


class ConfigError(ValueError):
    """Raised when environment configuration is invalid or incomplete."""


@dataclass(frozen=True)
class Settings:
    provider: str
    ollama_base_url: str
    ollama_model: str
    openai_compatible_base_url: str
    openai_compatible_model: str
    openai_compatible_api_key: str | None
    checkpoint_db: str


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if environ is None else environ
    provider = (env.get("LLM_PROVIDER") or "ollama").strip().lower()
    if provider not in PROVIDERS:
        raise ConfigError(
            f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}; got {provider!r}"
        )

    return Settings(
        provider=provider,
        ollama_base_url=env.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=env.get("OLLAMA_MODEL", "qwen3:4b"),
        openai_compatible_base_url=env.get(
            "OPENAI_COMPAT_BASE_URL", "https://api.groq.com/openai/v1"
        ),
        openai_compatible_model=env.get("OPENAI_COMPAT_MODEL", "openai/gpt-oss-20b"),
        openai_compatible_api_key=env.get("OPENAI_COMPAT_API_KEY") or None,
        checkpoint_db=env.get("LANGGRAPH_CHECKPOINT_DB", "checkpoints.sqlite"),
    )


def create_chat_model(settings: Settings) -> Any:
    if settings.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url)

    if settings.provider == "openai_compatible":
        if not settings.openai_compatible_api_key:
            raise ConfigError(
                "OPENAI_COMPAT_API_KEY must be set when LLM_PROVIDER=openai_compatible"
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_compatible_model,
            base_url=settings.openai_compatible_base_url,
            api_key=settings.openai_compatible_api_key,
        )

    raise ConfigError(f"unsupported LLM_PROVIDER: {settings.provider!r}")
