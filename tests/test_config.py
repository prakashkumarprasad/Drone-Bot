import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from nav_agent.config import ConfigError, create_chat_model, load_settings


class SettingsTests(unittest.TestCase):
    def test_defaults_to_ollama(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings()
        self.assertEqual(settings.provider, "ollama")
        self.assertEqual(settings.ollama_base_url, "http://localhost:11434")
        self.assertEqual(settings.ollama_model, "qwen3:4b")
        self.assertEqual(
            settings.openai_compatible_base_url,
            "https://api.groq.com/openai/v1",
        )
        self.assertEqual(settings.openai_compatible_model, "openai/gpt-oss-20b")
        self.assertIsNone(settings.openai_compatible_api_key)
        self.assertEqual(settings.checkpoint_db, "checkpoints.sqlite")

    def test_reads_provider_settings_from_environment(self):
        env = {
            "LLM_PROVIDER": "openai_compatible",
            "OPENAI_COMPAT_BASE_URL": "https://example.test/v1",
            "OPENAI_COMPAT_MODEL": "test-model",
            "OPENAI_COMPAT_API_KEY": "test-key",
            "LANGGRAPH_CHECKPOINT_DB": "custom.sqlite",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
        self.assertEqual(settings.provider, "openai_compatible")
        self.assertEqual(
            settings.openai_compatible_base_url, "https://example.test/v1"
        )
        self.assertEqual(settings.openai_compatible_model, "test-model")
        self.assertEqual(settings.openai_compatible_api_key, "test-key")
        self.assertEqual(settings.checkpoint_db, "custom.sqlite")

    def test_provider_is_case_insensitive(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "OLLAMA"}, clear=True):
            settings = load_settings()
        self.assertEqual(settings.provider, "ollama")

    def test_invalid_provider_raises(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "bogus"}, clear=True):
            with self.assertRaises(ConfigError):
                load_settings()

    def test_openai_compatible_requires_api_key(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai_compatible"}, clear=True):
            settings = load_settings()
        with self.assertRaises(ConfigError):
            create_chat_model(settings)

    def test_create_chat_model_rejects_unknown_provider(self):
        settings = replace(load_settings(environ={}), provider="bogus")
        with self.assertRaises(ConfigError):
            create_chat_model(settings)

    def test_default_provider_builds_chat_ollama(self):
        from langchain_ollama import ChatOllama

        settings = load_settings(
            environ={
                "LLM_PROVIDER": "ollama",
                "OLLAMA_MODEL": "test-ollama-model",
                "OLLAMA_BASE_URL": "http://localhost:9999",
            }
        )
        model = create_chat_model(settings)
        self.assertIsInstance(model, ChatOllama)
        self.assertEqual(model.model, "test-ollama-model")
        self.assertEqual(model.base_url, "http://localhost:9999")

    def test_openai_compatible_builds_chat_openai_with_groq_url(self):
        from langchain_openai import ChatOpenAI

        settings = load_settings(
            environ={
                "LLM_PROVIDER": "openai_compatible",
                "OPENAI_COMPAT_BASE_URL": "https://api.groq.com/openai/v1",
                "OPENAI_COMPAT_MODEL": "test-groq-model",
                "OPENAI_COMPAT_API_KEY": "test-key",
            }
        )
        model = create_chat_model(settings)
        self.assertIsInstance(model, ChatOpenAI)
        self.assertEqual(model.model_name, "test-groq-model")
        self.assertEqual(model.openai_api_base, "https://api.groq.com/openai/v1")


if __name__ == "__main__":
    unittest.main()
