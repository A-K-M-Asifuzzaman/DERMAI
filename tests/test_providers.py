"""Tests for LLM provider selection and the reasoning-token trap.

No network here -- these test the wiring and the budget logic, which is where the
silent failure lives. gpt-5 returned an empty string with a 100-token cap because
128 tokens went to hidden reasoning first, and no exception was raised.
"""

from __future__ import annotations

import pytest

from dermai.rag.providers import AnthropicProvider, OpenAIProvider, resolve_provider


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DERMAI_LLM", "OPENAI_MODEL",
                "ANTHROPIC_MODEL"):
        monkeypatch.delenv(var, raising=False)


class TestResolveProvider:
    def test_none_when_no_key_is_configured(self):
        # Must degrade to classifier + sources rather than crash the request.
        assert resolve_provider() is None

    def test_picks_openai_when_only_openai_key_present(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        p = resolve_provider()
        assert p is not None and p.name == "openai"

    def test_picks_anthropic_when_only_anthropic_key_present(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        p = resolve_provider()
        assert p is not None and p.name == "anthropic"

    def test_explicit_choice_wins_over_the_other_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("DERMAI_LLM", "anthropic")
        assert resolve_provider().name == "anthropic"

    def test_explicit_choice_without_its_key_fails_loudly_not_silently(self, monkeypatch):
        # Falling back to the other vendor here would silently change which model
        # produced the thesis's qualitative examples.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("DERMAI_LLM", "anthropic")
        assert resolve_provider() is None

    def test_argument_overrides_environment(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("DERMAI_LLM", "anthropic")
        assert resolve_provider("openai").name == "openai"


class TestOpenAIProvider:
    def test_defaults_to_gpt5(self):
        assert OpenAIProvider("k").model == "gpt-5"

    def test_model_is_overridable_by_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        assert OpenAIProvider("k").model == "gpt-4o"

    @pytest.mark.parametrize("model", ["gpt-5", "gpt-5-mini", "o1", "o3-mini", "o4"])
    def test_reasoning_families_are_detected(self, model):
        assert OpenAIProvider("k", model)._is_reasoning

    @pytest.mark.parametrize("model", ["gpt-4o", "gpt-4.1", "gpt-4o-mini"])
    def test_non_reasoning_families_are_not(self, model):
        assert not OpenAIProvider("k", model)._is_reasoning

    def test_reasoning_model_gets_the_larger_budget_under_the_right_param(self, monkeypatch):
        """The measured trap: `max_tokens` is rejected, and a small cap yields ''."""
        captured = {}

        class FakeCompletions:
            def create(self, **kw):
                captured.update(kw)
                msg = type("M", (), {"content": "ok"})()
                choice = type("C", (), {"message": msg, "finish_reason": "stop"})()
                return type("R", (), {"choices": [choice]})()

        class FakeClient:
            chat = type("Chat", (), {"completions": FakeCompletions()})()

        monkeypatch.setattr("openai.OpenAI", lambda api_key: FakeClient())
        OpenAIProvider("k", "gpt-5").complete("sys", "ctx", "b64", "image/jpeg")
        assert "max_completion_tokens" in captured
        assert "max_tokens" not in captured
        assert captured["max_completion_tokens"] >= 2000

    def test_non_reasoning_model_uses_max_tokens(self, monkeypatch):
        captured = {}

        class FakeCompletions:
            def create(self, **kw):
                captured.update(kw)
                msg = type("M", (), {"content": "ok"})()
                choice = type("C", (), {"message": msg, "finish_reason": "stop"})()
                return type("R", (), {"choices": [choice]})()

        class FakeClient:
            chat = type("Chat", (), {"completions": FakeCompletions()})()

        monkeypatch.setattr("openai.OpenAI", lambda api_key: FakeClient())
        OpenAIProvider("k", "gpt-4o").complete("sys", "ctx", "b64", "image/jpeg")
        assert "max_tokens" in captured
        assert "max_completion_tokens" not in captured

    def test_empty_response_raises_rather_than_returning_blank(self, monkeypatch):
        """A blank card in the UI is worse than an error the API can log."""

        class FakeCompletions:
            def create(self, **kw):
                msg = type("M", (), {"content": ""})()
                choice = type("C", (), {"message": msg, "finish_reason": "length"})()
                return type("R", (), {"choices": [choice]})()

        class FakeClient:
            chat = type("Chat", (), {"completions": FakeCompletions()})()

        monkeypatch.setattr("openai.OpenAI", lambda api_key: FakeClient())
        with pytest.raises(RuntimeError, match="reasoning tokens"):
            OpenAIProvider("k", "gpt-5").complete("sys", "ctx", "b64", "image/jpeg")


class TestAnthropicProvider:
    def test_default_model(self):
        assert AnthropicProvider("k").model == "claude-opus-4-8"

    def test_model_is_overridable(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5")
        assert AnthropicProvider("k").model == "claude-sonnet-5"
