"""Tests for llm_client.py — streaming, history management, sentence splitting."""
import sys
import pathlib
from unittest.mock import MagicMock, patch, PropertyMock
from contextlib import contextmanager

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def make_config(**kwargs):
    from config import LLMConfig
    cfg = LLMConfig.__new__(LLMConfig)
    cfg.api_key = "sk-test"
    cfg.model = "claude-haiku-4-5-20251001"
    cfg.max_tokens = 512
    cfg.system_prompt = "You are a helpful assistant."
    cfg.max_history_turns = 3
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def make_stream_context(tokens: list[str]):
    """Return a mock context manager that yields tokens via text_stream."""
    mock_stream = MagicMock()
    mock_stream.text_stream = iter(tokens)

    @contextmanager
    def stream_ctx(*args, **kwargs):
        yield mock_stream

    return stream_ctx


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestInit:
    def test_raises_on_missing_api_key(self):
        from config import LLMConfig
        cfg = LLMConfig.__new__(LLMConfig)
        cfg.api_key = ""
        cfg.model = "claude-haiku-4-5-20251001"
        cfg.max_tokens = 512
        cfg.system_prompt = "test"
        cfg.max_history_turns = 5

        with patch("llm_client.anthropic.Anthropic"):
            from llm_client import LLMClient
            with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
                LLMClient(cfg)

    def test_initialises_with_valid_key(self):
        with patch("llm_client.anthropic.Anthropic") as mock_cls:
            from llm_client import LLMClient
            client = LLMClient(make_config())
            mock_cls.assert_called_once_with(api_key="sk-test")


# ---------------------------------------------------------------------------
# Streaming and sentence splitting
# ---------------------------------------------------------------------------

class TestStream:
    def _make_client(self):
        with patch("llm_client.anthropic.Anthropic") as mock_cls:
            mock_anthropic = MagicMock()
            mock_cls.return_value = mock_anthropic
            from llm_client import LLMClient
            client = LLMClient(make_config())
            client._client = mock_anthropic
            return client, mock_anthropic

    def _set_tokens(self, mock_anthropic, tokens):
        mock_anthropic.messages.stream = make_stream_context(tokens)

    def test_single_sentence(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(mock_anthropic, ["Hello ", "world. "])

        sentences = list(client.stream("hi"))
        assert sentences == ["Hello world."]

    def test_multiple_sentences(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(
            mock_anthropic,
            ["The sky is blue. ", "The grass is green. ", "The sun is bright."]
        )

        sentences = list(client.stream("describe nature"))
        assert len(sentences) == 3
        assert "blue" in sentences[0]
        assert "green" in sentences[1]
        assert "bright" in sentences[2]

    def test_remainder_yielded_without_punctuation(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(mock_anthropic, ["Hello there"])

        sentences = list(client.stream("hi"))
        assert sentences == ["Hello there"]

    def test_question_mark_splits(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(mock_anthropic, ["Are you there? ", "Yes I am."])

        sentences = list(client.stream("hello"))
        assert len(sentences) == 2

    def test_exclamation_splits(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(mock_anthropic, ["Great job! ", "Keep it up."])

        sentences = list(client.stream("good"))
        assert len(sentences) == 2

    def test_history_appended(self):
        client, mock_anthropic = self._make_client()
        self._set_tokens(mock_anthropic, ["Hello there. "])

        list(client.stream("hi"))
        assert len(client._history) == 2
        assert client._history[0] == {"role": "user", "content": "hi"}
        assert client._history[1]["role"] == "assistant"
        assert "Hello there" in client._history[1]["content"]

    def test_history_trimmed(self):
        client, mock_anthropic = self._make_client()
        client._config.max_history_turns = 2  # keep only 2 turns = 4 messages

        for i in range(4):  # 4 turns
            self._set_tokens(mock_anthropic, [f"Response {i}. "])
            list(client.stream(f"query {i}"))

        # _trim_history() runs after user message is added, keeping last 4 messages,
        # then the assistant reply is appended → max 5 messages at end of any turn.
        max_messages = client._config.max_history_turns * 2
        assert len(client._history) <= max_messages + 1


# ---------------------------------------------------------------------------
# History management
# ---------------------------------------------------------------------------

class TestHistory:
    def _make_client(self):
        with patch("llm_client.anthropic.Anthropic"):
            from llm_client import LLMClient
            return LLMClient(make_config())

    def test_clear_history(self):
        client = self._make_client()
        client._history = [{"role": "user", "content": "hi"}]
        client.clear_history()
        assert client._history == []

    def test_turn_count_starts_at_zero(self):
        client = self._make_client()
        assert client.turn_count == 0

    def test_turn_count_increments(self):
        client = self._make_client()
        client._history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
            {"role": "assistant", "content": "goodbye"},
        ]
        assert client.turn_count == 2

    def test_trim_keeps_most_recent(self):
        client = self._make_client()
        client._config.max_history_turns = 1
        client._history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response1"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "response2"},
        ]
        client._trim_history()
        assert len(client._history) == 2
        assert client._history[0]["content"] == "second"
