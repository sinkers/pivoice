"""
LLM client: streams responses from Anthropic Claude.

Responses are broken into sentences as tokens arrive, so TTS can begin
speaking the first sentence while the rest of the response is still being
generated — giving a much lower perceived latency.
"""
import re
from typing import Generator

import anthropic

from config import LLMConfig


# Sentence-boundary pattern: end after .  !  ?  (optionally followed by quotes/parens)
# Must be followed by whitespace or end-of-buffer.
_SENTENCE_END = re.compile(r'[.!?]["\')]?\s+')


class LLMClient:
    """
    Manages conversation history and streams Claude responses.

    Usage:
        client = LLMClient(config)
        for sentence in client.stream(user_text):
            tts.speak(sentence)
    """

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it with: export ANTHROPIC_API_KEY='sk-ant-...'"
            )
        self._client = anthropic.Anthropic(api_key=config.api_key)
        self._config = config
        self._history: list[dict] = []
        print(f"[llm] Using model: {config.model}")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def stream(self, user_text: str) -> Generator[str, None, None]:
        """
        Send user_text to Claude and yield complete sentences as they arrive.

        Maintains conversation history across calls so Claude has context.
        Yields each sentence as soon as it's complete (sentence-streaming),
        which lets TTS begin speaking before the full response is done.
        """
        self._history.append({"role": "user", "content": user_text})
        self._trim_history()

        full_response = ""
        buffer = ""

        with self._client.messages.stream(
            model=self._config.model,
            max_tokens=self._config.max_tokens,
            system=self._config.system_prompt,
            messages=self._history,
        ) as stream:
            for token in stream.text_stream:
                full_response += token
                buffer += token

                # Yield every complete sentence we find in the buffer
                while True:
                    match = _SENTENCE_END.search(buffer)
                    if not match:
                        break
                    sentence = buffer[: match.end()].strip()
                    if sentence:
                        yield sentence
                    buffer = buffer[match.end():]

        # Yield any remaining text (e.g. a sentence without trailing punctuation)
        remainder = buffer.strip()
        if remainder:
            yield remainder

        # Store assistant turn in history
        self._history.append({"role": "assistant", "content": full_response})

    def clear_history(self) -> None:
        """Reset conversation history."""
        self._history.clear()
        print("[llm] Conversation history cleared.")

    @property
    def turn_count(self) -> int:
        """Number of complete conversation turns (user + assistant pairs)."""
        return len(self._history) // 2

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _trim_history(self) -> None:
        """Keep only the most recent N turns to avoid unbounded context growth."""
        max_messages = self._config.max_history_turns * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]
