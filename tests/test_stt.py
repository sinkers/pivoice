"""Tests for stt.py — STTEngine with mocked faster-whisper."""
import sys
import pathlib
from unittest.mock import MagicMock, patch
import numpy as np

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def make_stt(model_size="base"):
    from config import STTConfig
    cfg = STTConfig(model_size=model_size)
    with patch("stt.WhisperModel") as mock_cls:
        mock_model = MagicMock()
        mock_cls.return_value = mock_model
        from stt import STTEngine
        engine = STTEngine(cfg)
        engine.model = mock_model
        return engine, mock_model


def make_audio_bytes(seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Return fake int16 PCM bytes."""
    n = int(seconds * sample_rate)
    return (np.random.randint(-1000, 1000, n, dtype=np.int16)).tobytes()


def make_segment(text: str):
    seg = MagicMock()
    seg.text = text
    return seg


def make_info(language="en", probability=0.99):
    info = MagicMock()
    info.language = language
    info.language_probability = probability
    return info


# ---------------------------------------------------------------------------

class TestTranscribe:
    def test_empty_bytes_returns_empty_string(self):
        engine, _ = make_stt()
        result = engine.transcribe(b"")
        assert result == ""

    def test_segments_joined(self):
        engine, mock_model = make_stt()
        mock_model.transcribe.return_value = (
            [make_segment("Hello"), make_segment("world.")],
            make_info(),
        )
        audio = make_audio_bytes()
        result = engine.transcribe(audio)
        assert result == "Hello world."

    def test_whitespace_stripped(self):
        engine, mock_model = make_stt()
        mock_model.transcribe.return_value = (
            [make_segment("  hello there  ")],
            make_info(),
        )
        result = engine.transcribe(make_audio_bytes())
        assert result == "hello there"

    def test_no_segments_returns_empty(self):
        engine, mock_model = make_stt()
        mock_model.transcribe.return_value = ([], make_info())
        result = engine.transcribe(make_audio_bytes())
        assert result == ""

    def test_audio_converted_to_float32(self):
        engine, mock_model = make_stt()
        mock_model.transcribe.return_value = ([], make_info())

        int16_bytes = make_audio_bytes()
        engine.transcribe(int16_bytes)

        called_audio = mock_model.transcribe.call_args[0][0]
        assert called_audio.dtype == np.float32
        assert called_audio.max() <= 1.0
        assert called_audio.min() >= -1.0

    def test_vad_filter_passed_to_model(self):
        engine, mock_model = make_stt()
        engine.config.vad_filter = True
        mock_model.transcribe.return_value = ([], make_info())

        engine.transcribe(make_audio_bytes())

        _, kwargs = mock_model.transcribe.call_args
        assert kwargs.get("vad_filter") is True

    def test_language_passed_to_model(self):
        engine, mock_model = make_stt()
        engine.config.language = "en"
        mock_model.transcribe.return_value = ([], make_info())

        engine.transcribe(make_audio_bytes())

        _, kwargs = mock_model.transcribe.call_args
        assert kwargs.get("language") == "en"
