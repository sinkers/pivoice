"""Tests for config.py — defaults, env var overrides, and derived properties."""
import os
import sys
import pathlib
from unittest.mock import patch

import pytest

# Ensure the project root is on the path
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


class TestAudioConfig:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("AUDIO_INPUT_DEVICE", raising=False)
        monkeypatch.delenv("AUDIO_OUTPUT_DEVICE", raising=False)
        import importlib, config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.AudioConfig()
        assert cfg.sample_rate == 16000
        assert cfg.channels == 1
        assert cfg.chunk_ms == 30
        assert cfg.vad_aggressiveness == 2
        assert cfg.silence_frames == 25
        assert cfg.min_speech_frames == 8
        assert cfg.input_device == 1
        assert cfg.output_device == 1
        importlib.reload(cfg_mod)

    def test_chunk_samples(self):
        from config import AudioConfig
        cfg = AudioConfig(sample_rate=16000, chunk_ms=30)
        assert cfg.chunk_samples == 480

        cfg2 = AudioConfig(sample_rate=16000, chunk_ms=10)
        assert cfg2.chunk_samples == 160


class TestWakewordConfig:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("WAKEWORD_MODEL", raising=False)
        monkeypatch.delenv("AUDIO_INPUT_DEVICE", raising=False)
        import importlib, config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.WakewordConfig()
        assert cfg.model_path == ""
        assert cfg.threshold == 0.5
        assert cfg.device == 1
        importlib.reload(cfg_mod)

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("WAKEWORD_MODEL", "/tmp/custom.onnx")
        # Re-import to pick up env change (dataclass uses default_factory)
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.WakewordConfig()
        assert cfg.model_path == "/tmp/custom.onnx"
        importlib.reload(cfg_mod)  # restore


class TestSTTConfig:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("WHISPER_MODEL", raising=False)
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.STTConfig()
        assert cfg.model_size == "base"
        assert cfg.device == "cpu"
        assert cfg.compute_type == "int8"
        assert cfg.language == "en"
        assert cfg.beam_size == 5
        assert cfg.vad_filter is True
        importlib.reload(cfg_mod)

    def test_whisper_model_env(self, monkeypatch):
        monkeypatch.setenv("WHISPER_MODEL", "small")
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.STTConfig()
        assert cfg.model_size == "small"
        importlib.reload(cfg_mod)


class TestLLMConfig:
    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.LLMConfig()
        assert cfg.api_key == "sk-test-key"
        importlib.reload(cfg_mod)

    def test_empty_api_key_when_not_set(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.LLMConfig()
        assert cfg.api_key == ""
        importlib.reload(cfg_mod)

    def test_system_prompt_is_voice_optimised(self):
        from config import LLMConfig
        cfg = LLMConfig()
        assert "markdown" in cfg.system_prompt.lower()
        assert "voice" in cfg.system_prompt.lower()


class TestTTSConfig:
    def test_piper_defaults_to_amy_when_file_exists(self, monkeypatch, tmp_path):
        amy = tmp_path / "en_US-amy-medium.onnx"
        amy.touch()

        monkeypatch.delenv("TTS_BACKEND", raising=False)
        monkeypatch.delenv("PIPER_MODEL", raising=False)

        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)

        # Patch the module-level constant and helper functions after reload
        monkeypatch.setattr(cfg_mod, "_AMY_MODEL", str(amy))
        with patch("config.os.path.exists", return_value=True):
            backend = cfg_mod._default_tts_backend()
            model = cfg_mod._default_piper_model()

        assert backend == "piper"
        assert model == str(amy)
        importlib.reload(cfg_mod)

    def test_espeak_defaults_when_amy_absent(self, monkeypatch):
        monkeypatch.delenv("TTS_BACKEND", raising=False)
        monkeypatch.delenv("PIPER_MODEL", raising=False)

        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)

        monkeypatch.setattr(cfg_mod, "_AMY_MODEL", "/nonexistent/path.onnx")
        with patch("config.os.path.exists", return_value=False):
            backend = cfg_mod._default_tts_backend()
            model = cfg_mod._default_piper_model()

        assert backend == "espeak"
        assert model == ""
        importlib.reload(cfg_mod)

    def test_tts_backend_env_override(self, monkeypatch):
        monkeypatch.setenv("TTS_BACKEND", "espeak")
        import importlib
        import config as cfg_mod
        importlib.reload(cfg_mod)
        cfg = cfg_mod.TTSConfig()
        assert cfg.backend == "espeak"
        importlib.reload(cfg_mod)
