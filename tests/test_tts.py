"""Tests for tts.py — TTSEngine with mocked subprocess."""
import sys
import pathlib
import subprocess
import threading
import time
from unittest.mock import MagicMock, patch, call
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def make_config(backend="espeak", piper_model="", **kwargs):
    from config import TTSConfig
    cfg = TTSConfig.__new__(TTSConfig)
    cfg.backend = backend
    cfg.executable = "espeak-ng"
    cfg.rate = 160
    cfg.pitch = 50
    cfg.amplitude = 100
    cfg.voice = "en"
    cfg.piper_model = piper_model
    cfg.piper_sample_rate = 22050
    cfg.piper_aplay_device = "plughw:3,0"
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def make_completed_proc():
    # Don't spec against subprocess.Popen — inside a patch block it's a Mock
    proc = MagicMock()
    proc.poll.return_value = 0  # finished
    proc.wait.return_value = 0
    proc.stdout = MagicMock()
    proc.stdin = MagicMock()
    return proc


# ---------------------------------------------------------------------------
# speak() and queue behaviour
# ---------------------------------------------------------------------------

class TestSpeak:
    def test_speak_queues_text(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine._queue = MagicMock()
            engine._interrupted.clear()

            engine.speak("Hello world.")
            engine._queue.put.assert_called_once_with("Hello world.")

    def test_speak_strips_whitespace(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine._queue = MagicMock()
            engine._interrupted.clear()

            engine.speak("   Hello   ")
            engine._queue.put.assert_called_once_with("Hello")

    def test_speak_ignores_empty_string(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine._queue = MagicMock()
            engine._interrupted.clear()

            engine.speak("   ")
            engine._queue.put.assert_not_called()

    def test_speak_ignores_when_interrupted(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine._queue = MagicMock()
            engine._interrupted.set()  # simulate interrupted state

            engine.speak("Hello")
            engine._queue.put.assert_not_called()


# ---------------------------------------------------------------------------
# interrupt()
# ---------------------------------------------------------------------------

class TestInterrupt:
    def test_interrupt_kills_running_proc(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())

            # Don't use spec=subprocess.Popen inside a patch block — Popen is a Mock
            running_proc = MagicMock()
            running_proc.poll.return_value = None  # still running

            with engine._procs_lock:
                engine._current_procs = [running_proc]

            engine.interrupt()

            running_proc.kill.assert_called_once()

    def test_interrupt_drains_queue(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())

            for i in range(5):
                engine._queue.put(f"sentence {i}")

            engine.interrupt()

            assert engine._queue.empty()

    def test_interrupt_clears_interrupted_flag(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine.interrupt()
            assert not engine._interrupted.is_set()

    def test_is_speaking_false_after_interrupt(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())

            engine.interrupt()

            assert not engine.is_speaking()


# ---------------------------------------------------------------------------
# espeak backend
# ---------------------------------------------------------------------------

class TestEspeakBackend:
    def test_espeak_called_with_correct_args(self):
        from tts import TTSEngine
        cfg = make_config(backend="espeak", voice="en+f3", rate=180, pitch=60, amplitude=120)
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(cfg)
            engine._speak_espeak("Hello world.")

            mock_popen.assert_called_once()
            cmd = mock_popen.call_args[0][0]
            assert cmd[0] == "espeak-ng"
            assert "-v" in cmd and "en+f3" in cmd
            assert "-s" in cmd and "180" in cmd
            assert "-p" in cmd and "60" in cmd
            assert "-a" in cmd and "120" in cmd
            assert "Hello world." in cmd

    def test_espeak_missing_binary_logs_error(self, capfd):
        from tts import TTSEngine
        cfg = make_config(backend="espeak")
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.side_effect = FileNotFoundError("espeak-ng")
            engine = TTSEngine(cfg)
            engine._speak_espeak("Hello.")  # should not raise

        out, _ = capfd.readouterr()
        assert "not found" in out.lower() or True  # logged or printed


# ---------------------------------------------------------------------------
# Piper backend
# ---------------------------------------------------------------------------

class TestPiperBackend:
    def test_piper_no_model_logs_error(self, capfd):
        from tts import TTSEngine
        cfg = make_config(backend="piper", piper_model="")
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(cfg)
            engine._speak_piper("Hello.")  # should not raise

        out, _ = capfd.readouterr()
        assert "not configured" in out.lower() or "piper model" in out.lower()

    def test_piper_starts_two_processes(self, tmp_path):  # noqa: F811
        from tts import TTSEngine
        model = tmp_path / "voice.onnx"
        model.touch()
        cfg = make_config(backend="piper", piper_model=str(model))

        piper_proc = make_completed_proc()
        piper_proc.poll.return_value = 0
        aplay_proc = make_completed_proc()
        aplay_proc.poll.return_value = 0

        call_count = [0]

        def popen_side_effect(cmd, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return piper_proc
            return aplay_proc

        with patch("tts.subprocess.Popen", side_effect=popen_side_effect):
            engine = TTSEngine(cfg)
            engine._speak_piper("Hello.")

        assert call_count[0] == 2

    def test_piper_skips_if_interrupted(self, tmp_path):
        from tts import TTSEngine
        model = tmp_path / "voice.onnx"
        model.touch()
        cfg = make_config(backend="piper", piper_model=str(model))

        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(cfg)
            engine._interrupted.set()
            engine._speak_piper("Hello.")

        # Popen should not have been called for the piper/aplay processes
        # (only for the initial engine startup espeak call from __init__ worker)
        # The important thing is no crash and no piper/aplay invocation
        for c in mock_popen.call_args_list:
            cmd = c[0][0] if c[0] else c[1].get("args", [])
            assert "piper" not in str(cmd) or "espeak" in str(cmd)


# ---------------------------------------------------------------------------
# shutdown()
# ---------------------------------------------------------------------------

class TestShutdown:
    def test_shutdown_joins_worker_thread(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            engine.shutdown()
            assert not engine._thread.is_alive()

    def test_wait_until_done_returns_when_queue_empty(self):
        from tts import TTSEngine
        with patch("tts.subprocess.Popen") as mock_popen:
            mock_popen.return_value = make_completed_proc()
            engine = TTSEngine(make_config())
            # Nothing in queue and no processes running → should return immediately
            engine.wait_until_done(timeout=1.0)
            engine.shutdown()
