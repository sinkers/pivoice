"""Tests for wakeword.py — WakewordDetector logic with mocked hardware."""
import sys
import pathlib
import threading
import time
from unittest.mock import MagicMock, patch, call
import numpy as np

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_config(**kwargs):
    from config import WakewordConfig
    cfg = WakewordConfig()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def make_float32_chunk(samples: int = 1280, amplitude: float = 0.1) -> np.ndarray:
    """Return a fake mono float32 audio chunk."""
    return (np.random.rand(samples) * amplitude).astype(np.float32).reshape(-1, 1)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

class TestLoadModel:
    def test_raises_if_openwakeword_not_installed(self, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "openwakeword.model":
                raise ModuleNotFoundError("No module named 'openwakeword'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config())
        with pytest.raises(ImportError, match="openwakeword is not installed"):
            detector._load_model()

    def test_raises_if_model_file_missing(self, monkeypatch, tmp_path):
        missing = str(tmp_path / "nonexistent.onnx")
        fake_model_cls = MagicMock()

        with patch("openwakeword.model.Model", fake_model_cls), \
             patch("openwakeword.__file__", __file__):
            from wakeword import WakewordDetector
            detector = WakewordDetector(make_config(model_path=missing))
            with pytest.raises(FileNotFoundError, match="not found"):
                detector._load_model()

    def test_loads_custom_model_path(self, monkeypatch, tmp_path):
        model_file = tmp_path / "custom.onnx"
        model_file.touch()

        fake_model_instance = MagicMock()
        fake_model_cls = MagicMock(return_value=fake_model_instance)

        with patch.dict("sys.modules", {"openwakeword": MagicMock(), "openwakeword.model": MagicMock(Model=fake_model_cls)}):
            from importlib import reload
            import wakeword as ww_mod
            reload(ww_mod)
            detector = ww_mod.WakewordDetector(make_config(model_path=str(model_file)))
            detector._load_model()
            fake_model_cls.assert_called_once_with(wakeword_model_paths=[str(model_file)])

    def test_loads_bundled_jarvis_model(self, monkeypatch, tmp_path):
        # Create a fake openwakeword package structure
        fake_oww_pkg = MagicMock()
        fake_oww_pkg.__file__ = str(tmp_path / "openwakeword" / "__init__.py")
        models_dir = tmp_path / "openwakeword" / "resources" / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "hey_jarvis_v0.1.onnx").touch()

        fake_model_cls = MagicMock(return_value=MagicMock())
        fake_oww_model_mod = MagicMock(Model=fake_model_cls)

        with patch.dict("sys.modules", {
            "openwakeword": fake_oww_pkg,
            "openwakeword.model": fake_oww_model_mod,
        }):
            from importlib import reload
            import wakeword as ww_mod
            reload(ww_mod)
            detector = ww_mod.WakewordDetector(make_config(model_path=""))
            detector._load_model()
            expected_path = str(models_dir / "hey_jarvis_v0.1.onnx")
            fake_model_cls.assert_called_once_with(wakeword_model_paths=[expected_path])


# ---------------------------------------------------------------------------
# Audio callback logic
# ---------------------------------------------------------------------------

class TestCallback:
    def _make_detector_with_mock_oww(self, threshold=0.5):
        """Return a detector with a mock openwakeword model already loaded."""
        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config(threshold=threshold))
        detector._oww = MagicMock()
        return detector

    def test_callback_does_not_fire_below_threshold(self):
        detector = self._make_detector_with_mock_oww(threshold=0.5)
        detector._oww.predict.return_value = {"hey_jarvis_v0.1": 0.3}

        chunk = make_float32_chunk(1280)
        detector._callback(chunk, 1280, None, None)

        assert not detector._detected.is_set()

    def test_callback_fires_at_threshold(self):
        detector = self._make_detector_with_mock_oww(threshold=0.5)
        detector._oww.predict.return_value = {"hey_jarvis_v0.1": 0.6}

        chunk = make_float32_chunk(1280)
        detector._callback(chunk, 1280, None, None)

        assert detector._detected.is_set()

    def test_callback_accumulates_small_chunks(self):
        """Small audio blocks should be buffered until a full OWW chunk is available."""
        detector = self._make_detector_with_mock_oww(threshold=0.5)
        detector._oww.predict.return_value = {"hey_jarvis_v0.1": 0.1}

        # Send 3 chunks of 512 samples — predict should only be called when >= 1280
        for _ in range(3):
            tiny_chunk = make_float32_chunk(512)
            detector._callback(tiny_chunk, 512, None, None)

        assert detector._oww.predict.call_count == 1  # 512*3=1536 → one 1280-chunk processed

    def test_callback_drains_buffer_in_multiple_chunks(self):
        detector = self._make_detector_with_mock_oww(threshold=0.5)
        detector._oww.predict.return_value = {"hey_jarvis_v0.1": 0.1}

        # 3 full OWW chunks worth of audio at once
        big_chunk = make_float32_chunk(3840)
        detector._callback(big_chunk, 3840, None, None)

        assert detector._oww.predict.call_count == 3

    def test_callback_handles_predict_exception_gracefully(self):
        detector = self._make_detector_with_mock_oww()
        detector._oww.predict.side_effect = RuntimeError("onnx error")

        chunk = make_float32_chunk(1280)
        # Should not raise
        detector._callback(chunk, 1280, None, None)
        assert not detector._detected.is_set()

    def test_callback_downmixes_stereo(self):
        detector = self._make_detector_with_mock_oww(threshold=0.5)
        # Return above-threshold to confirm prediction ran
        detector._oww.predict.return_value = {"hey_jarvis_v0.1": 0.9}

        stereo = np.zeros((1280, 2), dtype=np.float32)
        stereo[:, 0] = 0.5  # left channel

        detector._callback(stereo, 1280, None, None)

        assert detector._detected.is_set()
        called_chunk = detector._oww.predict.call_args[0][0]
        assert called_chunk.ndim == 1
        assert len(called_chunk) == 1280


# ---------------------------------------------------------------------------
# reset() and stop()
# ---------------------------------------------------------------------------

class TestResetAndStop:
    def test_reset_clears_detected_event(self):
        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config())
        detector._oww = MagicMock()
        detector._detected.set()

        detector.reset()

        assert not detector._detected.is_set()
        detector._oww.reset.assert_called_once()

    def test_reset_clears_buffer(self):
        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config())
        detector._oww = MagicMock()
        detector._buffer = np.ones(500, dtype=np.int16)

        detector.reset()

        assert len(detector._buffer) == 0

    def test_stop_unblocks_wait(self):
        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config())
        detector._oww = MagicMock()

        result_holder = []

        def _wait():
            detector._detected.wait()
            result_holder.append(True)

        t = threading.Thread(target=_wait)
        t.start()
        time.sleep(0.05)
        detector.stop()
        t.join(timeout=1)

        assert result_holder == [True]

    def test_reset_does_nothing_before_model_loaded(self):
        from wakeword import WakewordDetector
        detector = WakewordDetector(make_config())
        # Should not raise even though _oww is None
        detector.reset()
