"""Tests for audio_input.py — VAD state machine and utterance emission."""
import sys
import pathlib
import queue
from unittest.mock import MagicMock, patch, PropertyMock
import numpy as np

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def make_config(**kwargs):
    from config import AudioConfig
    cfg = AudioConfig()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def pcm_bytes(n_samples: int, value: int = 0) -> np.ndarray:
    """Return a numpy int16 array (as passed by sounddevice callback)."""
    return np.full((n_samples, 1), value, dtype=np.int16)


# ---------------------------------------------------------------------------
# Helper: drive the VAD state machine directly via the callback
# ---------------------------------------------------------------------------

class TestVADStateMachine:
    def _make_audio_input(self, **cfg_kwargs):
        """Create an AudioInput with mocked webrtcvad and sounddevice.

        Defaults capture_rate == sample_rate (no downsampling) so VAD state
        machine tests are independent of the resampling logic.
        """
        cfg_kwargs.setdefault("capture_rate", 16000)  # 1:1 ratio — no downsampling
        with patch("audio_input.sd"), patch("audio_input.webrtcvad") as mock_vad_mod:
            mock_vad = MagicMock()
            mock_vad_mod.Vad.return_value = mock_vad

            from audio_input import AudioInput
            ai = AudioInput(make_config(**cfg_kwargs))
            ai._vad = mock_vad
            return ai

    def _call(self, ai, is_speech: bool, samples: int = 480):
        """Simulate one audio callback frame."""
        data = pcm_bytes(samples)
        ai._vad.is_speech.return_value = is_speech
        ai._callback(data, samples, None, None)

    # --- speech detection ---

    def test_single_speech_frame_sets_in_speech(self):
        ai = self._make_audio_input()
        assert not ai._in_speech
        self._call(ai, is_speech=True)
        assert ai._in_speech

    def test_no_utterance_emitted_if_too_short(self):
        # min_speech_frames=8: require at least 8 frames; send only 1 speech + 3 silence = 4
        ai = self._make_audio_input(min_speech_frames=8, silence_frames=3)
        self._call(ai, True)   # 1 speech frame
        for _ in range(3):
            self._call(ai, False)
        assert ai.utterances.empty()

    def test_utterance_emitted_after_silence(self):
        ai = self._make_audio_input(min_speech_frames=3, silence_frames=3)
        for _ in range(5):   # 5 speech frames
            self._call(ai, True)
        for _ in range(3):   # silence ends utterance
            self._call(ai, False)
        assert not ai.utterances.empty()
        utterance = ai.utterances.get_nowait()
        assert isinstance(utterance, bytes)
        assert len(utterance) > 0

    def test_state_resets_after_utterance(self):
        ai = self._make_audio_input(min_speech_frames=1, silence_frames=2)
        self._call(ai, True)
        self._call(ai, False)
        self._call(ai, False)

        # Emit happened, state should be reset
        assert not ai._in_speech
        assert ai._silence_count == 0
        assert ai._frames == []

    def test_silence_mid_speech_does_not_end_early(self):
        """One silence frame in the middle should not trigger end-of-utterance."""
        ai = self._make_audio_input(min_speech_frames=3, silence_frames=3)
        for _ in range(4):
            self._call(ai, True)
        self._call(ai, False)  # one silence frame — not enough to end
        self._call(ai, True)   # back to speech
        assert ai._in_speech
        assert ai.utterances.empty()

    def test_utterance_bytes_contain_trailing_silence(self):
        """Trailing silence frames should be included in the utterance bytes."""
        ai = self._make_audio_input(min_speech_frames=1, silence_frames=2)
        self._call(ai, True)
        self._call(ai, False)
        self._call(ai, False)

        utterance = ai.utterances.get_nowait()
        frame_bytes = 480 * 2  # 480 int16 samples = 960 bytes
        # 1 speech + 2 silence = 3 frames
        assert len(utterance) == 3 * frame_bytes

    def test_vad_exception_is_ignored(self):
        """A bad frame should not crash the callback."""
        ai = self._make_audio_input()
        ai._vad.is_speech.side_effect = Exception("bad frame")
        ai._callback(pcm_bytes(480), 480, None, None)
        # Should not raise; in_speech stays False
        assert not ai._in_speech

    def test_multiple_utterances_queued(self):
        ai = self._make_audio_input(min_speech_frames=1, silence_frames=2)

        for _ in range(2):  # two separate utterances
            self._call(ai, True)
            self._call(ai, False)
            self._call(ai, False)

        assert ai.utterances.qsize() == 2


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

class TestDeviceDetection:
    def test_uses_explicit_device(self):
        with patch("audio_input.sd") as mock_sd, patch("audio_input.webrtcvad"):
            mock_sd.query_devices.return_value = []
            from importlib import reload
            import audio_input as ai_mod
            reload(ai_mod)

            cfg = make_config(input_device=5)
            ai = ai_mod.AudioInput(cfg)
            assert ai._device == 5

    def test_auto_detects_usb_device(self):
        import audio_input as ai_mod

        devices = [
            {"name": "Built-in Mic", "max_input_channels": 1, "max_output_channels": 0},
            {"name": "USB Audio Device", "max_input_channels": 1, "max_output_channels": 0},
        ]

        # Don't reload — patch.object replaces the module attribute in-place
        with patch.object(ai_mod, "sd") as mock_sd:
            mock_sd.query_devices.side_effect = lambda *a: devices[a[0]] if a else devices

            ai = ai_mod.AudioInput(make_config(input_device=None))
            assert ai._device == 1  # USB device is index 1

    def test_falls_back_to_system_default(self):
        import audio_input as ai_mod

        devices = [
            {"name": "Built-in Mic", "max_input_channels": 1, "max_output_channels": 0},
        ]

        with patch.object(ai_mod, "sd") as mock_sd:
            mock_sd.query_devices.side_effect = lambda *a: devices[a[0]] if a else devices

            ai = ai_mod.AudioInput(make_config(input_device=None))
            assert ai._device is None
