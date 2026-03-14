"""
Wakeword detection using openwakeword.

Listens on a sounddevice audio stream for a configured wakeword.
Blocks in wait_for_wakeword() until the word is heard (or a timeout expires),
then returns so the caller can start recording a command.

Usage:
    detector = WakewordDetector(WakewordConfig())
    while True:
        print("Say 'Hey Jarvis'...")
        if detector.wait_for_wakeword(timeout=None):
            detector.reset()
            # ... record and process command ...
"""
import logging
import pathlib
import threading
from typing import Optional

import numpy as np
import sounddevice as sd

from config import WakewordConfig

logger = logging.getLogger(__name__)

# openwakeword requires exactly 1280 int16 samples per prediction call (at 16 kHz)
_OWW_CHUNK_SAMPLES = 1280


class WakewordDetector:
    """
    Non-blocking wakeword detector built on openwakeword.

    Thread-safe: wait_for_wakeword(), reset(), and stop() can be called
    from any thread.
    """

    def __init__(self, config: WakewordConfig):
        self.config = config
        self._oww = None            # lazy-loaded on first wait_for_wakeword()
        self._detected = threading.Event()
        self._buffer = np.array([], dtype=np.int16)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def wait_for_wakeword(self, timeout: Optional[float] = None) -> bool:
        """
        Open an audio stream and block until the wakeword is heard.

        Args:
            timeout: Seconds to wait before giving up.  None = wait forever.

        Returns:
            True if the wakeword was detected, False if the timeout expired
            or stop() was called.
        """
        if self._oww is None:
            self._load_model()

        self._detected.clear()
        self._buffer = np.array([], dtype=np.int16)

        try:
            with sd.InputStream(
                device=self.config.device,
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=_OWW_CHUNK_SAMPLES,
                callback=self._callback,
            ):
                return self._detected.wait(timeout=timeout)
        except sd.PortAudioError as exc:
            logger.error("[wakeword] Failed to open audio stream: %s", exc)
            return False
        except Exception as exc:
            logger.error("[wakeword] Unexpected error: %s", exc)
            return False

    def reset(self) -> None:
        """Clear openwakeword prediction state. Call after each wakeword event."""
        if self._oww is not None:
            self._oww.reset()
        self._detected.clear()
        self._buffer = np.array([], dtype=np.int16)

    def stop(self) -> None:
        """Unblock any pending wait_for_wakeword() call (e.g. for clean shutdown)."""
        self._detected.set()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Lazy-load the openwakeword model."""
        try:
            from openwakeword.model import Model  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "openwakeword is not installed. "
                "Install it with: pip install openwakeword"
            ) from exc

        model_path = self.config.model_path
        if not model_path:
            # Fall back to the bundled hey_jarvis model
            try:
                import openwakeword as _oww_pkg  # type: ignore
                oww_dir = pathlib.Path(_oww_pkg.__file__).parent / "resources" / "models"
                model_path = str(oww_dir / "hey_jarvis_v0.1.onnx")
            except Exception as exc:
                raise RuntimeError(
                    "Could not locate default wakeword model. "
                    "Set WAKEWORD_MODEL env var or pass model_path in WakewordConfig."
                ) from exc

        if not pathlib.Path(model_path).exists():
            raise FileNotFoundError(
                f"Wakeword model not found: {model_path}"
            )

        logger.info("[wakeword] Loading model: %s", model_path)
        self._oww = Model(wakeword_model_paths=[model_path])
        logger.info("[wakeword] Model ready.")

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """sounddevice audio callback — runs in the PortAudio thread."""
        if status:
            logger.debug("[wakeword] %s", status)

        mono = indata[:, 0] if indata.ndim > 1 else indata.flatten()
        i16 = (mono * 32767).astype(np.int16)

        # Buffer and process in exactly _OWW_CHUNK_SAMPLES chunks
        self._buffer = np.concatenate([self._buffer, i16])
        while len(self._buffer) >= _OWW_CHUNK_SAMPLES:
            chunk = self._buffer[:_OWW_CHUNK_SAMPLES]
            self._buffer = self._buffer[_OWW_CHUNK_SAMPLES:]

            try:
                preds = self._oww.predict(chunk)
            except Exception as exc:
                logger.warning("[wakeword] predict() error: %s", exc)
                continue

            for name, score in preds.items():
                if score > self.config.threshold:
                    logger.info(
                        "[wakeword] '%s' detected (score=%.3f)", name, score
                    )
                    self._detected.set()
                    return  # one detection is enough
