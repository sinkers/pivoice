"""
Speech-to-Text using faster-whisper (local, offline).

faster-whisper is a reimplementation of Whisper using CTranslate2, which is
significantly faster on CPU and uses less memory — ideal for Raspberry Pi.
"""
import numpy as np
from faster_whisper import WhisperModel

from config import STTConfig


class STTEngine:
    """Transcribes raw PCM audio bytes to text using Whisper."""

    def __init__(self, config: STTConfig):
        print(
            f"[stt] Loading Whisper '{config.model_size}' model "
            f"(device={config.device}, compute={config.compute_type})..."
        )
        self.model = WhisperModel(
            config.model_size,
            device=config.device,
            compute_type=config.compute_type,
        )
        self.config = config
        print("[stt] Whisper model loaded.")

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribe raw int16 PCM audio bytes.

        Args:
            audio_bytes: Raw PCM bytes captured from the microphone (int16, mono).
            sample_rate:  Sample rate used during capture (must match AudioConfig).

        Returns:
            Transcribed text as a single string, or empty string on failure.
        """
        if not audio_bytes:
            return ""

        # Convert int16 PCM → float32 in [-1.0, 1.0] as required by Whisper
        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # faster-whisper accepts a numpy array or a file path
        segments, info = self.model.transcribe(
            audio,
            language=self.config.language,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
        )

        text = " ".join(seg.text.strip() for seg in segments).strip()

        if text:
            print(f"[stt] Detected language: {info.language} "
                  f"(confidence={info.language_probability:.2f})")

        return text
