"""
Configuration for the Raspberry Pi voice assistant.
All values can be overridden via environment variables.
"""
import os
from dataclasses import dataclass, field
from typing import Optional

# Path to the Amy Piper voice model shipped with the voice-assistant package
_AMY_MODEL = "/opt/voice-assistant/voices/en_US-amy-medium.onnx"


@dataclass
class AudioConfig:
    # Sample rate must be 8000, 16000, 32000, or 48000 for webrtcvad
    sample_rate: int = 16000
    channels: int = 1
    # Chunk size in ms — webrtcvad requires exactly 10, 20, or 30ms
    chunk_ms: int = 30
    vad_aggressiveness: int = 3        # 0 (least) to 3 (most aggressive)
    silence_frames: int = 20           # ~600ms of silence ends an utterance
    min_speech_frames: int = 5         # ~150ms minimum to be considered speech
    max_utterance_frames: int = 500    # ~15s cap — force end if silence never comes
    # None = auto-detect first USB input device (typically the webcam mic, hw:2,0)
    input_device: Optional[int] = None
    output_device: Optional[int] = None

    @property
    def chunk_samples(self) -> int:
        return int(self.sample_rate * self.chunk_ms / 1000)


@dataclass
class WakewordConfig:
    model_path: str = field(
        default_factory=lambda: os.environ.get("WAKEWORD_MODEL", "")
    )
    threshold: float = 0.5
    device: Optional[int] = None      # None = same auto-detection as AudioConfig


@dataclass
class STTConfig:
    model_size: str = field(default_factory=lambda: os.environ.get("WHISPER_MODEL", "base"))
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = "en"
    beam_size: int = 5
    vad_filter: bool = True


@dataclass
class LLMConfig:
    api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))
    model: str = field(
        default_factory=lambda: os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
    )
    max_tokens: int = 512
    system_prompt: str = (
        "You are a helpful voice assistant running on a Raspberry Pi. "
        "Keep responses concise and conversational — typically 1-3 sentences. "
        "Never use markdown, bullet points, numbered lists, or special characters. "
        "Write naturally as if speaking aloud, since your text will be converted to speech."
    )
    max_history_turns: int = 10


def _default_tts_backend() -> str:
    backend = os.environ.get("TTS_BACKEND", "")
    if backend:
        return backend
    return "piper" if os.path.exists(_AMY_MODEL) else "espeak"


def _default_piper_model() -> str:
    path = os.environ.get("PIPER_MODEL", "")
    if path:
        return path
    return _AMY_MODEL if os.path.exists(_AMY_MODEL) else ""


@dataclass
class TTSConfig:
    backend: str = field(default_factory=_default_tts_backend)

    # espeak-ng settings
    executable: str = "espeak-ng"
    rate: int = 160
    pitch: int = 50
    amplitude: int = 100
    voice: str = "en"

    # Piper settings — invoked as: <piper_python> -m piper --model <piper_model> --output_raw
    piper_python: str = field(
        default_factory=lambda: os.environ.get(
            "PIPER_PYTHON", "/opt/voice-assistant/venv/bin/python3"
        )
    )
    piper_model: str = field(default_factory=_default_piper_model)
    piper_sample_rate: int = 22050
    # plughw lets ALSA handle rate/channel conversion (device needs 44100 Hz stereo)
    piper_aplay_device: str = field(
        default_factory=lambda: os.environ.get("APLAY_DEVICE", "plughw:3,0")
    )
