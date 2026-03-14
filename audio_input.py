"""
Audio input: captures from USB microphone with Voice Activity Detection (VAD).

The audio stream runs continuously in a background callback. Complete utterances
(speech followed by silence) are placed on a queue for the main thread to consume.
"""
import queue
import threading
from typing import Optional

import numpy as np
import sounddevice as sd
import webrtcvad

from config import AudioConfig


def list_devices() -> None:
    """Print all available audio devices with their indices."""
    devices = sd.query_devices()
    print("\n=== Audio Devices ===")
    for i, dev in enumerate(devices):
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        direction = []
        if in_ch > 0:
            direction.append(f"IN:{in_ch}ch")
        if out_ch > 0:
            direction.append(f"OUT:{out_ch}ch")
        marker = " <-- default" if i == sd.default.device[0] and in_ch > 0 else ""
        print(f"  [{i:2d}] {dev['name']}  ({', '.join(direction)}){marker}")
    print()


def find_usb_input_device() -> Optional[int]:
    """Return the index of the first USB audio input device, or None."""
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and "usb" in dev["name"].lower():
            return i
    return None


def find_usb_output_device() -> Optional[int]:
    """Return the index of the first USB audio output device, or None."""
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and "usb" in dev["name"].lower():
            return i
    return None


class AudioInput:
    """
    Continuously captures audio and emits complete utterances via the
    `utterances` queue (raw int16 PCM bytes at config.sample_rate).
    """

    def __init__(self, config: AudioConfig):
        self.config = config
        self.utterances: queue.Queue[bytes] = queue.Queue()

        self._vad = webrtcvad.Vad(config.vad_aggressiveness)
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()

        self._frames: list[bytes] = []
        self._in_speech: bool = False
        self._silence_count: int = 0

        if config.input_device is not None:
            self._device = config.input_device
        else:
            found = find_usb_input_device()
            if found is not None:
                print(f"[audio] Auto-detected USB input device [{found}]: "
                      f"{sd.query_devices(found)['name']}")
                self._device = found
            else:
                self._device = None
                print("[audio] No USB input device found — using system default.")

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="int16",
            device=self._device,
            blocksize=self.config.chunk_samples,
            callback=self._callback,
        )
        self._stream.start()
        device_name = (
            sd.query_devices(self._device)["name"] if self._device is not None else "default"
        )
        print(f"[audio] Microphone open: {device_name} @ {self.config.sample_rate}Hz")

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[audio] Stream status: {status}")

        frame_bytes = indata.tobytes()

        try:
            is_speech = self._vad.is_speech(frame_bytes, self.config.sample_rate)
        except Exception:
            is_speech = False

        if is_speech:
            if not self._in_speech:
                self._in_speech = True
            self._frames.append(frame_bytes)
            self._silence_count = 0
        elif self._in_speech:
            self._silence_count += 1
            self._frames.append(frame_bytes)

            if self._silence_count >= self.config.silence_frames:
                if len(self._frames) >= self.config.min_speech_frames:
                    self.utterances.put(b"".join(self._frames))
                self._frames = []
                self._in_speech = False
                self._silence_count = 0
                return

        # Force utterance if silence never comes (noisy environment)
        if self._in_speech and len(self._frames) >= self.config.max_utterance_frames:
            self.utterances.put(b"".join(self._frames))
            self._frames = []
            self._in_speech = False
            self._silence_count = 0
