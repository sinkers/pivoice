#!/usr/bin/env python3
"""Simple voice capture test — records 5s, transcribes, prints result."""
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

DEVICE = 0          # HD webcam mic — supports 16kHz natively
RATE = 16000
SECONDS = 5

print("Loading Whisper model...")
model = WhisperModel("base", device="cpu", compute_type="int8")

print(f"Recording {SECONDS}s — speak now...")
audio = sd.rec(RATE * SECONDS, samplerate=RATE,
               channels=1, dtype="int16", device=DEVICE)
sd.wait()
print("Done.")

audio_f32 = audio[:, 0].astype(np.float32) / 32768.0

segments, _ = model.transcribe(audio_f32, language="en", beam_size=5)
text = " ".join(s.text.strip() for s in segments).strip()

print(f"\nYou said: {text or '(nothing detected)'}")
