# CLAUDE.md — Clawbox project context

## What this project is

A Raspberry Pi voice assistant: microphone → VAD → Whisper STT → Claude LLM (streaming) → Piper TTS.
Two modes: wakeword ("Hey Jarvis") or always-listening. The assistant responds to its own name and
keeps multi-turn conversation history.

---

## Hardware (this specific RPi)

| Role | Device | sounddevice index | ALSA node |
|------|--------|-------------------|-----------|
| Mic input | HD webcam (USB) | 0 | hw:2,0 |
| Speaker output | USB Audio adapter | 1 | hw:3,0 |

- The webcam mic (device 0) supports 16 kHz natively — use it directly, no resampling needed.
- The USB audio adapter (device 1) only supports 44100/48000 Hz stereo. Use `plughw:3,0` (not `hw:3,0`) so ALSA handles rate/channel conversion for Piper's 22050 Hz mono output.
- `AudioConfig.input_device = None` auto-detects the first USB input device, which resolves to device 0.

---

## Piper TTS

Piper is installed in a separate venv at `/opt/voice-assistant/`:

```
/opt/voice-assistant/venv/bin/python3 -m piper
/opt/voice-assistant/voices/en_US-amy-medium.onnx   ← Amy voice (medium quality)
```

Invoke as: `python3 -m piper --model <path> --output_raw` piped to `aplay -D plughw:3,0 ...`

Do **not** rely on a `piper` binary on PATH — it is not always available. Always use the explicit python path.

The `TTSConfig` defaults point at the above paths. They can be overridden via `PIPER_PYTHON`, `PIPER_MODEL`, `APLAY_DEVICE` env vars.

---

## TTS architecture — gapless streaming

All sentences in one LLM response are fed to a **single** piper+aplay process, eliminating the ~500 ms per-sentence startup gap:

1. `tts.speak(sentence)` queues sentences as they arrive from the LLM.
2. The TTS worker opens one `piper | aplay` pipeline on the first sentence.
3. Subsequent sentences are written to piper's stdin as newline-delimited text.
4. `tts.flush()` closes piper's stdin; piper finalises audio; aplay drains.
5. `main.py` calls `flush()` in a `finally` block after the LLM stream loop — always runs even on error or interrupt.

`interrupt()` kills both processes immediately and drains the queue.

---

## Echo / self-response prevention

The webcam mic picks up the USB speaker. After each TTS response:

1. `tts.wait_until_done()` — block until aplay exits.
2. `time.sleep(1.0)` — wait out the VAD silence window (`silence_frames=20 × chunk_ms=30ms = 600 ms`). Without this the echo utterance arrives in the queue after the drain.
3. Drain `audio.utterances` queue — discard any audio captured during playback.

During LLM streaming the interrupt check only fires if `not tts.is_speaking()` — prevents mid-sentence echo from breaking the response.

---

## VAD constraints

- webrtcvad requires exactly **10, 20, or 30 ms** frames at **8000, 16000, 32000, or 48000 Hz**.
- Default: `chunk_ms=30`, `sample_rate=16000` → 480 samples per frame.
- An utterance is emitted after `silence_frames=20` consecutive silent frames → 600 ms of silence.
- `min_speech_frames=5` → at least 150 ms of speech required to emit.
- `max_utterance_frames=500` → force-emit after ~15 s (handles noisy environments where silence never comes).

---

## openwakeword

- Requires exactly **1280 int16 samples** per `predict()` call at 16 kHz.
- Model: `hey_jarvis_v0.1.onnx` (bundled with openwakeword package).
- `WakewordDetector` lazy-loads the model on first `wait_for_wakeword()` call.
- In wakeword mode the mic (AudioInput) is opened/closed **around each command** so the wakeword detector can reuse the device between commands.

---

## Key environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | (required) | Claude API auth |
| `WHISPER_MODEL` | `base` | faster-whisper model size |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | Claude model ID |
| `WAKEWORD_MODEL` | bundled hey_jarvis | Path to custom .onnx wakeword |
| `PIPER_PYTHON` | `/opt/voice-assistant/venv/bin/python3` | Python used to invoke piper |
| `PIPER_MODEL` | `/opt/voice-assistant/voices/en_US-amy-medium.onnx` | Piper voice model |
| `APLAY_DEVICE` | `plughw:3,0` | ALSA device for speaker output |

---

## Testing

```bash
source venv/bin/activate
pytest tests/
```

All hardware is mocked (sounddevice, subprocess, openwakeword, anthropic, faster-whisper). Tests do not play audio.

Quick mic/STT sanity check (records 5 s, prints transcript):
```bash
python test_stt.py
```

---

## What not to do

- Do not open AudioInput and WakewordDetector on the same device at the same time — PortAudio will raise "Device unavailable". In wakeword mode the main loop calls `audio.stop()` before wakeword listening and `audio.start()` after detection.
- Do not use `hw:3,0` directly with aplay for Piper output — the device only supports 44100 Hz stereo. Use `plughw:3,0`.
- Do not add resampling to AudioInput for the webcam mic — device 0 supports 16 kHz natively and resampling was removed after it caused capture failures.
