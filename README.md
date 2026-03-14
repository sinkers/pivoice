# Clawbox — Raspberry Pi Voice Assistant

A local-first conversational AI assistant running on Raspberry Pi.

| Component | Technology |
|-----------|-----------|
| Wake word | [openwakeword](https://github.com/dscripka/openWakeWord) — "Hey Jarvis" (offline) |
| Speech → Text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper `base` model, offline) |
| Language Model | Anthropic Claude via streaming API |
| Text → Speech | [Piper TTS](https://github.com/rhasspy/piper) — Amy voice (neural, offline); falls back to espeak-ng |
| VAD | [webrtcvad](https://github.com/wiseman/py-webrtcvad) |
| Audio I/O | [sounddevice](https://python-sounddevice.readthedocs.io/) / PortAudio |

## Features

- **Wakeword mode** — say "Hey Jarvis" to activate; mic is silent the rest of the time
- **Always-listening mode** — any speech is immediately transcribed (good for dev/testing)
- **Voice Activity Detection** — only transcribes when you actually speak
- **Sentence-streaming TTS** — starts speaking the first sentence while Claude is still generating the rest
- **Gapless TTS** — all sentences in a response are fed to a single Piper process, no inter-sentence startup gaps
- **Interrupt support** — start talking while the assistant is speaking and it stops immediately
- **Conversation history** — Claude remembers context within a session
- **Fully offline STT & TTS** — only the LLM call requires internet

---

## Hardware (tested setup)

| Role | Device | ALSA |
|------|--------|------|
| Microphone input | HD webcam (supports 16 kHz natively) | hw:2,0 — device index 0 |
| Speaker output | USB Audio adapter | hw:3,0 — device index 1 |

The assistant auto-detects the first USB input device for the mic. Pass `--input` / `--output` to override.

---

## Requirements

- Raspberry Pi 4 (or better) — RPi 3 works but Whisper inference will be slower
- USB microphone (or webcam with mic) + USB speaker / audio adapter
- Python 3.9+
- Anthropic API key
- Piper TTS installed at `/opt/voice-assistant/` (see Setup below)

---

## Setup

```bash
# Clone / copy files to your RPi, then:
bash setup.sh
```

The script installs system packages (portaudio, espeak-ng, alsa-utils), creates a Python virtual
environment, installs Python dependencies, and pre-downloads the Whisper `base` model.

### Piper TTS (Amy voice)

Piper is expected at `/opt/voice-assistant/`:

```
/opt/voice-assistant/venv/bin/python3          ← Piper runtime
/opt/voice-assistant/voices/en_US-amy-medium.onnx
```

Override paths with environment variables:

```bash
export PIPER_PYTHON=/path/to/python3
export PIPER_MODEL=/path/to/voice.onnx
export APLAY_DEVICE=plughw:3,0   # default; plughw lets ALSA handle rate conversion
```

If Piper is not found the assistant falls back to espeak-ng automatically.

---

## Configuration

```bash
export ANTHROPIC_API_KEY='sk-ant-...'          # required
export WHISPER_MODEL='base'                    # optional: tiny | base | small
export CLAUDE_MODEL='claude-haiku-4-5-20251001' # optional
export WAKEWORD_MODEL='/path/to/model.onnx'    # optional: custom wakeword
```

---

## Running

```bash
source venv/bin/activate

# List audio devices (find your mic/speaker index)
python main.py --list-devices

# Always-listening mode (default — good for development)
python main.py

# Wakeword mode — say "Hey Jarvis" to activate (recommended for deployment)
python main.py --wakeword

# Specify audio devices explicitly
python main.py --input 0 --output 1

# Use a larger Whisper model (more accurate, slower)
python main.py --model small

# Use espeak-ng instead of Piper
python main.py --tts-backend espeak

# Use a custom Piper voice model
python main.py --piper-model /path/to/voice.onnx

# Disable conversation history (each query is independent)
python main.py --no-history

# Verbose logging
python main.py --verbose
```

---

## Voice Commands

Say these aloud during a conversation:

| Phrase | Action |
|--------|--------|
| *"clear history"* / *"start over"* | Resets conversation context |
| *"goodbye"* / *"exit"* / *"quit"* | Shuts down the assistant |

---

## File Structure

```
├── main.py           # Entry point, conversation loop, CLI arg parsing
├── config.py         # All configuration dataclasses (AudioConfig, STTConfig, LLMConfig, TTSConfig, WakewordConfig)
├── audio_input.py    # USB mic capture with VAD — utterances placed on a Queue
├── stt.py            # faster-whisper Speech-to-Text engine
├── tts.py            # Piper / espeak-ng TTS engine with interrupt support
├── wakeword.py       # openwakeword "Hey Jarvis" detector
├── llm_client.py     # Anthropic Claude streaming client + conversation history
├── test_stt.py       # Quick standalone mic/STT test (record 5 s, print transcript)
├── tests/            # pytest unit tests (all hardware mocked)
│   ├── test_config.py
│   ├── test_audio_input.py
│   ├── test_stt.py
│   ├── test_tts.py
│   ├── test_wakeword.py
│   └── test_llm_client.py
├── requirements.txt
└── setup.sh          # One-shot RPi setup script
```

---

## Choosing a Whisper Model

| Model | Size | RPi 4 speed | Accuracy |
|-------|------|-------------|----------|
| `tiny` | ~73 MB | ~0.5 s | Good |
| `base` | ~145 MB | ~1–2 s | Better (default) |
| `small` | ~488 MB | ~4–6 s | Best for CPU |

---

## Troubleshooting

**No audio device found:**
```bash
python main.py --list-devices
# pass the correct index with --input / --output
```

**`ANTHROPIC_API_KEY is not set` error:**
```bash
export ANTHROPIC_API_KEY='sk-ant-...'
```

**Piper TTS silent / wrong rate:**
`plughw:X,0` (not `hw:X,0`) lets ALSA handle sample-rate and channel conversion.
If your speaker only works at 44100 Hz stereo, `plughw` converts Piper's 22050 Hz mono output automatically.

**Whisper is too slow:**
Use `--model tiny` for faster (less accurate) transcription.

**Mic picking up speaker output (echo loop):**
The assistant waits for TTS to finish and then drains the VAD buffer before listening again,
which prevents it from responding to its own speech. If echo still occurs, try increasing
`AudioConfig.silence_frames` or physically separating the mic and speaker.

**Mic picking up too much background noise:**
`AudioConfig.vad_aggressiveness` is set to `3` (maximum) by default in `config.py`.
