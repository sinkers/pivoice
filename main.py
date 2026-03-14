#!/usr/bin/env python3
"""
Raspberry Pi Voice Assistant
=============================
Two operating modes:

  --wakeword  (recommended for deployment)
      Listens for 'Hey Jarvis', then records and processes one command,
      then returns to wakeword listening.  No audio is transcribed until
      the wakeword fires, making this suitable for always-on deployments.

  (default — no flag)
      Always-listening mode: any speech is immediately transcribed and
      sent to the LLM.  Easier for development/testing.

Usage:
    python main.py                            # always-listening mode
    python main.py --wakeword                 # wakeword mode
    python main.py --list-devices             # show audio device indices
    python main.py --input 2 --output 3       # pick specific devices
    python main.py --model small              # use whisper 'small' model
    python main.py --tts-backend piper --piper-model /path/to/model.onnx

Voice commands (say aloud):
    "clear history" / "start over"  — reset conversation context
    "goodbye" / "exit" / "quit"     — shut down the assistant
"""
import argparse
import logging
import queue
import signal
import sys
import time
from typing import Optional

from config import AudioConfig, LLMConfig, STTConfig, TTSConfig, WakewordConfig
from audio_input import AudioInput, list_devices
from stt import STTEngine
from tts import TTSEngine
from llm_client import LLMClient

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Raspberry Pi Voice Assistant — Whisper + Claude + Piper/espeak"
    )
    parser.add_argument(
        "--list-devices", action="store_true",
        help="List all audio devices and exit."
    )
    parser.add_argument(
        "--input", type=int, default=None, metavar="INDEX",
        help="Audio input (microphone) device index."
    )
    parser.add_argument(
        "--output", type=int, default=None, metavar="INDEX",
        help="Audio output (speaker) device index."
    )
    parser.add_argument(
        "--model", default=None, metavar="SIZE",
        help="Whisper model size: tiny | base | small | medium (default: base)."
    )
    parser.add_argument(
        "--voice", default=None, metavar="VOICE",
        help="espeak-ng voice code, e.g. 'en', 'en-us', 'en+f3' (female)."
    )
    parser.add_argument(
        "--rate", type=int, default=None, metavar="WPM",
        help="TTS speech rate in words-per-minute (default: 160)."
    )
    parser.add_argument(
        "--tts-backend", default=None, choices=["espeak", "piper"],
        help="TTS backend: 'piper' (neural, natural) or 'espeak' (robotic, instant)."
    )
    parser.add_argument(
        "--piper-model", default=None, metavar="PATH",
        help="Path to Piper .onnx voice model."
    )
    parser.add_argument(
        "--wakeword", action="store_true",
        help="Enable wakeword mode: say 'Hey Jarvis' to activate."
    )
    parser.add_argument(
        "--wakeword-model", default=None, metavar="PATH",
        help="Path to custom openwakeword .onnx model "
             "(default: bundled hey_jarvis_v0.1.onnx)."
    )
    parser.add_argument(
        "--no-history", action="store_true",
        help="Disable conversation history (each query is independent)."
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Special voice command detection
# ---------------------------------------------------------------------------

_CLEAR_HISTORY_PHRASES = {"clear history", "start over", "new conversation", "reset conversation"}
_EXIT_PHRASES = {"goodbye", "bye", "exit", "quit", "shut down", "shutdown", "stop"}


def is_clear_command(text: str) -> bool:
    lower = text.lower().strip(" .,!?")
    return any(phrase in lower for phrase in _CLEAR_HISTORY_PHRASES)


def is_exit_command(text: str) -> bool:
    lower = text.lower().strip(" .,!?")
    return any(phrase in lower for phrase in _EXIT_PHRASES)


# ---------------------------------------------------------------------------
# Main assistant
# ---------------------------------------------------------------------------

class VoiceAssistant:
    def __init__(self, args: argparse.Namespace):
        # ---- Build configs from defaults + CLI overrides ----
        audio_cfg = AudioConfig()
        if args.input is not None:
            audio_cfg.input_device = args.input
        if args.output is not None:
            audio_cfg.output_device = args.output

        stt_cfg = STTConfig()
        if args.model:
            stt_cfg.model_size = args.model

        llm_cfg = LLMConfig()

        tts_cfg = TTSConfig()
        if args.voice:
            tts_cfg.voice = args.voice
        if args.rate:
            tts_cfg.rate = args.rate
        if args.tts_backend:
            tts_cfg.backend = args.tts_backend
        if args.piper_model:
            tts_cfg.piper_model = args.piper_model

        self._no_history = args.no_history
        self._wakeword_enabled = args.wakeword

        # ---- Initialise components ----
        print("\n=== Raspberry Pi Voice Assistant ===\n")
        self._audio = AudioInput(audio_cfg)
        self._stt = STTEngine(stt_cfg)
        self._tts = TTSEngine(tts_cfg)
        self._llm = LLMClient(llm_cfg)

        # Wakeword detector (lazy — only if --wakeword passed)
        self._wakeword: Optional[object] = None
        if self._wakeword_enabled:
            from wakeword import WakewordDetector
            ww_cfg = WakewordConfig()
            if args.wakeword_model:
                ww_cfg.model_path = args.wakeword_model
            if args.input is not None:
                ww_cfg.device = args.input
            self._wakeword = WakewordDetector(ww_cfg)
            print("[main] Wakeword mode enabled — say 'Hey Jarvis' to activate.")

        self._running = True

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self, say_goodbye: bool = False) -> None:
        self._running = False
        if self._wakeword is not None:
            self._wakeword.stop()
        if say_goodbye:
            self._tts.speak("Goodbye!")
            self._tts.wait_until_done(timeout=5)
        self._tts.interrupt()
        self._audio.stop()
        self._tts.shutdown()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        def _signal_handler(sig, frame):
            print("\n[main] Shutting down...")
            self._shutdown()
            sys.exit(0)

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        # In always-listening mode the mic stays open the whole time.
        # In wakeword mode we open/close it around each command so the
        # wakeword detector can use the same device in between.
        if not self._wakeword_enabled:
            self._audio.start()

        self._tts.speak("Hello! I am ready.")
        print("[main] Press Ctrl+C to exit.\n")

        while self._running:
            # ----------------------------------------------------------------
            # 1. Wait for wakeword (if enabled)
            # ----------------------------------------------------------------
            if self._wakeword is not None:
                print("[main] Say 'Hey Jarvis' to activate...")
                detected = self._wakeword.wait_for_wakeword()
                if not self._running:
                    break
                if not detected:
                    continue
                self._wakeword.reset()
                print("[main] Wakeword detected — listening for command...")
                # Open mic now that the wakeword stream has released the device
                self._audio.start()

            # ----------------------------------------------------------------
            # 2–5. Record command, transcribe, LLM, TTS
            # In wakeword mode the mic is released in the finally block so the
            # wakeword detector can reopen the device on the next iteration.
            # ----------------------------------------------------------------
            try:
                command_timeout = 8.0 if self._wakeword else 1.0
                try:
                    audio_bytes = self._audio.utterances.get(timeout=command_timeout)
                except queue.Empty:
                    if self._wakeword_enabled:
                        print("[main] (no command heard after wakeword)")
                    continue

                # If TTS is still playing, interrupt it — user has started talking
                if self._tts.is_speaking():
                    print("[main] Interrupting TTS...")
                    self._tts.interrupt()

                # ---- Transcribe ----
                print("[main] Transcribing...")
                text = self._stt.transcribe(audio_bytes)

                if not text:
                    print("[main] (no speech detected)")
                    continue

                print(f"\nYou: {text}")

                # ---- Voice commands ----
                if is_exit_command(text):
                    self._shutdown(say_goodbye=True)
                    print("[main] Goodbye!")
                    sys.exit(0)

                if is_clear_command(text):
                    self._llm.clear_history()
                    self._tts.speak("Conversation cleared. What would you like to talk about?")
                    self._tts.flush()
                    continue

                # ---- Stream LLM response ----
                if self._no_history:
                    self._llm.clear_history()

                print("Assistant: ", end="", flush=True)
                try:
                    for sentence in self._llm.stream(text):
                        # Only interrupt if TTS is idle — if it's still speaking the
                        # queued audio is almost certainly echo from the speaker.
                        if not self._audio.utterances.empty() and not self._tts.is_speaking():
                            print("\n[main] New utterance detected — stopping response.")
                            self._tts.interrupt()
                            break
                        print(sentence, end=" ", flush=True)
                        self._tts.speak(sentence)
                except Exception as exc:
                    logger.error("LLM error: %s", exc)
                    print(f"\n[llm] Error: {exc}")
                    self._tts.speak("Sorry, I ran into an error. Please try again.")
                finally:
                    # Always close the piper pipeline for this response so it
                    # can drain cleanly (no-op for espeak or if interrupted).
                    self._tts.flush()

                print()  # newline after response

                # Wait for TTS to finish, then drain any echo the mic
                # picked up during playback so we don't respond to ourselves.
                self._tts.wait_until_done(timeout=30)
                # VAD needs silence_frames × chunk_ms = 600 ms of silence before
                # it emits an utterance.  Sleep past that window so any echo
                # captured during playback has been emitted and can be drained.
                time.sleep(1.0)
                while not self._audio.utterances.empty():
                    try:
                        self._audio.utterances.get_nowait()
                    except queue.Empty:
                        break

            finally:
                # Always release the mic in wakeword mode so the detector
                # can reopen the device on the next iteration.
                if self._wakeword_enabled:
                    self._audio.stop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.list_devices:
        list_devices()
        sys.exit(0)

    try:
        assistant = VoiceAssistant(args)
        assistant.run()
    except ValueError as exc:
        print(f"\nConfiguration error: {exc}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)


if __name__ == "__main__":
    main()
