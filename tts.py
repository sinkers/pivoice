"""
Text-to-Speech supporting two backends:

  piper   — Piper neural TTS; natural sounding, fully offline.
            Default when the Amy model is present at the expected path.
            Requires: pip install piper-tts  +  a voice model file.
            All sentences in one response are streamed to a single
            piper+aplay process, eliminating inter-sentence startup gaps.

  espeak  — espeak-ng subprocess; robotic but zero-setup, fully offline.

Both backends are interruptible: interrupt() kills the subprocess immediately
and drains the queue so the engine is ready for the next call to speak().
"""
import logging
import queue
import subprocess
import threading
import time
from typing import List, Optional

from config import TTSConfig

logger = logging.getLogger(__name__)

# Sentinel placed in the queue by flush() to signal end of one response.
# The piper worker closes stdin when it sees this, letting aplay drain cleanly.
_FLUSH = object()


class TTSEngine:
    """
    Queue-based TTS engine.  Backend is selected by TTSConfig.backend.

    Thread-safe: speak(), flush(), and interrupt() can be called from any thread.

    Piper backend: all sentences queued before flush() are fed to a single
    piper+aplay process so there are no gaps between sentences.
    """

    def __init__(self, config: TTSConfig):
        self.config = config
        self._queue: queue.Queue = queue.Queue()
        # Subprocesses running for the currently active utterance
        self._current_procs: List[subprocess.Popen] = []
        self._procs_lock = threading.Lock()
        self._interrupted = threading.Event()

        self._thread = threading.Thread(target=self._worker, daemon=True, name="tts-worker")
        self._thread.start()
        logger.info("[tts] TTS engine ready (backend=%s).", self.config.backend)
        print(f"[tts] TTS engine ready (backend={self.config.backend}).")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def speak(self, text: str) -> None:
        """Add a sentence to the TTS queue (non-blocking)."""
        text = text.strip()
        if text and not self._interrupted.is_set():
            self._queue.put(text)

    def flush(self) -> None:
        """
        Signal that no more sentences are coming for the current response.

        For the piper backend this closes piper's stdin so it can finalise
        audio generation and aplay can drain.  Must be called after the last
        speak() of each response (even on error / interrupt paths).
        """
        self._queue.put(_FLUSH)

    def interrupt(self) -> None:
        """
        Stop current playback immediately and discard queued sentences.
        The engine is left ready to accept new calls to speak().
        """
        self._interrupted.set()

        with self._procs_lock:
            for proc in self._current_procs:
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            self._current_procs.clear()

        # Drain queue
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._interrupted.clear()

    def is_speaking(self) -> bool:
        """Return True if any TTS subprocess is currently running."""
        with self._procs_lock:
            return any(p.poll() is None for p in self._current_procs)

    def wait_until_done(self, timeout: Optional[float] = None) -> None:
        """Block until the TTS queue is empty and playback has finished."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._queue.empty() and not self.is_speaking():
                return
            if deadline and time.monotonic() > deadline:
                return
            time.sleep(0.05)

    def shutdown(self) -> None:
        """Cleanly shut down the worker thread."""
        self.interrupt()
        self._queue.put(None)  # shutdown sentinel
        self._thread.join(timeout=2)

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:
                break  # shutdown sentinel

            if item is _FLUSH:
                continue  # flush arrived with no pending text — nothing to do

            if self._interrupted.is_set():
                continue

            # item is the first sentence of a new response
            if self.config.backend == "piper":
                self._speak_piper_response(item)
            else:
                self._speak_espeak(item)

    # ------------------------------------------------------------------
    # Piper backend — one process per response
    # ------------------------------------------------------------------

    def _speak_piper_response(self, first_text: str) -> None:
        """
        Speak one complete response through a single piper+aplay process.

        Reads additional sentences from the queue until it sees the _FLUSH
        sentinel, then closes piper's stdin and waits for aplay to drain.
        This eliminates the ~500 ms process-startup gap between sentences.
        """
        if not self.config.piper_model:
            logger.error(
                "[tts] piper backend selected but PIPER_MODEL not set. "
                "Pass --piper-model or export PIPER_MODEL=/path/to/model.onnx"
            )
            print(
                "[tts] ERROR: piper model not configured.\n"
                "       Set via --piper-model or export PIPER_MODEL=/path/to/model.onnx"
            )
            return

        piper_cmd = [
            self.config.piper_python,
            "-m", "piper",
            "--model", self.config.piper_model,
            "--output_raw",
        ]
        aplay_cmd = [
            "aplay",
            "-D", self.config.piper_aplay_device,
            "--rate", str(self.config.piper_sample_rate),
            "--format", "S16_LE",
            "--channels", "1",
            "-",
        ]

        with self._procs_lock:
            if self._interrupted.is_set():
                return

            piper_proc: Optional[subprocess.Popen] = None
            aplay_proc: Optional[subprocess.Popen] = None

            try:
                piper_proc = subprocess.Popen(
                    piper_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                aplay_proc = subprocess.Popen(
                    aplay_cmd,
                    stdin=piper_proc.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                piper_proc.stdout.close()  # let piper receive SIGPIPE if aplay dies
                self._current_procs = [piper_proc, aplay_proc]
            except FileNotFoundError as exc:
                missing = "piper" if "piper" in str(exc) else "aplay"
                logger.error("[tts] '%s' not found.", missing)
                print(f"[tts] ERROR: '{missing}' not found.")
                if piper_proc and piper_proc.poll() is None:
                    piper_proc.kill()
                return
            except Exception as exc:
                logger.error("[tts] Failed to start piper pipeline: %s", exc)
                return

        def _write(text: str) -> bool:
            try:
                piper_proc.stdin.write((text + "\n").encode())
                piper_proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError):
                return False

        # Write the first sentence then keep feeding until the flush sentinel
        _write(first_text)

        while not self._interrupted.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue  # LLM still generating — keep waiting

            if item is None:
                self._queue.put(None)  # restore shutdown sentinel for outer loop
                break
            if item is _FLUSH:
                break  # end of this response — close stdin and let aplay drain
            # Another sentence
            if not _write(item):
                break

        try:
            piper_proc.stdin.close()
        except OSError:
            pass

        aplay_proc.wait()

        with self._procs_lock:
            self._current_procs.clear()

    # ------------------------------------------------------------------
    # espeak-ng backend
    # ------------------------------------------------------------------

    def _speak_espeak(self, text: str) -> None:
        """Run espeak-ng and block until it finishes (or is interrupted)."""
        cmd = [
            self.config.executable,
            "-v", self.config.voice,
            "-s", str(self.config.rate),
            "-p", str(self.config.pitch),
            "-a", str(self.config.amplitude),
            text,
        ]
        self._run_procs([cmd])

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _run_procs(self, cmds: List[List[str]]) -> None:
        """Launch one or more processes sequentially and wait for the last."""
        with self._procs_lock:
            if self._interrupted.is_set():
                return
            procs: List[subprocess.Popen] = []
            for cmd in cmds:
                try:
                    procs.append(subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ))
                except FileNotFoundError:
                    logger.error("[tts] '%s' not found.", cmd[0])
                    print(f"[tts] ERROR: '{cmd[0]}' not found.")
                    return
            self._current_procs = procs

        for proc in procs:
            proc.wait()

        with self._procs_lock:
            self._current_procs.clear()
