"""The dictation pipeline, with no opinion about how it is triggered.

Everything from "start capturing" to "here is the text" lives here: recording,
transcription, filler removal, vocabulary repair, and the one-utterance-at-a-time
rule. What it deliberately does not contain is a keyboard listener, a window, or
a tray icon -- those differ per platform and per front end, and this has to stay
the same across all of them.

Front ends drive it through three calls (``start`` / ``stop`` / ``cancel``) and
observe it through one callback. The callback fires on every state change and
carries enough for a UI to draw itself without asking anything back: which state
we are in, how long the take has run, and how loud it is right now.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .audio import Recorder, duration, write_wav
from .config import ENGINES
from .engines import build
from .engines.base import Bias
from .fillers import FillerFilter
from .vocabulary import Vocabulary

# Below this a press was a slip, not an utterance.
MIN_SECONDS = 0.3
# Below this RMS the take is silence. Worth checking separately from duration:
# an ASR model given silence does not return nothing, it returns whatever the
# prompt suggested -- with a vocabulary hint set, it echoes the word list back,
# and that would be pasted into the user's document.
SILENCE_RMS = 0.002

IDLE, RECORDING, DECODING = "idle", "recording", "decoding"


@dataclass
class Event:
    """One state snapshot, shaped for a UI to render directly."""

    state: str = IDLE
    elapsed: float = 0.0
    # 0.0-1.0, for a level meter. Only meaningful while recording.
    level: float = 0.0
    text: str = ""
    error: str = ""
    audio_s: float = 0.0
    decode_s: float = 0.0

    def json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class Settings:
    engine: str = "qwen-gguf"
    fillers: str = "safe"
    # "paste" hands over via the clipboard; "none" leaves delivery to the caller
    # (the HTTP front end just wants the text back).
    output: str = "paste"
    vocabulary: bool = True


class Session:
    def __init__(
        self,
        server_url: str,
        settings: Settings | None = None,
        *,
        on_event: Callable[[Event], None] | None = None,
        vocabulary_path: Path | None = None,
        log_path: Path | None = None,
        deliver: Callable[[str], None] | None = None,
    ):
        self.settings = settings or Settings()
        self.server_url = server_url
        self._on_event = on_event
        self._deliver = deliver
        self.log_path = log_path

        self.engine = build(ENGINES[self.settings.engine], url=server_url)
        self.recorder = Recorder()
        self.fillers = FillerFilter(self.settings.fillers)
        self.vocabulary = Vocabulary.load(vocabulary_path)

        self.state = IDLE
        self._started_at = 0.0
        self._level = 0.0
        self._busy = threading.Lock()
        self._meter: threading.Thread | None = None
        self._take = 0

    # ---- lifecycle ----------------------------------------------------

    def open(self) -> None:
        self.engine.load()
        self._emit(Event(state=IDLE))

    def close(self) -> None:
        if self.recorder.active:
            self.recorder.stop()
        self.engine.unload()

    # ---- control ------------------------------------------------------

    def start(self) -> bool:
        if self.state != IDLE:
            return False
        self.recorder.start()
        self.state = RECORDING
        self._started_at = time.monotonic()
        self._meter = threading.Thread(target=self._run_meter, daemon=True)
        self._meter.start()
        self._emit(Event(state=RECORDING))
        return True

    def cancel(self) -> bool:
        """Stop and throw the audio away -- the trigger turned out not to be
        dictation (a modifier used as a shortcut, or the user changing their
        mind)."""
        if self.state != RECORDING:
            return False
        self.recorder.stop()
        self.state = IDLE
        self._emit(Event(state=IDLE))
        return True

    def stop(self) -> bool:
        """Stop recording and transcribe in the background."""
        if self.state != RECORDING:
            return False
        audio = self.recorder.stop()
        secs = duration(audio)
        if secs < MIN_SECONDS:
            self.state = IDLE
            self._emit(Event(state=IDLE))
            return False
        if len(audio) and float(np.sqrt(np.mean(np.square(audio)))) < SILENCE_RMS:
            self.state = IDLE
            self._emit(Event(state=IDLE, error="音声が検出されませんでした"))
            return False
        self.state = DECODING
        self._emit(Event(state=DECODING, audio_s=secs))
        threading.Thread(target=self._transcribe, args=(audio, secs), daemon=True).start()
        return True

    def toggle(self) -> bool:
        return self.stop() if self.state == RECORDING else self.start()

    # ---- internals ----------------------------------------------------

    def _run_meter(self) -> None:
        """Publish elapsed time and input level while recording.

        The level is read from the recorder's most recent block rather than the
        whole buffer, so the meter tracks the voice rather than drifting towards
        an average.
        """
        while self.state == RECORDING:
            block = self.recorder.peek()
            if block is not None and len(block):
                rms = float(np.sqrt(np.mean(np.square(block))))
                # Speech sits far below full scale; this maps a normal voice to
                # roughly the top half of the meter.
                self._level = min(1.0, rms * 12.0)
            self._emit(
                Event(
                    state=RECORDING,
                    elapsed=time.monotonic() - self._started_at,
                    level=self._level,
                )
            )
            time.sleep(0.05)

    def _transcribe(self, audio: np.ndarray, secs: float) -> None:
        if not self._busy.acquire(blocking=False):
            self._finish(Event(state=IDLE, error="まだ前の発話を処理中です"))
            return
        self._take += 1
        wav = None
        try:
            wav = write_wav(audio)
            t0 = time.perf_counter()
            bias = (
                Bias(terms=[t.hint() for t in self.vocabulary.terms])
                if self.settings.vocabulary and self.vocabulary.terms
                else None
            )
            result = self.engine.transcribe(wav, bias)
            text = self._post(self._reject_echo(result.text, bias))
            took = time.perf_counter() - t0

            self._log(secs, took, result.text, text)
            if self.settings.output == "paste" and self._deliver is not None:
                self._deliver(text)
            self._finish(Event(state=IDLE, text=text, audio_s=secs, decode_s=took))
        except Exception as exc:
            self._finish(Event(state=IDLE, error=str(exc)))
        finally:
            if wav is not None:
                wav.unlink(missing_ok=True)
            self._busy.release()

    @staticmethod
    def _reject_echo(text: str, bias: Bias | None) -> str:
        """Drop a transcript that is really the prompt coming back.

        Belt and braces with the silence check: near-silence, clipped audio or a
        cough can all make the model fall back on its prompt, and the vocabulary
        hint is the last thing that should ever land on the clipboard.
        """
        if not bias or not bias.terms or not text:
            return text
        hits = sum(1 for term in bias.terms if term in text)
        if hits >= max(2, len(bias.terms) // 2):
            return ""
        return text

    def _post(self, raw: str) -> str:
        text = self.fillers(raw)
        if self.settings.vocabulary:
            text, _ = self.vocabulary.repair(text)
        return text

    def _log(self, secs: float, took: float, raw: str, text: str) -> None:
        if self.log_path is None:
            return
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "audio_s": round(secs, 2),
            "decode_s": round(took, 2),
            "raw": raw,
            "text": text,
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                print(json.dumps(entry, ensure_ascii=False), file=fh)
        except OSError:
            pass  # losing a log line must never lose the utterance

    def _finish(self, event: Event) -> None:
        self.state = event.state
        self._level = 0.0
        self._emit(event)

    def _emit(self, event: Event) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass  # a broken subscriber must not break dictation
