"""Resident dictation daemon: hotkey -> record -> transcribe -> type.

Two trigger styles, both live at once so you can use whichever suits the
utterance:

* **hold** (default F9) -- press and hold, talk, release. Best for short
  commands; there is no way to forget you are recording.
* **toggle** (default F10) -- press to start, press again to stop. The
  record-button behaviour familiar from web UIs, for dictating a long prompt
  without holding a key down for a minute.

The model is loaded once at startup and stays resident, because the whole point
is that the tool is always available: paying the load cost per utterance would
put several seconds in front of every sentence.

Delivery defaults to clipboard-paste rather than synthetic keystrokes. Typing
Japanese character-by-character fights with the IME and is slow for a long
prompt; a paste is atomic. The previous clipboard contents are restored
afterwards.
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import sys
import threading
import time
from pathlib import Path

from .audio import Recorder, duration, write_wav
from .config import ENGINES, POLISH_MODELS
from .engines import build
from .engines.base import Bias
from .fillers import LEVELS as FILLER_LEVELS
from .fillers import FillerFilter
from .glossary import Glossary
from .normalize import Normalizer
from .polish import Polisher
from .server import base_url, is_running
from .server import start as start_server

# Below this, the press was a mistake or a stray tap, not an utterance.
MIN_SECONDS = 0.3


def _beep(kind: str) -> None:
    """Audible confirmation. A resident tool must say when the mic is live."""
    try:
        import winsound

        tones = {"start": (880, 80), "stop": (620, 80), "done": (1200, 60), "error": (300, 200)}
        freq, ms = tones.get(kind, (800, 80))
        winsound.Beep(freq, ms)
    except Exception:
        pass  # no audio device, or not Windows -- never let feedback break the flow


class Typist:
    """Delivers finished text to whatever window has focus."""

    def __init__(self, mode: str = "paste"):
        self.mode = mode
        from pynput.keyboard import Controller

        self._kb = Controller()

    def deliver(self, text: str) -> None:
        if not text:
            return
        if self.mode == "type":
            self._kb.type(text)
            return

        import pyperclip
        from pynput.keyboard import Key

        try:
            previous = pyperclip.paste()
        except Exception:
            previous = None

        pyperclip.copy(text)
        # The clipboard write has to land before the target app reads it.
        time.sleep(0.05)
        with self._kb.pressed(Key.ctrl):
            self._kb.press("v")
            self._kb.release("v")

        if previous is not None:
            # Restore only after the paste has been consumed.
            time.sleep(0.25)
            try:
                pyperclip.copy(previous)
            except Exception:
                pass


class Dictation:
    """Owns the model, the recorder and the one-utterance-at-a-time rule."""

    def __init__(
        self,
        engine_key: str,
        bias_limit: int,
        typist: Typist,
        keep_wav: Path | None,
        log_path: Path | None = None,
        fillers: str = "off",
        polish: str | None = None,
        glossary: bool = False,
        mode: str = "flat",
        server_url: str | None = None,
    ):
        self.spec = ENGINES[engine_key]
        self.engine = build(self.spec, url=server_url)
        self.server_url = server_url
        self.recorder = Recorder()
        self.typist = typist
        self.keep_wav = keep_wav
        self.log_path = log_path
        self.fillers = FillerFilter(fillers)
        self.mode = mode

        # The coding glossary is off by default now. On real speech the
        # model already writes technical terms in latin script, and the one
        # time the dictionary fired it was wrong (プラグイン -> プRAGイン).
        # It earns its place only when the vocabulary is known in advance.
        if glossary:
            gloss = Glossary.load()
            self.normalizer = Normalizer(gloss)
            self.bias = Bias(
                terms=gloss.bias_terms()[:bias_limit],
                prompt=gloss.context_prompt(limit=bias_limit),
            )
        else:
            self.normalizer = None
            self.bias = Bias()

        self.polisher = (
            Polisher(POLISH_MODELS[polish].path, **POLISH_MODELS[polish].options)
            if polish
            else None
        )
        # Transcription runs off the hotkey thread; this stops a second
        # utterance from starting while the first is still decoding.
        self._busy = threading.Lock()
        self._take = 0

    def load(self) -> None:
        where = self.server_url or "a private server"
        print(f"connecting to {self.spec.key} on {where} ...", flush=True)
        t0 = time.perf_counter()
        self.engine.load()
        print(f"  asr ready in {time.perf_counter() - t0:.1f}s "
              f"({self.engine.resident_mb() or 0:.0f} MB)", flush=True)
        if self.polisher is not None:
            t0 = time.perf_counter()
            self.polisher.load()
            print(f"  polish ready in {time.perf_counter() - t0:.1f}s "
                  f"({self.polisher.resident_mb() or 0:.0f} MB)", flush=True)

    def unload(self) -> None:
        self.engine.unload()
        if self.polisher is not None:
            self.polisher.unload()

    def toggle_mode(self) -> None:
        if self.polisher is None:
            print("[mode] polish is not loaded (start with --polish)", flush=True)
            return
        self.mode = "polish" if self.mode == "flat" else "flat"
        print(f"[mode] {self.mode}", flush=True)

    def start(self) -> None:
        if self.recorder.active:
            return
        self.recorder.start()
        _beep("start")
        print("[rec]", flush=True)

    def stop(self) -> None:
        if not self.recorder.active:
            return
        audio = self.recorder.stop()
        _beep("stop")
        secs = duration(audio)
        if secs < MIN_SECONDS:
            print(f"[skip] {secs:.2f}s is too short", flush=True)
            return
        threading.Thread(target=self._transcribe, args=(audio, secs), daemon=True).start()

    def cancel(self) -> None:
        """Stop recording and discard it -- the key press was a shortcut."""
        if not self.recorder.active:
            return
        self.recorder.stop()
        print("[cancel] shortcut, not dictation", flush=True)

    def toggle(self) -> None:
        self.stop() if self.recorder.active else self.start()

    def _post(self, raw: str):
        """Everything between the transcript and the clipboard.

        Order matters. Fillers first, because removing one can join two katakana
        spans the filler had split. The glossary next, while the text is still
        close to what the engine produced. The LLM last, since it is the only
        stage that rewrites whole sentences.

        In polish mode the LLM already removes fillers with context the regex
        list does not have, so the cheap pass is skipped rather than run twice.
        """
        text = raw if self.mode == "polish" else self.fillers(raw)
        reps = []
        if self.normalizer is not None:
            text, reps = self.normalizer.apply(text)
        if self.mode == "polish" and self.polisher is not None:
            result = self.polisher(text)
            print(f"    polish {result.elapsed:.1f}s"
                  f"{'' if result.changed else ' (no change)'}", flush=True)
            text = result.text
        return text, reps

    def _take_path(self) -> Path | None:
        """Where this utterance's audio goes, or None for a temp file.

        A directory means "keep every take" -- the way to collect real
        recordings for the benchmark, since one fixed filename would overwrite
        the previous utterance every time.
        """
        if self.keep_wav is None:
            return None
        if self.keep_wav.suffix.lower() == ".wav":
            return self.keep_wav
        self.keep_wav.mkdir(parents=True, exist_ok=True)
        return self.keep_wav / f"take-{time.strftime('%Y%m%d-%H%M%S')}-{self._take:03d}.wav"

    def _transcribe(self, audio, secs: float) -> None:
        self._take += 1
        if not self._busy.acquire(blocking=False):
            print("[busy] still decoding the previous utterance", flush=True)
            return
        wav = None
        try:
            wav = write_wav(audio, self._take_path())
            t0 = time.perf_counter()
            result = self.engine.transcribe(wav, self.bias)
            fixed, reps = self._post(result.text)
            took = time.perf_counter() - t0

            print(f"[{secs:.1f}s audio / {took:.1f}s decode] {fixed}", flush=True)
            for r in reps:
                print(f"    {r.source} -> {r.term} ({r.ratio:.2f})", flush=True)

            self._log(secs, took, wav, result.text, fixed, reps)
            self.typist.deliver(fixed)
            _beep("done")
        except Exception as exc:
            _beep("error")
            print(f"[error] {exc}", file=sys.stderr, flush=True)
        finally:
            if wav is not None and self.keep_wav is None:
                wav.unlink(missing_ok=True)
            elif wav is not None:
                print(f"    saved {wav}", flush=True)
            self._busy.release()


    def _log(self, secs, took, wav, raw, fixed, reps) -> None:
        """Append one utterance to the transcript log.

        Printing to the console is not keeping it: scrollback gets cleared, and
        the interesting cases are the ones you only notice later. Both the raw
        and the corrected text go in, because when a correction turns out to be
        wrong you need to see what the engine actually said.

        This file records everything dictated on this machine. Treat it the way
        you would treat shell history.
        """
        if self.log_path is None:
            return
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "engine": self.spec.key,
            "audio_s": round(secs, 2),
            "decode_s": round(took, 2),
            "wav": str(wav) if self.keep_wav is not None else None,
            "raw": raw,
            "text": fixed,
            "replacements": [
                {"from": r.source, "to": r.term, "ratio": round(r.ratio, 3)} for r in reps
            ],
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                print(json.dumps(entry, ensure_ascii=False), file=fh)
        except OSError as exc:
            print(f"[warn] could not write the transcript log: {exc}", file=sys.stderr, flush=True)


def _install_shutdown_handlers(stopping: threading.Event) -> None:
    """Route every stop signal into one event.

    Ctrl+C arrives as SIGINT, Ctrl+Break as SIGBREAK, and a `taskkill` as
    SIGTERM. Only SIGINT has a Python default that unwinds the stack; SIGBREAK
    and SIGTERM kill the interpreter outright, which skips the cleanup that
    shuts down llama-server and strands a gigabyte of resident weights. Setting
    the event for all three makes shutdown deterministic wherever the main
    thread happens to be waiting.
    """

    def handler(signum, frame):  # noqa: ANN001
        stopping.set()

    for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass  # not the main thread, or the platform has no such signal


# One name can legitimately arrive as more than one key object. Windows reports
# the right Alt of a JIS keyboard as alt_gr (VK 165), so a binding written as
# "alt_r" would never match if we looked for Key.alt_r alone.
KEY_ALIASES = {
    "alt_r": ("alt_r", "alt_gr"),
    "alt_gr": ("alt_r", "alt_gr"),
    # The two spare thumb keys on a Japanese keyboard. They have no pynput name,
    # only a virtual-key code, and they are ideal push-to-talk keys precisely
    # because nothing else uses them.
    "muhenkan": ("vk:29",),
    "henkan": ("vk:28",),
    "katakana": ("vk:21",),
}


def _resolve_key(name: str) -> tuple:
    """Return every key object that *name* should match."""
    from pynput.keyboard import Key, KeyCode

    resolved = []
    for token in KEY_ALIASES.get(name, (name,)):
        if token.startswith("vk:"):
            resolved.append(KeyCode.from_vk(int(token[3:])))
        elif hasattr(Key, token):
            resolved.append(getattr(Key, token))
        elif len(token) == 1:
            resolved.append(KeyCode.from_char(token))
        else:
            raise ValueError(f"unknown key: {token}")
    return tuple(resolved)


def main() -> int:
    p = argparse.ArgumentParser(prog="spz-daemon", description=__doc__)
    p.add_argument("--engine", default="qwen-gguf", choices=list(ENGINES))
    p.add_argument(
        "--port",
        type=int,
        default=None,
        help="the shared transcription server. Started if nothing answers, and "
        "left running on exit so the next front end can use it",
    )
    p.add_argument(
        "--no-autostart",
        action="store_true",
        help="fail instead of starting the server (use `spz-server start` first)",
    )
    p.add_argument(
        "--hold-key",
        default="alt_r",
        help="hold to talk. pynput names, plus muhenkan / henkan / katakana "
        "for the Japanese-keyboard thumb keys, or vk:<n>",
    )
    p.add_argument("--toggle-key", default="f10", help="press to start, press to stop")
    p.add_argument(
        "--quit-key",
        default="f8",
        help="shuts the daemon down without needing the console focused; pass an empty string to disable",
    )
    p.add_argument("--output", default="paste", choices=["paste", "type"])
    p.add_argument(
        "--fillers",
        default="safe",
        choices=list(FILLER_LEVELS),
        help="strip spoken fillers. safe = only words that can be nothing else "
        "(えっと, あのー); aggressive = also まあ/なんか/ええ, which are real "
        "words elsewhere and can change meaning",
    )
    p.add_argument(
        "--log",
        type=Path,
        default=Path("logs/dictation.jsonl"),
        help="append every utterance (raw and corrected) here as JSONL. "
        "Pass an empty string to keep nothing on disk",
    )
    p.add_argument(
        "--mode",
        default="flat",
        choices=["flat", "polish"],
        help="flat = transcribe and hand it over, nothing else. "
        "polish = also run a local LLM over it to remove fillers and "
        "resolve self-corrections (needs --polish, and costs seconds)",
    )
    p.add_argument(
        "--polish",
        default=None,
        choices=list(POLISH_MODELS),
        help="load this text model for polish mode. Held resident, so it "
        "adds its own memory on top of the ASR model",
    )
    p.add_argument(
        "--mode-key",
        default="f7",
        help="switch between flat and polish while running",
    )
    p.add_argument(
        "--glossary",
        action="store_true",
        help="enable the coding term dictionary. Off by default: on real "
        "speech the model already writes technical terms in latin script",
    )
    p.add_argument("--bias-limit", type=int, default=60)
    p.add_argument(
        "--keep-wav",
        type=Path,
        default=None,
        help="keep the recorded audio. A path ending in .wav is overwritten each "
        "take; anything else is treated as a directory and every take is kept, "
        "which is how you collect real recordings for the benchmark",
    )
    args = p.parse_args()

    from pynput import keyboard

    if not is_running(args.port):
        if args.no_autostart:
            print("転写サーバが起動していません。`spz-server start` を実行してください", file=sys.stderr)
            return 1
        print("転写サーバを起動しています ...", flush=True)
        t0 = time.perf_counter()
        start_server(args.engine, args.port)
        print(f"  up in {time.perf_counter() - t0:.1f}s (left running on exit; "
              f"`spz-server stop` to free it)", flush=True)
    url = base_url(args.port)
    if url is None:
        print("転写サーバのポートを特定できませんでした", file=sys.stderr)
        return 1

    app = Dictation(
        args.engine,
        args.bias_limit,
        Typist(args.output),
        args.keep_wav,
        log_path=args.log if str(args.log) else None,
        fillers=args.fillers,
        polish=args.polish,
        glossary=args.glossary,
        mode=args.mode,
        server_url=url,
    )

    # Release the engine however we leave: a normal quit, a traceback, or a
    # Ctrl+C. Note what this does *not* do any more -- the engine is built with
    # a server_url, so it attaches to the shared llama-server and unload() is a
    # no-op for it. Leaving that 1.2 GB up is deliberate: the daemon is the
    # entry point that gets restarted repeatedly, and `spz-server stop` is how
    # it is reclaimed. What this still tears down is the polish model, which is
    # owned rather than shared.
    atexit.register(app.unload)
    try:
        app.load()

        hold = _resolve_key(args.hold_key)
        toggle = _resolve_key(args.toggle_key)
        quit_key = _resolve_key(args.quit_key) if args.quit_key else ()
        mode_key = _resolve_key(args.mode_key) if args.mode_key else ()
        held = False
        shortcut = False
        stopping = threading.Event()
        _install_shutdown_handlers(stopping)

        def on_press(key):
            nonlocal held, shortcut
            if key in quit_key:
                stopping.set()
                return False  # tears the listener down from its own thread
            if key in mode_key:
                app.toggle_mode()
                return
            if key in hold:
                if not held:
                    held = True
                    shortcut = False
                    app.start()
                return
            if held:
                # A modifier is a comfortable push-to-talk key but it is still a
                # modifier: alt+tab must not end up recorded and pasted. Another
                # key going down while it is held means this was a shortcut, so
                # the take is thrown away on release.
                shortcut = True
                return
            if key in toggle:
                app.toggle()

        def on_release(key):
            nonlocal held, shortcut
            if key in hold and held:
                held = False
                app.cancel() if shortcut else app.stop()
                shortcut = False

        quit_hint = f"{args.quit_key} or ctrl+c" if args.quit_key else "ctrl+c"
        mode_hint = f" / {args.mode_key} switches mode" if args.polish else ""
        print(
            f"hold {args.hold_key} to talk / press {args.toggle_key} to start-stop / "
            f"{quit_hint} to quit{mode_hint}  [{args.mode}, {args.output}]",
            flush=True,
        )

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        try:
            # A bare listener.join() blocks in a way that never lets the
            # interpreter deliver KeyboardInterrupt, so Ctrl+C appears to do
            # nothing. Waiting in short slices keeps the main thread reachable.
            while listener.running and not stopping.is_set():
                stopping.wait(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()
            print("\nstopping", flush=True)
    finally:
        app.unload()
        atexit.unregister(app.unload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
