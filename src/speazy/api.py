"""HTTP + WebSocket front door, for a native shell to drive.

The shell owns what only the OS can do -- global hotkey, tray icon, an overlay
that must not steal focus -- and nothing else. Everything from the microphone
inwards lives on this side, so the same pipeline serves the Tauri shell, a
command line, or anything else that can speak HTTP.

The split is deliberate about where the platform work goes. Recording,
transcription and text repair are identical on Windows and macOS; hotkeys and
window flags are not. Keeping the second group in one small shell means porting
is a matter of a handful of calls rather than the whole application.

    POST /record/start        begin capturing
    POST /record/stop         end, transcribe, return the text
    POST /record/cancel       discard the take
    GET  /state               current state, for a shell that just started
    WS   /events              state stream: idle / recording (+level) / decoding
    GET|PUT /settings         filler level, output mode, vocabulary on/off
    GET|PUT /vocabulary       in-house terms and their readings
    GET  /history             recent transcripts
"""

# No `from __future__ import annotations` here, and the FastAPI imports and
# request models stay at module level. FastAPI resolves handler annotations
# against the *module* globals: with postponed evaluation, a model defined
# inside a factory function is invisible to it, and the failure is silent --
# body parameters turn into 422 and the websocket route answers 403. Optional
# installation is handled by the `api` extra, not by deferring the import.

import argparse
import asyncio
import contextlib
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from . import discovery
from .config import USER_ROOT, user_data_file
from .server import base_url, is_running
from .server import start as start_model_server
from .session import Event, Session, Settings
from .vocabulary import Term, Vocabulary

# Both are written to, so they follow USER_ROOT rather than the code: a frozen
# build's own directory may be read-only, and is replaced on upgrade.
LOG_PATH = USER_ROOT / "logs" / "dictation.jsonl"
VOCAB_PATH = USER_ROOT / "data" / "vocabulary.yaml"


class SettingsIn(BaseModel):
    fillers: Optional[str] = None
    output: Optional[str] = None
    vocabulary: Optional[bool] = None


class TermIn(BaseModel):
    text: str
    yomi: str = ""
    fix: list[str] = []
    note: str = ""


def build_app(session: Session, vocab_path: Path):
    app = FastAPI(title="Speazy", docs_url="/docs")

    # Every connected shell gets its own queue, so a slow one cannot stall the
    # pipeline or steal another's events.
    subscribers: set = set()
    loop = None
    latest = Event()

    def publish(event: Event) -> None:
        nonlocal latest
        latest = event
        if loop is None:
            return
        for q in list(subscribers):
            # Called from the recording thread; hop to the event loop.
            loop.call_soon_threadsafe(q.put_nowait, event)

    session._on_event = publish

    @app.on_event("startup")
    async def _startup() -> None:
        nonlocal loop
        loop = asyncio.get_running_loop()

    # ---- control ------------------------------------------------------

    @app.get("/state")
    async def state() -> dict:
        return asdict(latest)

    @app.post("/record/start")
    async def record_start() -> dict:
        return {"ok": session.start(), "state": session.state}

    @app.post("/record/stop")
    async def record_stop() -> dict:
        """Stop and wait for the transcript, so a shell can paste it itself."""
        if not session.stop():
            return {"ok": False, "state": session.state, "text": ""}
        # Decoding runs on its own thread; wait for the terminal event without
        # blocking the loop.
        while session.state == "decoding":
            await asyncio.sleep(0.05)
        return {"ok": not latest.error, "text": latest.text, "error": latest.error,
                "audio_s": latest.audio_s, "decode_s": latest.decode_s}

    @app.post("/record/cancel")
    async def record_cancel() -> dict:
        return {"ok": session.cancel(), "state": session.state}

    @app.websocket("/events")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue()
        subscribers.add(q)
        try:
            await ws.send_text(latest.json())
            while True:
                await ws.send_text((await q.get()).json())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            subscribers.discard(q)

    # ---- configuration -------------------------------------------------

    @app.get("/settings")
    async def get_settings() -> dict:
        return asdict(session.settings)

    @app.put("/settings")
    async def put_settings(body: SettingsIn) -> dict:
        from .fillers import LEVELS, FillerFilter

        if body.fillers is not None:
            if body.fillers not in LEVELS:
                return {"ok": False, "error": f"unknown filler level: {body.fillers}"}
            session.settings.fillers = body.fillers
            session.fillers = FillerFilter(body.fillers)
        if body.output is not None:
            session.settings.output = body.output
        if body.vocabulary is not None:
            session.settings.vocabulary = body.vocabulary
        return {"ok": True, **asdict(session.settings)}

    @app.get("/vocabulary")
    async def get_vocabulary() -> dict:
        return {
            "terms": [asdict(t) for t in session.vocabulary.terms],
            # The shell shows these as warnings rather than refusing to save:
            # the check is a heuristic, not a rule.
            "risky": session.vocabulary.risky_fixes(),
        }

    @app.put("/vocabulary")
    async def put_vocabulary(terms: list[TermIn]) -> dict:
        vocab = Vocabulary(terms=[Term(**t.model_dump()) for t in terms])
        vocab.save(vocab_path)
        session.vocabulary = vocab
        return {"ok": True, "count": len(vocab.terms), "risky": vocab.risky_fixes()}

    @app.get("/history")
    async def history(limit: int = 50) -> dict:
        import json

        if session.log_path is None or not session.log_path.exists():
            return {"entries": []}
        lines = session.log_path.read_text(encoding="utf-8").splitlines()
        entries = []
        for line in reversed(lines):
            if line.strip():
                with contextlib.suppress(json.JSONDecodeError):
                    entries.append(json.loads(line))
            if len(entries) >= limit:
                break
        return {"entries": entries}

    @app.get("/health")
    async def health() -> dict:
        return {
            "ok": True,
            "engine": session.settings.engine,
            "model_server": session.server_url,
            "resident_mb": session.engine.resident_mb(),
        }

    return app


def main() -> int:
    p = argparse.ArgumentParser(prog="spz-api", description=__doc__)
    p.add_argument("--port", type=int, default=None,
                   help="既定は初回起動時に決めたポート（~/.speazy/api.json）")
    p.add_argument("--model-port", type=int, default=None)
    p.add_argument("--fillers", default="safe")
    p.add_argument(
        "--output",
        default="paste",
        choices=["paste", "none"],
        help="paste puts the text on the clipboard and sends ctrl+v; none just "
        "returns it, for a shell that wants to deliver it itself",
    )
    p.add_argument("--no-autostart", action="store_true")
    p.add_argument(
        "--paths",
        action="store_true",
        help="設置先を JSON で出して終わる。シェルのセットアップ画面が、"
        "モデルがまだ無い状態で置き場所を知るために使う",
    )
    args = p.parse_args()

    if args.paths:
        # Deliberately before anything touches the model server: this has to
        # answer on a machine where nothing has been downloaded yet.
        import json

        from .config import describe

        print(json.dumps(describe(), ensure_ascii=False))
        return 0

    import uvicorn

    # Start first, then look up the port. The server allocates its own, so
    # asking for the URL beforehand would return a number nobody is listening on.
    if not is_running(args.model_port):
        if args.no_autostart:
            print("転写サーバが起動していません。先に `spz-server start` を実行してください")
            return 1
        print("転写サーバを起動しています ...", flush=True)
        start_model_server(port=args.model_port)
    url = base_url(args.model_port)
    if url is None:
        print("転写サーバのポートを特定できませんでした")
        return 1
    print(f"転写サーバ: {url}", flush=True)

    deliver = None
    if args.output == "paste":
        from .daemon import Typist

        deliver = Typist("paste").deliver

    # Seeds the user's copy from the bundled defaults the first time; a no-op
    # in a checkout, where the two are the same file.
    vocab_path = user_data_file("vocabulary.yaml")
    session = Session(
        url,
        Settings(fillers=args.fillers, output=args.output),
        vocabulary_path=vocab_path,
        log_path=LOG_PATH,
        deliver=deliver,
    )
    session.open()
    port = args.port if args.port is not None else discovery.pick_port(discovery.API_SERVICE)
    # Written before uvicorn binds: the shell polls for this file, and a couple
    # of failed connections while the port comes up cost nothing.
    discovery.write(discovery.API_SERVICE, port, pid=os.getpid())
    print(f"spz-api on http://127.0.0.1:{port}  (docs at /docs)", flush=True)
    try:
        uvicorn.run(
            build_app(session, vocab_path),
            host="127.0.0.1",
            port=port,
            log_level="warning",
            # uvicorn's default "websockets" implementation does not accept
            # websockets>=14; it rejects the handshake with 403 rather than
            # failing loudly. The sansio implementation is the supported path.
            ws="websockets-sansio",
        )
    finally:
        session.close()
        discovery.clear(discovery.API_SERVICE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
