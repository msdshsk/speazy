"""Where the services are listening, and how anything else finds out.

Fixed ports are convenient right up until they collide, and the numbers people
reach for are exactly the ones already taken: 3000/5173/4173 for front ends,
8000/8080/8888 for back ends, 3306/5432 for databases. Picking one and hoping
is not a plan on a developer's machine.

So the port is chosen at first launch and written down. Clients read the file
instead of hard-coding a number -- the same trick Jupyter uses for its runtime
files, and the reason the shared-service design still works when the port is
not knowable in advance.

Range: 40000-48999. Above where development tooling clusters, and below 49152,
where Windows starts handing out ephemeral ports for outbound connections --
binding a fixed port up there risks losing the race against the OS.

    ~/.speazy/model-server.json   {"port": 42317, "pid": 1234, ...}
    ~/.speazy/api.json            {"port": 44190, "pid": 5678}

Override with CODING_VOICE_MODEL_PORT / CODING_VOICE_API_PORT when a fixed
number is wanted after all.
"""

from __future__ import annotations

import json
import os
import random
import socket
from pathlib import Path

from .config import STATE_DIR

PORT_MIN, PORT_MAX = 40000, 48999

MODEL_SERVICE = "model-server"
API_SERVICE = "api"
# 会話モデル。llama-server は 1 プロセス 1 モデルなので、ASR とは別に立つ。
CHAT_SERVICE = "chat"

_ENV = {
    MODEL_SERVICE: "CODING_VOICE_MODEL_PORT",
    API_SERVICE: "CODING_VOICE_API_PORT",
    CHAT_SERVICE: "CODING_VOICE_CHAT_PORT",
}


def state_file(service: str) -> Path:
    return STATE_DIR / f"{service}.json"


def is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def pick_port(service: str) -> int:
    """The port this service should use.

    Preference order: an explicit environment override, the port recorded last
    time (so scripts and bookmarks keep working across restarts), then a fresh
    random one. A remembered port that something else has taken is silently
    replaced rather than failing -- the discovery file is what clients read, so
    a changed number costs nothing.
    """
    override = os.environ.get(_ENV.get(service, ""))
    if override:
        return int(override)

    remembered = (read(service) or {}).get("preferred")
    if isinstance(remembered, int) and is_free(remembered):
        return remembered

    for _ in range(200):
        port = random.randint(PORT_MIN, PORT_MAX)
        if is_free(port):
            return port
    raise RuntimeError(f"{PORT_MIN}-{PORT_MAX} に空きポートが見つかりません")


def write(service: str, port: int, **extra) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"port": port, "preferred": port, **extra}
    # Write then move, so a reader never sees a half-written file.
    path = state_file(service)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read(service: str) -> dict | None:
    path = state_file(service)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(int(pid))
    except Exception:
        # psutil が無い環境では判定を諦め、生きている前提にする。
        # 誤って「死んでいる」と決めつけるより害が小さい。
        return True


def clear(service: str) -> None:
    """Forget the running port but keep the preference for next time."""
    state = read(service) or {}
    preferred = state.get("preferred")
    state_file(service).unlink(missing_ok=True)
    if isinstance(preferred, int):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        state_file(service).write_text(
            json.dumps({"preferred": preferred}, ensure_ascii=False), encoding="utf-8"
        )


def port_of(service: str) -> int | None:
    """The port a running service is on, or None.

    A recorded port is not evidence that anything is listening on it. The file
    is written when a service starts and cleared when it stops cleanly -- and a
    service that is killed outright never gets to clear it. What is left behind
    points at a dead port, and a client that trusts it silently talks to
    nothing. So the recorded pid is checked, and a stale entry is treated as
    absent (and tidied, so the next reader does not repeat the check).
    """
    state = read(service) or {}
    port = state.get("port")
    if not isinstance(port, int):
        return None
    pid = state.get("pid")
    if isinstance(pid, int) and not _pid_alive(pid):
        clear(service)
        return None
    return port


def base_url(service: str) -> str | None:
    port = port_of(service)
    return f"http://127.0.0.1:{port}" if port else None
