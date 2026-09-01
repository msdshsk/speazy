"""The transcription server, as a shared service rather than a child process.

The model costs ~1.2 GB and 1.7 s to load. If every front end owned its own
copy, running the dictation daemon and a KurokoMDI panel at once would mean two
copies of the same weights. So the server runs on a fixed port, and anything
that wants transcription attaches to it -- this daemon, another tool, a shell
script with curl.

Lifetime follows from that: whoever starts the server does not own it. The
daemon starts one if none is running and leaves it up on exit, because the next
front end will want it. ``spz-server stop`` is the way to take it down.

    spz-server status
    spz-server start
    spz-server stop
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import discovery
from .config import DEFAULT_ENGINE, ENGINES, EngineSpec
from .llama_server import find_binary

SERVICE = discovery.MODEL_SERVICE
# DEFAULT_ENGINE moved to config (the setup screen needs it too) but is still
# imported above, so `server.DEFAULT_ENGINE` keeps working for existing callers.


def resolve_port(port: int | None = None) -> int | None:
    """The port the recorded server is on. None when nothing is recorded.

    Deliberately does not fall back to picking a new port: this is a lookup,
    and inventing a number here would hand a different one to every caller.
    Allocation happens once, inside start().
    """
    return port if port is not None else discovery.port_of(SERVICE)


def base_url(port: int | None = None) -> str | None:
    resolved = resolve_port(port)
    return f"http://127.0.0.1:{resolved}" if resolved else None


def is_running(port: int | None = None, timeout: float = 2.0) -> bool:
    known = discovery.port_of(SERVICE) if port is None else port
    if known is None:
        return False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{known}/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def wait_ready(port: int, timeout: float = 300.0, proc: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        if is_running(port):
            return
        time.sleep(0.4)
    raise TimeoutError(f"llama-server did not become ready within {timeout:.0f}s")


def start(
    engine: str = DEFAULT_ENGINE,
    port: int | None = None,
    *,
    detached: bool = True,
    timeout: float = 300.0,
) -> int:
    """Start the server if it is not already up. Returns its pid."""
    if is_running(port):
        existing = discovery.read(SERVICE) or {}
        return int(existing.get("pid", 0))
    port = port if port is not None else discovery.pick_port(SERVICE)

    spec: EngineSpec = ENGINES[engine]
    if not spec.path.exists():
        raise FileNotFoundError(
            f"weights missing: {spec.path}. Run: uv run py scripts/fetch_models.py {engine}"
        )
    opts = spec.options
    mmproj = Path(opts["mmproj"]) if "mmproj" in opts else None
    if mmproj is not None and not mmproj.exists():
        raise FileNotFoundError(f"mmproj missing: {mmproj}")

    cmd = [
        str(find_binary("llama-server", opts.get("backend", "cpu"))),
        "-m", str(spec.path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(opts.get("n_threads", 8)),
        "-c", str(opts.get("ctx_size", 2048)),
    ]
    cmd += ["--mmproj", str(mmproj)] if mmproj else ["--no-mmproj"]
    cmd += list(opts.get("extra_args", []))

    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    if detached:
        # Outlive the process that started it, and detach from its console so a
        # Ctrl+C there does not reach the server.
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags)
    wait_ready(port, timeout, None if detached else proc)

    discovery.write(SERVICE, port, pid=proc.pid, engine=engine, detached=detached)
    return proc.pid


def read_state(port: int | None = None) -> dict | None:
    return discovery.read(SERVICE)


def stop(port: int | None = None) -> bool:
    """Terminate the server we recorded for this port."""
    state = read_state(port)
    if state is None:
        return False
    try:
        import psutil

        proc = psutil.Process(int(state["pid"]))
        # Guard against the pid having been recycled by something unrelated.
        if "llama-server" not in proc.name():
            discovery.clear(SERVICE)
            return False
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except psutil.TimeoutExpired:
            proc.kill()
    except Exception:
        return False
    finally:
        discovery.clear(SERVICE)
    return True


def resident_mb(port: int | None = None) -> float | None:
    state = read_state()
    if state is None:
        return None
    try:
        import psutil

        proc = psutil.Process(int(state["pid"]))
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            total += child.memory_info().rss
        return total / 1e6
    except Exception:
        return None


def main() -> int:
    p = argparse.ArgumentParser(prog="spz-server", description=__doc__)
    p.add_argument("action", choices=["start", "stop", "status", "restart"])
    p.add_argument("--engine", default=DEFAULT_ENGINE, choices=list(ENGINES))
    p.add_argument("--port", type=int, default=None,
                   help="既定は初回起動時に決めたポート（~/.speazy/model-server.json）")
    p.add_argument("--foreground", action="store_true", help="do not detach; dies with this shell")
    args = p.parse_args()

    if args.action in ("stop", "restart"):
        print("stopped" if stop(args.port) else "not running (or not started by spz-server)")
        if args.action == "stop":
            return 0

    if args.action in ("start", "restart"):
        if is_running(args.port):
            print(f"already running on {base_url(args.port)}")
            return 0
        t0 = time.perf_counter()
        pid = start(args.engine, args.port, detached=not args.foreground)
        mb = resident_mb(args.port) or 0
        print(f"started {args.engine} pid={pid} on {base_url(args.port)} "
              f"in {time.perf_counter() - t0:.1f}s ({mb:.0f} MB)")
        if args.foreground:
            print("foreground mode: ctrl+c to stop")
            try:
                while is_running(args.port):
                    time.sleep(1)
            except KeyboardInterrupt:
                stop(args.port)
        return 0

    # status
    up = is_running(args.port)
    state = read_state(args.port) or {}
    print(f"{base_url(args.port) or '(未起動)'}: {'up' if up else 'down'}")
    if up:
        print(f"  engine={state.get('engine', '?')}  pid={state.get('pid', '?')}  "
              f"resident={resident_mb(args.port) or 0:.0f} MB")
        if not state:
            print("  (started outside spz-server; stop it yourself)")
    return 0 if up else 1


if __name__ == "__main__":
    sys.exit(main())
