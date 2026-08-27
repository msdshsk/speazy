"""A managed llama-server process.

Both models in this tool run on llama.cpp -- the ASR model and, in polish mode,
a text model. They need the same things: start a server, wait until it answers,
know how much memory it is holding, and be reliably killed when the daemon
stops. That lifetime handling is the fiddly part (an orphaned server keeps
gigabytes resident with nothing driving it), so it lives here once.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import ASR_ROOT

LLAMA_ROOT = ASR_ROOT / "llama.cpp"


def find_binary(name: str = "llama-server", backend: str = "cpu") -> Path:
    root = LLAMA_ROOT / backend
    for cand in (root / f"{name}.exe", *root.rglob(f"{name}.exe"), *root.rglob(name)):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"{name} not found under {root}. "
        f"Run: uv run py scripts/fetch_llama_cpp.py --backend {backend}"
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """One llama-server instance, owned for the lifetime of this object."""

    def __init__(
        self,
        model: Path,
        *,
        backend: str = "cpu",
        mmproj: Path | None = None,
        threads: int = 8,
        ctx_size: int = 2048,
        extra_args: list[str] | None = None,
    ):
        self.model = Path(model)
        self.backend = backend
        self.mmproj = Path(mmproj) if mmproj else None
        self.threads = threads
        self.ctx_size = ctx_size
        self.extra_args = list(extra_args or [])
        self.port: int | None = None
        self._proc: subprocess.Popen | None = None
        # True when we are borrowing someone else's server; stop() must then be
        # a no-op, or one front end exiting would take transcription away from
        # every other one.
        self.attached = False

    # ---- lifetime -----------------------------------------------------

    def start(self, timeout: float = 300.0) -> None:
        if not self.model.exists():
            raise FileNotFoundError(f"weights missing: {self.model}")
        binary = find_binary("llama-server", self.backend)

        cmd = [
            str(binary),
            "-m", str(self.model),
            "--host", "127.0.0.1",
            "--port", str(_free_port() if self.port is None else self.port),
            "-t", str(self.threads),
            "-c", str(self.ctx_size),
        ]
        self.port = int(cmd[cmd.index("--port") + 1])
        if self.mmproj is not None:
            cmd += ["--mmproj", str(self.mmproj)]
        else:
            # Without this, llama-server tries to fetch a projector for models
            # that ship one, loading a gigabyte we have no use for in text mode.
            cmd += ["--no-mmproj"]
        cmd += self.extra_args

        # Its own process group: otherwise a console Ctrl+C reaches the server
        # first and kills it while the daemon is still running.
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self._wait_ready(timeout)

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self._proc.returncode}")
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError, TimeoutError):
                time.sleep(0.4)
        raise TimeoutError(f"llama-server did not become ready within {timeout:.0f}s")

    def attach(self, url: str) -> None:
        """Use a server that is already running at *url*."""
        self.port = int(url.rsplit(":", 1)[-1].rstrip("/"))
        self.attached = True
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                if r.status != 200:
                    raise RuntimeError(f"server at {url} is not healthy ({r.status})")
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise RuntimeError(f"no server at {url}: {exc}") from exc

    def stop(self) -> None:
        if self.attached:
            self.port = None
            self.attached = False
            return
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None
        self.port = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def resident_mb(self) -> float | None:
        if self.attached:
            from .server import resident_mb as shared_resident

            return shared_resident(self.port) if self.port else None
        if self._proc is None:
            return None
        try:
            import psutil

            proc = psutil.Process(self._proc.pid)
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                total += child.memory_info().rss
            return total / 1e6
        except Exception:
            return None

    # ---- inference ----------------------------------------------------

    def chat(
        self,
        content: list[dict] | str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout: float = 600.0,
    ) -> tuple[str, dict]:
        """One /v1/chat/completions round trip. Returns (text, usage)."""
        if self.port is None:
            raise RuntimeError("server is not running")

        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        payload = json.dumps(
            {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                raise RuntimeError(
                    f"llama-server rejected the request (ctx_size={self.ctx_size}). "
                    "The input is most likely past the context limit."
                ) from exc
            raise
        return body["choices"][0]["message"]["content"], body.get("usage", {})

    @staticmethod
    def audio_part(wav: Path) -> dict:
        return {
            "type": "input_audio",
            "input_audio": {
                "data": base64.b64encode(Path(wav).read_bytes()).decode("ascii"),
                "format": "wav",
            },
        }
