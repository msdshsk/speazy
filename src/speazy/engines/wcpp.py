"""whisper.cpp backend, driven as a subprocess.

This is the only candidate that needs no Python at inference time, which is why
it is in the comparison at all: if its accuracy holds up, the shipping daemon
can be a native binary plus a thin hotkey layer instead of a torch install.

Two consequences of being a subprocess:

* Biasing is prompt-only. whisper-cli exposes ``--prompt`` (Whisper's
  initial_prompt) but has no hotword slot, so Layer A is weaker here than on
  faster-whisper.
* Wall-clock around the process would count interpreter startup and a fresh
  model load on every clip. We parse whisper.cpp's own timing report instead and
  subtract load time, so the RTF column stays comparable with the in-process
  engines.
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import soundfile as sf

from ..config import ASR_ROOT, EngineSpec
from .base import Bias, Engine, Result

# whisper.cpp writes its timing report to stderr.
_LOAD_MS = re.compile(r"load time\s*=\s*([\d.]+)\s*ms")
_TOTAL_MS = re.compile(r"total time\s*=\s*([\d.]+)\s*ms")

BIN_DIR = ASR_ROOT / "whisper.cpp"
# The Windows release zip nests everything under Release/; other platforms put
# the binary at the top level. rglob below covers both.
BIN_NAMES = ("whisper-cli.exe", "whisper-cli", "main.exe", "main")


def find_binary(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"whisper.cpp binary not found: {p}")
    for name in BIN_NAMES:
        for cand in (BIN_DIR / name, *BIN_DIR.rglob(name)):
            if cand.exists():
                return cand
    raise FileNotFoundError(
        f"no whisper.cpp binary under {BIN_DIR}. "
        "Run: uv run py scripts/fetch_whisper_cpp.py"
    )


class WhisperCppEngine(Engine):
    def __init__(self, spec: EngineSpec):
        self.key = spec.key
        self.spec = spec
        self.binary: Path | None = None
        opts = spec.options
        self.threads = opts.get("n_threads", 8)
        self.language = opts.get("language", "ja")
        # The transcript process is short-lived, so its memory has to be
        # sampled while it runs; there is nothing left to measure afterwards.
        self._peak_child_mb = 0.0

    def load(self) -> None:
        self.binary = find_binary(self.spec.options.get("binary"))
        if not self.spec.path.exists():
            raise FileNotFoundError(
                f"weights missing: {self.spec.path}. "
                f"Run: uv run py scripts/fetch_models.py {self.key}"
            )

    def resident_mb(self) -> float | None:
        """Peak RSS seen in the whisper-cli process, across every clip so far.

        Note this is a *transient* peak, not a steady resident cost: the
        process exits between utterances. Running whisper.cpp resident would
        mean whisper-server instead.
        """
        return self._peak_child_mb or None

    @staticmethod
    def _run_watched(cmd: list[str]) -> tuple[subprocess.CompletedProcess, float]:
        """Run *cmd*, sampling the child's RSS while it works."""
        import threading

        peak = 0.0
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace",
        )

        def sample() -> None:
            nonlocal peak
            try:
                import psutil

                p = psutil.Process(proc.pid)
                while proc.poll() is None:
                    peak = max(peak, p.memory_info().rss / 1e6)
                    time.sleep(0.2)
            except Exception:
                pass  # the process can vanish mid-sample; the number is advisory

        watcher = threading.Thread(target=sample, daemon=True)
        watcher.start()
        out, err = proc.communicate()
        watcher.join(timeout=1.0)
        done = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        return done, peak

    def transcribe(self, wav: Path, bias: Bias | None = None) -> Result:
        assert self.binary is not None, "call load() first"
        seconds = sf.info(str(wav)).duration

        cmd = [
            str(self.binary),
            "-m", str(self.spec.path),
            "-f", str(wav),
            "-l", self.language,
            "-t", str(self.threads),
            "-nt",  # no timestamps in the transcript
            # Deliberately no --no-prints: it would also suppress the timing
            # report we parse below. whisper.cpp already keeps the transcript on
            # stdout and everything else on stderr.
        ]
        if bias and bias.prompt:
            cmd += ["--prompt", bias.prompt]

        wall = time.perf_counter()
        proc, peak = self._run_watched(cmd)
        wall = time.perf_counter() - wall
        self._peak_child_mb = max(self._peak_child_mb, peak)
        if proc.returncode != 0:
            raise RuntimeError(f"whisper-cli failed ({proc.returncode}): {proc.stderr[-500:]}")

        # Prefer whisper.cpp's own accounting; fall back to wall clock.
        load_m = _LOAD_MS.search(proc.stderr)
        total_m = _TOTAL_MS.search(proc.stderr)
        if load_m and total_m:
            elapsed = (float(total_m.group(1)) - float(load_m.group(1))) / 1000.0
        else:
            elapsed = wall

        text = " ".join(line.strip() for line in proc.stdout.splitlines() if line.strip())
        return Result(
            text=text.strip(),
            elapsed=elapsed,
            audio_seconds=seconds,
            extra={"wall_s": round(wall, 3), "binary": self.binary.name},
        )
