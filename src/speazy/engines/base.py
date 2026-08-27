"""Common surface every ASR backend exposes to the benchmark and the daemon."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Bias:
    """Layer A input: what the engine should be steered towards.

    Engines take this in different shapes -- Whisper has a 224-token
    ``initial_prompt`` and a separate ``hotwords`` slot, Qwen3-ASR takes a
    free-form ``context`` string of up to 10k tokens. Each adapter picks the
    fields it can use and ignores the rest, so callers build one Bias and hand
    it to everybody.
    """

    terms: list[str] = field(default_factory=list)
    prompt: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.terms or self.prompt)


@dataclass
class Result:
    text: str
    # Seconds of wall clock spent inside transcribe(), decode only.
    elapsed: float
    audio_seconds: float
    extra: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        """Real-time factor: <1 means faster than the audio plays."""
        return self.elapsed / self.audio_seconds if self.audio_seconds else float("nan")


class Engine(abc.ABC):
    """One ASR backend, loaded once and reused across the whole run."""

    key: str

    @abc.abstractmethod
    def load(self) -> None:
        """Bring weights into memory. Separate from __init__ so the benchmark
        can time and measure it without counting it as decode cost."""

    @abc.abstractmethod
    def transcribe(self, wav: Path, bias: Bias | None = None) -> Result: ...

    def unload(self) -> None:
        """Release weights. Default is to let refcounting handle it."""

    def resident_mb(self) -> float | None:
        """Weights held outside this process, in MB, or None if in-process.

        Engines that shell out to a native binary keep their weights in another
        process, where the benchmark's own RSS measurement cannot see them --
        and resident memory is exactly what decides whether a model can sit in
        the tray all day. Those backends report it themselves.
        """
        return None

    def __enter__(self) -> "Engine":
        self.load()
        return self

    def __exit__(self, *exc) -> None:
        self.unload()
