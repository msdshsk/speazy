"""Qwen3-ASR on llama.cpp -- the Python-free inference path.

Weights are GGUF: the decoder in one file, the audio encoder in an mmproj file
beside it. Q8_0 is the sweet spot; the publisher's LibriSpeech numbers put it at
the same WER as bf16 (2.11) for roughly half the memory.

The model runs in a llama-server held resident, not a CLI per utterance -- a
CLI would reload a gigabyte of weights every time you press the key. Server
lifetime handling lives in ``llama_server``, shared with polish mode.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import soundfile as sf

from ..config import EngineSpec
from ..llama_server import LlamaServer
from .base import Bias, Engine, Result

# Qwen3-ASR emits a language tag and a marker before the transcript:
#   language Japanese<asr_text>....
_ASR_PREFIX = re.compile(r"^\s*language\s+\S+\s*<asr_text>\s*", re.I)


def strip_asr_markers(text: str) -> str:
    return _ASR_PREFIX.sub("", text).strip()


class LlamaCppEngine(Engine):
    def __init__(self, spec: EngineSpec, url: str | None = None):
        """*url* attaches to a server someone else is running.

        The benchmark wants a private server it can start and stop; the daemon
        wants to share the machine-wide one. Both go through the same class.
        """
        self.key = spec.key
        self.spec = spec
        self.url = url
        opts = spec.options
        self.max_tokens = opts.get("max_tokens", 256)
        self.server = LlamaServer(
            spec.path,
            backend=opts.get("backend", "cpu"),
            mmproj=Path(opts["mmproj"]) if "mmproj" in opts else None,
            threads=opts.get("n_threads", 8),
            ctx_size=opts.get("ctx_size", 2048),
            extra_args=opts.get("extra_args"),
        )

    def load(self) -> None:
        if self.url is not None:
            self.server.attach(self.url)
            return
        if self.server.mmproj is None or not self.server.mmproj.exists():
            raise FileNotFoundError(
                f"mmproj missing: {self.server.mmproj}. The audio encoder lives in a "
                "separate GGUF; without it the model cannot hear anything."
            )
        self.server.start()

    def unload(self) -> None:
        self.server.stop()

    def resident_mb(self) -> float | None:
        return self.server.resident_mb()

    def transcribe(self, wav: Path, bias: Bias | None = None) -> Result:
        seconds = sf.info(str(wav)).duration
        # Qwen3-ASR treats the text part as a vocabulary hint, not an
        # instruction, so a bare comma list beats a full sentence.
        hint = (
            "Vocabulary: " + ", ".join(bias.terms)
            if bias and bias.terms
            else "Transcribe the audio."
        )
        content = [self.server.audio_part(wav), {"type": "text", "text": hint}]

        start = time.perf_counter()
        raw, usage = self.server.chat(content, max_tokens=self.max_tokens)
        elapsed = time.perf_counter() - start

        return Result(
            text=strip_asr_markers(raw),
            elapsed=elapsed,
            audio_seconds=seconds,
            extra={
                "backend": self.server.backend,
                "raw": raw[:120],
                "completion_tokens": usage.get("completion_tokens"),
            },
        )
