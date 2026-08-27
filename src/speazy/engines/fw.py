"""faster-whisper (CTranslate2) backend.

Covers both CT2 checkpoints in the comparison -- Whisper large-v3-turbo and
kotoba-whisper-v2.0-faster -- since they differ only in weights and decoding
defaults.

On biasing: faster-whisper offers two slots and they are not equivalent.
``initial_prompt`` is prepended to the decoder context and is capped at 224
tokens, past which Whisper silently drops the rest -- a 189-term glossary blows
straight through that. ``hotwords`` exists precisely for keyword steering and
is the default here; ``initial_prompt`` is kept selectable so the benchmark can
show the difference rather than assert it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import EngineSpec, prepare_env
from .base import Bias, Engine, Result

SAMPLE_RATE = 16000


def read_audio(wav: Path) -> tuple[np.ndarray, float]:
    """Load mono float32 at 16 kHz, straight from the file.

    All fixtures are already 16 kHz mono, so this stays a plain read and the
    project needs neither ffmpeg nor a resampler on the critical path.
    """
    data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{wav.name}: expected {SAMPLE_RATE} Hz, got {sr}")
    return data, len(data) / sr


class FasterWhisperEngine(Engine):
    def __init__(self, spec: EngineSpec):
        self.key = spec.key
        self.spec = spec
        self.model = None
        opts = spec.options
        self.language = opts.get("language", "ja")
        self.compute_type = opts.get("compute_type", "int8")
        self.device = opts.get("device", "cpu")
        self.beam_size = opts.get("beam_size", 5)
        # "hotwords" | "initial_prompt" | "both" | "none"
        self.bias_mode = opts.get("bias_mode", "hotwords")

    def load(self) -> None:
        prepare_env()
        from faster_whisper import WhisperModel

        source = str(self.spec.path) if self.spec.path.exists() else self.spec.source
        self.model = WhisperModel(
            source,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.spec.options.get("cpu_threads", 0),  # 0 = ctranslate2 default
        )

    def transcribe(self, wav: Path, bias: Bias | None = None) -> Result:
        assert self.model is not None, "call load() first"
        audio, seconds = read_audio(wav)

        kwargs: dict = {
            "language": self.language,
            "beam_size": self.beam_size,
            # Distil/turbo decoders drift badly when fed their own prior output
            # on short, unrelated clips.
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        if bias and bias.enabled and self.bias_mode != "none":
            if self.bias_mode in ("hotwords", "both") and bias.terms:
                kwargs["hotwords"] = " ".join(bias.terms)
            if self.bias_mode in ("initial_prompt", "both") and bias.prompt:
                kwargs["initial_prompt"] = bias.prompt

        start = time.perf_counter()
        segments, info = self.model.transcribe(audio, **kwargs)
        # transcribe() is lazy; the work happens while the generator drains.
        text = "".join(seg.text for seg in segments).strip()
        elapsed = time.perf_counter() - start

        return Result(
            text=text,
            elapsed=elapsed,
            audio_seconds=seconds,
            extra={"language": info.language, "lang_prob": round(info.language_probability, 3)},
        )

    def unload(self) -> None:
        self.model = None
