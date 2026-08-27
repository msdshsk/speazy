"""Qwen3-ASR backend (transformers).

The reason this model is in the comparison: biasing is a first-class input, not
a decoder hack. ``apply_transcription_request(prompt=...)`` takes a free-form
vocabulary string with a far larger budget than Whisper's 224-token
initial_prompt, so the whole glossary fits. If that keeps identifiers in ASCII
at the source, Layer B becomes a safety net instead of the main mechanism.

The cost is speed. This is an autoregressive LLM decoder on CPU with no
CTranslate2-style int8 path in transformers, so expect it to be the slowest
entry by some margin -- which is exactly what the RTF column is for.
"""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf

from ..config import EngineSpec, prepare_env
from .base import Bias, Engine, Result


class Qwen3AsrEngine(Engine):
    def __init__(self, spec: EngineSpec):
        self.key = spec.key
        self.spec = spec
        self.model = None
        self.processor = None
        opts = spec.options
        self.device = opts.get("device", "cpu")
        self.dtype = opts.get("dtype", "float32")
        self.language = opts.get("language", "Japanese")
        self.max_new_tokens = opts.get("max_new_tokens", 256)

    def load(self) -> None:
        prepare_env()
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        source = str(self.spec.path) if self.spec.path.exists() else self.spec.source
        self.processor = AutoProcessor.from_pretrained(source)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            source,
            dtype=getattr(torch, self.dtype),
        ).to(self.device)
        self.model.eval()

    def transcribe(self, wav: Path, bias: Bias | None = None) -> Result:
        assert self.model is not None and self.processor is not None, "call load() first"
        import torch

        seconds = sf.info(str(wav)).duration

        request: dict = {"audio": str(wav), "language": self.language}
        if bias and bias.enabled:
            # The model card's own phrasing for the biasing slot. A bare comma
            # list works better here than a full instruction sentence -- the
            # prompt is treated as vocabulary, not as an order to follow.
            terms = bias.terms or []
            request["prompt"] = "Vocabulary: " + ", ".join(terms) if terms else bias.prompt

        inputs = self.processor.apply_transcription_request(**request).to(
            self.model.device, self.model.dtype
        )

        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        elapsed = time.perf_counter() - start

        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        text = self.processor.decode(generated, return_format="transcription_only")[0]

        return Result(text=text.strip(), elapsed=elapsed, audio_seconds=seconds)

    def unload(self) -> None:
        self.model = None
        self.processor = None
