"""Engine registry.

Backends are imported lazily: the optional dependency groups mean a slim
install has faster-whisper but not torch, and importing this package must not
demand every extra at once.
"""

from __future__ import annotations

from ..config import EngineSpec
from .base import Bias, Engine, Result

__all__ = ["Bias", "Engine", "Result", "build"]


def build(spec: EngineSpec, url: str | None = None) -> Engine:
    """*url* attaches to an already-running llama-server (llama_cpp kind only)."""
    if spec.kind == "faster_whisper":
        from .fw import FasterWhisperEngine

        return FasterWhisperEngine(spec)
    if spec.kind == "qwen3_asr":
        from .qwen import Qwen3AsrEngine

        return Qwen3AsrEngine(spec)
    if spec.kind == "whisper_cpp":
        from .wcpp import WhisperCppEngine

        return WhisperCppEngine(spec)
    if spec.kind == "llama_cpp":
        from .llamacpp import LlamaCppEngine

        return LlamaCppEngine(spec, url=url)
    raise ValueError(f"unknown engine kind: {spec.kind}")
