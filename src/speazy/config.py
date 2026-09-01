"""Paths and engine registry.

Models live outside the repo, under a shared user-level root, so other tools on
this machine can point at the same weights instead of each keeping a private
copy. ``~/models`` already holds a GGUF model here, so we extend that layout
rather than inventing a second convention.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# A frozen build has no repo. PyInstaller unpacks the package into a temporary
# directory (onefile) or an ``_internal`` folder beside the executable
# (onedir), so walking up from ``__file__`` lands in the install directory
# rather than in a checkout that is not there.
FROZEN = bool(getattr(sys, "frozen", False))

# Shared model root. Override with CODING_VOICE_MODELS to relocate everything.
MODEL_ROOT = Path(os.environ.get("CODING_VOICE_MODELS") or (Path.home() / "models"))
ASR_ROOT = MODEL_ROOT / "asr"
# Hugging Face downloads land here too, so `huggingface-cli download` and this
# project share one cache instead of filling both ~/.cache and ~/models.
HF_HOME = MODEL_ROOT / "hf"

REPO_ROOT = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
RESULTS_DIR = REPO_ROOT / "results"

# Runtime state (which server is on which port) lives outside the repo:
# the server is shared between tools, so its record cannot belong to one
# checkout.
STATE_DIR = Path(os.environ.get("CODING_VOICE_STATE") or (Path.home() / ".speazy"))

# Files the user edits, and files we append to. In a checkout that is the repo,
# so ``logs/`` and ``data/vocabulary.yaml`` stay where the README says they
# are. A frozen build may sit under Program Files -- unwritable -- and is
# replaced wholesale on upgrade, so its writable files belong beside the state.
USER_ROOT = STATE_DIR if FROZEN else REPO_ROOT


def user_data_file(name: str) -> Path:
    """A writable copy of ``data/<name>``, seeded from the bundled one.

    Only does anything on a frozen build: in a checkout the two paths are the
    same file, and copying it onto itself would be a way to lose it.
    """
    target = USER_ROOT / "data" / name
    if not target.exists():
        source = DATA_DIR / name
        if source.is_file() and source != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    return target


def describe() -> dict:
    """Every path the setup screen needs, as plain strings.

    The shell has to know where the model and the llama.cpp binary go before
    either exists, and it cannot ask a service that will not start until they
    do. The alternative -- restating this layout in Rust -- means two copies of
    the same convention drifting apart in silence, and the failure mode is
    downloading a gigabyte into a directory nothing reads. So the shell runs
    `spz-api --paths` and is told.
    """
    spec = ENGINES[DEFAULT_ENGINE]
    return {
        "engine": spec.key,
        "model_root": str(MODEL_ROOT),
        "asr_root": str(ASR_ROOT),
        "state_dir": str(STATE_DIR),
        "user_root": str(USER_ROOT),
        # Backend is fixed to cpu: measured, the Vulkan build is slower here,
        # so there is nothing for the user to choose between.
        "llama_dir": str(ASR_ROOT / "llama.cpp" / spec.options.get("backend", "cpu")),
        "model": str(spec.path),
        "mmproj": str(spec.options["mmproj"]),
    }


def prepare_env() -> None:
    """Point the HF libraries at the shared cache before they are imported."""
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@dataclass(frozen=True)
class EngineSpec:
    """One row of the comparison table."""

    key: str
    kind: str  # faster_whisper | qwen3_asr | whisper_cpp
    # Hugging Face repo id, or a URL for single-file GGML weights.
    source: str
    # Where the weights end up under ASR_ROOT.
    local: str
    notes: str = ""
    # Kind-specific knobs (compute_type, device, n_threads, ...).
    options: dict = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return ASR_ROOT / self.local


GGML_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

ENGINES: dict[str, EngineSpec] = {
    "fw-turbo": EngineSpec(
        key="fw-turbo",
        kind="faster_whisper",
        # Systran publishes large-v3 but not the turbo CT2 conversion; deepdml's
        # is the widely-used one.
        source="deepdml/faster-whisper-large-v3-turbo-ct2",
        local="faster-whisper-large-v3-turbo",
        notes="Baseline. Best term recall measured, but RTF 2.4 is not interactive.",
        options={
            "compute_type": "int8",
            "device": "cpu",
            # Measured: hotwords make Whisper emit half-anglicised spellings
            # ("Posgre", "Pretia", "tomr") that are neither correct ASCII nor
            # katakana, so Layer B can no longer repair them. Term recall goes
            # 91% (Layer B alone) -> 85% (both). Bias off is strictly better here.
            "bias_mode": "none",
        },
    ),
    "kotoba": EngineSpec(
        key="kotoba",
        kind="faster_whisper",
        source="kotoba-tech/kotoba-whisper-v2.0-faster",
        local="kotoba-whisper-v2.0-faster",
        notes="Japanese-distilled Whisper. Layer A breaks it -- see bias_mode.",
        options={
            "compute_type": "int8",
            "device": "cpu",
            "language": "ja",
            # Measured: with hotwords set, this model returns an empty string on
            # every clip (CER 1.00, term recall 0%). Distil checkpoints keep only
            # two decoder layers and cannot absorb prompt conditioning, so Layer
            # A is disabled here rather than left as a trap.
            "bias_mode": "none",
        },
    ),
    "qwen3-asr": EngineSpec(
        key="qwen3-asr",
        kind="qwen3_asr",
        source="Qwen/Qwen3-ASR-0.6B-hf",
        local="qwen3-asr-0.6b",
        notes="Native context biasing -- the glossary goes in as a prompt.",
        options={"device": "cpu", "dtype": "float32"},
    ),
    # The Python-free path. Same model as qwen3-asr, but Q8_0 GGUF on a native
    # server -- roughly a third of the resident memory, and the publisher's
    # LibriSpeech WER for Q8_0 matches bf16 (2.11), so the quantisation is free.
    "qwen-gguf": EngineSpec(
        key="qwen-gguf",
        kind="llama_cpp",
        source="unslothai/Qwen3-ASR-0.6B-GGUF",
        local="qwen3-asr-0.6b-gguf/Qwen3-ASR-0.6B-Q8_0.gguf",
        notes="Qwen3-ASR Q8_0 on llama-server. No Python at inference time.",
        options={
            "backend": "cpu",
            "n_threads": 8,
            # Resident memory scales with the KV cache, and dictation never
            # needs a long context: measured 953 MB at 512, 1121 MB at 2048,
            # 1345 MB at 4096. 2048 holds the vocabulary prompt (~200 tokens)
            # plus roughly two minutes of audio, which is far more than one
            # utterance, while staying inside a 2 GB resident budget.
            "ctx_size": 2048,
            "mmproj": str(
                ASR_ROOT / "qwen3-asr-0.6b-gguf" / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
            ),
        },
    ),
    # Same weights through the Vulkan build, to answer whether the Arc iGPU is
    # worth using. -ngl 99 pushes every layer onto the GPU.
    "qwen-gguf-vulkan": EngineSpec(
        key="qwen-gguf-vulkan",
        kind="llama_cpp",
        source="unslothai/Qwen3-ASR-0.6B-GGUF",
        local="qwen3-asr-0.6b-gguf/Qwen3-ASR-0.6B-Q8_0.gguf",
        notes="Same Q8_0 weights, offloaded to the Arc iGPU via Vulkan.",
        options={
            "backend": "vulkan",
            "n_threads": 8,
            "extra_args": ["-ngl", "99"],
            "mmproj": str(
                ASR_ROOT / "qwen3-asr-0.6b-gguf" / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
            ),
        },
    ),
    "wcpp-turbo": EngineSpec(
        key="wcpp-turbo",
        kind="whisper_cpp",
        source=f"{GGML_BASE}/ggml-large-v3-turbo-q5_0.bin",
        local="ggml/ggml-large-v3-turbo-q5_0.bin",
        notes="No Python at inference time. Vulkan build can use the Arc iGPU.",
        options={"n_threads": 8},
    ),
}


# What everything defaults to. Lives here rather than in server.py because the
# setup screen needs to know which engine's files to fetch, and config is the
# layer both of them already import.
DEFAULT_ENGINE = "qwen-gguf"


@dataclass(frozen=True)
class PolishSpec:
    """A text model for polish mode, held resident beside the ASR model."""

    key: str
    local: str
    notes: str = ""
    options: dict = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return MODEL_ROOT / self.local


POLISH_MODELS: dict[str, PolishSpec] = {
    # Small enough that the wait might stay under the value of speaking. Qwen3
    # is a thinking model, so reasoning is turned off explicitly: a <think>
    # block before every answer would multiply the tokens generated, and this
    # task needs no deliberation.
    "qwen3-1.7b": PolishSpec(
        key="qwen3-1.7b",
        local="qwen3-1.7b/Qwen3-1.7B-Q8_0.gguf",
        notes="1.7B Q8_0. Thinking disabled.",
        options={"ctx_size": 4096, "threads": 8, "extra_args": ["--reasoning", "off"]},
    ),
    # Japanese-specialised but answers as an assistant rather than editing the
    # text ("了解しました。…変更します"), and emits a literal </s>. Kept only so
    # the benchmark can show why it was rejected.
    "sarashina2.2-3b": PolishSpec(
        key="sarashina2.2-3b",
        local="sarashina2.2-3b/sarashina2.2-3b-instruct-v0.1-Q4_K_M.gguf",
        notes="3B Q4_K_M. Behaves as an assistant, not a proofreader.",
        options={"ctx_size": 4096, "threads": 8},
    ),
    # The pick if polish mode is wanted at all: 98% on the intent rubric with the
    # conservative prompt, 3.2 s median. The 2507 Instruct variant is
    # non-thinking by design, so it needs no flag. ctx 1024 rather than 4096
    # because dictation is short and it saves ~430 MB (measured 4289 MB idle at
    # 1024, 4721 MB at 4096).
    "qwen3-4b-instruct": PolishSpec(
        key="qwen3-4b-instruct",
        local="qwen3-4b-instruct/Qwen3-4B-Instruct-2507.Q4_K_M.gguf",
        notes="4B Q4_K_M. Best intent score per second; still 4.3 GB resident.",
        options={"ctx_size": 1024, "threads": 8},
    ),
    # Ternary (1.58-bit) Qwen3-8B from PrismML: 8.19B parameters in 2.18 GB,
    # because every weight is {-1, 0, +1} with one FP16 scale per 128. The
    # interesting property for this project is not the size but the bandwidth --
    # the measured bottleneck for polish was bytes-streamed-per-token, and this
    # is 8B-class capability at less than half of gemma-4-e4b's 5.13 GB.
    #
    # The catch: Q2_0 is not in mainline llama.cpp, so this needs PrismML's fork
    # (backend "prism"). Their notes list CPU kernels for NEON and "generic" --
    # no mention of an AVX2 path -- so on x86 the arithmetic may not be as cheap
    # as the file size suggests. That is what the benchmark is for.
    "bonsai-8b": PolishSpec(
        key="bonsai-8b",
        local="ternary-bonsai-8b/Ternary-Bonsai-8B-Q2_0.gguf",
        notes="Ternary Qwen3-8B, 2.18 GB. Needs the prism fork for Q2_0.",
        options={"ctx_size": 2048, "threads": 8, "backend": "prism"},
    ),
    # Was already on this machine, which is why it was tried first. Measured
    # here: 4.8 GB resident and 2.4-5.5 tokens/sec on 8 CPU threads, i.e. 13-44 s
    # to clean one utterance -- longer than the transcription it follows. Kept
    # as the quality reference, never as a default.
    "gemma-4-e4b": PolishSpec(
        key="gemma-4-e4b",
        local="gemma-4-e4b/gemma-4-E4B-it-UD-Q4_K_XL.gguf",
        notes="Best quality available locally, but too slow for interactive use.",
        options={"ctx_size": 4096, "threads": 8},
    ),
}
