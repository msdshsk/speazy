"""Print what a model file actually is, straight from its header.

Model names mislead: Qwen3-ASR-0.6B is a 752M LLM plus a separate 188M audio
encoder, and gemma-4-E4B carries 7.5B parameters. The header is the only
record that does not round or rebrand, so docs/MODELS.md quotes this tool
rather than the model cards.

Handles both formats in use here: GGUF (llama.cpp) and the older ggml layout
that whisper.cpp uses for Whisper weights.

    uv run py scripts/gguf_info.py ~/models/qwen3-1.7b/*.gguf
    uv run py scripts/gguf_info.py ~/models/asr/ggml/*.bin
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

# GGUF value type tags -> struct format characters. 8 (string) and 9 (array)
# are variable-length and handled separately.
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

# whisper.cpp writes its hyperparameters as a flat run of int32 after the magic.
_WHISPER_FIELDS = [
    "n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer",
    "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype",
]

INTERESTING = (
    "general.architecture", "general.name", "general.size_label", "general.type",
    "general.file_type", "block_count", "embedding_length", "context_length",
    "feed_forward_length", "attention.head_count", "vocab_size",
    "clip.has_audio_encoder", "clip.has_vision_encoder", "clip.projector_type",
    "embedding_length_per_layer_input",
)


def read_gguf(f) -> tuple[int, dict]:
    def u32() -> int:
        return struct.unpack("<I", f.read(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", f.read(8))[0]

    def string() -> str:
        return f.read(u64()).decode("utf-8", "replace")

    def value(tag: int):
        if tag == 8:
            return string()
        if tag == 9:
            elem, count = u32(), u64()
            if elem == 8:
                head = [string() for _ in range(min(count, 3))]
                for _ in range(count - len(head)):
                    string()
                return head + (["..."] if count > 3 else [])
            f.read(struct.calcsize(_SCALAR[elem]) * count)
            return f"<{count} values>"
        fmt = _SCALAR[tag]
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

    u32()  # version
    tensors = u64()
    kv = {}
    for _ in range(u64()):
        key = string()
        kv[key] = value(u32())
    return tensors, kv


def describe(path: Path) -> None:
    size = path.stat().st_size / 1e9
    print(f"===== {path.name}  ({size:.2f} GB)")
    with path.open("rb") as f:
        magic = f.read(4)
        if magic == b"GGUF":
            tensors, kv = read_gguf(f)
            print(f"  format=gguf  tensors={tensors}  arch={kv.get('general.architecture', '?')}")
            for key, val in kv.items():
                if any(w in key for w in INTERESTING):
                    print(f"    {key} = {val}")
            return
        # whisper.cpp writes the magic little-endian, so it reads as "lmgg".
        if magic in (b"lmgg", b"ggml"):
            values = struct.unpack("<11i", f.read(4 * len(_WHISPER_FIELDS)))
            print("  format=ggml (whisper.cpp)")
            for key, val in zip(_WHISPER_FIELDS, values):
                print(f"    {key} = {val}")
            return
    print(f"  unrecognised magic: {magic!r}")


def main() -> int:
    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    for path in paths:
        if path.is_file():
            describe(path)
        else:
            print(f"===== {path}: not a file", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
