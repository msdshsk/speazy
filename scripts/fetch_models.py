"""Download ASR weights into the shared model root.

Weights go to ``~/models/asr/<name>`` rather than a cache inside the venv, so
the other tools on this machine can load the same files. Re-running is cheap:
snapshot_download skips what is already present.

    uv run py scripts/fetch_models.py            # everything in the registry
    uv run py scripts/fetch_models.py fw-turbo kotoba
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speazy.config import ASR_ROOT, ENGINES, EngineSpec, prepare_env  # noqa: E402


def _download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  GET {url}")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100.0, blocks * block_size * 100.0 / total)
            print(f"\r  {pct:5.1f}%  {total / 1e6:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    print()
    tmp.replace(dest)


def fetch(spec: EngineSpec) -> None:
    print(f"[{spec.key}] {spec.source}")
    if spec.kind == "whisper_cpp":
        _download_file(spec.source, spec.path)
        return

    if spec.kind == "llama_cpp":
        # Two files, not a whole repo: the decoder GGUF named by spec.local and
        # the mmproj holding the audio encoder. Pulling the snapshot would drag
        # down every other quantisation as well.
        from huggingface_hub import hf_hub_download

        for path in (spec.path, Path(spec.options["mmproj"])):
            hf_hub_download(
                repo_id=spec.source,
                filename=path.name,
                local_dir=str(path.parent),
            )
            print(f"  -> {path}")
        return

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=spec.source,
        local_dir=str(spec.path),
        # The CT2 repos ship both a .bin and a safetensors copy of the same
        # weights; pulling both doubles the download for nothing.
        ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "original/*"],
    )
    print(f"  -> {spec.path}")


def main() -> int:
    prepare_env()
    ASR_ROOT.mkdir(parents=True, exist_ok=True)

    keys = sys.argv[1:] or list(ENGINES)
    unknown = [k for k in keys if k not in ENGINES]
    if unknown:
        print(f"unknown engine(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"available: {', '.join(ENGINES)}", file=sys.stderr)
        return 2

    for key in keys:
        fetch(ENGINES[key])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
