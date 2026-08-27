"""Fetch prebuilt llama.cpp binaries into the shared model root.

llama.cpp runs Qwen3-ASR through its multimodal path (llama-mtmd-cli): the LLM
weights in one GGUF, the audio encoder in an mmproj GGUF beside it. That is the
Python-free route -- inference becomes a native binary, and the Q8_0 quant cuts
resident memory to roughly a third of the transformers float32 load.

Unlike whisper.cpp, the llama.cpp release *does* ship Windows GPU builds, so
the Arc iGPU is reachable without a local toolchain:

    cpu       plain CPU, the baseline
    vulkan    Arc iGPU via Vulkan
    openvino  Intel CPU/GPU/NPU via OpenVINO

The latest tag is a rolling nightly with no binaries; we walk back to the most
recent build tag that actually has assets.

    uv run py scripts/fetch_llama_cpp.py                  # cpu
    uv run py scripts/fetch_llama_cpp.py --backend vulkan
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speazy.config import ASR_ROOT  # noqa: E402

UPSTREAM = "ggml-org/llama.cpp"
# PrismML's fork carries the Q2_0 ternary kernels that Bonsai needs; the format
# is not in mainline yet. Their releases ship a prebuilt Windows x64 CPU binary,
# so trying it costs a download rather than a toolchain.
PRISM = "PrismML-Eng/llama.cpp"
RELEASES = "https://api.github.com/repos/{repo}/releases?per_page=10"

# Substring that identifies each backend's Windows x64 asset.
# backend -> (repo, asset substring). The prism entries are the same binaries
# built from the fork, kept under their own name so both can be installed.
BACKENDS = {
    "cpu": (UPSTREAM, "bin-win-cpu-x64"),
    "vulkan": (UPSTREAM, "bin-win-vulkan-x64"),
    "openvino": (UPSTREAM, "bin-win-openvino"),
    "sycl": (UPSTREAM, "bin-win-sycl-x64"),
    "prism": (PRISM, "llama-bin-win-cpu-x64"),
    "prism-vulkan": (PRISM, "llama-bin-win-vulkan-x64"),
}


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "speazy"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="cpu", choices=list(BACKENDS))
    ap.add_argument("--dest", type=Path, default=None)
    args = ap.parse_args()

    repo, needle = BACKENDS[args.backend]
    releases = json.loads(_get(RELEASES.format(repo=repo)))

    for release in releases:
        asset = next((a for a in release["assets"] if needle in a["name"]), None)
        if asset:
            break
    else:
        tags = ", ".join(r["tag_name"] for r in releases)
        print(f"no {needle} asset in any of: {tags}", file=sys.stderr)
        return 2

    dest = args.dest or (ASR_ROOT / "llama.cpp" / args.backend)
    print(f"{repo} {release['tag_name']} / {asset['name']} ({asset['size'] / 1e6:.1f} MB)")

    blob = _get(asset["browser_download_url"], timeout=900)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(dest)

    exes = sorted(p.name for p in dest.rglob("*.exe"))
    print(f"extracted to {dest}")
    mtmd = [e for e in exes if "mtmd" in e]
    print(f"  multimodal CLI: {', '.join(mtmd) or '(NOT FOUND -- check the asset)'}")
    (dest / "VERSION").write_text(f"{release['tag_name']} {asset['name']}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
