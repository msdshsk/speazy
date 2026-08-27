"""Fetch a prebuilt whisper.cpp binary into the shared model root.

Defaults to the OpenBLAS x64 build -- the fastest CPU binary the project ships
prebuilt for Windows. Note what is *not* here: the upstream release has no
Vulkan asset, so running the encoder on this machine's Arc iGPU means building
whisper.cpp locally with cmake + Visual Studio Build Tools. See README.

    uv run py scripts/fetch_whisper_cpp.py
    uv run py scripts/fetch_whisper_cpp.py --asset whisper-bin-x64.zip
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

from speazy.engines.wcpp import BIN_DIR  # noqa: E402

RELEASES = "https://api.github.com/repos/ggml-org/whisper.cpp/releases/latest"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset", default="whisper-blas-bin-x64.zip")
    ap.add_argument("--dest", type=Path, default=BIN_DIR)
    args = ap.parse_args()

    req = urllib.request.Request(RELEASES, headers={"User-Agent": "speazy"})
    release = json.load(urllib.request.urlopen(req, timeout=60))
    asset = next((a for a in release["assets"] if a["name"] == args.asset), None)
    if asset is None:
        names = ", ".join(a["name"] for a in release["assets"])
        print(f"asset {args.asset!r} not in {release['tag_name']}. Available: {names}", file=sys.stderr)
        return 2

    print(f"{release['tag_name']} / {asset['name']} ({asset['size'] / 1e6:.1f} MB)")
    blob = urllib.request.urlopen(asset["browser_download_url"], timeout=600).read()

    args.dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(args.dest)

    exes = sorted(p.name for p in args.dest.rglob("*.exe"))
    print(f"extracted to {args.dest}")
    print(f"  binaries: {', '.join(exes) or '(none found)'}")
    (args.dest / "VERSION").write_text(f"{release['tag_name']} {asset['name']}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
