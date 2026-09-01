# -*- mode: python ; coding: utf-8 -*-
"""Freeze spz-api into a directory that can ship as a Tauri sidecar.

The shell can already start the service, but only as `uv run spz-api` inside a
checkout -- two prerequisites (uv on PATH, the repo on disk) that an installer
cannot assume. A frozen build carries the interpreter and, more to the point,
the native pieces: PortAudio for capture and libsndfile for WAV.

    uv run --group packaging pyinstaller packaging/spz-api.spec
    dist/spz-api/spz-api.exe --selftest

onedir rather than onefile: onefile unpacks ~90 MB into a temp directory on
every launch, and a tray app starts and stops this process repeatedly.

No hiddenimports. uvicorn resolves its protocol, loop and lifespan modules by
string, which is the usual reason a frozen ASGI server starts and then answers
nothing -- verified present by --selftest, so nothing is listed here on
suspicion. If that changes, add it here rather than passing --collect-all.
"""

from pathlib import Path

ROOT = Path(SPECPATH).parent  # noqa: F821 -- injected by PyInstaller

a = Analysis(
    [str(ROOT / "packaging" / "spz_api_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    # Read-only defaults. The user's editable copy is seeded from these the
    # first time the service runs -- see speazy.config.user_data_file.
    datas=[
        (str(ROOT / "data" / "vocabulary.yaml"), "data"),
        (str(ROOT / "data" / "glossary.yaml"), "data"),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The engines that need torch or faster-whisper are development
    # comparisons; the shipped path is qwen-gguf, which needs neither. Naming
    # them here keeps an accidental import from pulling in gigabytes.
    excludes=["torch", "transformers", "faster_whisper", "ctranslate2", "librosa"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="spz-api",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # Kept as a console app: the shell spawns it with CREATE_NO_WINDOW, so
    # nothing shows, and running it by hand still prints why it failed.
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="spz-api",
)
