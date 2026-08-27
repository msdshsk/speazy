"""Drive the built shell for real and check the one thing that must hold.

Everything else about the overlay is cosmetic; taking focus is not. If the
overlay activates when it appears, the transcript is pasted into it instead of
whatever the user was typing in, and the tool is useless. This starts the
service and the shell, synthesises a right-Alt hold, and compares the
foreground window before, during and after.

    uv run py scripts/smoke_shell.py
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
def _shell_exe() -> Path:
    """Prefer the release build, the way the launcher does."""
    target = REPO / "shell" / "src-tauri" / "target"
    for profile in ("release", "debug"):
        exe = target / profile / "shell.exe"
        if exe.exists():
            return exe
    return target / "release" / "shell.exe"


SHELL_EXE = _shell_exe()
API = "http://127.0.0.1:8130"

_u32 = ctypes.windll.user32


def foreground() -> tuple[int, str]:
    hwnd = _u32.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(256)
    _u32.GetWindowTextW(hwnd, buf, 256)
    return hwnd, buf.value[:38]


def get(path: str) -> dict:
    return json.load(urllib.request.urlopen(API + path, timeout=5))


def main() -> int:
    if not SHELL_EXE.exists():
        print(f"シェルが未ビルドです: {SHELL_EXE}\n  cd shell/src-tauri && cargo build")
        return 1

    api_log = open(REPO / "api.log", "w+", encoding="utf-8")
    api = subprocess.Popen(
        ["uv", "run", "spz-api"], cwd=REPO, stdout=api_log, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    shell = None
    try:
        for _ in range(120):
            time.sleep(1)
            try:
                get("/health")
                break
            except Exception:
                pass
        else:
            print(api_log_tail(REPO))
            return 1
        print("spz-api  : up")

        shell_log = open(REPO / "shell.log", "w+", encoding="utf-8")
        shell = subprocess.Popen([str(SHELL_EXE)], cwd=REPO,
                                 stdout=shell_log, stderr=subprocess.STDOUT)
        time.sleep(6)
        if shell.poll() is not None:
            print(f"shell   : 起動失敗 ({shell.returncode})")
            print((REPO / "shell.log").read_text(encoding="utf-8", errors="replace")[-1200:])
            return 1
        print(f"shell   : pid {shell.pid}  ({SHELL_EXE.parent.name} / {SHELL_EXE.stat().st_size/1e6:.2f} MB)")

        from pynput.keyboard import Controller, Key

        kb = Controller()
        before = foreground()
        print(f"押す前  : {before[1]!r}")

        kb.press(Key.alt_r)
        time.sleep(1.5)
        during = foreground()
        st = get("/state")
        print(f"押下中  : focus={during[1]!r} state={st['state']} level={st['level']:.3f}")
        ok_focus = during[0] == before[0]
        print(f"          フォーカス奪取: {'なし  OK' if ok_focus else 'あり  NG'}")

        kb.release(Key.alt_r)
        time.sleep(4)
        after = foreground()
        st2 = get("/state")
        print(f"離した後: focus={after[1]!r} state={st2['state']} text={st2['text'][:30]!r}")
        print(f"          フォーカス維持: {'OK' if after[0] == before[0] else 'NG'}")
        return 0 if ok_focus else 1
    finally:
        if shell is not None and shell.poll() is None:
            shell.terminate()
        try:
            os.kill(api.pid, signal.CTRL_BREAK_EVENT)
            api.wait(timeout=20)
        except Exception:
            api.kill()
        print("(停止)")


def api_log_tail(repo: Path) -> str:
    return (repo / "api.log").read_text(encoding="utf-8", errors="replace")[-1000:]


if __name__ == "__main__":
    sys.exit(main())
