"""PyInstaller entry point for spz-api, with a --selftest that runs inside the
frozen bundle. The risky part of freezing this service is not the pure Python
but the native pieces (PortAudio, libsndfile) and the imports uvicorn resolves
by string; --selftest exercises exactly those, without loading a model."""
import multiprocessing
import sys


def selftest() -> int:
    ok = True

    def check(label, fn):
        nonlocal ok
        try:
            print(f"  OK   {label}: {fn()}")
        except Exception as exc:
            ok = False
            print(f"  FAIL {label}: {type(exc).__name__}: {exc}")

    print("frozen:", getattr(sys, "frozen", False), "  meipass:", getattr(sys, "_MEIPASS", "-"))
    check("numpy", lambda: __import__("numpy").__version__)
    check("fastapi", lambda: __import__("fastapi").__version__)
    check("pydantic", lambda: __import__("pydantic").VERSION)
    check("uvicorn", lambda: __import__("uvicorn").__version__)
    check("uvicorn ws-sansio", lambda: __import__(
        "uvicorn.protocols.websockets.websockets_sansio_impl", fromlist=["x"]).__name__)
    check("uvicorn h11 impl", lambda: __import__(
        "uvicorn.protocols.http.h11_impl", fromlist=["x"]).__name__)
    check("uvicorn asyncio loop", lambda: __import__(
        "uvicorn.loops.asyncio", fromlist=["x"]).__name__)
    check("uvicorn lifespan", lambda: __import__(
        "uvicorn.lifespan.on", fromlist=["x"]).__name__)
    check("websockets", lambda: __import__("websockets").__version__)
    check("soundfile (libsndfile)", lambda: __import__("soundfile").__libsndfile_version__)
    check("sounddevice (portaudio)", lambda: __import__("sounddevice").get_portaudio_version()[1])
    check("input devices", lambda: sum(
        1 for d in __import__("sounddevice").query_devices() if d["max_input_channels"] > 0))
    check("pynput", lambda: __import__("pynput.keyboard", fromlist=["Key"]).Key.f8)
    check("pyperclip", lambda: __import__("pyperclip").determine_clipboard()[0].__name__)
    check("yaml", lambda: __import__("yaml").__version__)
    check("rapidfuzz", lambda: __import__("rapidfuzz").__version__)
    check("psutil", lambda: __import__("psutil").__version__)
    check("speazy.api", lambda: __import__("speazy.api", fromlist=["main"]).__name__)

    from speazy import config
    print("paths:")
    for label, path in (
        ("bundled data", config.DATA_DIR),
        ("writable root", config.USER_ROOT),
        ("state", config.STATE_DIR),
        ("models", config.ASR_ROOT),
    ):
        print(f"  {label:<14} = {path}  (exists={path.exists()})")
    check("vocabulary seed", lambda: config.user_data_file("vocabulary.yaml"))
    try:
        from speazy.llama_server import find_binary
        print(f"  llama-server = {find_binary()}")
    except Exception as exc:
        ok = False
        print(f"  llama-server NOT FOUND: {exc}")
    return 0 if ok else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from speazy.api import main
    sys.exit(main())
