"""Microphone capture.

Recording is open-ended: the caller starts a stream, the user talks for as long
as they talk, and the caller stops it. Both UI modes (hold-to-talk and
click-to-start/click-to-stop) are the same recording underneath and differ only
in what triggers ``stop``.

Audio is captured directly at 16 kHz mono float32 -- the format every engine in
this project consumes -- so nothing resamples and the project needs no ffmpeg.
"""

from __future__ import annotations

import queue
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
# Long enough to keep callback overhead low, short enough that stopping feels
# immediate.
BLOCK = 1024


class Recorder:
    """Non-blocking microphone capture into an in-memory buffer."""

    def __init__(self, samplerate: int = SAMPLE_RATE, device: int | str | None = None):
        self.samplerate = samplerate
        self.device = device
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._stream = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd

        with self._lock:
            if self._stream is not None:
                return
            # Drain anything left from a previous take.
            while not self._q.empty():
                self._q.get_nowait()

            def callback(indata, frames, time_info, status):  # noqa: ANN001
                # status carries overflow/underflow flags; dropping a block is
                # better than blocking the audio thread, so we just record.
                self._q.put(indata.copy())

            self._stream = sd.InputStream(
                samplerate=self.samplerate,
                channels=CHANNELS,
                dtype="float32",
                blocksize=BLOCK,
                device=self.device,
                callback=callback,
            )
            self._stream.start()

    def peek(self) -> np.ndarray | None:
        """The most recent block, without consuming the buffer.

        A level meter wants what the microphone is hearing *now*; averaging the
        whole take would make the bar drift towards a constant. The block is
        left in the queue so stop() still returns the complete recording.
        """
        with self._lock:
            if not self._q.queue:
                return None
            return self._q.queue[-1].reshape(-1)

    def stop(self) -> np.ndarray:
        """Stop the stream and return everything captured, as mono float32."""
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()

        chunks = []
        while not self._q.empty():
            chunks.append(self._q.get_nowait())
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)


def write_wav(audio: np.ndarray, path: Path | None = None, samplerate: int = SAMPLE_RATE) -> Path:
    """Write float32 samples as 16-bit PCM.

    Engines are given a file rather than an array because whisper.cpp is a
    subprocess and can only take a path; using one code path for every backend
    keeps their timings comparable.
    """
    if path is None:
        fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        fd.close()
        path = Path(fd.name)

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(pcm.tobytes())
    return path


def duration(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> float:
    return len(audio) / samplerate


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())
