"""Upload handling: one temp file, ffmpeg decode to 16 kHz mono, temp file always deleted.

The request body is streamed straight into a single temp file (no multipart parser, which would
spool large uploads to a second temp file of its own). ffmpeg needs a seekable file for some
containers (m4a/mp4 keep their index at the end), so the file cannot be skipped entirely.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import AsyncIterator

import numpy as np

from vdetect.preprocess import find_ffmpeg
from vdetect.streaming.processor import AnalysisError

TEMP_PREFIX = "vdetect_upload_"


async def save_to_temp(chunks: AsyncIterator[bytes], max_bytes: int,
                       temp_dir: str | None = None) -> str:
    """Write the streamed body to one temp file and return its path.

    On any error the file is removed before the exception propagates; on success the caller
    owns the path and must delete it (see delete_quietly) in a finally block.
    """
    fd, path = tempfile.mkstemp(prefix=TEMP_PREFIX, dir=temp_dir)
    size = 0
    try:
        with os.fdopen(fd, "wb") as f:
            async for chunk in chunks:
                size += len(chunk)
                if size > max_bytes:
                    raise AnalysisError("too_large",
                                        f"File is larger than {max_bytes // 2**20} MB.", 413)
                f.write(chunk)
        if size == 0:
            raise AnalysisError("no_audio", "The request body is empty; send the audio file "
                                            "as the request body.", 400)
        return path
    except BaseException:
        delete_quietly(path)
        raise


def delete_quietly(path: str | None) -> None:
    if path:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def decode_file(path: str, sr: int = 16000, max_sec: float = 300.0,
                ffmpeg: str | None = None) -> tuple[np.ndarray, bool]:
    """Any ffmpeg-readable audio -> mono float32 at `sr`, cut to max_sec. Returns (audio, truncated)."""
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise AnalysisError("server_error", "ffmpeg is not installed on the server.", 500)
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-vn",
           "-ac", "1", "-ar", str(sr), "-t", f"{max_sec + 1:g}", "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)   # stderr is dropped, never logged
    if proc.returncode != 0:
        raise AnalysisError("unsupported_audio",
                            "Could not read this file as audio (wav, mp3, m4a, ogg/opus).", 415)
    audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
    limit = int(max_sec * sr)
    return audio[:limit], len(audio) > limit


def pcm_from_bytes(data: bytes, fmt: str) -> np.ndarray:
    """Raw little-endian PCM frame from the WebSocket -> float32 samples."""
    if fmt == "f32le":
        if len(data) % 4:
            raise AnalysisError("bad_frame", "f32le frames must be a multiple of 4 bytes.", 400)
        x = np.frombuffer(data, dtype="<f4").astype(np.float32)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if fmt == "s16le":
        if len(data) % 2:
            raise AnalysisError("bad_frame", "s16le frames must be a multiple of 2 bytes.", 400)
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    raise AnalysisError("bad_format", 'format must be "f32le" or "s16le".', 400)
