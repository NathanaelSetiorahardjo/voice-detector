"""app/backend: /analyze on generated clips, temp-file deletion, /stream WebSocket."""
import os
import subprocess

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app.backend.main as backend  # noqa: E402
from vdetect.preprocess import find_ffmpeg  # noqa: E402
from vdetect.streaming import DummyScorer, WindowEngine  # noqa: E402
from vdetect.streaming.config import AppConfig  # noqa: E402

SR = 16000
FFMPEG = find_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


def energy_detector(audio):
    idx = np.flatnonzero(np.abs(audio) > 0.02)
    return [] if len(idx) == 0 else [(int(idx[0]), int(idx[-1]) + 1)]


def tone(sec, amp=0.3, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class Text:
    def transcribe(self, w):
        return "halo"


@pytest.fixture
def tmpdir_upload(tmp_path):
    d = tmp_path / "uploads"
    d.mkdir()
    return d


def make_client(temp_dir, **cfg):
    cfg = AppConfig(**cfg)
    eng = WindowEngine(DummyScorer(0.8), Text(), cfg, detector=energy_detector)
    return TestClient(backend.create_app(cfg, eng, temp_dir=str(temp_dir)))


def encode(tmp_path, audio, ext, args=()):
    wav = tmp_path / "clip.wav"
    sf.write(wav, audio, SR)
    if ext == "wav":
        return wav.read_bytes()
    out = tmp_path / f"clip.{ext}"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), *args, str(out)],
                   check=True)
    return out.read_bytes()


@needs_ffmpeg
@pytest.mark.parametrize("ext,args", [
    ("wav", ()),
    ("mp3", ()),
    ("m4a", ("-c:a", "aac")),
    ("ogg", ("-c:a", "libopus", "-b:a", "24k")),     # WhatsApp-style voice note
])
def test_analyze_generated_clip(tmp_path, tmpdir_upload, ext, args):
    body = encode(tmp_path, tone(5.0), ext, args)
    r = make_client(tmpdir_upload).post("/analyze", content=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert [w["start"] for w in out["windows"]][:2] == pytest.approx([0.0, 2.0], abs=0.1)
    assert out["score_0_100"] == 80 and out["band"] == "likely synthetic"
    assert out["note"] == "estimate, not proof" and out["language"] == "id"
    assert out["transcript"].startswith("halo")
    assert "dummy_scorer" in [w["code"] for w in out["warnings"]]
    assert os.listdir(tmpdir_upload) == []


@needs_ffmpeg
def test_exactly_one_temp_file_and_it_is_deleted(tmp_path, tmpdir_upload, monkeypatch):
    seen = []
    real = backend.decode_file

    def spy(path, *a, **kw):
        seen.append((os.path.exists(path), sorted(os.listdir(tmpdir_upload))))
        return real(path, *a, **kw)
    monkeypatch.setattr(backend, "decode_file", spy)
    client = make_client(tmpdir_upload)
    assert client.post("/analyze", content=encode(tmp_path, tone(5.0), "wav")).status_code == 200
    assert seen[0][0] and len(seen[0][1]) == 1          # one temp file while decoding
    assert os.listdir(tmpdir_upload) == []              # deleted after the request


@needs_ffmpeg
def test_temp_file_deleted_on_errors(tmp_path, tmpdir_upload):
    client = make_client(tmpdir_upload, max_upload_mb=0.05)
    r = client.post("/analyze", content=b"definitely not audio" * 10)
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_audio"
    r = client.post("/analyze", content=encode(tmp_path, tone(5.0), "wav"))   # ~160 KB
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    r = client.post("/analyze", content=encode(tmp_path, np.zeros(SR * 4, np.float32), "mp3"))
    assert r.json()["error"]["code"] in ("no_speech", "too_large")
    assert os.listdir(tmpdir_upload) == []


@needs_ffmpeg
def test_analyze_error_codes(tmp_path, tmpdir_upload):
    client = make_client(tmpdir_upload)
    r = client.post("/analyze", content=encode(tmp_path, tone(2.0), "wav"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_short"
    r = client.post("/analyze", content=encode(tmp_path, np.zeros(SR * 5, np.float32), "wav"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_speech"
    r = client.post("/analyze", content=b"")
    assert r.status_code == 400 and r.json()["error"]["code"] == "no_audio"
    r = client.post("/analyze", files={"file": ("a.wav", b"x")})
    assert r.status_code == 415
    assert os.listdir(tmpdir_upload) == []


@needs_ffmpeg
def test_long_upload_truncated(tmp_path, tmpdir_upload):
    r = make_client(tmpdir_upload, max_duration_sec=6).post(
        "/analyze", content=encode(tmp_path, tone(9.0), "wav"))
    out = r.json()
    assert "truncated" in [w["code"] for w in out["warnings"]]
    assert out["windows"][-1]["end"] <= 6.0


def test_health(tmpdir_upload):
    h = make_client(tmpdir_upload).get("/health").json()
    assert h["status"] == "ok" and h["dummy_scorer"] is True and h["language"] == "id"


@pytest.mark.parametrize("fmt,sr", [("f32le", 48000), ("s16le", 16000)])
def test_stream_websocket(tmpdir_upload, fmt, sr):
    audio = tone(7.0, sr=sr)
    data = (audio.astype("<f4").tobytes() if fmt == "f32le"
            else (audio * 32767).astype("<i2").tobytes())
    frame = int(0.1 * sr) * (4 if fmt == "f32le" else 2)   # 100 ms frames
    with make_client(tmpdir_upload).websocket_connect("/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": sr, "format": fmt})
        assert ws.receive_json()["type"] == "ready"
        msgs = []
        for i in range(0, len(data), frame):
            ws.send_bytes(data[i:i + frame])
        ws.send_json({"type": "stop"})
        while True:
            m = ws.receive_json()
            if m["type"] == "end":
                break
            msgs.append(m)
    assert [m["windows"][0]["start"] for m in msgs] == [0.0, 2.0, 4.0]   # last = flushed tail
    assert msgs[-1]["windows"][0]["end"] == pytest.approx(7.0, abs=0.01)
    assert all(m["type"] == "window" and m["band"] == "likely synthetic" for m in msgs)
    assert msgs[0]["transcript"] == "halo"
    assert set(msgs[0]) >= {"windows", "score_0_100", "band", "note", "transcript", "language",
                            "latency_ms", "warnings"}


def test_stream_rejects_audio_before_start(tmpdir_upload):
    with make_client(tmpdir_upload).websocket_connect("/stream") as ws:
        ws.send_bytes(b"\x00" * 400)
        m = ws.receive_json()
        assert m["type"] == "error" and m["error"]["code"] == "not_started"


@pytest.mark.parametrize("start", [{"type": "start", "sample_rate": 22050.5},
                                   {"type": "start", "format": "mp3"}])
def test_stream_rejects_bad_start(tmpdir_upload, start):
    with make_client(tmpdir_upload).websocket_connect("/stream") as ws:
        ws.send_json(start)
        assert ws.receive_json()["type"] == "error"


def test_serves_built_frontend_on_same_port(tmp_path, tmpdir_upload, monkeypatch):
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>CekSuara</title>")
    monkeypatch.setenv("VDETECT_FRONTEND_DIR", str(web))
    with make_client(tmpdir_upload) as c:
        r = c.get("/")
        assert r.status_code == 200 and "CekSuara" in r.text
        assert c.get("/health").json()["status"] == "ok"      # API routes keep priority
        with c.websocket_connect("/stream") as ws:
            ws.send_json({"type": "start", "sample_rate": 16000})
            assert ws.receive_json()["type"] == "ready"


def test_no_frontend_when_not_built(tmp_path, tmpdir_upload, monkeypatch):
    monkeypatch.setenv("VDETECT_FRONTEND_DIR", str(tmp_path / "missing"))
    with make_client(tmpdir_upload) as c:
        assert c.get("/").status_code == 404
        assert c.get("/health").status_code == 200
