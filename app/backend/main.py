"""FastAPI backend: POST /analyze (file upload), WebSocket /stream (live microphone), GET /health.

Run from the repo root:  uvicorn app.backend.main:app --port 8000
Settings: configs/app.yaml, or another file via env VDETECT_APP_CONFIG.
If the frontend is built (app/frontend/dist, or env VDETECT_FRONTEND_DIR), the same server also
serves the web page at "/", so the whole app runs on one port (scripts/start_demo.bat).
Privacy: no audio or transcript is stored or logged; see app/backend/README.md.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.backend.audio_io import decode_file, delete_quietly, pcm_from_bytes, save_to_temp
from vdetect.streaming import AnalysisError, StreamProcessor, WindowEngine, analyze_audio
from vdetect.streaming.config import AppConfig, load_config

log = logging.getLogger("vdetect.app")
MAX_FRAME_BYTES = 1 << 20     # one WebSocket audio frame; 1 MB is ~5 s of 48 kHz float32
DEFAULT_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "frontend", "dist")


def frontend_dir() -> str | None:
    """Built web page to serve at "/": env VDETECT_FRONTEND_DIR ("" = none), else app/frontend/dist."""
    d = os.environ.get("VDETECT_FRONTEND_DIR", DEFAULT_FRONTEND_DIR)
    return d if d and os.path.isfile(os.path.join(d, "index.html")) else None


def setup_logging() -> None:
    """Per-window timings at INFO on stderr (env VDETECT_LOG_LEVEL). Timings only, no audio/text."""
    lg = logging.getLogger("vdetect")
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        lg.addHandler(h)
    lg.setLevel(os.environ.get("VDETECT_LOG_LEVEL", "INFO"))


def create_app(cfg: AppConfig | None = None, engine: WindowEngine | None = None,
               temp_dir: str | None = None) -> FastAPI:
    """Build the app. Tests pass a ready `engine`; otherwise models load at startup."""
    cfg = cfg or load_config(os.environ.get("VDETECT_APP_CONFIG"))
    setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            from vdetect.streaming import build_engine
            app.state.engine = await run_in_threadpool(build_engine, cfg)
            await run_in_threadpool(app.state.engine.warmup)
        yield

    app = FastAPI(title="vdetect backend", lifespan=lifespan)
    app.state.cfg, app.state.engine, app.state.temp_dir = cfg, engine, temp_dir
    origins = os.environ.get("VDETECT_CORS_ORIGINS", "*").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["*"])

    @app.get("/health")
    def health():
        eng = app.state.engine
        return {"status": "ok" if eng else "loading",
                "scorer": type(eng.scorer).__name__ if eng else None,
                "dummy_scorer": eng.is_dummy if eng else None,
                "model": eng.scorer.info() if eng and hasattr(eng.scorer, "info") else None,
                "transcriber": cfg.transcriber.get("backend"),
                "whisper_model": cfg.transcriber.get("model"),
                "language": cfg.language, "window_sec": cfg.window_sec, "hop_sec": cfg.hop_sec}

    @app.post("/analyze")
    async def analyze(request: Request):
        t0 = time.perf_counter()
        if request.headers.get("content-type", "").startswith("multipart/"):
            return JSONResponse(AnalysisError(
                "bad_request", "Send the audio file as the raw request body, not as a form.",
                415).to_json(), status_code=415)
        path = None
        try:
            path = await save_to_temp(request.stream(), int(cfg.max_upload_mb * 2**20),
                                      app.state.temp_dir)
            try:
                audio, truncated = await run_in_threadpool(
                    decode_file, path, cfg.sample_rate, cfg.max_duration_sec)
            finally:
                delete_quietly(path)          # gone before any scoring starts
            decode_ms = (time.perf_counter() - t0) * 1000
            result = await run_in_threadpool(analyze_audio, audio, app.state.engine,
                                             truncated, decode_ms)
            return JSONResponse(result)
        except AnalysisError as e:
            return JSONResponse(e.to_json(), status_code=e.status)
        finally:
            delete_quietly(path)

    @app.websocket("/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        proc, fmt = None, None

        async def fail(code: str, message: str):
            await ws.send_json({"type": "error", "error": {"code": code, "message": message}})
            await ws.close(code=1008)

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        return await fail("bad_message", "Text messages must be JSON.")
                    kind = data.get("type") if isinstance(data, dict) else None
                    if kind == "start":
                        fmt = data.get("format", "f32le")
                        if fmt not in ("f32le", "s16le"):
                            return await fail("bad_format", 'format must be "f32le" or "s16le".')
                        try:
                            proc = StreamProcessor(app.state.engine,
                                                   data.get("sample_rate", 16000))
                        except (TypeError, ValueError):
                            return await fail("bad_sample_rate",
                                              "sample_rate must be an integer Hz value such as "
                                              "16000, 44100 or 48000.")
                        await ws.send_json({"type": "ready", "language": cfg.language,
                                            "window_sec": cfg.window_sec,
                                            "hop_sec": cfg.hop_sec, "note": cfg.note})
                    elif kind == "stop":
                        if proc is not None:
                            for out in await run_in_threadpool(proc.flush):
                                await ws.send_json(out)
                        await ws.send_json({"type": "end"})
                        await ws.close()
                        return
                    else:
                        return await fail("bad_message", 'Expected {"type": "start"} or "stop".')
                elif msg.get("bytes") is not None:
                    if proc is None:
                        return await fail("not_started", 'Send {"type": "start"} first.')
                    if len(msg["bytes"]) > MAX_FRAME_BYTES:
                        return await fail("bad_frame", "Audio frame larger than 1 MB.")
                    try:
                        samples = pcm_from_bytes(msg["bytes"], fmt)
                    except AnalysisError as e:
                        return await fail(e.code, e.message)
                    for out in await run_in_threadpool(proc.feed, samples):
                        await ws.send_json(out)
        except WebSocketDisconnect:
            return

    # Mounted last so /health, /analyze and /stream keep priority over the static files.
    web = frontend_dir()
    if web:
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
        log.info("serving the web page from %s", os.path.abspath(web))
    return app


app = create_app()
