"""CekSuara inference Space (Hugging Face, Gradio SDK; ZeroGPU or CPU hardware, runs on CPU).

What it serves, on one port (7860):
  POST /analyze   the team backend's upload endpoint, unchanged (app/backend/main.py): raw audio
                  body in, per-window spoof scores + file verdict out. The Vercel backend calls this.
  GET  /health    which model is loaded, calibrated or not.
  /               a small Gradio test page that runs the same upload path.

How it starts (every container start; nothing private is baked into the Space image):
  1. Downloads this repo's code from GitHub at a pinned commit (the GitHub repo is public).
  2. Downloads best.pt + calibration.json from a PRIVATE Hugging Face model repo with the Space
     secret HF_TOKEN, then removes HF_TOKEN from the environment. Checkpoints never go into a
     public place (CLAUDE.md hard rule 6). The public Space only holds this file, requirements.txt,
     packages.txt and README.md.
  3. Loads the scorer exactly as the local app does (configs/app.yaml: int8 on CPU, calibration
     checked by SHA-256, faster-whisper base for the transcript), warms it up, then serves.

Privacy: no uploaded audio is kept or logged. /analyze deletes its temp file right after decoding
(app/backend README, Privacy). The Gradio page deletes Gradio's copy of the upload right after
decoding too. Logs hold timings only.

Space settings (Settings -> Variables and secrets):
  secret   HF_TOKEN              fine-grained token with READ access to the private model repo only
  variable VDETECT_MODEL_REPO    the private model repo, e.g. "your-name/ceksuara-weights"
  optional VDETECT_REPO_REF      commit of NathanaelSetiorahardjo/voice-detector to run (default below)
  optional VDETECT_MODEL_FILES   files to fetch from the model repo (default "best.pt,calibration.json")
  optional VDETECT_MODEL_NAME    folder name for them, shown in logs (default "E2-frozen")
  optional VDETECT_CORS_ORIGINS  read by the backend; default "*"

Local test (no download of code or weights), from any folder:
  set VDETECT_CODE_DIR=<a checkout of the repo>
  set VDETECT_LOCAL_CKPT_DIR=<folder with best.pt and calibration.json>
  python deploy/hf-space/app.py
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

# Read the token once and take it out of the environment before anything else is imported, so
# neither the team code nor transformers / huggingface_hub can see or log it.
_HF_TOKEN = os.environ.pop("HF_TOKEN", None)

# ZeroGPU hardware: `spaces` must be imported before torch. No @spaces.GPU function is used: the
# model runs on the container's CPU (int8, as calibrated), so no ZeroGPU quota is spent.
try:
    import spaces  # noqa: F401
except ImportError:
    spaces = None
os.environ.setdefault("USE_HUB_KERNELS", "NO")      # transformers: no hub kernels (they need triton)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage pings to third parties

REPO = os.environ.get("VDETECT_REPO", "NathanaelSetiorahardjo/voice-detector")
# main at "App: calibrate scores on real speech, optional int8 on CPU (#21)", 12 Dec 2026
REPO_REF = os.environ.get("VDETECT_REPO_REF", "6fe8d26da80f995dd546d4dd63be7b860097c02e")
MODEL_REPO = os.environ.get("VDETECT_MODEL_REPO", "").strip()
MODEL_FILES = [f.strip() for f in os.environ.get("VDETECT_MODEL_FILES",
                                                 "best.pt,calibration.json").split(",") if f.strip()]
MODEL_NAME = os.environ.get("VDETECT_MODEL_NAME", "E2-frozen")
# Outside Gradio's working directory, and blocked from Gradio's file routes below.
WORK = Path(os.environ.get("VDETECT_WORK_DIR", Path.home() / "vdetect-private")).resolve()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("space")


def fetch_code() -> Path:
    """The repo at REPO_REF (or VDETECT_CODE_DIR for a local test)."""
    local = os.environ.get("VDETECT_CODE_DIR")
    if local:
        return Path(local).resolve()
    dest = WORK / f"code-{REPO_REF[:12]}"
    if (dest / "app" / "backend" / "main.py").is_file():
        return dest
    WORK.mkdir(parents=True, exist_ok=True)
    url = f"https://codeload.github.com/{REPO}/tar.gz/{REPO_REF}"
    log.info("downloading code %s@%s", REPO, REPO_REF)
    tmp = Path(tempfile.mkdtemp(dir=WORK))
    try:
        with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
            tar.extractall(tmp, filter="data")
        (top,) = [p for p in tmp.iterdir() if p.is_dir()]
        shutil.rmtree(dest, ignore_errors=True)
        top.rename(dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest


def fetch_weights() -> Path:
    """best.pt (+ calibration.json) into WORK/checkpoints/<MODEL_NAME>/seed0; returns best.pt."""
    dest = WORK / "checkpoints" / MODEL_NAME / "seed0"
    dest.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("VDETECT_LOCAL_CKPT_DIR")
    if local:
        for name in MODEL_FILES:
            shutil.copy2(Path(local) / name, dest / Path(name).name)
    else:
        if not MODEL_REPO:
            sys.exit("Set the Space variable VDETECT_MODEL_REPO to the private model repo "
                     "(e.g. your-name/ceksuara-weights). See docs/DEPLOY.md.")
        if not _HF_TOKEN:
            sys.exit("Add the Space secret HF_TOKEN (read access to the private model repo). "
                     "See docs/DEPLOY.md.")
        from huggingface_hub import hf_hub_download
        for name in MODEL_FILES:
            log.info("downloading %s from the private model repo", name)
            got = hf_hub_download(MODEL_REPO, name, repo_type="model", token=_HF_TOKEN,
                                  local_dir=dest)
            if Path(got).resolve() != (dest / name).resolve():
                shutil.copy2(got, dest / Path(name).name)
    best = dest / Path(MODEL_FILES[0]).name
    if not best.is_file():
        sys.exit(f"{best.name} missing after download")
    return best


INTRO = """\
# CekSuara: real or synthetic voice?

Course project (BINUS, Speech Recognition). Upload or record a clip of **Indonesian** speech
(at least 3 s). The model scores every 4 s window (hop 2 s); the file score is the mean of all
windows. Score 0-100, higher = more likely synthetic. **This is an estimate, not proof.**

Audio is not stored: the clip is deleted right after decoding and never logged.
The web app calls `POST /analyze` on this Space (raw audio body); `GET /health` shows the model.
"""


def build_ui(cfg, engine):
    import gradio as gr
    from app.backend.audio_io import decode_file, delete_quietly
    from vdetect.streaming import AnalysisError, analyze_audio

    def run(path: str | None):
        if not path:
            return "Upload or record a clip first.", None
        t0 = time.perf_counter()
        try:
            try:
                audio, truncated = decode_file(path, cfg.sample_rate, cfg.max_duration_sec)
            finally:
                delete_quietly(path)          # Gradio's copy of the upload, gone before scoring
            result = analyze_audio(audio, engine, truncated, (time.perf_counter() - t0) * 1000)
        except AnalysisError as e:
            return f"**{e.code}**: {e.message}", None
        warns = "".join(f"\n- {w['message']}" for w in result.get("warnings", []))
        md = (f"### {result['band']} · {result['score_0_100']}/100\n"
              f"_{result['note']}_ · {len(result['windows'])} windows · "
              f"{result['latency_ms']} ms{warns}")
        return md, result

    with gr.Blocks(title="CekSuara detector", delete_cache=(600, 600), analytics_enabled=False) as demo:
        gr.Markdown(INTRO)
        clip = gr.Audio(sources=["upload", "microphone"], type="filepath", format=None,
                        label="Clip")
        go = gr.Button("Analyse", variant="primary")
        summary = gr.Markdown()
        details = gr.JSON(label="Response (same shape as POST /analyze)")
        go.click(run, clip, [summary, details])
    return demo


def main() -> None:
    code = fetch_code()
    best = fetch_weights()
    os.environ["VDETECT_SCORER_CKPT"] = str(best)        # this file only, never another checkpoint
    sys.path[:0] = [str(code / "src"), str(code)]

    from vdetect.streaming import build_engine, load_config
    from app.backend.main import create_app
    logging.getLogger("vdetect").propagate = False   # it has its own handler (setup_logging)

    cfg = load_config(os.environ.get("VDETECT_APP_CONFIG") or code / "configs" / "app.yaml")
    # CPU by default: int8 only applies on CPU and the calibration was made with int8; on ZeroGPU
    # torch also reports CUDA outside @spaces.GPU functions, where it cannot really be used.
    cfg.scorer["device"] = os.environ.get("VDETECT_DEVICE", "cpu")
    log.info("loading the scorer (first start downloads XLS-R 300M, ~1.2 GB, public)")
    engine = build_engine(cfg)
    engine.warmup()
    if engine.is_dummy:
        sys.exit("The placeholder scorer loaded instead of the model: check best.pt")
    info = engine.scorer.info() if hasattr(engine.scorer, "info") else {}
    log.info("scorer: %s", info)
    if not info.get("calibrated"):
        log.warning("NOT calibrated: calibration.json missing or made for another best.pt")

    import gradio as gr
    import uvicorn

    api = create_app(cfg, engine=engine)
    app = gr.mount_gradio_app(api, build_ui(cfg, engine), path="/",
                              blocked_paths=[str(WORK)], ssr_mode=False,
                              max_file_size=f"{int(cfg.max_upload_mb)}mb")
    uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))


if __name__ == "__main__":
    main()
