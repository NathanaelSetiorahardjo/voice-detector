# App backend (realtime workstream)

FastAPI server that scores speech as real or synthetic, from an uploaded file or a live
microphone stream. It cuts audio into 4 s windows every 2 s, scores each window, and returns
per-window scores, a running verdict and a transcript.

- Code: `app/backend/` (HTTP/WebSocket layer), `src/vdetect/streaming/` (windows, scorer,
  transcript, verdict), settings in `configs/app.yaml`.
- The scorer is the first trained checkpoint found in `checkpoints/` (E3, E2, E2-frozen, E1a,
  or the laptop-trained `lite` model); see [docs/APP_MODEL.md](../../docs/APP_MODEL.md). With
  none there, it falls back to a **dummy scorer**: its scores mean nothing, and every response
  carries the warning `dummy_scorer`.

## Run it

Needs Python 3.10+ and ffmpeg on PATH. From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

On Windows, install ffmpeg with `winget install --id Gyan.FFmpeg -e` and open a new terminal.
On a CPU-only laptop, install torch from `https://download.pytorch.org/whl/cpu` first, as in
`docs/EXPERIMENTS.md`.

The first start downloads Whisper `base` (configs/app.yaml `transcriber.model`). Models load and
warm up before the server accepts requests; `GET /health` then returns `"status": "ok"`.

Useful settings (`configs/app.yaml`, or point env `VDETECT_APP_CONFIG` at a copy):

| Setting | Default | Meaning |
| --- | --- | --- |
| `language` | `id` | Scorer (and Whisper feature) language, fixed (never auto-detected) |
| `transcriber.language` | `auto` | Display transcript only: detect `id` or `en` per chunk (faster backend); responses then carry the detected `language` and `language_detected: true`. Remove it to transcribe in `language` |
| `transcriber.backend` | `openai` | `openai` (same Whisper code as the features), `scorer`, `faster`, `none` |
| `transcriber.model` | `base` | `small` on the GPU demo laptop if the latency bench says it fits |
| `threshold` | `0.5` | **placeholder** until calibrated on Common Voice ID (calibration split) |
| `bands` | 30 / 70 | display bands on `score_0_100` |
| `min_speech_sec` | 3 | shorter uploads get `too_short` |
| `max_upload_mb`, `max_duration_sec` | 25, 300 | upload limits |

Env vars: `VDETECT_CORS_ORIGINS` (default `*`, comma-separated list for the frontend's origin),
`VDETECT_LOG_LEVEL` (default `INFO`), `VDETECT_SCORER_CKPT` (one model checkpoint path; overrides
the `scorer.checkpoint` list).

## Scores and bands

- `score` per window: 0 to 1, higher = more likely synthetic. `null` = no speech in that window.
- `score_0_100` = `round(100 × mean)`. Uploads: mean of **all** windows (same as file-level
  scoring in training). Live: mean of the **last 3** windows that had speech.
- `band`: under 30 `"likely real"`, 30 to 70 (inclusive) `"unclear"`, over 70 `"likely synthetic"`.
- `note` is always `"estimate, not proof"`. The UI must show it next to the band and must never
  say "proof", "fake" or "real" as a certainty.
- `above_threshold`: mean ≥ `threshold`. The threshold is a placeholder (0.5) until it is set
  on the Common Voice ID calibration split; show the band, not this flag, until then.
- Times (`start`, `end`) are seconds in the uploaded file. Uploads are silence-trimmed first, so
  the first window starts where speech starts. A window at the end can be shorter than 4 s.

## POST /analyze

Send the audio file as the **raw request body** (not a multipart form; see Privacy for why).
Accepted: anything ffmpeg reads, including wav, mp3, m4a, ogg/opus voice notes.

```bash
curl -X POST --data-binary @voice_note.ogg http://127.0.0.1:8000/analyze
```

```js
// browser: file from <input type="file">
const res = await fetch("http://127.0.0.1:8000/analyze", { method: "POST", body: file });
const data = await res.json();   // res.ok false -> data.error.code
```

Response `200` (example values):

```json
{
  "windows": [
    {"start": 0.1, "end": 4.1, "score": 0.12},
    {"start": 2.1, "end": 6.1, "score": 0.18},
    {"start": 4.1, "end": 8.1, "score": 0.15},
    {"start": 6.1, "end": 8.83, "score": 0.2}
  ],
  "score_0_100": 16,
  "band": "likely real",
  "note": "estimate, not proof",
  "above_threshold": false,
  "transcript": "kalau banyak berlatih kamu pasti bisa selamat pagi semuanya",
  "language": "id",
  "latency_ms": 830,
  "warnings": [
    {"code": "too_noisy", "message": "Background noise is high; the result may be less reliable."}
  ]
}
```

`latency_ms` is the whole request (decode + all windows). Errors use one shape:

```json
{"error": {"code": "too_short", "message": "Need at least 3 s of speech."}}
```

| HTTP | `error.code` | When |
| --- | --- | --- |
| 400 | `no_audio` | empty body |
| 413 | `too_large` | over `max_upload_mb` |
| 415 | `unsupported_audio` | ffmpeg cannot read it |
| 415 | `bad_request` | sent as a multipart form instead of the raw body |
| 422 | `too_short` | under 3 s of audio, or under 3 s of speech after trimming silence |
| 422 | `no_speech` | no speech detected |
| 500 | `server_error` | ffmpeg missing on the server |

## WebSocket /stream

1. Client opens `ws://127.0.0.1:8000/stream` and sends
   `{"type": "start", "sample_rate": 48000, "format": "f32le"}`.
   `format`: `f32le` (Float32 samples, what Web Audio gives) or `s16le` (16-bit). Send the
   browser's own sample rate (`audioContext.sampleRate`, e.g. 44100 or 48000); the server
   resamples to 16 kHz.
2. Server replies `{"type": "ready", "language": "id", "window_sec": 4.0, "hop_sec": 2.0, "note": "estimate, not proof"}`.
3. Client sends binary frames of mono PCM, any size up to 1 MB (about 100 ms each is fine).
4. Server pushes one message per window, first after 4 s of audio, then every 2 s:

```json
{
  "type": "window",
  "index": 3,
  "windows": [{"start": 6.0, "end": 10.0, "score": 0.81}],
  "score_0_100": 74,
  "band": "likely synthetic",
  "note": "estimate, not proof",
  "above_threshold": true,
  "text": "",
  "transcript": "kalau banyak berlatih kamu pasti bisa",
  "language": "id",
  "latency_ms": 640,
  "warnings": []
}
```

   - `windows` holds only the newest window; `score` is `null` if it had no speech
     (warning `no_speech`), and then the verdict is unchanged.
   - `score_0_100` / `band`: mean of the last 3 windows with speech (`null` until the first one).
   - `transcript`: the running transcript (newest 2000 characters). `text`: the new words from
     this window. Text is taken from non-overlapping windows (0-4 s, 4-8 s, ...), so
     every other message has `"text": ""`.
   - `latency_ms`: processing time of this window. It must stay under 2000 for real time.
5. Client sends `{"type": "stop"}`. The server scores the leftover audio (if at least 1 s),
   sends `{"type": "end"}` and closes.

Errors arrive as `{"type": "error", "error": {"code": ..., "message": ...}}`, then the socket
closes. Codes: `not_started`, `bad_format`, `bad_sample_rate`, `bad_frame`, `bad_message`.

Browser sketch (**untested**: written against the Web Audio API docs; no browser was available
when it was written):

```js
const ws = new WebSocket("ws://127.0.0.1:8000/stream");
const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
const ctx = new AudioContext();
await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([`
  registerProcessor("tap", class extends AudioWorkletProcessor {
    process(inputs) { if (inputs[0][0]) this.port.postMessage(inputs[0][0].slice(0)); return true; }
  });`], { type: "application/javascript" })));
const tap = new AudioWorkletNode(ctx, "tap");
ctx.createMediaStreamSource(stream).connect(tap);
let buf = [];
tap.port.onmessage = (e) => {                       // 128 samples per call; send ~100 ms
  buf.push(e.data);
  if (buf.length * 128 >= ctx.sampleRate / 10 && ws.readyState === 1) {
    const out = new Float32Array(buf.length * 128); buf.forEach((b, i) => out.set(b, i * 128));
    ws.send(out.buffer); buf = [];
  }
};
ws.onopen = () => ws.send(JSON.stringify({ type: "start", sample_rate: ctx.sampleRate, format: "f32le" }));
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.type === "window") render(m); };
// stop: ws.send(JSON.stringify({ type: "stop" })); stream.getTracks().forEach(t => t.stop());
```

## Warnings

| `code` | Meaning |
| --- | --- |
| `too_noisy` | Rough SNR under 10 dB. **Uncalibrated** cutoff; the result is still returned |
| `no_speech` | Live: this window had no speech, no score |
| `truncated` | Upload longer than `max_duration_sec`; only the start was analysed |
| `falling_behind` | Live: more than one window was waiting, i.e. slower than real time |
| `dummy_scorer` | Placeholder model; the scores mean nothing |

## Privacy

- **No audio is kept.** An upload is streamed into exactly one temp file (ffmpeg needs a
  seekable file for m4a), decoded to memory, and the file is deleted straight after decoding,
  again in a `finally` block whatever happens. Uploads are sent as the raw body because a
  multipart parser would spool large files into a second temp file of its own.
- Live audio exists only in memory: the buffer keeps at most one window and is dropped when
  the socket closes.
- **Logs hold timings only**: no audio, no transcripts, no file names. Transcripts are returned
  to the caller and never stored.
- Tests check that the temp file is gone after both successful and failed requests, and that
  transcripts do not reach the logs.

## Latency

Every window logs its stage timings (INFO, logger `vdetect.streaming`):

```
INFO vdetect.streaming: window 3 prep=46ms whisper=690ms scorer=120ms total=860ms
```

`prep` = speech check + loudness. Whisper runs on every other window (transcript windows).
To measure on a laptop (real Indonesian speech clip of 8 s or more, never committed):

```bash
# Whisper alone, as in docs/EXPERIMENTS.md (adds rows to its Latency table)
python scripts/bench_whisper_latency.py --wav data/test_clip.wav --models base small --backends openai faster --language id
# the whole backend per window, with the scorer and transcriber from configs/app.yaml
python scripts/bench_backend_latency.py --wav data/test_clip.wav --whisper base
python scripts/bench_backend_latency.py --wav data/test_clip.wav --whisper small
```

## Plugging in the trained model

Drop the `best.pt` from Drive into `checkpoints/<experiment>/seed0/` and restart: the steps, the
preference order, the laptop-only fallback model and CPU timings are in
[docs/APP_MODEL.md](../../docs/APP_MODEL.md). `GET /health` → `"model"` says which one is loaded.

Any other model: write `build_scorer(checkpoint, device, language)` that returns an object with
`score(window) -> float` in [0, 1] (window = 64000 float32 samples, 16 kHz, -23 LUFS), then set
`scorer: {kind: factory, factory: "module:build_scorer", checkpoint: ...}` in configs/app.yaml
(see the docstring of `src/vdetect/streaming/scorer.py`). If the model already runs Whisper, also
give it `score_with_text(window) -> (score, text)` and set `transcriber.backend: scorer`, so
Whisper runs once per window instead of twice (the E4 fusion scorer does this).

## Known limits

- Scores are placeholders while no checkpoint is in `checkpoints/` (warning `dummy_scorer`).
- `threshold` and the `too_noisy` cutoff are uncalibrated.
- One request is processed at a time (models are shared behind a lock); fine for a demo,
  not for many users.
- In `scorer` transcript mode the last upload window can repeat up to 2 s of words.
