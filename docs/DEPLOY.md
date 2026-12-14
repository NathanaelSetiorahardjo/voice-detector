# Deploying CekSuara: model on a Hugging Face Space, web app on Vercel

```
browser ──► Vercel: app/frontend (static) + api/analyze.ts, api/health.ts
                         │  POST raw audio body, server-side, SPACE_URL env var
                         ▼
            Hugging Face Space (public, Gradio SDK, free CPU basic): deploy/hf-space/app.py
              = the unchanged app/backend (/analyze, /health) at a pinned commit + a Gradio test page
                         │  at container start, with the Space secret HF_TOKEN (read-only)
                         ▼
            Hugging Face model repo (PRIVATE): best.pt + calibration.json
```

- **Model:** E2-frozen seed0 (XLS-R 300M frozen, 12 layers + AASIST), int8 on CPU, with
  `calibration.json` (target false-alarm rate 10% on the Common Voice ID calibration split).
- **Result:** per-window scores (4 s windows, 2 s hop) and the file score = mean of all windows,
  exactly as `app/backend` returns it (see `app/backend/README.md`).
- **Online, Record = record, then upload:** Vercel cannot relay the `/stream` WebSocket, so the
  deployed Record button records in the browser and sends the clip once. The live meter (a score
  every 2 s) stays in the local demo (`scripts\start_demo.bat`).

Everything below is done by you in a browser. No token ever goes into a file, a commit, a chat
or a `VITE_` variable.

## A. Private model repo (the weights)

1. On huggingface.co: **New → Model**. Name `ceksuara-weights`, visibility **Private**. Create.
2. **Files and versions → Add file → Upload files.** Drag in exactly these two files from
   `VoiceDetector\MODELS\checkpoints\E2-frozen\seed0\`:
   - `best.pt` (1.9 MB, SHA-256 `dc995da1edf27817f80d46bae5ab90439cd5aba14a7b2f5cd07ccdcb677e8414`)
   - `calibration.json`

   Not `calibration_far05.json`, not the `results` folder. Commit.

## B. A read-only token for the Space

1. **Settings → Access Tokens → Create new token → Fine-grained.** Name it `ceksuara-space-read`.
2. Under **Repositories permissions**, pick `<you>/ceksuara-weights` and tick **Read access to
   contents of selected repos**. Tick nothing else. Create.
3. Copy the token; HF shows it once. You paste it in step C3 only.

## C. The Space (the model endpoint)

1. **New → Space.** Name `ceksuara`, SDK **Gradio** (blank), hardware **CPU basic (free)**,
   visibility **Public**. Create.
2. **Files → Add file → Upload files.** Upload the four files from `deploy/hf-space/` in this
   repo: `app.py`, `requirements.txt`, `packages.txt`, `README.md` (it replaces the generated
   README; keep its header block, it tells HF the SDK, version and Python 3.12). Commit.
3. **Settings → Variables and secrets:**
   - **New secret:** name `HF_TOKEN`, value = the token from B.
   - **New variable:** name `VDETECT_MODEL_REPO`, value `<you>/ceksuara-weights`.

   The Space restarts. Building takes ~5-10 min (installs torch CPU and friends); the first start
   another ~2-3 min (downloads the repo code, your two files, and XLS-R 300M, 1.2 GB, public).
4. **Check it.** In **Logs → Container** look for a line `scorer: {... 'experiment': 'E2-frozen',
   ... 'calibrated': True ...}`. Then:
   - The Space page shows the test page: upload a short Indonesian clip, press Analyse.
   - Your Space URL is `https://<you>-ceksuara.hf.space` (Space page → ⋮ → *Embed this Space* →
     Direct URL). Open `<that URL>/health`: `"status": "ok"`, `"dummy_scorer": false`,
     `"calibrated": true`.

If the Space stops with an error, the log's last line says what is missing (variable, secret, file).

## D. Vercel (the web app)

Vercel imports a GitHub repo only if it can access it, and only the owner (Nathanael) can let
Vercel into `NathanaelSetiorahardjo/voice-detector`. Without him, use a fork:

1. On GitHub, **Fork** the repo to your account. **Untick "Copy the main branch only"**, so the
   branch `realtime/hf-space-vercel` comes along.
2. On vercel.com, sign up with GitHub (Hobby, free). **Add New → Project → Import** your fork.
3. Configure before the first deploy:
   - **Root Directory:** `app/frontend`. Framework preset: **Vite** (detected). Build and output:
     leave the defaults (`npm run build`, `dist`).
   - **Environment Variables:**

     | Name | Value | Note |
     | --- | --- | --- |
     | `SPACE_URL` | `https://<you>-ceksuara.hf.space` | server-only, read by `api/*.ts` |
     | `VITE_API_BASE` | `/api` | the browser talks to the Vercel functions |
     | `VITE_LIVE_MODE` | `upload` | Record = record, then upload |
     | `VITE_MAX_UPLOAD_MB` | `4` | Vercel accepts at most 4.5 MB per request |
4. Deploy. Until the PR is merged, the code is on branch `realtime/hf-space-vercel`, not `main`:
   in the project, set the **production branch** to `realtime/hf-space-vercel` (Settings →
   Environments → Production → Branch Tracking; older UI: Settings → Git), then **Deployments →
   Redeploy**. After the merge: switch it back to `main` and press **Sync fork** on GitHub.
5. **Check it.** Open `https://<project>.vercel.app/api/health` (the Space's health JSON), then the
   site: upload a clip, and record a clip.

`VITE_` variables are baked in at build time: after changing any variable, **Redeploy**.

## E. Before a demo

- A free Space **sleeps after 48 h** without visits. The first request wakes it, which takes a
  few minutes (the web app then says the server is starting). Open the Space page before the demo.
- Online limits: uploads up to 4 MB; a recording stops itself at ~40 s (48 kHz mic). For longer
  files, use the Space's own test page (25 MB, 5 min).
- The Space handles one request at a time on 2 vCPUs. Expect several seconds per 10 s of audio
  (not yet measured on HF hardware).

## F. Rules this setup keeps (CLAUDE.md)

- **Hard rule 6:** the weights live only in the private model repo. The public Space holds four
  small files and downloads the weights when the container starts. Never upload `best.pt` to the
  Space itself: anyone can download a public Space's files and its built image.
- **Privacy / rule 7:** no uploaded audio is stored or logged. `/analyze` deletes its temp file
  right after decoding, the Gradio test page deletes its copy right after decoding, the Vercel
  function only holds the body in memory, and the logs hold timings only. Don't add log drains or
  anything that records request bodies.
- **Secrets:** `HF_TOKEN` exists only as a Space secret (`app.py` removes it from the environment
  after the download). If it ever leaks: delete it in HF settings and make a new one (B, C3).
  `SPACE_URL` is not secret but stays server-side (no `VITE_` prefix).

## G. Updating

- **New checkpoint or calibration:** upload it to the model repo under the same names, then
  Space → Settings → **Restart**. For another model: set the variable `VDETECT_MODEL_NAME`
  (e.g. `E2`) and keep the files named `best.pt` and `calibration.json`.
- **New backend code:** set the variable `VDETECT_REPO_REF` to a commit SHA on `main`, restart.
  The default in `app.py` is `6fe8d26` (main on 12 Dec 2026).
- **Web app:** push to the production branch; Vercel redeploys.

## H. Local test of the Space app (optional)

From the repo root, with a venv that has the repo requirements and Gradio 6.33:

```
set VDETECT_CODE_DIR=%CD%
set VDETECT_LOCAL_CKPT_DIR=<folder with best.pt and calibration.json>
python deploy\hf-space\app.py
```

Then open http://127.0.0.1:7860 (test page) and http://127.0.0.1:7860/health.
