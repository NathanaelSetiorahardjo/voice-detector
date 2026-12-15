# Deploying CekSuara: model on a Hugging Face Space, web app on Vercel

```
browser ──► Vercel: app/frontend (static) + api/analyze.ts, api/health.ts
                         │  POST raw audio body, server-side, SPACE_URL env var
                         ▼
            Hugging Face Space (public, Gradio SDK, ZeroGPU hardware, model on CPU):
              deploy/hf-space/app.py = the unchanged app/backend (/analyze, /health) at a pinned
              commit + a Gradio test page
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

## Current deployment (15 Dec 2026)

| What | Where | Owner |
| --- | --- | --- |
| Web app | https://ceksuara.vercel.app (Vercel project `ceksuara`, Hobby) | Teammate 1 |
| Model endpoint | https://blazion801-ceksuara.hf.space (Space `Blazion801/ceksuara`) | Teammate 1 |
| Weights | `Blazion801/ceksuara-weights` (private model repo) | Teammate 1 |

The Vercel project is not connected to GitHub: it is deployed from a laptop with the Vercel CLI
(D, route 1), so only its owner can redeploy it.

**Why ZeroGPU and not CPU basic:** on 15 Dec 2026 Hugging Face refused to create a free CPU-basic
Gradio Space ("hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription",
HTTP 402). ZeroGPU Spaces are still free, at most 2 per free account. `app.py` imports `spaces` but
never asks for the GPU (no `@spaces.GPU`), so the model runs on the container's CPU, exactly as it
was calibrated (int8), and spends no ZeroGPU quota.

No token ever goes into a file, a commit, a chat or a `VITE_` variable.

## A. Private model repo (the weights)

1. On huggingface.co: **New → Model**. Name `ceksuara-weights`, visibility **Private**. Create.
2. **Files and versions → Add file → Upload files.** Drag in exactly these two files from
   `VoiceDetector\MODELS\checkpoints\E2-frozen\seed0\`:
   - `best.pt` (1.9 MB, SHA-256 `dc995da1edf27817f80d46bae5ab90439cd5aba14a7b2f5cd07ccdcb677e8414`)
   - `calibration.json`

   Not `calibration_far05.json`, not the `results` folder. Commit.

Put it in the same account as the Space (C), so one fine-grained token covers it.

## B. A read-only token for the Space

1. **Settings → Access Tokens → Create new token → Fine-grained.** Name it `ceksuara-space-read`.
2. Under **Repositories permissions**, pick `<you>/ceksuara-weights` and tick **Read access to
   contents of selected repos**. Tick nothing else. Create.
3. Copy the token; HF shows it once. You paste it in step C3 only.

## C. The Space (the model endpoint)

1. **New → Space.** Name `ceksuara`, SDK **Gradio** (blank), hardware **ZeroGPU** (free; CPU basic
   needs PRO, see above), visibility **Public**. Create. If HF says the account already has 2
   ZeroGPU Spaces, use another account; don't reuse a Space someone else's project runs on.
2. **Files → Add file → Upload files.** Upload the four files from `deploy/hf-space/` in this
   repo: `app.py`, `requirements.txt`, `packages.txt`, `README.md` (it replaces the generated
   README; keep its header block, it tells HF the SDK, version and Python 3.12). Commit.
3. **Settings → Variables and secrets:**
   - **New secret:** name `HF_TOKEN`, value = the token from B.
   - **New variable:** name `VDETECT_MODEL_REPO`, value `<you>/ceksuara-weights`.

   The Space restarts. Building takes a few minutes; the first start about a minute more
   (downloads the repo code, your two files, and XLS-R 300M, 1.2 GB, public).
4. **Check it.** In **Logs → Container** look for a line `scorer: {... 'experiment': 'E2-frozen',
   ... 'calibrated': True ...}`. Then:
   - The Space page shows the test page: upload a short Indonesian clip, press Analyse.
   - Your Space URL is `https://<you>-ceksuara.hf.space` (Space page → ⋮ → *Embed this Space* →
     Direct URL). Open `<that URL>/health`: `"status": "ok"`, `"dummy_scorer": false`,
     `"device": "cpu"`, `"int8": true`, `"calibrated": true`.

If the Space stops with an error, the log's last line says what is missing (variable, secret, file).

## D. Vercel (the web app)

Settings for either route:

| Name | Value | Note |
| --- | --- | --- |
| Root Directory | `app/frontend` | framework Vite, build `npm run build`, output `dist` |
| `SPACE_URL` | `https://<you>-ceksuara.hf.space` | server-only, read by `api/*.ts` |
| `VITE_API_BASE` | `/api` | the browser talks to the Vercel functions |
| `VITE_LIVE_MODE` | `upload` | Record = record, then upload |
| `VITE_MAX_UPLOAD_MB` | `4` | Vercel accepts at most 4.5 MB per request |

`VITE_` variables are baked in at build time: after changing any variable, deploy again.

### Route 1: Vercel CLI from your laptop (what the current deployment uses)

No GitHub access needed. Node 18+ required; `npx` fetches the CLI.

```
cd app\frontend
npx vercel login
npx vercel project create ceksuara
npx vercel link --yes --project ceksuara
del .env.local
npx vercel env add SPACE_URL production
npx vercel env add VITE_API_BASE production
npx vercel env add VITE_LIVE_MODE production
npx vercel env add VITE_MAX_UPLOAD_MB production
npx vercel deploy --prod
```

- `vercel env add` asks for the value; type the values from the table.
- `vercel link` writes `.env.local` with a Vercel token (`VERCEL_OIDC_TOKEN`) and adds lines to
  `.gitignore`: delete the file and keep the repo's `.gitignore` as it is (it already ignores
  `.env.*` and `.vercel`). Never commit either.
- The CLI uploads the folder as it is on disk. Check out the branch you mean to deploy, and make
  sure `public/samples/` holds no audio (hard rule 6).

### Route 2: Git import (auto-deploy on push)

Vercel imports a GitHub repo only if it can access it, and only the owner (Nathanael) can let
Vercel into `NathanaelSetiorahardjo/voice-detector`. Without him, use a fork:

1. On GitHub, **Fork** the repo to your account. **Untick "Copy the main branch only"**, so the
   branch `realtime/hf-space-vercel` comes along.
2. On vercel.com, sign up with GitHub (Hobby, free). **Add New → Project → Import** your fork.
3. Before the first deploy, set the Root Directory and the four variables from the table.
4. Deploy. Until the PR is merged, the code is on branch `realtime/hf-space-vercel`, not `main`:
   in the project, set the **production branch** to `realtime/hf-space-vercel` (Settings →
   Environments → Production → Branch Tracking; older UI: Settings → Git), then **Deployments →
   Redeploy**. After the merge: switch it back to `main` and press **Sync fork** on GitHub.

### Check it

Open `https://<project>.vercel.app/api/health` (the Space's health JSON), then the site: upload a
clip, and record a clip.

## E. Before a demo

- The Space **sleeps** after a while without visits. The first request wakes it, which takes a
  minute or two (the web app then says the server is starting). Open the site or the Space page a
  few minutes before the demo.
- Online limits: uploads up to 4 MB; a recording stops itself at ~40 s (48 kHz mic). For longer
  files, use the Space's own test page (25 MB, 5 min).
- Measured 15 Dec 2026: a 3.5 s clip takes ~1-1.5 s on the Space, ~2.5 s round trip through
  Vercel. The Space handles one request at a time.

## F. Rules this setup keeps (CLAUDE.md)

- **Hard rule 6:** the weights live only in the private model repo. The public Space holds four
  small files and downloads the weights when the container starts. Never upload `best.pt` to the
  Space itself: anyone can download a public Space's files and its built image. Checked on the
  live Space: the Gradio file routes refuse the weights (403/404).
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
- **Device:** the model runs on CPU (variable `VDETECT_DEVICE`, default `cpu`). Don't set it to
  `cuda` on ZeroGPU: the GPU is only usable inside `@spaces.GPU` functions, and the calibration
  was made with int8 on CPU.
- **Web app:** route 1: `npx vercel deploy --prod` from `app/frontend`; route 2: push to the
  production branch.

## H. Local test of the Space app (optional)

From the repo root, with a venv that has the repo requirements and Gradio 6.33:

```
set VDETECT_CODE_DIR=%CD%
set VDETECT_LOCAL_CKPT_DIR=<folder with best.pt and calibration.json>
set CUDA_VISIBLE_DEVICES=-1
python deploy\hf-space\app.py
```

Then open http://127.0.0.1:7860 (test page) and http://127.0.0.1:7860/health. If ffmpeg is not on
`PATH`, set `VDETECT_FFMPEG` to the full path of `ffmpeg.exe`.
