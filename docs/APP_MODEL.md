# Putting a trained model into the app

The app (`app/backend`) loads its spoof scorer from `configs/app.yaml` → `scorer:`. With
`kind: model` it walks a list of checkpoint files in preference order and uses the **first one
that exists and loads**. If none is there it starts on placeholder scores, and every response then
carries the warning `dummy_scorer` (the frontend shows a "placeholder model" banner).

Order (edit the list to change it):

| # | File in the repo (same layout as Drive `voice-detector-data/checkpoints/`) | Made by | Also needs |
| --- | --- | --- | --- |
| 1 | `checkpoints/E3/seed*/best.pt` | notebook 04 (fusion on E2) | its E2 best.pt + Whisper small |
| 2 | `checkpoints/E3-frozen/seed*/best.pt` | notebook 04 (fusion on E2-frozen) | its E2-frozen best.pt + Whisper small |
| 3 | `checkpoints/E2/seed*/best.pt` | notebook 03 (A100) | nothing |
| 4 | `checkpoints/E2-frozen/seed*/best.pt` | notebook 03t (T4) | XLS-R 300M from Hugging Face (1.2 GB, first start only) |
| 5 | `checkpoints/E1a-phone/seed*/best.pt`, then `E1a` | notebook 02 | nothing |
| 6 | `checkpoints/lite/lite.npz` | `scripts/train_lite.py` on the laptop | nothing (numpy only) |

`seed*` matches every seed folder; seed0 is tried first. `checkpoints/` is git-ignored: checkpoints
never go into git (CLAUDE.md rule 6). Use `best.pt`, never `last.pt` (a finished run's `last.pt`
holds no weights).

## Steps (Windows, cmd, from the repo folder)

1. In Drive, open `voice-detector-data/checkpoints/<experiment>/seed0/` and download `best.pt`.
2. Put it at the same place in the repo, e.g.
   `checkpoints\E2-frozen\seed0\best.pt`.
   For E3 / E3-frozen also download the acoustic model it was built on
   (`checkpoints\E2\seed0\best.pt` or `checkpoints\E2-frozen\seed0\best.pt`). The app checks by
   SHA-256 that it is the exact file the fusion was trained on and skips the fusion otherwise.
3. Start the demo: `scripts\start_demo.bat` (one server on port 8000 for the page and the API;
   opens the browser once the model has loaded; run guide: docs/RUN_DEMO.md), or the backend alone as usual:
   ```
   .venv\Scripts\activate
   uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
   ```
   The log says `scorer: using {...}` with the experiment and file. `http://127.0.0.1:8000/health`
   shows the same under `"model"` and `"dummy_scorer": false`.
4. To force one file without editing the yaml (one terminal only):
   `set VDETECT_SCORER_CKPT=checkpoints\E2-frozen\seed0\best.pt`

Downloads on first start (keep them on D:, C: is nearly full): E2-frozen fetches XLS-R into
`HF_HOME` (already `D:\whisper-cache\hf` on the dev laptop); E3 fetches Whisper small into
`VDETECT_WHISPER_CACHE` (or set `scorer.whisper_cache`).

## Calibrate on real Indonesian speech (do this before a demo)

The models are trained on English ASVspoof audio. On Indonesian speech recorded with a phone or
laptop mic, their raw scores drift up, so real voices can show as "likely synthetic" (seen on
11 Dec: E2-frozen scored a real-sounding Indonesian clip 96/100). The locked design sets the
threshold on the Common Voice ID **calibration** split at a target false-alarm rate. For the app:

```
py -3.10 scripts\calibrate_app.py --real D:\vd-data\cv_id_calib [--fake D:\vd-data\indo_fake_calib] --target-far 0.05
```

- `--real`: a folder of real speech files (any format ffmpeg reads) or a manifest.csv. Use the
  Common Voice ID calibration split, or clips the team records for calibration with consent. At
  least 20 files; 100-300 is better. **Never a test set** (hard rule 1).
- `--fake` (optional): synthetic Indonesian clips (the indo_fake calibration part), only to report
  how many fakes are still caught.
- Every file goes through the app's own upload path. The script finds the logit offset at which at
  most 5% of the real files land above the threshold, and writes `calibration.json` next to the
  checkpoint (plus `calibration_files.csv` with every file's score before and after). The app
  applies it on its next start, only to that exact checkpoint (checked by SHA-256); `/health` then
  shows `"calibrated": true`. `--dry-run` reports without writing.
- Expect a trade-off: fewer false alarms on real voices also means some fakes score lower. The
  `--fake` numbers show how many.

## Faster on a CPU-only laptop

- `scorer.int8: true` in configs/app.yaml quantises the Linear layers to int8 (about 1.5x faster
  XLS-R on the cloud CPU: E2-frozen 434 -> 280 ms per window). Scores change slightly, so run
  `calibrate_app.py` again with int8 on (the calibration records it and the log warns on a mismatch).
- The transcript is the slowest part with Whisper on CPU. With E1a/E2/E2-frozen (no Whisper inside
  the scorer) use `transcriber.backend: faster` (faster-whisper, CTranslate2 int8) or `none`.
  With E3/E4 keep `openai`, the same Whisper code as the features.

## Last resort: the laptop model (no Colab, no GPU)

`scripts/train_lite.py` trains a small classic detector (LFCC + long-term spectrum statistics,
logistic regression or a 1-layer MLP, picked on LA DEV) from ASVspoof 2019 LA. It is much weaker
than E1a/E2/E3 and generalises poorly beyond LA-style attacks, but it is a real detector, so the
demo never runs on placeholder scores.

1. From the shared Drive folder `processed/asvspoof2019_la/` download `train/audio.zip` +
   `train/manifest.csv` (~2 GB) and, if you can, `dev/audio.zip` + `dev/manifest.csv` (~2 GB).
   Keep each pair together in its own folder on D:, e.g. `D:\vd-data\la_train\` and
   `D:\vd-data\la_dev\`. The zips are read in place: no need to extract them.
2. Train (cmd, repo folder, venv active):
   ```
   py -3.10 scripts\train_lite.py --train D:\vd-data\la_train\audio.zip --dev D:\vd-data\la_dev\audio.zip
   ```
   Without `--dev` it holds out 20% of the training files instead. It writes
   `checkpoints\lite\lite.npz` and `lite.json` (dev EER, classifier, file counts). It uses all
   25,380 LA train files; expect ~5-10 minutes on 4 cores (`--max-files 6000` for a quick run).
3. Start the backend; with no other checkpoint present it uses `lite`.

## Speed (per 4 s window, batch 1, CPU)

Cloud CPU, 4 vCPU Intel Xeon 2.1 GHz, torch 2.15, 4 threads, real architectures with random
weights (`python scripts/bench_scorer.py --arch all --threads 4`):

| Scorer | median | p90 |
| --- | --- | --- |
| lite | 7 ms | 8 ms |
| E1a (LCNN) | 22 ms | 22 ms |
| E2-frozen (XLS-R 12 layers + AASIST) | 313 ms | 322 ms |
| E2 (XLS-R 24 layers + AASIST) | 495 ms | 540 ms |
| E3-frozen (E2-frozen + Whisper-small encoder) | 1,192 ms | 1,251 ms |

The live mode has 2 s per window (the hop) for the scorer, the transcriber (Whisper base on CPU
is ~0.8 s, docs/DECISIONS.md 2026-12-03) and preprocessing together. On a CPU-only laptop everything up to E2 fits;
E3 plus a separate transcriber probably does not: use a GPU laptop, or set
`transcriber.backend: none` for live mode. Uploads are not real-time, so any model works there.
Not yet measured on the dev laptop (i7-1165G7): run
`py -3.10 scripts\bench_scorer.py` there with the real checkpoint (it loads what the app would).
