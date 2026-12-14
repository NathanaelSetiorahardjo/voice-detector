# Real-Time AI Voice Detection with ASR-Assisted Features

Speech Recognition course project, BINUS. Detects AI-generated or altered speech in real time,
fusing an XLS-R + AASIST acoustic model with frozen Whisper features and decoding statistics.

Read **CLAUDE.md** first: design decisions and hard rules live there.

## Setup on Colab (main workflow)
We have no team GPU; training runs on Google Colab.
1. Open `notebooks/colab_setup.ipynb` (File > Open notebook > GitHub) and run all cells. It mounts Drive,
   clones the repo (public, so no token or Colab Secret is needed), installs it, runs the tests and
   prints the GPU type.
2. List the preprocessed splits you need in `SPLITS` (Data cell) to extract them to /content.
3. Training: `notebooks/02_first_experiments.ipynb` is self-contained (Drive shortcut, A100 runtime,
   run all; it resumes after a disconnect and disconnects the runtime when done).
   Before a long GPU session, `python scripts/colab_dry_run.py` runs all the notebooks locally on tiny
   fake data (see its docstring).

Colab rules (full list in CLAUDE.md, "Compute: Colab"): checkpoint to Drive every epoch and use `--resume`;
one zip per split in the shared Drive folder (`voice-detector-data`), extracted to /content each session; Whisper features are
precomputed once and saved to Drive; every logged result records the GPU type.

## Local setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Set the data root (datasets are never committed):
```bash
export VDETECT_DATA=/path/to/datasets
```

## Run the demo
Windows: double-click `scripts\start_demo.bat`. Run guide and troubleshooting: **docs/RUN_DEMO.md**.

## App backend
FastAPI server for the demo: `POST /analyze` (file upload) and `WebSocket /stream` (live microphone),
4 s windows every 2 s, per-window scores, running verdict and transcript. Stores no audio.
How to run it, the JSON shapes and the privacy rules: **app/backend/README.md**.

## Preprocessing
Mono 16 kHz → silero-vad trim of leading/trailing silence → (optional phone copy) → -23 LUFS.
Writes WAVs plus `manifest.csv` (path, label, dataset, speaker_id, duration_s) and `skipped.csv`.
```bash
python scripts/preprocess.py $VDETECT_DATA/raw/X $VDETECT_DATA/proc/X --dataset X --meta X_meta.csv
python scripts/preprocess.py $VDETECT_DATA/raw/X $VDETECT_DATA/proc/X_phone --dataset X --meta X_meta.csv --phone
```
Data sources and the phone-channel plan: docs/DATA_PLAN.md. `--phone` needs ffmpeg with libopus, on PATH or in `VDETECT_FFMPEG` (Colab's apt ffmpeg has it).

ASVspoof 2019 LA and In-the-Wild are downloaded and preprocessed on Colab by
`notebooks/01_data_prep.ipynb` into the shared Drive folder `voice-detector-data`
(`raw/` zips, `processed/<dataset>/<split>/`). `src/vdetect/data/meta.py` builds the `--meta` CSVs.

## EDA (Colab, CPU runtime, ~5-15 min)
`notebooks/00_eda.ipynb`: class balance, durations, duration as a shortcut, ASVspoof attack systems,
speakers, files dropped by preprocessing, content-free audio stats and raw loudness / VAD trim, for every
processed set (plus Gavinn's Indonesian sets if their Drive folder is shortcut into My Drive). Writes
presentation-ready figures and `summary.csv/.md` to `voice-detector-data/results/eda/`. Reads metadata;
decodes audio only for a fixed sample (`--sample` per set and class). CLI equivalent:
```bash
python scripts/eda.py --processed DRIVE/processed --raw DRIVE/raw --shortcut-cache DRIVE/features/shortcut \
    --out DRIVE/results/eda [--sample 300 --seed 0]
```

## Whisper features (E3/E4)
Precomputed once per split with frozen Whisper, saved to Drive as resumable shards:
```bash
python scripts/extract_whisper_features.py $VDETECT_DATA/asvspoof2019_la/train/manifest.csv \
    /content/drive/MyDrive/voice-detector-data/features/whisper-small/asvspoof2019_la/train --language en
```
Load with `vdetect.asr.whisper_features.load_features(out_dir)`.

## First experiments (Colab, GPU runtime)
`notebooks/02_first_experiments.ipynb`: Whisper features for ASVspoof train/dev + ITW, the Whisper
probe, then E1a LCNN clean vs phone-augmented, scored on ITW clean and through 3 phone channels.
Everything resumes from Drive. CLI equivalents:
```bash
python scripts/train.py configs/e1_logspec_cnn.yaml --seed 0 --out CKPT/E1a/seed0 [--resume]
python scripts/score.py CKPT/E1a/seed0/best.pt $VDETECT_DATA/itw/test/manifest.csv results/E1a_s0_itw.csv [--phone amr_nb]
python scripts/probe_whisper.py --train FEAT/asvspoof2019_la/train --eval dev=FEAT/asvspoof2019_la/dev itw=FEAT/itw/test
```

## E2: XLS-R 300M + AASIST (Colab, L4 or A100)
`notebooks/03_xlsr_aasist.ipynb`: GPU latency check, then E2 (RawBoost) and E2-phone (RawBoost + phone
channel) seed 0, fine-tuned end to end from `facebook/wav2vec2-xls-r-300m`, scored on ITW clean and
through 3 phone channels. A finished run keeps only `best.pt` (1.3 GB) on Drive. CLI equivalents:
```bash
python scripts/train.py configs/e2_xlsr_aasist.yaml --seed 0 --out CKPT/E2/seed0 [--resume]
python scripts/score.py CKPT/E2/seed0/best.pt $VDETECT_DATA/itw/test/manifest.csv results/E2_s0_itw.csv [--phone amr_nb]
python scripts/bench_acoustic_latency.py [--device cpu] [--int8]   # ms per 4 s window vs the 2 s deadline
```

## First task: is real time feasible on the target GPU?
```bash
python scripts/bench_whisper_latency.py --wav sample_id.wav --models base small medium --backends openai faster
```
Paste the table into docs/EXPERIMENTS.md (Latency section), with the GPU type.

## Layout
```
configs/            YAML configs, one per experiment
notebooks/          Colab setup and run notebooks
src/vdetect/data    loading, VAD, windowing, manifests
src/vdetect/models  log-spec CNN, AASIST, XLS-R + AASIST
src/vdetect/asr     Whisper features and decoding statistics
src/vdetect/fusion  fusion MLP
src/vdetect/eval    metrics (EER, AUC, F1), bootstrap CIs
src/vdetect/streaming  real-time loop and demo
docs/               decisions and experiment log
```

## Workstreams
| Workstream | Owner | Experiments |
| --- | --- | --- |
| data | | all |
| indo-set | | E6, E8 data |
| acoustic | | E1, E2 |
| asr | | E3, E4, E8 |
| fusion-eval | | E3–E6 |
| realtime | | E7, demo |

## Using Claude Code
Run `claude` in the repo root. It reads CLAUDE.md automatically. Good opening prompts:
- "Read CLAUDE.md and docs/DECISIONS.md, then implement the windowing in src/vdetect/data/windowing.py with tests."
- "Set up the E2 config following Tak et al.; don't touch test-set manifests."
