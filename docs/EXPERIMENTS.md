# Experiment log

Every reported number goes here. EER in %, mean ± sd over seeds.
Columns: test sets are In-the-Wild (ITW), MLAAD held-out (MLAAD-H), Indonesian clean (ID), Indonesian phone (ID-ph).

| ID | Config | Train | Seeds | Dev EER | ITW EER | MLAAD-H EER | ID EER | ID-ph EER | Commit | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-enc | scripts/probe_whisper.py --features enc (Whisper small) | T1 | n/a | | | | | | | logistic regression, deterministic |
| P-dec | scripts/probe_whisper.py --features dec (Whisper small) | T1 | n/a | | | | | | | |
| P-both | scripts/probe_whisper.py --features both (Whisper small) | T1 | n/a | | | | | | | |
| E1a | configs/e1_logspec_cnn.yaml | T1 | | | | | | | | |
| E1a-phone | configs/e1_logspec_cnn_phone.yaml | T1 + phone aug | | | | | | | | |
| E1b | configs/e1_aasist.yaml | T1 | | | | | | | | |
| E2 | configs/e2_xlsr_aasist.yaml | T1 + RawBoost | | | | | | | | |
| E2-phone | configs/e2_xlsr_aasist_phone.yaml | T1 + RawBoost + phone aug | | | | | | | | |
| E2-frozen | configs/e2f_xlsr_aasist_frozen_t4.yaml | T1 + RawBoost | | | | | | | | XLS-R frozen (12 layers), AASIST trained; T4 variant, NOT E2. Dev = 6,000-file DEV subset |
| E2-mlp | configs/fusion_control.yaml on frozen E2 | head on LA dev | | | | | | | | control: E2 embedding only, same head as E3/E4 (notebook 04) |
| E3 | configs/e3_fusion.yaml on frozen E2 + Whisper small | head on LA dev | | | | | | | | E2 embedding + Whisper encoder mean/std (notebook 04) |
| E4 | configs/e4_fusion.yaml on frozen E2 + Whisper small | head on LA dev | | | | | | | | E3 + decoding stats (notebook 04) |
| E2-frozen-mlp / E3-frozen / E4-frozen | same configs on frozen E2-frozen | head on LA dev | | | | | | | | fusion on the T4 variant; never compare with E3/E4 on full E2 |

## Phone channel (EER %, file level; AMR-NB never seen in training)
| ID | Test set | Clean | Opus 12k | AMR-NB 12.2k | mu-law | Seeds | Commit | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1a | ITW | | | | | | | |
| E1a-phone | ITW | | | | | | | |
| E2 | ITW | | | | | | | |
| E2-phone | ITW | | | | | | | |

## E6 Indonesian, clean audio (2026-12-15, PRELIMINARY: one seed)
Real = `cv_id/test`, fake = `indo_fake/test` (TTS) + `indo_fake_vc/test` (VC). File-level EER in %, higher score = spoof,
so 50% = chance and above 50% = the fakes score as MORE real than the real clips. [95% CI], bootstrap over real speakers and fake clips.

| ID | Seed | Fakes | Real / fake clips | EER, all clips | EER, clips >= 3 s |
| --- | --- | --- | --- | --- | --- |
| E2-frozen | 0 | all fakes | 16,915 / 19,571 | 63.2 [59.8, 66.6] | 56.9 [51.2, 61.1] |
| E2-frozen | 0 | TTS female (OmniVoice f1) | 16,915 / 9,684 | 49.6 [44.9, 52.9] | 37.8 [27.9, 44.4] |
| E2-frozen | 0 | TTS male (OmniVoice m1) | 16,915 / 9,687 | 82.0 [78.7, 84.8] | 80.4 [74.1, 85.4] |
| E2-frozen | 0 | VC (kNN-VC) | 16,915 / 200 | 41.8 [37.0, 46.3] | 28.1 [20.3, 33.7] |
| E2-phone | 0 | all fakes | 16,915 / 19,571 | 74.6 [70.9, 77.6] | 77.5 [72.7, 80.6] |
| E2-phone | 0 | TTS female (OmniVoice f1) | 16,915 / 9,684 | 67.0 [61.5, 70.6] | 68.9 [62.2, 73.0] |
| E2-phone | 0 | TTS male (OmniVoice m1) | 16,915 / 9,687 | 86.5 [83.1, 88.6] | 90.6 [87.6, 92.6] |
| E2-phone | 0 | VC (kNN-VC) | 16,915 / 200 | 54.2 [49.7, 59.2] | 45.1 [35.8, 51.1] |

False alarms and detection at a threshold set for 10% false alarms on `cv_id/calib` only (all clips):

| ID | Real test clips flagged | TTS caught | VC caught |
| --- | --- | --- | --- |
| E2-frozen | 21.0% | 6.7% | 33.5% |
| E2-phone | 16.1% | 0.9% | 13.0% |

- Configs: `configs/e2f_xlsr_aasist_frozen_t4.yaml` and `configs/e2_xlsr_aasist_phone.yaml`, both trained on T1 (English) only.
  Checkpoints `best.pt` seed 0, SHA-256 `dc995da1edf2...` (E2-frozen) and `54536d28d5de...` (E2-phone).
- Scored with `scripts/score.py` (commit 71d2314) on an NVIDIA GeForce RTX 5070 Laptop GPU, torch 2.8.0+cu128, not int8.
  The clips >= 3 s column matches what the app accepts (`min_speech_sec`).
- Checks: E2-phone's In-the-Wild scores have the right sign (11.4% EER); its fp32 and autocast scores agree on 450 clips
  (largest difference 0.21 logits). So this is not a label flip or a precision problem.
- Reading: neither model detects the TTS fakes reliably; E2-frozen separates VC only partly. The cause is open: both models
  were trained on English speech only. Background level alone does not explain it: the male TTS voice fools the models most, yet its
  median level (-42 dBFS) is close to real speech (-44); the female voice is far quieter (-62) (all clips, 10th-percentile frame energy).
- Caveats: Common Voice clips were MP3 before preprocessing and the fakes never were; VC has only 200 clips (64 of >= 3 s).
- Still to do: at least 3 seeds (hard rule 5), phone copies (ID-ph), full E2.

## Latency
| Date | GPU | Whisper | Backend | Encoder ms/window | Full decode ms/window | Fits 2 s? |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-20 | none (CPU, dev laptop) | base | openai | 649 | 819 | yes |
| 2026-10-20 | none (CPU, dev laptop) | base | faster | - | 710 | yes |
| 2026-10-20 | none (CPU, dev laptop) | small | openai | 2164 | 2796 | NO |
| 2026-10-20 | none (CPU, dev laptop) | small | faster | - | 2097 | NO |
| 2026-10-20 | none (CPU, dev laptop) | medium | openai | 8908 | 13334 | NO |
| 2026-10-20 | none (CPU, dev laptop) | medium | faster | - | 7263 | NO |
| 2026-10-20 | none (CPU, dev laptop) | small | faster, cpu_threads=8 | - | 2126 | NO |

### 2026-10-20 dev laptop (slowest-machine reference, NOT the demo machine)
- Machine: Intel Core i7-1165G7 (4 cores / 8 threads), 7.7 GB RAM, Windows 11, on AC power, Balanced power plan.
  GPU: NVIDIA GeForce MX350 2 GB, not used (CPU-only run).
- Software: Python 3.10.9, torch 2.14.1+cpu, openai-whisper 20250625 (FP32), faster-whisper 1.2.1 /
  CTranslate2 4.8.3 (INT8), librosa 0.11.0.
- Command (script at commit a2a6bdb):
  `python scripts/bench_whisper_latency.py --wav data/test_clip.wav --models base small medium --backends openai faster --language id --device cpu`
  Medians of 10 runs after 2 warm-up runs. faster-whisper has no separate encoder timing.
- Clip: team member reading s01 of docs/indo_sentences.csv (phone MP3, 48 kHz mono, 8.0 s),
  converted with ffmpeg to 16 kHz mono WAV; the benchmark uses the first 4 s window.
- Transcripts of the 4 s window ("Kalau banyak berlatih"): base gets it wrong on both backends
  ("Kalau bajak berlati", avg_logprob -0.66 / -0.68); small and medium get it right
  (avg_logprob -0.35 to -0.44).
- Result: only base fits the 2 s deadline on this CPU (0.7-0.8 s). small/faster misses by ~0.1 s
  (2.10 s); small/openai's encoder alone (2.16 s) is already over budget. medium is 3.6-6.7x over.
  These timings are Whisper only; XLS-R + AASIST has to fit in the same 2 s (see "Acoustic model latency").

### 2026-10-20 dev laptop: faster-whisper small, cpu_threads=8
- Same machine, clip and settings as above (faster-whisper already runs with beam_size=1,
  without_timestamps=True, INT8), plus `--cpu-threads 8`.
- Repeated 4 times, alternating with the default thread count. Each value is itself a median of 10 runs:
  - cpu_threads=8: 2063, 2301, 2157, 2095 ms (median 2126) -> table row above
  - default threads: 1881, 1992, 2023, 1911 ms (median ~1950); the first run above gave 2097
- 8 threads is slower than the default in every repeat: the CPU has 4 physical cores, and the
  extra hyperthreads compete instead of helping. Use the default.
- Run-to-run noise is ~10%, so small/faster on this laptop sits right on the 2 s line with no margin
  and no time left for XLS-R + AASIST. Treat it as not fitting here.

## How to run the latency benchmark on your laptop
Run this on mains power, close other heavy apps, and use a real Indonesian speech clip
(e.g. you reading s01 of docs/indo_sentences.csv, about 5-8 s). Never commit the clip.
The first run downloads about 3.5 GB of models (base + small + medium, both backends).

**Windows (PowerShell)**, from the repo root:
```powershell
winget install --id Gyan.FFmpeg -e           # then open a NEW terminal so ffmpeg is on PATH
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install librosa soundfile openai-whisper faster-whisper
ffmpeg -y -i data\test_clip.mp3 -ac 1 -ar 16000 -c:a pcm_s16le data\test_clip.wav
# optional: keep the model downloads off a full C: drive
$env:XDG_CACHE_HOME = "D:\whisper-cache"; $env:HF_HOME = "D:\whisper-cache\hf"
.venv\Scripts\python scripts\bench_whisper_latency.py --wav data\test_clip.wav `
    --models base small medium --backends openai faster --language id --device cpu
```

**macOS / Linux**, from the repo root:
```bash
brew install ffmpeg                          # Linux: sudo apt install ffmpeg
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch librosa soundfile openai-whisper faster-whisper
ffmpeg -y -i data/test_clip.mp3 -ac 1 -ar 16000 -c:a pcm_s16le data/test_clip.wav
.venv/bin/python scripts/bench_whisper_latency.py --wav data/test_clip.wav \
    --models base small medium --backends openai faster --language id --device cpu
```

Then:
1. Check the transcripts it prints match what you said. If not, the clip is wrong; don't log the numbers.
2. Run it twice. Numbers vary ~10% between runs; if they differ a lot, something else is using the CPU.
3. For the app's end-to-end time per window (speech check + loudness + scorer + Whisper), also run
   `python scripts/bench_backend_latency.py --wav data/test_clip.wav --whisper base` (and `small`);
   it needs the full install (`pip install -r requirements.txt` then `pip install -e .`), see
   app/backend/README.md. Note its output in your machine section.
4. Add the rows to the Latency table above (Date, GPU = `none (CPU, <your laptop>)`), plus a short
   section with your CPU, cores/threads, RAM, OS, power state and the package versions
   (`.venv/Scripts/python -m pip show torch openai-whisper faster-whisper ctranslate2`).

## Acoustic model latency (E2: XLS-R 300M + AASIST, one 4 s window, batch 1)
| Date | Machine | Precision | Median ms/window | Fits 2 s alone? | Left for Whisper |
| --- | --- | --- | --- | --- | --- |
| 2026-12-03 | cloud CPU, 4 vCPU Intel Xeon 2.1 GHz | fp32 | 507 | yes | ~1.5 s |
| 2026-12-03 | cloud CPU, 4 vCPU Intel Xeon 2.1 GHz | int8 dynamic (Linear) | 324 | yes | ~1.7 s |

- `python scripts/bench_acoustic_latency.py [--int8]` (commit of patch 0007), torch 2.15.0, Python 3.13,
  8 runs after 2 warm-ups, random weights with the real XLS-R 300M architecture (timing does not depend
  on the weights). int8 accuracy is unmeasured: never report E2 numbers for int8 without re-scoring.
- Combined with the 2026-10-20 dev-laptop Whisper numbers (different machine, so only indicative):
  Whisper small (~2 s) + E2 does NOT fit on a laptop-class CPU; Whisper base (~0.8 s) + E2 (~0.5 s) would.
  Still to measure: dev laptop, the demo machine, Colab GPU (notebook 03 saves `results/latency_e2_*.txt`).
