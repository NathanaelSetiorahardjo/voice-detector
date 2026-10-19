# Experiment log

Every reported number goes here. EER in %, mean ± sd over seeds.
Columns: test sets are In-the-Wild (ITW), MLAAD held-out (MLAAD-H), Indonesian clean (ID), Indonesian phone (ID-ph).

| ID | Config | Train | Seeds | Dev EER | ITW EER | MLAAD-H EER | ID EER | ID-ph EER | Commit | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1a | configs/e1_logspec_cnn.yaml | T1 | | | | | | | | |
| E1b | configs/e1_aasist.yaml | T1 | | | | | | | | |
| E2 | configs/e2_xlsr_aasist.yaml | T1 | | | | | | | | |

## Latency
| Date | GPU | Whisper | Backend | Encoder ms/window | Full decode ms/window | Fits 2 s? |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-20 | none (CPU, dev laptop) | base | openai | 649 | 819 | yes |
| 2026-10-20 | none (CPU, dev laptop) | base | faster | - | 710 | yes |
| 2026-10-20 | none (CPU, dev laptop) | small | openai | 2164 | 2796 | NO |
| 2026-10-20 | none (CPU, dev laptop) | small | faster | - | 2097 | NO |
| 2026-10-20 | none (CPU, dev laptop) | medium | openai | 8908 | 13334 | NO |
| 2026-10-20 | none (CPU, dev laptop) | medium | faster | - | 7263 | NO |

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
  These timings are Whisper only; XLS-R + AASIST has to fit in the same 2 s and was not measured.
