# CLAUDE.md: project rules for Claude Code

Claude Code reads this file at the start of every session. It is the team's shared memory.
Keep it short and current. If a decision changes, update docs/DECISIONS.md in the same PR.

## Working with us
- After every task, report: what you did, what works now, what's next, and why you stopped.
- Never guess. If something is unclear or missing, stop and ask.

## What we are building
A real-time detector that decides whether speech is bona fide or AI-generated/altered,
with ASR-assisted features. Course: Speech Recognition (BINUS). Goal beyond the course: a paper.

Research question: do frozen Whisper encoder features (E3) and Whisper decoding statistics (E4)
improve spoof detection over an XLS-R + AASIST acoustic model, especially on Indonesian speech?

## Locked design (change only via docs/DECISIONS.md)
- Audio: 16 kHz mono, loudness-normalised, VAD-trimmed. Windows 4 s, hop 2 s.
- Acoustic branch: XLS-R 300M + AASIST, fine-tuned with RawBoost, following Tak et al. (Odyssey 2022).
- ASR branch: FROZEN Whisper. Language is FIXED (never auto-detect). Features:
  pooled encoder output + mean token log-prob + mean token entropy, z-normalised per language
  using bona fide TRAINING speech of that language.
- Fusion: two-stage. Train acoustic branch, freeze it, precompute all features, then train a small MLP.
- Verdict: mean of last 3 window scores vs a threshold set on the Common Voice ID calibration split
  at a target false-alarm rate. EER is the reported metric, not the demo threshold.
- Score convention: higher score = more likely SPOOF. Label 1 = spoof, 0 = bona fide.

## Training regimes
- T1: ASVspoof 2019 LA only.
- T2: T1 + fixed ASVspoof 5 subset + MLAAD/M-AILABS subset (rest of MLAAD held out as unseen generators).

## Hard rules (a violation invalidates results)
1. Test sets (In-the-Wild, held-out MLAAD, Common Voice ID test split, our Indonesian synthetic set,
   podcasts, LibriSpeech clone set, ASVspoof 2019 eval) are NEVER used for training, normalisation
   statistics, early stopping or threshold selection.
2. Splits are defined once in data manifests (CSV) and committed. Never re-split ad hoc.
3. Common Voice speakers are never cloned. Common Voice ID is split BY SPEAKER into calibration and test.
4. Every reported number comes from a config in configs/ plus a seed, and is logged in docs/EXPERIMENTS.md.
5. Report EER as mean ± sd over >= 3 seeds. Indonesian set also gets bootstrap 95% CIs.
6. No audio, checkpoints, or the synthetic Indonesian set are committed or shared publicly.
7. No private phone calls are collected and we record nobody. Cloning only from consenting team
   members or within a corpus licence (LibriSpeech test-clean). Never clone Common Voice speakers,
   podcast speakers or public figures. Podcasts are a real-speech TEST set only, never redistributed.

## Data
docs/DATA_PLAN.md lists every corpus, its role and licence, and the phone-channel plan.
No Team A recordings: real speech comes from open consented corpora, fakes from existing benchmarks
and our own TTS/VC set. Users upload phone recordings, so every test set also gets phone copies
(src/vdetect/data/channel.py); AMR-NB is held out of training augmentation.

## Experiments
E1 baselines (log-spec CNN, AASIST) · E2 XLS-R+AASIST · E3 +Whisper features · E4 +decoding stats ·
E5 cross-dataset (T1/T2 → ITW, MLAAD held-out) · E6 Indonesian (Common Voice ID test vs our
text-matched TTS/VC fakes) · E7 window sweep 2/4/6 s · E8 Whisper WER real vs fake.
E4 confound check: does it hold on the matched set AND the phone copy?

## Real-time budget
Deadline = 2 s per window (the hop). Whisper pads to 30 s: 7.5x per window, ~15x per second of stream.
Mitigations in order: smaller Whisper → faster-whisper (CTranslate2 FP16/INT8) → shorter audio context
(re-check E3 + transcript quality) → decode every other window.

## Compute: Colab
We train on Google Colab, not a team GPU. Sessions die without warning, so:
- Training scripts save a checkpoint to Google Drive every epoch and support `--resume`.
- Datasets live in the shared Drive folder (voice-detector-data) as one zip per split; extract to /content each session
  (never train off the mounted Drive directly). Point VDETECT_DATA at the extracted copy.
- Whisper features are precomputed once and saved to Drive; never recompute per session.
- Every logged result records the GPU type (e.g. T4, L4, A100) alongside config and seed.
- Start each session with notebooks/colab_setup.ipynb. The repo is public: clone without a token.
- Before a long GPU session, run `python scripts/colab_dry_run.py` (all notebooks on tiny fake data).

## Code conventions
- Python >= 3.10. Package lives in src/vdetect. Configs are YAML in configs/.
- Data paths come from configs or env var VDETECT_DATA, never hard-coded.
- Metrics live in src/vdetect/eval/metrics.py. Use compute_eer there; do not reimplement EER elsewhere.
- Add or update a test in tests/ for any change to metrics, windowing or data splits.
- Run `pytest -q` before opening a PR.

## Workflow
- Branches: `<workstream>/<short-desc>`, e.g. `asr/decoding-stats`. PR into main, one reviewer.
- Workstreams: data · indo-set · acoustic · asr · fusion-eval · realtime.
- When a session makes a decision or finds something surprising, add a line to docs/DECISIONS.md.
