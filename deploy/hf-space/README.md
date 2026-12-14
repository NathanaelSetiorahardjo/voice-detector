---
title: CekSuara Detector
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Real vs synthetic speech, BINUS course project demo
---

# CekSuara detector (inference endpoint)

Scores speech as bona fide or synthetic. Course project for Speech Recognition at BINUS; code at
[NathanaelSetiorahardjo/voice-detector](https://github.com/NathanaelSetiorahardjo/voice-detector)
(`deploy/hf-space/`, `app/backend/`).

- `POST /analyze`: send an audio file as the raw request body (wav, mp3, m4a, ogg/opus...). Returns
  per-window scores (4 s windows, 2 s hop, 0-1, higher = more likely synthetic), the file score
  (mean of all windows, 0-100), a band and a transcript. Contract: `app/backend/README.md`.
- `GET /health`: which model is loaded and whether it is calibrated.
- `/`: a test page for the same upload path.

The score is **an estimate, not proof**. Model: XLS-R 300M (frozen, 12 layers) + AASIST
("E2-frozen"), trained on ASVspoof 2019 LA, calibrated on Common Voice Indonesian. The weights are
private and are not part of this Space. Uploaded audio is never stored or logged.
