# Decision log

Newest first. One line per decision: date · decision · why · who.

| Date | Decision | Why | Who |
| --- | --- | --- | --- |
| 2026-10-19 | Compute is Google Colab: per-epoch checkpoints to Drive with --resume, zipped datasets extracted to /content, Whisper features precomputed once to Drive, GPU type logged per result | No team GPU; Colab sessions are pre-emptible and GPU type varies | team |
| 2026-10-19 | Demo threshold set on Common Voice ID calibration split at a target false-alarm rate | Dev-set EER threshold is English and the costly error is flagging real callers | team |
| 2026-10-19 | Fusion is two-stage with precomputed features | Cheaper, and keeps E2/E3/E4 comparison clean | team |
| 2026-10-19 | Whisper language fixed, decoding stats z-normalised on bona fide training speech per language | Avoid language-ID noise; make stats comparable across languages | team |
| 2026-10-19 | Generators: one commercial multilingual TTS with cloning + one voice-conversion model | Indonesian support; gives TTS vs VC split | team (names TBD) |
| 2026-10-19 | T2 uses a fixed ASVspoof 5 subset | Compute budget | team (size TBD) |

## Open
- [ ] Exact generators (check Indonesian support and ToS)
- [ ] ASVspoof 5 subset size
- [ ] Whisper model size (decided by scripts/bench_whisper_latency.py)
- [ ] Target false-alarm rate for the demo threshold (e.g. 1% or 5%)
