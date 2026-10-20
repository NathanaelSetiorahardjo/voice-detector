# Decision log

Newest first. One line per decision: date · decision · why · who.

| Date | Decision | Why | Who |
| --- | --- | --- | --- |
| 2026-10-20 | In-the-Wild licence recorded as conflicting: Apache 2.0 (Fraunhofer page) vs CC BY-SA 4.0 (Hugging Face card); we follow the stricter CC BY-SA 4.0. Source: huggingface.co/datasets/mueller91/In-The-Wild `release_in_the_wild.zip` (8,161,489,023 bytes). ASVspoof 2019 LA: Open Data Commons Attribution License (LICENSE_text.txt in the record), source Edinburgh DataShare doi:10.7488/ds/2555 `LA.zip` (7,640,952,520 bytes) | The two In-the-Wild sources disagree; we never redistribute the data, so this only affects attribution | team |
| 2026-10-20 | Drive layout: shared folder `voice-detector-data` (owner's My Drive, team = Editor; teammates add a My Drive shortcut). Raw zips in `raw/`, preprocessed output in `processed/<dataset>/<split>/` as `audio.zip` + `manifest.csv` (+ `skipped.csv`). Built by `notebooks/01_data_prep.ipynb` (clean only) | One place for raw and processed data; one zip per split is fast to copy to /content | team |
| 2026-10-20 | ASVspoof 2019 LA keeps the official CM splits (train.trn / dev.trl / eval.trl). Only protocol-listed files are used: the dev/eval flac folders also hold ASV enrolment files not in the CM protocol (dev 24,986 files vs 24,844 lines; eval 71,933 vs 71,237) | Enrolment files are not part of the CM task and have no CM label | team |
| 2026-10-20 | Phone copy codec: resample 16→8 kHz (scipy polyphase), encode Opus with ffmpeg `libopus` at 12 kbps VBR, `-application voip`, Ogg container; decode at 8 kHz, resample back to 16 kHz, length matched to input. ffmpeg found via `VDETECT_FFMPEG` or PATH; `--phone` stops before processing if libopus is missing | Opus narrowband is what VoIP/messenger calls use; 8 kHz caps bandwidth at 4 kHz like a phone line; 12 kbps is a typical rate inside Opus's narrowband range (bitrate open to team review) | team |
| 2026-10-20 | Preprocess order: mono 16 kHz → silero-vad trim (first speech start to last speech end, inner pauses kept; threshold 0.5, pad 30 ms) → phone copy → loudness -23 LUFS (pyloudnorm). Files with no detected speech or < 0.4 s are skipped and listed in `skipped.csv`. Output 16-bit WAV; gain capped so peak ≤ 0.999 | Trim before codec so clean and phone copies share trim points (E4 confound check); normalise last so both are at -23 LUFS; 0.4 s is the BS.1770 minimum block | team |
| 2026-10-19 | Final Indonesian sentence list: excluded 4 more after review (mistranslated "bengal" + bomb; doubled "tapi"; cloned voice introducing itself as "Tasya"; religious content). Re-run with seed 2026 changed only s02, s11, s23, s28. 1208 candidates, 9 exclusions in total | Hand review of the draw; slot-stable sampling kept the other 26 ids unchanged | team |
| 2026-10-19 | Sentence sampling made stable under exclusions (supersedes the row below's draw): filtered pool shuffled once with seed 2026 BEFORE exclusions; slot k takes the first non-excluded of shuffled[k], shuffled[k+30], … Exclusions now 5 (added "terhening" non-standard; illogical "ujian … mendapatkan nilai"). 1208 candidates pass the filters | A later exclusion found by Team A or a reviewer changes only that sentence's id; all other ids keep their sentence | team |
| 2026-10-19 | Indonesian recording sentences = 30 sampled by `scripts/sample_cv_sentences.py` (seed 2026) from Common Voice `server/data/id/sentence-collector.txt`. Filters: 8–15 words (punctuation-only tokens not counted), starts uppercase, ends with . ? !, no digits, no double quotation marks, deduplicated (case/whitespace-insensitive). 3 sentences excluded via `docs/indo_sentences_excluded.txt` (misspelling + sensitive claim; religious content; source typo). 1205 candidates passed | Reproducible ("filters X, seed 2026") instead of hand swaps; first draw had fragments, slang, dialogue and typos | team |
| 2026-10-19 | Compute is Google Colab: per-epoch checkpoints to Drive with --resume, zipped datasets extracted to /content, Whisper features precomputed once to Drive, GPU type logged per result | No team GPU; Colab sessions are pre-emptible and GPU type varies | team |
| 2026-10-19 | Demo threshold set on Common Voice ID calibration split at a target false-alarm rate | Dev-set EER threshold is English and the costly error is flagging real callers | team |
| 2026-10-19 | Fusion is two-stage with precomputed features | Cheaper, and keeps E2/E3/E4 comparison clean | team |
| 2026-10-19 | Whisper language fixed, decoding stats z-normalised on bona fide training speech per language | Avoid language-ID noise; make stats comparable across languages | team |
| 2026-10-19 | Generators: one commercial multilingual TTS with cloning + one voice-conversion model | Indonesian support; gives TTS vs VC split | team (names TBD) |
| 2026-10-19 | T2 uses a fixed ASVspoof 5 subset | Compute budget | team (size TBD) |

## Open
- [ ] Exact generators (check Indonesian support and ToS)
- [ ] ASVspoof 5 subset size
- [ ] Whisper model size (decided by scripts/bench_whisper_latency.py); dev-laptop CPU reference logged 2026-10-20 (only base fits), still needs the demo laptop + Colab runs
- [ ] Which laptop runs the live demo (re-run the latency bench on it before locking the Whisper size)
- [ ] Target false-alarm rate for the demo threshold (e.g. 1% or 5%)
