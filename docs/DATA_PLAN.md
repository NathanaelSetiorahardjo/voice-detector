# Data plan (2026-11-24): open corpora, no recordings of our own

We no longer wait for Team A recordings. Every audio file comes from an openly licensed corpus
whose speakers consented to their recordings being published, or from an existing deepfake
benchmark. This file is the single list of what we use, for what, and under which licence.
Decision log entry: docs/DECISIONS.md, 2026-11-24.

Licences marked *(check)* were not verified against the source page when this was written.
Whoever downloads the corpus checks the licence on the official page first and fixes this table.

## Roles

| Corpus | Real / fake | Role | Licence | Notes |
| --- | --- | --- | --- | --- |
| ASVspoof 2019 LA | both | **T1 train/dev**; eval = test | ODC-By | already in `01_data_prep.ipynb` |
| In-the-Wild | both | **test only** (E5) | CC BY-SA 4.0 (stricter of two) | already in `01_data_prep.ipynb` |
| ASVspoof 5 subset | both | T2 train | *(check)* | size still open |
| MLAAD (+ M-AILABS real) | both | T2 train subset; held-out generators = test | *(check)* | multilingual TTS fakes |
| WaveFake + LJSpeech | both | optional extra test (vocoder fakes) | WaveFake CC BY-SA 4.0 *(check)*; LJSpeech public domain | |
| LibriSpeech test-clean / dev-clean | real | bona fide for our own English clone set (E6-EN) | CC BY 4.0 | readers consented to public release |
| VCTK 0.92 | real | optional train-side bona fide only | CC BY 4.0 | ASVspoof 2019 is built from VCTK: **never a test set** for ASVspoof-trained models |
| Common Voice ID (Indonesian) | real | split BY SPEAKER: `calib` (demo threshold) / `test` (false alarms, E6) | CC0 | **never cloned** (hard rule 3) |
| Indonesian synthetic set (ours) | fake | E6 test: replaces the Team A set | depends on generator ToS | see below; never shared publicly (rule 6) |
| Podcasts | real | **test only**: in-the-wild bona fide, mostly Indonesian | copyright of the show | see below |

## Indonesian test set (E6) without recordings

E6 used to be "team members read 30 sentences, then we clone them". It becomes:

- **Real:** Common Voice ID `test` split (speaker-disjoint from `calib`).
- **Fake, TTS:** stock (built-in, non-cloned) Indonesian voices of the chosen TTS reading the
  **same sentences** as the Common Voice `test` clips, so real and fake are text-matched
  (needed for the E4 confound check: decoding stats must not just measure sentence difficulty).
  No real person's voice is copied.
- **Fake, VC/cloning:** only from consenting teammates' own voices (optional, small), never from
  Common Voice, podcasts or any public figure.
- **Phone copies:** every clip, real and fake, also gets the fixed phone test channels below.

Generators are still open (docs/DECISIONS.md "Open"): one multilingual TTS with Indonesian and one
voice-conversion model. Check Indonesian support and terms of service before generating.

## English clone set (E6-EN, optional, strengthens the paper)

Clone LibriSpeech **test-clean** speakers with one open zero-shot TTS and one VC model, reading
LibriSpeech test-clean transcripts. CC BY 4.0 allows derivatives with attribution; we still never
publish the clones (rule 6). test-clean speakers are disjoint from everything we train on.

## Podcasts (real-speech test set only)

Why: Common Voice is read speech on laptop/phone mics; podcasts give spontaneous, conversational
Indonesian speech with real-world mics, music beds and compression. This is the set where a false
alarm ("your mum's real voice note is fake") would hurt most.

Rules (paper ethics section quotes these):
1. Test only. Never used for training, normalisation, thresholds or early stopping (rule 1).
2. Never cloned, never used as a TTS/VC reference, never redistributed (not even inside the team
   beyond the private Drive folder).
3. Every clip is listed in `sources.csv` (`file,show,episode_url,speaker,licence_note`) so the
   paper can cite it; `vdetect.data.meta.podcast_meta` refuses a clip with no `episode_url`.
4. No public figures' voices are cloned anywhere in the project (podcast hosts included).
5. Clips that contain an AI voice (some shows use TTS intros or ads) are cut out by hand.

## Phone channel

Our users upload phone recordings, so every model must survive the phone channel.
Implementation: `src/vdetect/data/channel.py` (one channel = 300-3400 Hz band-limit, 8 kHz,
narrowband codec, optional packet loss and noise, back to 16 kHz).

| Codec | Stands for | Training augmentation | Phone test copy |
| --- | --- | --- | --- |
| G.711 mu-law / A-law | landline / PSTN | yes | mu-law |
| Opus 6-16 kbps, voip | WhatsApp calls and voice notes | yes | 12 kbps |
| GSM 06.10 | 2G mobile | yes | |
| AMR-NB 4.75-12.2 kbps | GSM/3G mobile calls | **held out** | 12.2 kbps |

- Training: `PhoneAugment(p=0.5)` on the fly. AMR-NB is held out so we can report robustness to a
  codec the model never saw. If ffmpeg lacks an encoder, that codec is skipped (`available_codecs`).
- Test: each test set gets fixed copies `<set>_ph-opus`, `<set>_ph-amr`, `<set>_ph-mulaw`
  (`channel.test_channels()`). The existing `preprocess.py --phone` (Opus 12 kbps) stays valid and
  equals the `ph-opus` copy.
- Paper table: EER clean vs each phone channel, per test set.

## What the hard rules now mean
- Rule 1 test sets: In-the-Wild, held-out MLAAD, Common Voice ID `test`, our Indonesian synthetic
  set, podcasts, LibriSpeech clone set, ASVspoof 2019 eval.
- Rule 7: unchanged in spirit; we collect no private calls and record nobody. Cloning only from
  consenting teammates (optional) and within corpus licences (LibriSpeech test-clean).
