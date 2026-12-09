# Sample clips (local only)

Audio is **never committed** (CLAUDE.md hard rule 6): everything in this folder except this README
and `manifest.example.json` is git-ignored. Each teammate puts the clips here on their own computer.

## Allowed sources (docs/DATA_PLAN.md)

| Kind | Source | Licence (per DATA_PLAN.md) |
| --- | --- | --- |
| real | Common Voice ID (Indonesian) clip | CC0 |
| real | LibriSpeech test-clean / dev-clean clip | CC BY 4.0 |
| fake | ASVspoof 2019 LA clip | ODC-By |

Do not use: VCTK clips (ASVspoof 2019 is built from VCTK), podcast clips, any public figure's
voice, clips recorded from teammates or anyone else, or any Common Voice speaker as a clone target.
Prefer clips from an **evaluation/test split** so the demo does not play data the model was trained on.

## Clip requirements

- At least 4 s of speech (the server rejects under 3 s), under 25 MB, any format ffmpeg reads.
- The server's language is fixed (`language: id` in `configs/app.yaml`), so use Indonesian clips for
  a meaningful demo. If a clip's `language` in the manifest differs from the server's, the result
  screen warns that the transcript may be unreliable.

## manifest.json

Copy `manifest.example.json` to `manifest.json` and fill in real file names and the real source of
each clip (corpus, clip id, split). Fields: `id`, `file`, `title.id`, `title.en`, `kind`
(`real` | `fake`), `language` (`id` | `en`), `source`, `licence`. The source and licence are shown
under the result. Keep titles neutral: do not reveal whether a clip is real or fake before the result.
