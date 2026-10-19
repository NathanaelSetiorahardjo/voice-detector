# Real-Time AI Voice Detection with ASR-Assisted Features

Speech Recognition course project, BINUS. Detects AI-generated or altered speech in real time,
fusing an XLS-R + AASIST acoustic model with frozen Whisper features and decoding statistics.

Read **CLAUDE.md** first: design decisions and hard rules live there.

## Setup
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

## First task: is real time feasible on our GPU?
```bash
python scripts/bench_whisper_latency.py --wav sample_id.wav --models base small medium --backends openai faster
```
Paste the table into docs/EXPERIMENTS.md (Latency section).

## Layout
```
configs/            YAML configs, one per experiment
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
