"""End-to-end per-window latency of the app backend (speech check + loudness + scorer + Whisper).

scripts/bench_whisper_latency.py times Whisper alone; this times what the live app actually does
for every 4 s window, with the scorer and transcriber from configs/app.yaml (or --config).

Usage (repo root, after `pip install -e .`):
  python scripts/bench_backend_latency.py --wav data/test_clip.wav
  python scripts/bench_backend_latency.py --wav data/test_clip.wav --whisper small --backend openai

Use a REAL speech clip of at least 8 s (Indonesian ideally); never commit it. The first run
downloads the Whisper weights.
"""
from __future__ import annotations

import argparse
import statistics
import time

DEADLINE_MS = 2000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--config", default=None, help="default: configs/app.yaml")
    ap.add_argument("--whisper", default=None, help="override transcriber.model (base, small)")
    ap.add_argument("--backend", default=None, choices=["openai", "faster", "scorer", "none"])
    ap.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    ap.add_argument("--repeats", type=int, default=3, help="passes over the clip")
    args = ap.parse_args(argv)

    from vdetect.preprocess import load_audio
    from vdetect.streaming import StreamProcessor, build_engine, load_config
    cfg = load_config(args.config)
    tr = dict(cfg.transcriber)
    if args.whisper:
        tr["model"] = args.whisper
    if args.backend:
        tr["backend"] = args.backend
    if args.device:
        tr["device"] = args.device
    cfg.transcriber = tr
    audio = load_audio(args.wav)
    if len(audio) < cfg.window_len * 2:
        raise SystemExit("clip must be at least 8 s long")

    t0 = time.perf_counter()
    engine = build_engine(cfg)
    engine.warmup()
    print(f"load + warm-up: {time.perf_counter() - t0:.1f} s | scorer {type(engine.scorer).__name__}"
          f" | transcriber {tr.get('backend')}/{tr.get('model')} | language {cfg.language}")

    timings = []
    for _ in range(args.repeats):
        proc = StreamProcessor(engine, input_sr=cfg.sample_rate)
        for i in range(0, len(audio), cfg.hop_len):     # one hop at a time, like a live stream
            proc.feed(audio[i:i + cfg.hop_len])
        timings += proc.timings
    scored = [t for t in timings if "scorer_ms" in t]       # windows with speech
    rows = {"prep_ms": [t["prep_ms"] for t in timings],
            "scorer_ms": [t["scorer_ms"] for t in scored],
            "total_ms": [t["total_ms"] + t["decode_ms"] for t in timings]}
    text_rows = [t["whisper_ms"] for t in scored if "whisper_ms" in t]

    def med(xs):
        return f"{statistics.median(xs):.0f}" if xs else "-"
    worst = max(rows["total_ms"]) if rows["total_ms"] else float("nan")
    print(f"\nwindows timed: {len(timings)}, with speech: {len(scored)} "
          "(Whisper transcribes every other window)")
    print("| prep ms | scorer ms | Whisper ms (text windows) | total ms median | total ms max | Fits 2 s? |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(f"| {med(rows['prep_ms'])} | {med(rows['scorer_ms'])} | {med(text_rows)} | "
          f"{med(rows['total_ms'])} | {worst:.0f} | {'yes' if worst < DEADLINE_MS else 'NO'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
