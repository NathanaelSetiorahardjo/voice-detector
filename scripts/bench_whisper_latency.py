"""Day-one feasibility check: can Whisper keep up with a 4 s window / 2 s hop stream?

Times, per 4 s window:
  - encoder only (openai backend): the cost of Whisper *features* (E3)
  - full decode with fixed language: the cost of decoding statistics + transcript (E4, demo)
and compares against the 2 s per-window deadline.

Usage:
  python scripts/bench_whisper_latency.py --wav speech_id.wav --models base small medium \
      --backends openai faster --language id

Use a REAL speech clip (Indonesian ideally). Noise or silence makes Whisper hallucinate
and decode times become meaningless.
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

SR = 16000
DEADLINE_S = 2.0


def load_window(path: str | None, window_sec: float) -> np.ndarray:
    n = int(window_sec * SR)
    if path is None:
        print("WARNING: no --wav given, using a synthetic tone. Decode timings will be unrealistic.")
        t = np.arange(n) / SR
        return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    import librosa
    audio, _ = librosa.load(path, sr=SR, mono=True)
    if len(audio) < n:
        audio = np.pad(audio, (0, n - len(audio)))
    return audio[:n].astype(np.float32)


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def time_fn(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return out


def bench_openai(model_name, audio, language, device, warmup, runs):
    import torch
    import whisper

    model = whisper.load_model(model_name, device=device)
    fp16 = device == "cuda"
    padded = whisper.pad_or_trim(torch.from_numpy(audio))  # pads to 30 s
    mel = whisper.log_mel_spectrogram(padded, n_mels=model.dims.n_mels).to(device)
    if fp16:
        mel = mel.half()
    opts = whisper.DecodingOptions(language=language, without_timestamps=True, fp16=fp16)

    with torch.no_grad():
        enc = time_fn(lambda: model.embed_audio(mel.unsqueeze(0)), warmup, runs)
        res_holder = {}

        def full():
            res_holder["r"] = whisper.decode(model, mel, opts)

        dec = time_fn(full, warmup, runs)
    r = res_holder["r"]
    return enc, dec, r.text.strip(), r.avg_logprob


def bench_faster(model_name, audio, language, device, warmup, runs, cpu_threads=0):
    from faster_whisper import WhisperModel

    compute_type = "float16" if device == "cuda" else "int8"
    # cpu_threads=0 keeps CTranslate2's default thread count
    model = WhisperModel(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
    holder = {}

    def full():
        segs, _ = model.transcribe(audio, language=language, beam_size=1,
                                   without_timestamps=True, vad_filter=False,
                                   condition_on_previous_text=False)
        segs = list(segs)  # generator: must be consumed to actually decode
        holder["text"] = " ".join(s.text.strip() for s in segs)
        holder["lp"] = float(np.mean([s.avg_logprob for s in segs])) if segs else float("nan")

    dec = time_fn(full, warmup, runs)
    return None, dec, holder["text"], holder["lp"]


def ms(xs):
    return f"{1000 * statistics.median(xs):.0f}" if xs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default=None)
    ap.add_argument("--models", nargs="+", default=["base", "small"])
    ap.add_argument("--backends", nargs="+", default=["openai", "faster"], choices=["openai", "faster"])
    ap.add_argument("--language", default="id")
    ap.add_argument("--window-sec", type=float, default=4.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="faster-whisper CPU threads (0 = CTranslate2 default)")
    args = ap.parse_args()

    try:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    except ImportError:
        device, gpu = args.device or "cpu", "CPU"

    audio = load_window(args.wav, args.window_sec)
    print(f"Device: {gpu} | window {args.window_sec}s | deadline {DEADLINE_S}s per window\n")

    rows = []
    for m in args.models:
        for b in args.backends:
            try:
                if b == "openai":
                    enc, dec, text, lp = bench_openai(m, audio, args.language, device, args.warmup, args.runs)
                else:
                    enc, dec, text, lp = bench_faster(m, audio, args.language, device, args.warmup, args.runs,
                                                      args.cpu_threads)
            except Exception as e:  # keep going if one combo fails
                print(f"[{m}/{b}] failed: {e}")
                continue
            med = statistics.median(dec)
            rows.append((m, b, ms(enc), ms(dec), "yes" if med < DEADLINE_S else "NO", text[:60], lp))

    print("| Whisper | Backend | Encoder ms/window | Full decode ms/window | Fits 2 s? |")
    print("| --- | --- | --- | --- | --- |")
    for m, b, e, d, ok, _, _ in rows:
        print(f"| {m} | {b} | {e} | {d} | {ok} |")
    print("\nTranscripts (sanity check, should match the clip):")
    for m, b, *_, text, lp in rows:
        print(f"  {m}/{b}: avg_logprob={lp:.3f} | {text}")
    print("\nNote: the acoustic branch (XLS-R + AASIST) also needs time inside the same 2 s budget.")
    print("Paste the table into docs/EXPERIMENTS.md -> Latency.")


if __name__ == "__main__":
    main()
