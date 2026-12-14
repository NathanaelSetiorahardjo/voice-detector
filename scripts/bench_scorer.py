"""CPU/GPU time of the app's spoof scorer per 4 s window (batch 1, as in the live demo).

  py -3.10 scripts/bench_scorer.py                       # the scorer configs/app.yaml would load
  py -3.10 scripts/bench_scorer.py --checkpoint checkpoints/E2-frozen/best.pt
  py -3.10 scripts/bench_scorer.py --arch all [--threads 4]   # every model type, RANDOM weights
  add --int8 to time the int8 CPU variant (configs/app.yaml scorer.int8)

--arch uses the real architectures with random weights (timing depends on the architecture, not
the weights; nothing is downloaded): lite, e1a (LCNN width 16), e2-frozen (XLS-R 300M, first 12
layers + AASIST), e2 (all 24 layers + AASIST), e3-frozen (e2-frozen + Whisper-small encoder,
30 s padded, no decoding). Scores of random models mean nothing; only the times do.
The app also runs its own Whisper transcriber per window (configs/app.yaml transcriber), so the
2 s budget is shared: scorer + transcriber + preprocessing must stay under the 2 s hop.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import time

import numpy as np

SR = 16000
DEADLINE_S = 2.0
WHISPER_SMALL = dict(n_mels=80, n_audio_ctx=1500, n_audio_state=768, n_audio_head=12,
                     n_audio_layer=12, n_vocab=51865, n_text_ctx=448, n_text_state=768,
                     n_text_head=12, n_text_layer=12)


def random_scorer(arch: str, device: str, int8: bool = False):
    import torch
    from vdetect.streaming import model_scorer as ms
    torch.manual_seed(0)
    if arch == "lite":
        from vdetect.lite import FEATURE_DIM, LiteModel
        rng = np.random.default_rng(0)
        m = LiteModel(np.zeros(FEATURE_DIM), np.ones(FEATURE_DIM),
                      [rng.standard_normal((FEATURE_DIM, 128)) * 0.05,
                       rng.standard_normal((128, 1)) * 0.05], [np.zeros(128), np.zeros(1)])
        s = ms.LiteScorer.__new__(ms.LiteScorer)
        s.model, s.kind, s.path, s.device, s.experiment = m, "lite", None, "cpu", "lite"
        return s
    if arch == "e1a":
        from vdetect.models.logspec_cnn import LogSpecLCNN
        model, cfg = LogSpecLCNN(width=16), {"name": "logspec_lcnn"}
    else:
        try:
            from bench_acoustic_latency import XLSR_300M_ARCH          # run as a script
        except ImportError:
            from scripts.bench_acoustic_latency import XLSR_300M_ARCH  # imported from the repo root
        from vdetect.models.aasist import XLSRAASIST
        kw = {"freeze_ssl": True, "ssl_layers": 12} if arch in ("e2-frozen", "e3-frozen") else {}
        model = XLSRAASIST(ssl_config=dict(XLSR_300M_ARCH), **kw)
        cfg = {"name": "xlsr_aasist", **kw}
    ck = {"model": {}, "config": {"experiment": arch, "model": cfg, "train": {"amp": "fp16"}}}
    acoustic = ms.AcousticScorer("random", device, ck=ck, model=model,
                                 int8=int8 and arch != "e3-frozen")
    if arch != "e3-frozen":
        return acoustic
    from whisper.model import ModelDimensions, Whisper
    from vdetect.asr.whisper_features import WhisperFeaturizer
    from vdetect.fusion.embeddings import AcousticEmbedder
    from vdetect.fusion.mlp import FusionMLP
    w = Whisper(ModelDimensions(**WHISPER_SMALL))
    feat = WhisperFeaturizer("small", "id", device=device, model=w, decode=False)
    if int8:
        model = ms.quantize_int8(model.eval())
    emb = AcousticEmbedder(None, device=device, model=model, config=ck["config"])
    dims = {"e2": emb.dim, "enc": 2 * WHISPER_SMALL["n_audio_state"]}
    norm = {b: {"mean": [0.0] * d, "std": [1.0] * d} for b, d in dims.items()}
    head = FusionMLP(sum(dims.values()))
    fck = {"model": head.state_dict(), "config": {"experiment": "E3-frozen", "mlp": {},
           "fusion": {"blocks": ["e2", "enc"], "in_dim": sum(dims.values()), "norm": norm,
                      "whisper": "small"}}}
    return ms.FusionScorer("random", device, "id", ck=fck, featurizer=feat, embedder=emb)


def time_scorer(scorer, runs: int, warmup: int = 2) -> list[float]:
    rng = np.random.default_rng(0)
    w = (0.05 * rng.standard_normal(4 * SR)).astype(np.float32)
    for _ in range(warmup):
        scorer.score(w)
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        scorer.score(w)
        out.append(time.perf_counter() - t0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", help="a best.pt / lite.npz (default: configs/app.yaml's list)")
    ap.add_argument("--arch", help="lite | e1a | e2-frozen | e2 | e3-frozen | all (random weights)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--int8", action="store_true", help="CPU: int8 Linear layers (scorer.int8)")
    args = ap.parse_args(argv)
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    print(f"{platform.processor() or platform.machine()} | torch {torch.__version__} | "
          f"device {args.device} | threads {torch.get_num_threads()}")
    if args.arch:
        archs = ["lite", "e1a", "e2-frozen", "e2", "e3-frozen"] if args.arch == "all" else [args.arch]
        scorers = [(a, lambda a=a: random_scorer(a, args.device, args.int8)) for a in archs]
    else:
        from vdetect.streaming import load_config
        from vdetect.streaming.model_scorer import build_scorer
        cfg = load_config().scorer
        ck = args.checkpoint or cfg.get("checkpoint")
        int8 = args.int8 or bool(cfg.get("int8", False))
        scorers = [("configured", lambda: build_scorer(ck, args.device,
                                                       acoustic_checkpoint=cfg.get("acoustic_checkpoint"),
                                                       whisper_cache=cfg.get("whisper_cache"),
                                                       int8=int8))]
    for name, make in scorers:
        s = make()
        if name == "configured":
            name = f"{s.info()['experiment']} ({s.info()['checkpoint']})"
        t = time_scorer(s, args.runs)
        med = statistics.median(t)
        p90 = sorted(t)[max(0, int(round(0.9 * len(t))) - 1)]
        verdict = "fits" if med < DEADLINE_S else "OVER"
        print(f"{name:12s} median {med * 1000:8.1f} ms  p90 {p90 * 1000:8.1f} ms  "
              f"({verdict} the {DEADLINE_S:.0f} s hop, before the transcriber)", flush=True)
        del s
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
