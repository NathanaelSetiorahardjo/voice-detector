"""Latency of the E2 acoustic model (XLS-R 300M + AASIST) per 4 s window vs the 2 s deadline.

  python scripts/bench_acoustic_latency.py [--device cpu|cuda] [--threads N] [--int8] [--runs 10]

Uses the real XLS-R 300M architecture with RANDOM weights by default (timing depends on the
architecture, not the weights; no 1.2 GB download). --pretrained loads the real weights instead.
One window at a time (batch 1), as in the live demo. Medians after warm-up runs.

--int8: dynamic int8 quantisation of the Linear layers (CPU only). A latency option for the demo;
any accuracy number with it must be re-measured, never assumed equal to fp32.
Whisper runs in the same 2 s, so the budget left for Whisper = 2 s - this number
(scripts/bench_whisper_latency.py).
"""
from __future__ import annotations

import argparse
import platform
import statistics
import time

import torch

from vdetect.models.aasist import XLSR_300M, XLSRAASIST

SR = 16000
DEADLINE_S = 2.0
# facebook/wav2vec2-xls-r-300m config.json (architecture fields), so --pretrained is not needed
XLSR_300M_ARCH = dict(
    hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
    hidden_act="gelu", conv_dim=(512,) * 7, conv_stride=(5, 2, 2, 2, 2, 2, 2),
    conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_bias=True, feat_extract_norm="layer",
    feat_extract_activation="gelu", do_stable_layer_norm=True, num_conv_pos_embeddings=128,
    num_conv_pos_embedding_groups=16)


def build(pretrained: bool) -> torch.nn.Module:
    if pretrained:
        return XLSRAASIST(XLSR_300M, pretrained=True)
    torch.manual_seed(0)
    return XLSRAASIST(ssl_config=XLSR_300M_ARCH)


def bench(model, device, window_sec, runs, warmup, amp):
    x = torch.randn(1, int(window_sec * SR), device=device) * 0.1
    cuda = device.startswith("cuda")
    times = []
    with torch.inference_mode():
        for i in range(warmup + runs):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=amp, enabled=cuda and amp is not None):
                model(x)
            if cuda:
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - t0)
    return times


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--int8", action="store_true", help="dynamic int8 Linear layers (CPU)")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--window-sec", type=float, default=4.0)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model = build(args.pretrained).eval()
    if args.int8:
        if args.device != "cpu":
            raise SystemExit("--int8 is CPU only")
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.to(args.device)
    amp = None
    if args.device.startswith("cuda"):
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    times = bench(model, args.device, args.window_sec, args.runs, args.warmup, amp)
    med = statistics.median(times)
    dev = (torch.cuda.get_device_name(0) if args.device.startswith("cuda")
           else f"CPU {platform.processor() or platform.machine()}, {torch.get_num_threads()} threads")
    prec = "int8 dynamic" if args.int8 else (str(amp).replace("torch.", "") if amp else "fp32")
    print(f"device: {dev} | torch {torch.__version__} | {prec} | "
          f"{'pretrained' if args.pretrained else 'random'} weights")
    print(f"XLS-R 300M + AASIST, {args.window_sec:g} s window, batch 1: median {1000 * med:.0f} ms "
          f"(min {1000 * min(times):.0f}, max {1000 * max(times):.0f}, {args.runs} runs)")
    left = DEADLINE_S - med
    print(f"fits the {DEADLINE_S:g} s deadline: {'yes' if left > 0 else 'NO'}; "
          f"left for Whisper: {1000 * left:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
