"""Precompute frozen Whisper features (E3 encoder pooling + E4 decoding stats) for one split.

Reads a preprocessed split (manifest.csv + 16 kHz WAVs), windows every file (config window/hop),
and writes resumable shards to OUT_DIR (put OUT_DIR on Drive). Re-run the same command after a
Colab disconnect: finished shards are skipped. Never recompute features per session (CLAUDE.md).

Usage (Colab, after colab_setup.ipynb extracted the split to /content/data):
  python scripts/extract_whisper_features.py /content/data/asvspoof2019_la/train/manifest.csv \
      /content/drive/MyDrive/voice-detector-data/features/whisper-small/asvspoof2019_la/train \
      --language en

The language is FIXED per evaluation set (never auto-detect): ASVspoof/In-the-Wild/LibriSpeech
are English (en), Common Voice ID and our Indonesian set are Indonesian (id).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from vdetect.asr.whisper_features import WhisperFeaturizer, extract_manifest

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--audio-root", type=Path, help="default: the manifest's folder")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--model", help="Whisper size; default: config whisper.model")
    ap.add_argument("--language", help="fixed language code; default: config whisper.language")
    ap.add_argument("--device", help="cuda | cpu; default: cuda if available")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=500, help="files per shard")
    ap.add_argument("--no-decode", action="store_true",
                    help="encoder features only (E3); much faster, but E4 cannot use them. "
                         "Use a different OUT_DIR than for full features")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    wcfg = cfg["whisper"]
    feat = WhisperFeaturizer(args.model or wcfg["model"], args.language or wcfg["language"],
                             device=args.device, window_sec=cfg["window_sec"],
                             max_tokens=wcfg.get("max_tokens", 96), decode=not args.no_decode)
    print(f"Whisper {feat.model_name} on {feat.device} (fp16={feat.fp16}), language={feat.language}, "
          f"decode={feat.decode}")
    t0 = time.time()
    paths = extract_manifest(args.manifest, args.out_dir, feat, args.audio_root,
                             cfg["window_sec"], cfg["hop_sec"], args.batch_size, args.shard_size)
    print(f"{len(paths)} shards in {args.out_dir} ({(time.time() - t0) / 60:.1f} min this run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
