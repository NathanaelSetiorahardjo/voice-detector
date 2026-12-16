"""Voice-converted Indonesian fakes for E6 with kNN-VC (docs/DECISIONS.md 2026-12-08).

Converts up to n_clips of our own OmniVoice clips (scripts/gen_tts.py output) into the voice of
one LibriSpeech test-clean speaker. No real speech is converted and nobody is recorded; Common
Voice speakers are never cloned (hard rule 3).

  select    n_clips sentences ranked by sha256(select_salt:source_clip_id), source voice
            alternating over source_voices; sentences listed in --exclude are skipped
  convert   OUT/<voice>/<source_clip_id>.wav (16 kHz, 16-bit), voice = knnvc_ls<speaker>;
            then OUT/manifest.csv (columns of vdetect.data.fakes) and OUT/sources.csv
            (which TTS clip each VC clip was made from)

Resumable (existing WAVs are skipped; .part file + rename) and deterministic (kNN-VC does not
sample), so --limit 10 makes the first 10 clips of the full run.

kNN-VC is not on PyPI: download the code at configs' code_commit and the two weight files of
its v0.1 release yourself, and pass their folders. Weights are loaded with weights_only=True.

Usage ($VDETECT_DATA = your data folder, outside the repo):
  python scripts/gen_vc.py --tts-dir $VDETECT_DATA/gen/omnivoice --out $VDETECT_DATA/gen/knnvc \
      --librispeech $VDETECT_DATA/raw/librispeech --knnvc-src KNN_VC_CODE --weights KNN_VC_WEIGHTS \
      [--exclude processed/indo_fake/test/skipped.csv] [--limit 10]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from vdetect.data.fakes import read_fake_manifest, write_fake_manifest

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "indo_vc_knnvc.yaml"
SR = 16000
MIN_RMS = 0.01  # same near-silence rule as gen_tts.py
MAX_PEAK = 0.99  # louder output is scaled down as a whole, never clipped


# ---------------------------------------------------------------- pure helpers (tested)

def target_voice(speaker) -> str:
    return f"knnvc_ls{speaker}"


def out_rel(voice: str, source_clip_id: str) -> str:
    return f"{voice}/{source_clip_id}.wav"


def rank_key(salt: str, source_clip_id: str) -> str:
    return hashlib.sha256(f"{salt}:{source_clip_id}".encode("utf-8")).hexdigest()


def select_items(tts_rows: list[dict], n: int, salt: str, voices: list[str],
                 exclude: set[str] = frozenset()) -> list[dict]:
    """Pick n sentences of the TTS manifest and one source voice each (alternating by rank).

    exclude: TTS files (manifest `file`) that must not be used as a source. A sentence whose
    chosen source is excluded is skipped, so the next sentence in rank order takes its place.
    """
    by_id: dict[str, dict[str, dict]] = {}
    for r in tts_rows:
        by_id.setdefault(r["source_clip_id"], {})[r["voice"]] = r
    items = []
    for cid in sorted(by_id, key=lambda c: rank_key(salt, c)):
        if len(items) == n:
            break
        voice = voices[len(items) % len(voices)]
        row = by_id[cid].get(voice)
        if row is None or row["file"] in exclude:
            continue
        items.append({"source_file": row["file"], "source_voice": voice, "text": row["text"],
                      "source_clip_id": cid})
    if len(items) < n:
        raise ValueError(f"only {len(items)} usable sentences, need {n}")
    return items


def read_exclude(path: str | Path | None) -> set[str]:
    """skipped.csv of a processed split (column `path`) -> set of files."""
    if path is None:
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["path"] for r in csv.DictReader(f)}


def fit_peak(audio: np.ndarray, peak: float = MAX_PEAK) -> np.ndarray:
    """Scale the whole clip down if it would clip; quieter clips are left as they are."""
    top = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio * (peak / top) if top > peak else audio


def write_wav_atomic(dst: Path, audio: np.ndarray, sr: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    sf.write(str(tmp), np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    os.replace(tmp, dst)


def convert_all(items: list[dict], tts_dir: Path, out_dir: Path, convert, *, generator: str,
                voice: str, sr: int = SR, log=print) -> tuple[list[dict], list[dict]]:
    """Convert every item whose WAV does not exist yet; return (manifest rows, source rows).

    convert(path) -> 1-D float audio at `sr`. Existing WAVs are never touched. Output that
    would clip is scaled down as a whole (fit_peak). Empty,
    non-finite or near-silent output stops the run (kNN-VC is deterministic: a retry
    would give the same audio).
    """
    rows, sources, made, t0 = [], [], 0, time.perf_counter()
    for k, it in enumerate(items, 1):
        rel = out_rel(voice, it["source_clip_id"])
        dst = out_dir / rel
        if not dst.exists():
            audio = np.asarray(convert(tts_dir / it["source_file"]), dtype=np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            if not (audio.size and np.isfinite(audio).all() and rms >= MIN_RMS):
                raise RuntimeError(f"bad VC output for {it['source_file']} (rms {rms:.4f})")
            write_wav_atomic(dst, fit_peak(audio), sr)
            made += 1
            if made % 50 == 0:
                log(f"  {voice}: {k}/{len(items)} done, {(time.perf_counter() - t0) / made:.2f} s/clip")
        rows.append({"file": rel, "text": it["text"], "generator": generator, "voice": voice,
                     "label": 1, "source_clip_id": it["source_clip_id"]})
        sources.append({"file": rel, "source_file": it["source_file"],
                        "source_voice": it["source_voice"]})
    log(f"{voice}: made {made}, skipped {len(items) - made} existing, "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    return rows, sources


def write_sources(rows: list[dict], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source_file", "source_voice"])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def speaker_files(librispeech: Path, speaker) -> list[Path]:
    """All test-clean utterances of one speaker (LibriSpeech/test-clean/<spk>/<chapter>/*.flac)."""
    root = librispeech / "LibriSpeech" / "test-clean" / str(speaker)
    files = sorted(root.glob("*/*.flac"))
    if not files:
        raise FileNotFoundError(f"no flac files under {root}")
    return files


_CONV_LAYERS = re.compile(r"^[\d\s\[\]\(\),+*]+$")


def check_conv_layers(spec: str) -> str:
    """WavLM's config string is passed to eval(): allow only a list-of-tuples expression."""
    if not isinstance(spec, str) or not _CONV_LAYERS.match(spec):
        raise ValueError(f"unexpected conv_feature_layers in WavLM checkpoint: {spec!r}")
    return spec


def load_audio_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


# ---------------------------------------------------------------- kNN-VC (needs GPU + weights)

class KnnVC:
    def __init__(self, src_dir: Path, weights_dir: Path, cfg: dict, device: str):
        import torch
        sys.path.insert(0, str(src_dir))
        from hifigan.models import Generator
        from hifigan.utils import AttrDict
        from matcher import KNeighborsVC
        from wavlm.WavLM import WavLM, WavLMConfig

        self.torch, self.cfg = torch, cfg
        dev = torch.device(device)
        h = AttrDict(json.loads((src_dir / "hifigan" / "config_v1_wavlm.json").read_text()))
        g_state = torch.load(weights_dir / cfg["weights"]["hifigan"], map_location=dev,
                             weights_only=True)
        hifigan = Generator(h).to(dev)
        hifigan.load_state_dict(g_state["generator"])
        hifigan.eval()
        hifigan.remove_weight_norm()

        ck = torch.load(weights_dir / cfg["weights"]["wavlm"], map_location=dev, weights_only=True)
        check_conv_layers(ck["cfg"].get("conv_feature_layers"))
        wavlm = WavLM(WavLMConfig(ck["cfg"]))
        wavlm.load_state_dict(ck["model"])
        wavlm = wavlm.to(dev).eval()
        self.vc = KNeighborsVC(wavlm, hifigan, h, device)
        self.matching_set = None

    def set_target(self, files: list[Path]) -> float:
        """Build the kNN matching set; returns its length in minutes."""
        wavs = [self.torch.from_numpy(load_audio_16k(p))[None] for p in files]
        self.matching_set = self.vc.get_matching_set(wavs)
        return self.matching_set.shape[0] * 320 / SR / 60

    def convert(self, path: Path) -> np.ndarray:
        query = self.vc.get_features(self.torch.from_numpy(load_audio_16k(path))[None])
        # tgt_loudness_db=None: kNN-VC's own -16 LUFS gain has no limiter and clipped most
        # clips; convert_all scales peaks instead and preprocessing sets -23 LUFS later.
        out = self.vc.match(query, self.matching_set, topk=int(self.cfg["topk"]),
                            tgt_loudness_db=None)
        return out.numpy()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tts-dir", type=Path, required=True, help="gen_tts.py output (manifest.csv)")
    ap.add_argument("--out", type=Path, required=True, help="output folder (outside the repo)")
    ap.add_argument("--librispeech", type=Path, required=True, help="folder holding LibriSpeech/")
    ap.add_argument("--knnvc-src", type=Path, required=True, help="bshall/knn-vc code at code_commit")
    ap.add_argument("--weights", type=Path, required=True, help="folder with the two .pt files")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--exclude", type=Path, help="CSV with a `path` column of TTS files to skip")
    ap.add_argument("--limit", type=int, help="only the first N clips (pilot)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    speaker = cfg["target"]["speaker"]
    if speaker is None:
        ap.error(f"set target.speaker in {args.config} first")
    items = select_items(read_fake_manifest(args.tts_dir / "manifest.csv"), int(cfg["n_clips"]),
                         cfg["select_salt"], list(cfg["source_voices"]), read_exclude(args.exclude))
    if args.limit:
        items = items[: args.limit]
    voice = target_voice(speaker)
    files = speaker_files(args.librispeech, speaker)

    vc = KnnVC(args.knnvc_src, args.weights, cfg, args.device)
    minutes = vc.set_target(files)
    print(f"{voice}: matching set {minutes:.1f} min from {len(files)} utterances; "
          f"{len(items)} clips to convert")
    args.out.mkdir(parents=True, exist_ok=True)
    import importlib.metadata as md
    with open(args.out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg, "argv": sys.argv[1:],
            "torch": vc.torch.__version__, "torchaudio": md.version("torchaudio"),
            "python": platform.python_version(), "matching_set_min": round(minutes, 2),
            "gpu": vc.torch.cuda.get_device_name(0) if vc.torch.cuda.is_available() else "cpu",
        }, ensure_ascii=False) + "\n")

    rows, sources = convert_all(items, args.tts_dir, args.out, vc.convert,
                                generator=cfg["generator"], voice=voice)
    write_fake_manifest(rows, args.out / "manifest.csv")
    write_sources(sources, args.out / "sources.csv")
    print(f"wrote {args.out / 'manifest.csv'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
