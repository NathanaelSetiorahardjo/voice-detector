"""Text-matched Indonesian TTS fakes for E6 with OmniVoice (docs/DECISIONS.md 2026-12-08).

Two steps, both writing only into OUT (never into the repo, never overwriting a file):

  design    makes each voice in the config once from its attributes (voice design, no recording
            of any person) and saves OUT/_voices/<voice>_s<design_seed>.wav + .pt (the reusable
            prompt). Listen to the WAVs before generating; to try another voice, change
            design_seed in the config (old files stay).
  generate  reads every unique sentence of the Common Voice ID test manifest with every voice:
            OUT/<voice>/<source_clip_id>.wav (24 kHz, 16-bit), then OUT/manifest.csv with the
            columns of vdetect.data.fakes (file, text, generator, voice, label=1, source_clip_id).

Input manifest: CSV with a `path` column (e.g. clips/common_voice_id_123.mp3, as written by
vdetect.data.meta for the `test` split) and either a `text` column or --cv-tsv pointing at
Common Voice's validated.tsv (sentence looked up by file name). Clips that read the same
sentence share one fake per voice; source_clip_id is the first such clip by path.

Resumable: existing WAVs are skipped, and each WAV is written to a .part file and renamed, so
an interrupted run never leaves a half file. Deterministic: each clip is seeded with
hash(seed, voice, sentence), so order, --limit and resuming do not change any clip (up to GPU
floating-point non-determinism). An empty or near-silent draw is retried with logged backup seeds
(OUT/retries.jsonl). No API key is needed; the model runs locally.

Usage ($VDETECT_DATA = your data folder, outside the repo):
  python scripts/gen_tts.py design   --out $VDETECT_DATA/gen/omnivoice
  python scripts/gen_tts.py generate --out $VDETECT_DATA/gen/omnivoice \
      --manifest cv_id_test_meta.csv --cv-tsv $VDETECT_DATA/raw/cv-id/validated.tsv [--limit 10]
Then run scripts/preprocess.py on OUT with --label 1, like the real clips.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from vdetect.data.fakes import write_fake_manifest

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "indo_tts_omnivoice.yaml"
VOICE_DIR = "_voices"
RETRY_LOG = "retries.jsonl"
# A draw quieter than this is a failed (near-silent) draw. On the 2026-12-08 full run the
# 2 silent clips had RMS < 0.004 and every good clip had RMS >= 0.019 (median 0.075).
MIN_RMS = 0.01


# ---------------------------------------------------------------- pure helpers (tested)

def norm_sentence(text: str) -> str:
    return " ".join(str(text).split())


def clip_id(path: str) -> str:
    """'clips/common_voice_id_123.mp3' -> 'common_voice_id_123'."""
    return Path(str(path).replace("\\", "/")).stem


def clip_seed(base_seed: int, voice: str, text: str, attempt: int = 0) -> int:
    """Seed for one clip. attempt > 0 gives the seed of a retry after a failed draw."""
    key = f"{base_seed}:{voice}:{norm_sentence(text)}"
    if attempt:
        key += f":retry{attempt}"
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def out_rel(voice: str, source_clip_id: str) -> str:
    return f"{voice}/{source_clip_id}.wav"


def prompt_paths(out_dir: Path, voice: str, design_seed: int) -> tuple[Path, Path]:
    stem = out_dir / VOICE_DIR / f"{voice}_s{design_seed}"
    return stem.with_suffix(".wav"), stem.with_suffix(".pt")


def read_cv_sentences(tsv: str | Path) -> dict[str, str]:
    """Common Voice validated.tsv -> {mp3 file name: sentence}."""
    with open(tsv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not {"path", "sentence"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{tsv}: expected columns path,sentence, got {reader.fieldnames}")
        return {r["path"]: r["sentence"] for r in reader}


def load_items(manifest: str | Path, cv_tsv: str | Path | None = None) -> list[dict]:
    """Test manifest -> one item {source_clip_id, text} per unique sentence, sorted by path."""
    with open(manifest, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        rows = list(reader)
    if "path" not in cols:
        raise ValueError(f"{manifest}: needs a `path` column, got {sorted(cols)}")
    if not rows:
        raise ValueError(f"{manifest}: no rows")
    lookup = None
    if "text" not in cols:
        if cv_tsv is None:
            raise ValueError(f"{manifest}: no `text` column, so --cv-tsv is required")
        lookup = read_cv_sentences(cv_tsv)
    items, seen_text, seen_id = [], set(), set()
    for r in sorted(rows, key=lambda r: r["path"]):
        if lookup is None:
            text = r["text"]
        else:
            name = Path(r["path"].replace("\\", "/")).name
            if name not in lookup:
                raise ValueError(f"{name} (from {manifest}) is not in {cv_tsv}")
            text = lookup[name]
        text = norm_sentence(text)
        if not text:
            raise ValueError(f"{manifest}: empty sentence for {r['path']}")
        cid = clip_id(r["path"])
        if cid in seen_id:
            raise ValueError(f"{manifest}: duplicate clip id {cid}")
        seen_id.add(cid)
        if text in seen_text:
            continue
        seen_text.add(text)
        items.append({"source_clip_id": cid, "text": text})
    return items


def write_wav_atomic(dst: Path, audio: np.ndarray, sr: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    sf.write(str(tmp), np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    os.replace(tmp, dst)


def _log_retry(out_dir: Path, entry: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / RETRY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate_all(items: list[dict], voices: list[str], out_dir: Path, synth, *, generator: str,
                 base_seed: int, sr: int, log=print, max_attempts: int = 3) -> list[dict]:
    """Make every (voice, sentence) WAV that does not exist yet; return the manifest rows.

    synth(voice, text, seed) -> 1-D float audio at `sr`. Existing WAVs are never touched.
    A draw that comes back empty, non-finite or near-silent (RMS < MIN_RMS; OmniVoice sometimes
    draws silence for a one-word sentence) is retried with clip_seed(..., attempt=1, 2, ...).
    Every retry goes to retries.jsonl; a clip that fails all attempts is logged there as
    failed, gets no row, and the run goes on.
    """
    rows = []
    for voice in voices:
        made, failed, audio_s, wall_s, t_start = 0, 0, 0.0, 0.0, time.perf_counter()
        for k, it in enumerate(items, 1):
            rel = out_rel(voice, it["source_clip_id"])
            dst = out_dir / rel
            if not dst.exists():
                t0 = time.perf_counter()
                for attempt in range(max_attempts):
                    seed = clip_seed(base_seed, voice, it["text"], attempt)
                    audio = np.asarray(synth(voice, it["text"], seed), dtype=np.float32).reshape(-1)
                    ok = (audio.size > 0 and bool(np.isfinite(audio).all())
                          and float(np.sqrt(np.mean(np.square(audio)))) >= MIN_RMS)
                    if ok:
                        break
                entry = {"voice": voice, "source_clip_id": it["source_clip_id"], "text": it["text"],
                         "attempt": attempt, "seed": seed, "status": "ok" if ok else "failed"}
                if attempt or not ok:
                    _log_retry(out_dir, entry)
                if not ok:
                    log(f"  {voice}: no usable audio for {it['source_clip_id']} after "
                        f"{max_attempts} seeds; skipped (see {RETRY_LOG})")
                    failed += 1
                    continue
                if attempt:
                    log(f"  {voice}: {it['source_clip_id']} needed retry seed {attempt}")
                write_wav_atomic(dst, audio, sr)
                made += 1
                audio_s += audio.size / sr
                wall_s += time.perf_counter() - t0
                if made % 100 == 0:
                    left = len(items) - k
                    eta = wall_s / made * left / 60
                    log(f"  {voice}: {k}/{len(items)} done, RTF {wall_s / audio_s:.3f}, "
                        f"~{eta:.0f} min left for this voice")
            rows.append({"file": rel, "text": it["text"], "generator": generator, "voice": voice,
                         "label": 1, "source_clip_id": it["source_clip_id"]})
        skipped = len(items) - made - failed
        rtf = f"{wall_s / audio_s:.3f}" if audio_s else "-"
        log(f"{voice}: made {made}, skipped {skipped} existing, failed {failed}, "
            f"{audio_s / 60:.1f} min audio, "
            f"RTF {rtf}, {(time.perf_counter() - t_start) / 60:.1f} min")
    return rows


# ---------------------------------------------------------------- OmniVoice (needs GPU + weights)

class OmniVoiceTTS:
    def __init__(self, cfg: dict, device: str):
        # transformers otherwise downloads and runs optional kernels from the Hub (they need
        # triton, which Windows lacks, and would make runs depend on whatever the Hub serves).
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import torch
        from omnivoice import OmniVoice

        self.torch = torch
        self.cfg = cfg
        self.gen = dict(cfg.get("generation") or {})
        self.model = OmniVoice.from_pretrained(cfg["model"], device_map=device,
                                               dtype=getattr(torch, cfg.get("dtype", "float16")))
        self.sr = int(self.model.sampling_rate)
        self.prompts: dict = {}

    def _generate(self, text: str, seed: int, **mode) -> np.ndarray:
        self.torch.manual_seed(seed)
        out = self.model.generate(text=text, language=self.cfg["language"],
                                  normalize_text=bool(self.cfg.get("normalize_text", False)),
                                  **mode, **self.gen)
        return out[0]

    def design(self, instruct: str, text: str, seed: int) -> np.ndarray:
        return self._generate(text, seed, instruct=instruct)

    def make_prompt(self, wav: Path, text: str, pt: Path) -> None:
        prompt = self.model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=text)
        tmp = pt.with_name(pt.name + ".part")
        prompt.save(str(tmp))
        os.replace(tmp, pt)

    def load_prompt(self, voice: str, pt: Path) -> None:
        from omnivoice.models.omnivoice import VoiceClonePrompt
        self.prompts[voice] = VoiceClonePrompt.load(str(pt))

    def synth(self, voice: str, text: str, seed: int) -> np.ndarray:
        return self._generate(text, seed, voice_clone_prompt=self.prompts[voice])


def run_info(cfg: dict, args, tts: OmniVoiceTTS) -> dict:
    import importlib.metadata as md
    torch = tts.torch
    return {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": args.cmd, "config": cfg, "argv": sys.argv[1:],
        "omnivoice": md.version("omnivoice"), "torch": torch.__version__,
        "transformers": md.version("transformers"), "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model_path": str(getattr(tts.model, "name_or_path", "")),
        "sampling_rate": tts.sr,
    }


def append_run_log(out_dir: Path, info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("design", "generate"))
    ap.add_argument("--out", type=Path, required=True, help="output folder (outside the repo)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--manifest", type=Path, help="Common Voice ID test manifest (generate)")
    ap.add_argument("--cv-tsv", type=Path, help="validated.tsv, if the manifest has no text")
    ap.add_argument("--voices", help="comma-separated subset of the config's voices")
    ap.add_argument("--limit", type=int, help="only the first N sentences (pilot)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    voices = list(cfg["voices"])
    if args.voices:
        voices = [v.strip() for v in args.voices.split(",")]
        unknown = set(voices) - set(cfg["voices"])
        if unknown:
            ap.error(f"voices not in {args.config}: {sorted(unknown)}")

    items = None
    if args.cmd == "generate":
        if args.manifest is None:
            ap.error("generate needs --manifest")
        items = load_items(args.manifest, args.cv_tsv)
        if args.limit:
            items = items[: args.limit]
        for v in voices:
            _, pt = prompt_paths(args.out, v, cfg["voices"][v]["design_seed"])
            if not pt.exists():
                ap.error(f"{pt} missing: run `design` first and listen to the voice")
        print(f"{len(items)} unique sentences x {len(voices)} voices from {args.manifest}")

    tts = OmniVoiceTTS(cfg, args.device)
    append_run_log(args.out, run_info(cfg, args, tts))

    if args.cmd == "design":
        for v in voices:
            spec = cfg["voices"][v]
            wav, pt = prompt_paths(args.out, v, spec["design_seed"])
            if not wav.exists():
                audio = tts.design(spec["instruct"], cfg["design_text"], spec["design_seed"])
                write_wav_atomic(wav, np.asarray(audio, dtype=np.float32).reshape(-1), tts.sr)
            if not pt.exists():
                tts.make_prompt(wav, cfg["design_text"], pt)
            print(f"{v}: {spec['instruct']!r} -> {wav}")
        return 0

    for v in voices:
        tts.load_prompt(v, prompt_paths(args.out, v, cfg["voices"][v]["design_seed"])[1])
    rows = generate_all(items, voices, args.out, tts.synth, generator=cfg["generator"],
                        base_seed=int(cfg["seed"]), sr=tts.sr)
    write_fake_manifest(rows, args.out / "manifest.csv")
    print(f"wrote {args.out / 'manifest.csv'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
