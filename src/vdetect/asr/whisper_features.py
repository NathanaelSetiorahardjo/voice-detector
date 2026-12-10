"""Frozen Whisper features per window: encoder pooling (E3) + greedy-decode statistics (E4).

Implementation: openai-whisper (the `whisper` package), used directly.
  Why this one: it exposes the encoder output and the decoder logits at every step, which we need for
  pooled encoder features AND per-token log-prob/entropy; its tokenizer files ship inside the pip
  package, so tests can build a tiny random Whisper with no download; and the same code runs on
  Colab (CUDA, fp16) and on a laptop (CPU, fp32). faster-whisper does not expose encoder outputs or
  full per-step distributions, and HF transformers needs tokenizer downloads even for a random model.

Per 4 s window (16 kHz):
  1. log-mel, padded to Whisper's 30 s context as in training (no shortened audio context here),
     computed per window (Whisper's dynamic-range clamp uses the input's max, so batching it
     would leak information between windows)
  2. encoder output; keep the frames that cover the window (50 frames/s -> 200 for 4 s),
     pool mean and std over time -> `enc` with 2*d_model values
  3. (decode=True, the default) greedy decode with a FIXED language (never auto-detect), no timestamps -> `dec`:
     DEC_COLS = mean/min token log-prob, mean/max token entropy (nats), n_tokens, no_speech_prob.
     Log-probs and entropies are over the distribution after Whisper's standard suppression
     (timestamps and special tokens; blank and EOT at the first step), i.e. the same distribution
     Whisper's own avg_logprob uses. The EOT step is included, so every window has >= 1 entry;
     n_tokens counts text tokens only.
No z-normalisation here (that happens later on bona fide TRAINING speech per language).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEC_COLS = ("mean_logprob", "min_logprob", "mean_entropy", "max_entropy", "n_tokens",
            "no_speech_prob")
FRAMES_PER_SEC = 50  # Whisper encoder: 30 s -> 1500 frames


@dataclass
class WindowFeatures:
    enc: np.ndarray      # (B, 2*d_model) float32
    dec: np.ndarray      # (B, len(DEC_COLS)) float32
    text: list[str]


class WhisperFeaturizer:
    """Frozen Whisper. Pass `model` (a whisper.model.Whisper) to skip loading (tests)."""

    def __init__(self, model_name: str = "small", language: str = "id", device: str | None = None,
                 model=None, window_sec: float = 4.0, max_tokens: int = 96,
                 fp16: bool | None = None, download_root: str | None = None,
                 decode: bool = True):
        import torch
        import whisper
        if not language:
            raise ValueError("language must be fixed (CLAUDE.md: never auto-detect)")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            download_root = download_root or os.environ.get("VDETECT_WHISPER_CACHE")
            model = whisper.load_model(model_name, device=self.device, download_root=download_root)
        self.model = model.to(self.device).eval()
        self.fp16 = (self.device != "cpu") if fp16 is None else fp16
        # fp16 = half-precision ACTIVATIONS (the mel input), exactly like whisper.decode(): the
        # weights stay float32. Whisper's Linear/Conv cast weights to the input dtype, but its
        # LayerNorm runs in float32 with the float32 weights, so model.half() breaks LayerNorm
        # ("expected scalar type Float but found Half" on CUDA with current torch).
        self.model_name, self.language = model_name, language
        self.enc_frames = int(round(window_sec * FRAMES_PER_SEC))
        self.max_tokens = max_tokens
        # decode=False: encoder features only (E3), no greedy decode (E4 needs it). Decoding is most
        # of the cost, so this is the cheap mode for a T4; `dec` is then all NaN and `text` empty.
        self.decode = bool(decode)
        self.tok = whisper.tokenizer.get_tokenizer(
            model.is_multilingual, num_languages=model.num_languages, language=language,
            task="transcribe")
        self.sot_seq = list(self.tok.sot_sequence_including_notimestamps)
        self._build_masks(torch)

    def _build_masks(self, torch):
        vocab = self.model.dims.n_vocab
        tok = self.tok
        suppress = set(range(tok.timestamp_begin, vocab))          # timestamps
        suppress |= {t for t in tok.special_tokens.values() if t < vocab} - {tok.eot}
        suppress |= set(tok.non_speech_tokens)                      # Whisper's default "-1" set
        mask = torch.zeros(vocab, dtype=torch.bool)
        mask[sorted(suppress)] = True
        first = mask.clone()
        first[tok.encode(" ") + [tok.eot]] = True                   # suppress_blank
        self.mask, self.first_mask = mask.to(self.device), first.to(self.device)

    @property
    def dim(self) -> int:
        return 2 * self.model.dims.n_audio_state

    def __call__(self, windows: np.ndarray) -> WindowFeatures:
        """windows: (B, n_samples) float32 at 16 kHz, each shorter than 30 s."""
        import torch
        import whisper
        from whisper.decoding import PyTorchInference
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)).to(self.device)
        dtype = torch.float16 if self.fp16 else torch.float32
        with torch.no_grad():
            # One window at a time: log_mel_spectrogram clamps to (max - 8) over the WHOLE input
            # tensor, so a batched call would make each window's features depend on its batch.
            mel = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(w),
                                                           n_mels=self.model.dims.n_mels)
                               for w in x]).to(dtype)
            audio = self.model.embed_audio(mel)                       # (B, 1500, d)
            f = audio[:, : self.enc_frames].float()
            enc = torch.cat([f.mean(1), f.std(1, unbiased=False)], dim=1)
            if self.decode:
                dec, text = self._decode(audio, torch, PyTorchInference)
            else:
                dec = np.full((len(x), len(DEC_COLS)), np.nan, dtype=np.float32)
                text = [""] * len(x)
        return WindowFeatures(enc.cpu().numpy().astype(np.float32), dec, text)

    def _decode(self, audio, torch, PyTorchInference):
        B, tok = audio.shape[0], self.tok
        tokens = torch.tensor([self.sot_seq] * B, device=self.device)
        inf = PyTorchInference(self.model, len(self.sot_seq))
        lps = [[] for _ in range(B)]
        ents = [[] for _ in range(B)]
        out = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        no_speech = np.zeros(B, dtype=np.float32)
        try:
            for step in range(self.max_tokens):
                logits = inf.logits(tokens, audio).float()
                if step == 0:
                    sot_i = self.sot_seq.index(tok.sot)
                    no_speech = logits[:, sot_i].softmax(-1)[:, tok.no_speech].cpu().numpy()
                last = logits[:, -1].masked_fill(self.first_mask if step == 0 else self.mask,
                                                 float("-inf"))
                logp = last.log_softmax(-1)
                ent = (-(logp.exp() * logp.nan_to_num(neginf=0.0)).sum(-1)).clamp_min(0.0)
                nxt = logp.argmax(-1)
                lp_sel = logp.gather(1, nxt[:, None])[:, 0]
                # One device->host copy per step (per-element float()/int() on CUDA tensors
                # forced a GPU sync for every window at every step).
                lp_c, ent_c, nxt_c = (t.tolist() for t in (lp_sel, ent, nxt))
                for b in torch.nonzero(~done).flatten().tolist():
                    lps[b].append(lp_c[b])
                    ents[b].append(ent_c[b])
                    if nxt_c[b] != tok.eot:
                        out[b].append(nxt_c[b])
                nxt = torch.where(done, torch.full_like(nxt, tok.eot), nxt)
                done |= nxt == tok.eot
                tokens = torch.cat([tokens, nxt[:, None]], dim=1)
                if bool(done.all()):
                    break
        finally:
            inf.cleanup_caching()
        dec = np.array([[np.mean(lp), np.min(lp), np.mean(en), np.max(en), len(o), ns]
                        for lp, en, o, ns in zip(lps, ents, out, no_speech)], dtype=np.float32)
        return dec, [tok.decode(o).strip() for o in out]

    def info(self) -> dict:
        import whisper
        out = {"model": self.model_name, "language": self.language,
               "enc_frames": self.enc_frames, "max_tokens": self.max_tokens,
               "fp16": self.fp16, "device": self.device, "dim": self.dim,
               "dec_cols": list(DEC_COLS), "whisper_version": whisper.__version__}
        if not self.decode:  # only when off, so full extractions keep their old meta.json
            out["decode"] = False
        return out


# ---------------------------------------------------------------- manifest -> shards

def _sha256(path: Path) -> str:
    """Streamed (a 1.3 GB acoustic checkpoint is hashed too); same digest as hashing all bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def extract_manifest(manifest: str | Path, out_dir: str | Path, featurizer, audio_root=None,
                     window_sec: float = 4.0, hop_sec: float = 2.0, batch_size: int = 16,
                     shard_size: int = 500, progress: bool = True) -> list[Path]:
    """Features for every window of every file in a manifest.csv, written as resumable shards.

    out_dir/meta.json records settings + the manifest hash; a re-run with different settings
    or a different manifest refuses to mix shards. out_dir/shard_XXXXX.npz holds files
    [k*shard_size, (k+1)*shard_size) of the manifest; existing shards are skipped, so a dead
    Colab session resumes where it stopped. Each shard is written to a temp name, then renamed.
    """
    import pandas as pd
    import soundfile as sf
    from vdetect.data.windowing import make_windows

    manifest, out_dir = Path(manifest), Path(out_dir)
    audio_root = Path(audio_root) if audio_root else manifest.parent
    rows = pd.read_csv(manifest)
    meta = {**featurizer.info(), "window_sec": window_sec, "hop_sec": hop_sec,
            "shard_size": shard_size, "manifest": manifest.name,
            "manifest_sha256": _sha256(manifest), "n_files": len(rows)}
    meta.pop("device", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = [k for k in {**old, **meta} if k not in ("fp16", "whisper_version")]
        diff = {k: (old.get(k), meta.get(k)) for k in keys if old.get(k) != meta.get(k)}
        if diff:
            raise RuntimeError(f"{out_dir} holds features made with other settings: {diff}. "
                               "Use a new out_dir.")
    else:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    n_shards = (len(rows) + shard_size - 1) // shard_size
    it = range(n_shards)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, desc=f"shards -> {out_dir}")
    paths = []
    for k in it:
        dst = out_dir / f"shard_{k:05d}.npz"
        paths.append(dst)
        if dst.exists():
            continue
        part = rows.iloc[k * shard_size:(k + 1) * shard_size]
        wins, fidx, widx = [], [], []
        for i, rel in zip(part.index, part["path"]):
            audio, sr = sf.read(str(audio_root / rel), dtype="float32", always_2d=False)
            if sr != 16000 or audio.ndim != 1:
                raise ValueError(f"{rel}: expected preprocessed 16 kHz mono, got {sr} Hz "
                                 f"{audio.shape}")
            w = make_windows(audio, 16000, window_sec, hop_sec)
            wins.append(w)
            fidx += [i] * len(w)
            widx += list(range(len(w)))
        wins = np.concatenate(wins) if wins else np.zeros((0, int(window_sec * 16000)), np.float32)
        enc, dec, text = [], [], []
        for s in range(0, len(wins), batch_size):
            r = featurizer(wins[s:s + batch_size])
            enc.append(r.enc), dec.append(r.dec), text.extend(r.text)
        fidx = np.asarray(fidx, dtype=np.int64)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez(tmp,
                 enc=np.concatenate(enc).astype(np.float16) if enc else np.zeros((0, featurizer.dim), np.float16),
                 dec=np.concatenate(dec) if dec else np.zeros((0, len(DEC_COLS)), np.float32),
                 text=np.asarray(text, dtype=str),
                 file_idx=fidx, win_idx=np.asarray(widx, dtype=np.int32),
                 label=rows["label"].to_numpy()[fidx].astype(np.int8) if len(fidx) else np.zeros(0, np.int8))
        os.replace(tmp, dst)
    return paths


def load_features(out_dir: str | Path) -> dict:
    """Concatenate all shards of a finished extraction. Raises if any shard is missing."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    n_shards = (meta["n_files"] + meta["shard_size"] - 1) // meta["shard_size"]
    missing = [k for k in range(n_shards) if not (out_dir / f"shard_{k:05d}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{out_dir}: {len(missing)} of {n_shards} shards missing "
                                f"(first: {missing[0]}); extraction not finished")
    parts = [np.load(out_dir / f"shard_{k:05d}.npz") for k in range(n_shards)]
    out = {key: np.concatenate([p[key] for p in parts]) for key in
           ("enc", "dec", "text", "file_idx", "win_idx", "label")}
    out["meta"] = meta
    return out
