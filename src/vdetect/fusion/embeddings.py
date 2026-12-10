"""Frozen acoustic branch (E2 or E2-frozen) -> per-window embeddings for the E3/E4 fusion.

Two-stage fusion (CLAUDE.md): the acoustic model is trained first and frozen; its per-window
embedding is precomputed once, like the Whisper features, and the fusion MLP trains on both.

Embedding = the 160 values AASIST feeds its output layer (5 x 32: |max| and mean of the temporal
and spectral graph nodes, plus the master node), i.e. everything the acoustic model knows right
before its own decision. The logit is kept too (it equals out_layer(embedding) in eval mode), so
the acoustic model's own file scores can be checked against scripts/score.py.

Windows are made exactly like the Whisper features (make_windows, same window/hop, file_idx =
manifest row, win_idx = window number), and shards hold the same files (shard_size), so the two
feature sets line up row by row; vdetect.fusion.mlp.load_fusion_inputs checks that they do.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from vdetect.asr.whisper_features import _sha256


class AcousticEmbedder:
    """Load a trained XLS-R + AASIST checkpoint (best.pt of E2, E2-phone or E2-frozen).

    amp: "fp16" | "bf16" | "auto" | "none" as in vdetect.train.amp_dtype (CUDA only); None = the
    checkpoint config's train.amp (what the model was trained with). For tests,
    `autocast=("cpu", torch.float16)` forces the same half-precision path on a CPU.
    Weights always stay fp32 (never model.half()).
    """

    def __init__(self, ckpt: str | Path, device: str | None = None, amp: str | None = None,
                 autocast: tuple | None = None, model=None, config: dict | None = None):
        from vdetect.train import amp_dtype, build_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = Path(ckpt) if ckpt else None
        if model is None:
            ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
            config = ck["config"]
            model = build_model(config["model"], for_checkpoint=True)
            model.load_state_dict(ck["model"])
            self.best_epoch = ck.get("epoch")
        else:
            self.best_epoch = None
        self.config = config or {}
        self.amp = amp or self.config.get("train", {}).get("amp", "fp16")
        self._sha = None
        if getattr(model, "backend", None) is None or not hasattr(model.backend, "out_layer"):
            raise TypeError("expected an XLS-R + AASIST model (model.backend.out_layer)")
        self.model = model.to(self.device).eval()
        if autocast is not None:
            self.ac_device, self.ac_dtype = autocast
        else:
            dt = amp_dtype(self.amp, self.device)
            self.ac_device, self.ac_dtype = ("cuda", dt) if dt is not None else ("cpu", None)
        self._grab = None
        model.backend.out_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._grab = inputs[0]

    @property
    def dim(self) -> int:
        return self.model.backend.out_layer.in_features

    @torch.no_grad()
    def __call__(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """windows (B, n_samples) float32 16 kHz -> (embedding (B, dim), logit (B,)), float32."""
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)).to(self.device)
        ctx = (torch.autocast(self.ac_device, dtype=self.ac_dtype) if self.ac_dtype is not None
               else contextlib.nullcontext())
        with ctx:
            logit = self.model(x)
        emb = self._grab
        self._grab = None
        emb, logit = emb.float(), logit.float()
        if not (torch.isfinite(emb).all() and torch.isfinite(logit).all()):
            raise FloatingPointError("non-finite acoustic embedding (fp16 overflow?); "
                                     "re-run with --amp none or bf16")
        return emb.cpu().numpy(), logit.cpu().numpy()

    @property
    def ckpt_sha256(self) -> str | None:
        if self._sha is None and self.ckpt:
            self._sha = _sha256(self.ckpt)
        return self._sha

    def info(self) -> dict:
        return {"experiment": self.config.get("experiment"), "seed": self.config.get("seed"),
                "ckpt": str(self.ckpt) if self.ckpt else None, "best_epoch": self.best_epoch,
                "dim": self.dim, "model": {k: v for k, v in self.config.get("model", {}).items()
                                           if k != "ssl_config"}}


def extract_embeddings(manifest: str | Path, out_dir: str | Path, embedder, audio_root=None,
                       window_sec: float = 4.0, hop_sec: float = 2.0, batch_size: int = 64,
                       shard_size: int = 500, progress: bool = True) -> list[Path]:
    """Embeddings for every window of every file in manifest.csv, as resumable shards.

    Same layout and resume rules as vdetect.asr.whisper_features.extract_manifest: meta.json
    records settings + manifest hash + checkpoint hash and refuses to mix; finished shards are
    skipped; each shard is written to a temp name and renamed.
    """
    import pandas as pd
    import soundfile as sf
    from vdetect.data.windowing import make_windows

    manifest, out_dir = Path(manifest), Path(out_dir)
    audio_root = Path(audio_root) if audio_root else manifest.parent
    rows = pd.read_csv(manifest)
    meta = {**embedder.info(), "window_sec": window_sec, "hop_sec": hop_sec,
            "shard_size": shard_size, "manifest": manifest.name,
            "manifest_sha256": _sha256(manifest), "n_files": len(rows),
            "ckpt_sha256": embedder.ckpt_sha256}
    meta.pop("ckpt", None)  # the path differs between Drive mounts; the hash is what matters
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = ("window_sec", "hop_sec", "shard_size", "manifest_sha256", "n_files", "ckpt_sha256",
                "dim")
        diff = {k: (old.get(k), meta[k]) for k in keys if old.get(k) != meta[k]}
        if diff:
            raise RuntimeError(f"{out_dir} holds embeddings made with another checkpoint or "
                               f"settings: {diff}. Use a new out_dir.")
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
        emb, logit = [], []
        for s in range(0, len(wins), batch_size):
            e, lg = embedder(wins[s:s + batch_size])
            emb.append(e), logit.append(lg)
        fidx = np.asarray(fidx, dtype=np.int64)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez(tmp,
                 emb=np.concatenate(emb) if emb else np.zeros((0, embedder.dim), np.float32),
                 logit=np.concatenate(logit) if logit else np.zeros(0, np.float32),
                 file_idx=fidx, win_idx=np.asarray(widx, dtype=np.int32),
                 label=rows["label"].to_numpy()[fidx].astype(np.int8) if len(fidx) else np.zeros(0, np.int8))
        os.replace(tmp, dst)
    return paths


def load_embeddings(out_dir: str | Path) -> dict:
    """Concatenate all shards of a finished extraction. Raises if any shard is missing."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    n_shards = (meta["n_files"] + meta["shard_size"] - 1) // meta["shard_size"]
    missing = [k for k in range(n_shards) if not (out_dir / f"shard_{k:05d}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{out_dir}: {len(missing)} of {n_shards} shards missing "
                                f"(first: {missing[0]}); extraction not finished")
    parts = [np.load(out_dir / f"shard_{k:05d}.npz") for k in range(n_shards)]
    out = {key: np.concatenate([p[key] for p in parts])
           for key in ("emb", "logit", "file_idx", "win_idx", "label")}
    out["meta"] = meta
    return out
