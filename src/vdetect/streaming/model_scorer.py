"""Load a trained model as the app's spoof scorer, whichever training run finished.

configs/app.yaml:

    scorer:
      kind: model
      checkpoint:                 # preference order: the first file that exists AND loads is used
        - checkpoints/E3/seed*/best.pt          # globs allowed; matches sorted, seed0 first
        - checkpoints/E2/seed*/best.pt
        - ...
        - checkpoints/lite/lite.npz
      acoustic_checkpoint: [...]  # E3/E4 only: where to find the E2 / E2-frozen best.pt the
                                  # fusion was trained on (picked by SHA-256 among the matches)
      if_missing: dummy           # none of them there -> placeholder scores (the app says so)

What each file is, is read from the file itself, not from its name:

  E3 / E4 / "<acoustic>-mlp"   fusion best.pt from scripts/train_fusion.py (notebook 04). Needs the
                               acoustic best.pt it was trained on (checked by SHA-256) and the
                               Whisper model named in it (downloaded on first use).
  E2 / E2-phone / E2-frozen    best.pt from scripts/train.py (notebooks 03 / 03t). E2-frozen holds
                               only AASIST (a few MB); the frozen XLS-R comes from Hugging Face
                               (1.2 GB, once; set HF_HOME to a disk with room).
  E1a / E1a-phone              best.pt from scripts/train.py (notebook 02), log-spec LCNN.
  lite                         .npz from scripts/train_lite.py: cheap spectral features + a small
                               classifier, trained on a laptop CPU. The last-resort detector.

Every model outputs a logit (higher = spoof); the app gets sigmoid((logit - offset) / temperature)
in [0, 1]. offset/temperature come from calibration.json next to the checkpoint, written by
scripts/calibrate_app.py on real speech of the demo language (none = offset 0, temperature 1). It
records the checkpoint's SHA-256 and is ignored for any other file.
int8: true (configs/app.yaml) quantises the Linear layers to int8 on CPU (faster; re-calibrate).
Relative paths are relative to the repository root, so the same config works from any folder.
The layout mirrors Drive's voice-detector-data/checkpoints/<experiment>/seed<N>/best.pt, so a
folder downloaded from Drive is dropped into checkpoints/ as it is.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("vdetect.scorer")
REPO_ROOT = Path(__file__).resolve().parents[3]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


CALIBRATION_FILE = "calibration.json"


def load_calibration(ckpt: Path) -> dict | None:
    """calibration.json next to `ckpt`, if it was made for this exact file (SHA-256)."""
    import json
    p = Path(ckpt).parent / CALIBRATION_FILE
    if not p.is_file():
        return None
    cal = json.loads(p.read_text(encoding="utf-8"))
    if cal.get("checkpoint_sha256") != sha256(ckpt):
        log.warning("scorer: %s was made for another checkpoint; not applied", p)
        return None
    if not float(cal.get("temperature", 1.0)) > 0:
        raise ValueError(f"{p}: temperature must be > 0")
    return cal


class _Calibrated:
    """score = sigmoid((logit - offset) / temperature); subclasses define logit(window)."""

    calibration: dict | None = None

    def set_calibration(self, cal: dict | None) -> None:
        self.calibration = cal
        self._off = float(cal.get("logit_offset", 0.0)) if cal else 0.0
        self._temp = float(cal.get("temperature", 1.0)) if cal else 1.0

    def prob(self, logit: float) -> float:
        if self.calibration is None:
            return _sigmoid(logit)
        return _sigmoid((logit - self._off) / self._temp)

    def score(self, window: np.ndarray) -> float:
        return self.prob(self.logit(window))

    def _cal_info(self) -> dict:
        if not self.calibration:
            return {"calibrated": False}
        c = self.calibration
        return {"calibrated": True, "logit_offset": c.get("logit_offset"),
                "temperature": c.get("temperature", 1.0), "target_far": c.get("target_far"),
                "calibrated_on": c.get("real_source")}


def quantize_int8(model):
    """Dynamic int8 quantisation of every nn.Linear (CPU inference only)."""
    import torch
    from torch import nn
    q = getattr(torch, "ao", torch).quantization.quantize_dynamic
    return q(model, {nn.Linear}, dtype=torch.qint8)


def resolve_path(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def expand(c: str | Path) -> list[Path]:
    """One config entry -> files. Glob patterns (checkpoints/E2/seed*/best.pt) give every match,
    sorted (seed0 first); a plain path gives itself, whether it exists or not."""
    p = resolve_path(c)
    if any(ch in str(c) for ch in "*?["):
        anchor = Path(p.anchor)
        return sorted(anchor.glob(str(p.relative_to(anchor)))) or [p]
    return [p]


def _as_list(x) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _device(device: str | None) -> str:
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _torch_load(path: Path) -> dict:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck or "config" not in ck:
        raise ValueError(f"{path}: not a best.pt from our training scripts (no model/config). "
                         "last.pt of a finished run holds no weights: use best.pt")
    return ck


def checkpoint_kind(path: Path, ck: dict | None = None) -> str:
    """'lite' | 'fusion' | 'acoustic', read from the file's contents."""
    if path.suffix == ".npz":
        return "lite"
    ck = ck if ck is not None else _torch_load(path)
    if "fusion" in ck["config"]:
        return "fusion"
    if ck["config"].get("model", {}).get("name") in ("xlsr_aasist", "logspec_lcnn"):
        return "acoustic"
    raise ValueError(f"{path}: unknown checkpoint type (config keys {sorted(ck['config'])})")


class _TorchWindowModel:
    """One window -> logit, fp32 on CPU; autocast as trained on CUDA (weights stay fp32)."""

    def __init__(self, model, device: str, amp: str | None):
        import torch
        from vdetect.train import amp_dtype
        self.torch, self.device = torch, device
        self.model = model.to(device).eval()
        self.dtype = amp_dtype(amp or "none", device)

    def logits(self, windows: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)).to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype or torch.float16,
                                                    enabled=self.dtype is not None):
            out = self.model(x).float()
        return out.cpu().numpy()


class AcousticScorer(_Calibrated):
    """E1a / E1a-phone (log-spec LCNN) or E2 / E2-phone / E2-frozen (XLS-R + AASIST) best.pt."""

    def __init__(self, path: Path, device: str | None = None, ck: dict | None = None, model=None,
                 int8: bool = False):
        ck = ck if ck is not None else _torch_load(path)
        cfg = ck["config"]
        if model is None:
            from vdetect.train import build_model
            model = build_model(cfg["model"], for_checkpoint=True)
            model.load_state_dict(ck["model"])
        self.device = _device(device)
        self.int8 = bool(int8) and self.device == "cpu"
        if self.int8:
            model = quantize_int8(model.eval())
        self.net = _TorchWindowModel(model, self.device, cfg.get("train", {}).get("amp"))
        self.kind, self.path = "acoustic", Path(path)
        self.experiment = cfg.get("experiment") or cfg["model"]["name"]
        self.meta = {"seed": cfg.get("seed"), "best_epoch": ck.get("epoch"),
                     "dev_eer_file": (ck.get("dev") or {}).get("eer_file")}

    def logit(self, window: np.ndarray) -> float:
        return float(self.net.logits(window[None])[0])

    def info(self) -> dict:
        return {"kind": self.kind, "experiment": self.experiment, "checkpoint": str(self.path),
                "device": self.device, "int8": self.int8, **self.meta, **self._cal_info()}


class FusionScorer(_Calibrated):
    """E3 / E4 / control fusion head on a frozen acoustic model (+ frozen Whisper features)."""

    def __init__(self, path: Path, device: str | None = None, language: str = "id",
                 acoustic_checkpoint=None, ck: dict | None = None, featurizer=None,
                 embedder=None, whisper_cache: str | None = None, int8: bool = False):
        from vdetect.fusion.mlp import build_fusion
        ck = ck if ck is not None else _torch_load(path)
        self.head, self.fcfg = build_fusion(ck)
        self.blocks = list(self.fcfg["blocks"])
        self.device = _device(device)
        self.kind, self.path = "fusion", Path(path)
        self.experiment = ck["config"].get("experiment")
        self.meta = {"seed": ck["config"].get("seed"), "best_epoch": ck.get("epoch"),
                     "dev_eer_file": (ck.get("dev") or {}).get("eer_file"),
                     "acoustic": self.fcfg.get("acoustic"), "whisper": self.fcfg.get("whisper")}
        self.embedder = embedder
        self.int8 = bool(int8) and self.device == "cpu"
        if "e2" in self.blocks and embedder is None:
            self.embedder = self._load_acoustic(acoustic_checkpoint)
            if self.int8:  # the XLS-R front-end is most of the acoustic cost
                self.embedder.model = quantize_int8(self.embedder.model)
        self.featurizer = featurizer
        if {"enc", "dec"} & set(self.blocks) and featurizer is None:
            from vdetect.asr.whisper_features import WhisperFeaturizer
            self.featurizer = WhisperFeaturizer(self.fcfg["whisper"], language=language,
                                                device=self.device, download_root=whisper_cache,
                                                decode="dec" in self.blocks)
        self.head = self.head.to(self.device)

    def _load_acoustic(self, candidates):
        from vdetect.fusion.embeddings import AcousticEmbedder
        want = self.fcfg.get("acoustic_ckpt_sha256")
        tried = []
        for p in [q for c in _as_list(candidates) for q in expand(c)]:
            if not p.is_file():
                tried.append(f"{p} (missing)")
                continue
            got = sha256(p)
            if want and got != want:
                tried.append(f"{p} (another checkpoint: sha256 {got[:12]}, need {want[:12]})")
                continue
            # amp "none" on CPU anyway; on CUDA the training amp of the acoustic model
            return AcousticEmbedder(p, device=self.device)
        raise FileNotFoundError(
            f"{self.experiment} needs the {self.fcfg.get('acoustic')} best.pt it was trained on "
            f"(sha256 {str(want)[:12]}...). Set scorer.acoustic_checkpoint. Tried: {tried or 'nothing'}")

    def _features(self, window: np.ndarray) -> tuple[dict, str]:
        x, text = {}, ""
        w = window[None].astype(np.float32)
        if "e2" in self.blocks:
            x["e2"] = self.embedder(w)[0]
        if {"enc", "dec"} & set(self.blocks):
            f = self.featurizer(w)
            if "enc" in self.blocks:
                x["enc"] = f.enc
            if "dec" in self.blocks:
                x["dec"] = f.dec
            text = f.text[0] if f.text else ""
        return x, text

    def logit_and_text(self, window: np.ndarray) -> tuple[float, str]:
        import torch
        from vdetect.fusion.mlp import apply_normaliser
        x, text = self._features(window)
        z = apply_normaliser(x, self.fcfg["norm"], self.blocks)
        with torch.inference_mode():
            lg = self.head(torch.from_numpy(z).to(self.device)).float().cpu().numpy()[0]
        return float(lg), text

    def logit(self, window: np.ndarray) -> float:
        return self.logit_and_text(window)[0]

    def info(self) -> dict:
        return {"kind": self.kind, "experiment": self.experiment, "checkpoint": str(self.path),
                "blocks": self.blocks, "device": self.device, "int8": self.int8, **self.meta,
                **self._cal_info()}


class FusionTextScorer(FusionScorer):
    """E4 (Whisper decodes anyway): also returns that transcript, so the app can skip its own
    Whisper pass (configs/app.yaml transcriber.backend: scorer)."""

    def score_with_text(self, window: np.ndarray) -> tuple[float, str]:
        lg, text = self.logit_and_text(window)
        return self.prob(lg), text


class LiteScorer(_Calibrated):
    """scripts/train_lite.py model: numpy only, ~ms per window on any CPU."""

    def __init__(self, path: Path):
        from vdetect.lite import LiteModel
        self.model = LiteModel.load(path)
        self.kind, self.path, self.device = "lite", Path(path), "cpu"
        self.experiment = "lite"

    def logit(self, window: np.ndarray) -> float:
        return self.model.logit(window)

    def info(self) -> dict:
        return {"kind": self.kind, "experiment": self.experiment, "checkpoint": str(self.path),
                "device": "cpu", **self.model.meta_summary(), **self._cal_info()}


def load_one(path: Path, device: str | None = None, language: str = "id",
             acoustic_checkpoint=None, whisper_cache: str | None = None, int8: bool = False,
             calibrate: bool = True):
    kind = checkpoint_kind(path) if path.suffix == ".npz" else None
    if kind == "lite":
        scorer = LiteScorer(path)
    else:
        ck = _torch_load(path)
        kind = checkpoint_kind(path, ck)
        if kind == "acoustic":
            scorer = AcousticScorer(path, device, ck=ck, int8=int8)
        else:
            cls = FusionTextScorer if "dec" in ck["config"]["fusion"]["blocks"] else FusionScorer
            scorer = cls(path, device, language, acoustic_checkpoint, ck=ck,
                         whisper_cache=whisper_cache, int8=int8)
    cal = load_calibration(path) if calibrate else None
    if cal and bool(cal.get("int8", False)) != bool(getattr(scorer, "int8", False)):
        log.warning("scorer: calibration.json was made with int8=%s, the model now runs with "
                    "int8=%s; re-run scripts/calibrate_app.py", cal.get("int8", False),
                    getattr(scorer, "int8", False))
    scorer.set_calibration(cal)
    return scorer


def build_scorer(checkpoint, device: str | None = None, language: str = "id",
                 acoustic_checkpoint=None, whisper_cache: str | None = None, int8: bool = False,
                 calibrate: bool = True):
    """Factory for configs/app.yaml (scorer.kind: model). `checkpoint` is one path or a list in
    preference order: missing files are skipped, a file that fails to load is logged and
    skipped, the first one that loads is used. Raises FileNotFoundError if none loads."""
    tried = []
    for p in [q for c in _as_list(checkpoint) for q in expand(c)]:
        if not p.is_file():
            tried.append(f"{p}: missing")
            continue
        try:
            scorer = load_one(p, device, language, acoustic_checkpoint, whisper_cache, int8,
                              calibrate)
        except Exception as e:  # noqa: BLE001 - fall through to the next candidate, loudly
            log.warning("scorer: %s did not load, trying the next one: %s", p, e)
            tried.append(f"{p}: {type(e).__name__}: {e}")
            continue
        log.info("scorer: using %s", scorer.info())
        for t in tried:
            log.info("scorer: skipped %s", t)
        return scorer
    raise FileNotFoundError("no scorer checkpoint could be loaded:\n  " + "\n  ".join(tried))
