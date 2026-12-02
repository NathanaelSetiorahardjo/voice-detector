"""Training / scoring loop shared by scripts/train.py and scripts/score.py.

Colab rules (CLAUDE.md): checkpoint every epoch to out_dir (on Drive), `resume=True` continues
from out_dir/last.pt, GPU type is recorded in every metrics line. Early stopping and best-model
selection use the DEV split only (never a test set, hard rule 1).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from vdetect.eval.metrics import compute_auc, compute_eer

MODELS = {}


def register(name):
    def deco(cls):
        MODELS[name] = cls
        return cls
    return deco


def build_model(cfg: dict) -> nn.Module:
    from vdetect.models.logspec_cnn import LogSpecLCNN
    MODELS.setdefault("logspec_lcnn", LogSpecLCNN)
    kw = {k: v for k, v in cfg.items() if k != "name"}
    return MODELS[cfg["name"]](**kw)


def gpu_type() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"


def resolve_num_workers(n="auto") -> int:
    """DataLoader workers. "auto" = all CPUs but one, at most 10: crops are read (and phone-coded
    through ffmpeg) on the CPU, so too few workers leave the GPU idle (a Colab A100 has 12 vCPUs)."""
    if n is None or n == "auto":
        try:
            cpus = len(os.sched_getaffinity(0))
        except AttributeError:  # Windows / macOS
            cpus = os.cpu_count() or 1
        return max(0, min(10, cpus - 1))
    return int(n)


def _save_atomic(obj, path: Path) -> None:
    """Write to a temp file, then rename: a session dying mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def score_windows(model, ds, batch_size=64, num_workers=0, device="cpu"):
    """Per-window logits for an EvalWindows dataset -> (window_scores, labels, file_idx)."""
    model.eval()
    cuda = str(device).startswith("cuda")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=resolve_num_workers(num_workers), pin_memory=cuda)
    s, y, f = [], [], []
    for wav, lab, fi in dl:
        with torch.autocast("cuda", enabled=cuda):
            s.append(model(wav.to(device, non_blocking=True)).float())
        y.append(lab), f.append(fi)
    return torch.cat(s).cpu().numpy(), torch.cat(y).numpy(), torch.cat(f).numpy()


def file_scores(win_scores, labels, file_idx):
    """Mean window score per file (the demo's verdict without the last-3 restriction)."""
    n = int(file_idx.max()) + 1
    tot = np.bincount(file_idx, weights=win_scores, minlength=n)
    cnt = np.bincount(file_idx, minlength=n)
    lab = np.zeros(n, dtype=int)
    lab[file_idx] = labels
    return tot / np.maximum(cnt, 1), lab


def evaluate(model, ds, **kw) -> dict:
    ws, wl, fi = score_windows(model, ds, **kw)
    fs, fl = file_scores(ws, wl, fi)
    out = {"n_files": int(len(fs)), "n_windows": int(len(ws))}
    if len(set(fl)) == 2:
        out.update(eer_file=compute_eer(fs, fl)[0], eer_window=compute_eer(ws, wl)[0],
                   auc_file=compute_auc(fs, fl))
    return out


def fit(model, train_ds, dev_ds, out_dir, epochs=30, batch_size=64, lr=3e-4, weight_decay=1e-4,
        patience=5, num_workers="auto", class_weight="balanced", seed=0, resume=False,
        device=None, config=None, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda")
    num_workers = resolve_num_workers(num_workers)
    if cuda:
        torch.backends.cudnn.benchmark = True  # fixed 4 s input size: let cuDNN pick fast kernels
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    y = train_ds.labels()
    pos_weight = None
    if class_weight == "balanced":  # spoof is the majority class in ASVspoof train
        pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)
    state = {"epoch": 0, "best_eer": float("inf"), "best_epoch": -1, "bad_epochs": 0}
    last = out_dir / "last.pt"
    if resume and last.exists():
        # map to CPU: torch.set_rng_state needs a CPU tensor (map_location="cuda" broke GPU
        # resumes); load_state_dict moves weights and optimizer state to the model's device.
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]), scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        if cuda and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        log(f"resumed from {last} at epoch {state['epoch']}"
            + (" (already finished)" if state["epoch"] >= epochs
               or state["bad_epochs"] >= patience else ""))
    elif last.exists():
        raise FileExistsError(f"{last} exists: pass --resume, or use a new out_dir")

    gen = torch.Generator().manual_seed(seed)
    while state["epoch"] < epochs and state["bad_epochs"] < patience:
        ep = state["epoch"]
        train_ds.set_epoch(ep)
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                        generator=gen, drop_last=len(train_ds) > batch_size,
                        persistent_workers=False, pin_memory=cuda)
        model.train()
        t0, n = time.time(), 0
        tot = torch.zeros((), device=device)  # summed on the device: no GPU sync every step
        for wav, lab in dl:
            wav = wav.to(device, non_blocking=True)
            lab = lab.float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = loss_fn(model(wav).float(), lab)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.detach() * len(lab)
            n += len(lab)
        tot = float(tot)
        sched.step()
        dev = evaluate(model, dev_ds, batch_size=batch_size, num_workers=num_workers,
                       device=device)
        state["epoch"] = ep + 1
        improved = dev.get("eer_file", float("inf")) < state["best_eer"]
        if improved:
            state.update(best_eer=dev["eer_file"], best_epoch=ep, bad_epochs=0)
            _save_atomic({"model": model.state_dict(), "config": config, "epoch": ep,
                          "dev": dev}, out_dir / "best.pt")
        else:
            state["bad_epochs"] += 1
        line = {"epoch": ep, "train_loss": tot / max(n, 1), **{f"dev_{k}": v for k, v in dev.items()},
                "best_epoch": state["best_epoch"], "sec": round(time.time() - t0, 1),
                "gpu": gpu_type(), "seed": seed}
        with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        log(json.dumps(line))
        _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                      "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                      "state": state, "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None,
                      "config": config}, last)
    return state
