"""Run the Colab notebooks end to end on tiny FAKE data, on any machine (no GPU, no Colab, no Drive).

  python scripts/colab_dry_run.py [--work DIR] [--keep]

Catches notebook errors before someone spends GPU compute units on them. It builds:
  - a fake Drive folder (DRIVE_ROOT/raw/LA.zip and release_in_the_wild.zip with the real archive
    layouts, filled with a few dozen seconds of synthetic voiced audio; no real data is used)
  - a fake `google.colab` package (drive.mount / flush_and_unmount / runtime.unassign are no-ops)
  - a clone of this repo (working tree included, so uncommitted changes are tested)
then executes colab_setup.ipynb, 01_data_prep.ipynb, 02_first_experiments.ipynb, 03_xlsr_aasist.ipynb,
03t_xlsr_aasist_frozen_t4.ipynb and 04_fusion_e3_e4.ipynb (3 times: on E2, re-run, on E2-frozen
without E4) in a real Jupyter kernel, with "/content" pointing at the work dir. 02 runs twice: 2 epochs, then 3
epochs, so the second run exercises every resume/skip path (feature shards, --resume, finished scores).
03 and 03t run twice with the same epochs: the second run must skip finished runs and scores.

What it changes in the notebooks while running (and only then): pip/apt lines are skipped (use a
venv that already has requirements.txt + nbclient + ipykernel), the GPU check is bypassed on a CPU
machine, the expected raw zip byte counts are set to the fake zips' sizes, and Whisper is replaced by
a tiny RANDOM Whisper (no 460 MB download; features are meaningless, the code path is the same);
in 03 the XLS-R front-end is likewise a tiny random wav2vec2 (the latency cell still builds the full
300M architecture, random weights, on the CPU).
Every substitution must match exactly, so a notebook edit that breaks this script fails loudly.

What it cannot check: real Colab images (preinstalled package versions, the apt ffmpeg's AMR-NB
encoder), CUDA/AMP numerics, Drive sync and quotas, real dataset sizes and run times.
Needs: pip install nbclient ipykernel (plus requirements.txt).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SR = 16000


# ---------------------------------------------------------------- fake audio + raw zips

def voiced(sec: float, seed: int, spoof: bool) -> np.ndarray:
    """Synthetic vowel-like speech (pulse train through random formants, 4 Hz syllables) that
    silero-vad accepts as speech, with 0.5 s silence on both ends. Spoof = higher pitch."""
    from scipy.signal import lfilter
    r = np.random.default_rng(seed)
    n = int(sec * SR)
    t = np.arange(n) / SR
    f0 = (170 if spoof else 110) + 20 * np.sin(2 * np.pi * 0.7 * t) + r.uniform(-10, 10)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    src = sum(np.sin(k * ph) / k for k in range(1, 30))
    out, seg = np.zeros(n), int(0.2 * SR)
    for s in range(0, n, seg):
        x = src[s:s + seg]
        for f in (r.uniform(300, 800), r.uniform(900, 2200), r.uniform(2400, 3000)):
            rr, th = np.exp(-np.pi * 80 / SR), 2 * np.pi * f / SR
            x = lfilter([1 - rr], [1, -2 * rr * np.cos(th), rr * rr], x)
        out[s:s + seg] = x
    out *= 0.5 * (1 + np.sin(2 * np.pi * 4 * t))
    out = 0.3 * out / (np.abs(out).max() + 1e-9)
    pad = np.zeros(int(0.5 * SR))
    return np.concatenate([pad, out, pad]).astype(np.float32)


def fake_la_zip(dst: Path, tmp: Path, n_per_split=(24, 16, 12)) -> None:
    """LA.zip with the official layout: LA/ASVspoof2019_LA_cm_protocols/*.txt and
    LA/ASVspoof2019_LA_<split>/flac/*.flac, plus ASV enrolment files that are NOT in the CM
    protocols (the real dev/eval folders have them too)."""
    from vdetect.data import meta
    root = tmp / "la_src"
    seed = 0
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for split, n in zip(meta.ASVSPOOF_SPLITS, n_per_split):
            lines = []
            tag = {"train": "T", "dev": "D", "eval": "E"}[split]
            for i in range(n + (2 if split != "train" else 0)):
                spoof = i % 3 != 0  # spoof is the majority class, as in ASVspoof
                utt = f"LA_{tag}_{1000000 + i}"
                p = root / f"{utt}.flac"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(p), voiced(1.5 + (i % 5) * 1.7, seed, spoof), SR, format="FLAC")
                seed += 1
                z.write(p, f"LA/{meta.ASVSPOOF_AUDIO_DIR[split]}/{utt}.flac")
                if i < n:  # the extra 2 are enrolment files missing from the CM protocol
                    lines.append(f"LA_00{i % 4} {utt} - {'A01' if spoof else '-'} "
                                 f"{'spoof' if spoof else 'bonafide'}")
            z.writestr(f"LA/{meta.ASVSPOOF_PROTOCOL[split]}", "\n".join(lines) + "\n")


def fake_itw_zip(dst: Path, tmp: Path, n: int = 18) -> None:
    """release_in_the_wild.zip: release_in_the_wild/meta.csv (file,speaker,label) + N.wav."""
    root = tmp / "itw_src"
    root.mkdir(parents=True, exist_ok=True)
    rows = ["file,speaker,label"]
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for i in range(n):
            spoof = i % 2 == 0
            p = root / f"{i}.wav"
            sf.write(str(p), voiced(2.0 + (i % 4) * 2.3, 10_000 + i, spoof), SR, subtype="PCM_16")
            z.write(p, f"release_in_the_wild/{i}.wav")
            rows.append(f"{i}.wav,Speaker {i % 3},{'spoof' if spoof else 'bona-fide'}")
        z.writestr("release_in_the_wild/meta.csv", "\n".join(rows) + "\n")


# ---------------------------------------------------------------- fake Colab

STUBS = {
    "google/colab/__init__.py": "",
    "google/colab/drive.py": '''
import os
def mount(path, force_remount=False, **kw):
    assert os.path.isdir(os.path.join(path, "MyDrive")), f"dry run: {path}/MyDrive missing"
    print(f"[dry-run] drive.mount({path!r})")
def flush_and_unmount(**kw):
    print("[dry-run] drive.flush_and_unmount()")
''',
    "google/colab/runtime.py": '''
def unassign():
    print("[dry-run] runtime.unassign(): the runtime would disconnect now")
''',
    "google/colab/userdata.py": '''
def get(key):
    raise RuntimeError("dry run: notebooks must not need Colab Secrets (asked for %r)" % key)
''',
    # Every Python process started with this folder on PYTHONPATH swaps Whisper for a tiny random
    # model, so feature extraction runs without downloading checkpoints.
    "sitecustomize.py": '''
import os
if os.environ.get("VDETECT_DRY_RUN_RANDOM_WHISPER"):
    import torch, whisper
    from whisper.model import ModelDimensions, Whisper

    def _random_whisper(name, device=None, download_root=None, in_memory=False):
        torch.manual_seed(0)
        m = Whisper(ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2,
                                    n_audio_layer=1, n_vocab=51865, n_text_ctx=448,
                                    n_text_state=32, n_text_head=2, n_text_layer=1))
        with torch.no_grad():
            m.decoder.positional_embedding.normal_(0, 0.02)
        print(f"[dry-run] random tiny Whisper instead of {name!r}")
        return m.to(device or "cpu")

    whisper.load_model = _random_whisper

# Same for the XLS-R front-end of E2: a tiny RANDOM wav2vec2 instead of the 1.2 GB download.
if os.environ.get("VDETECT_DRY_RUN_RANDOM_XLSR"):
    import transformers
    # 12 layers: configs/e2f_xlsr_aasist_frozen_t4.yaml keeps the first 12 (still tiny: width 32)
    _TINY = dict(hidden_size=32, num_hidden_layers=12, num_attention_heads=2, intermediate_size=64,
                 conv_dim=[32] * 7, do_stable_layer_norm=True, feat_extract_norm="layer",
                 conv_bias=True)

    def _tiny_config(cls, name, *a, **k):
        print(f"[dry-run] tiny random wav2vec2 config instead of {name!r}")
        return transformers.Wav2Vec2Config(**_TINY)

    def _tiny_model(cls, name, *a, config=None, **k):
        print(f"[dry-run] tiny random wav2vec2 instead of {name!r}")
        return transformers.Wav2Vec2Model(config or transformers.Wav2Vec2Config(**_TINY))

    transformers.Wav2Vec2Config.from_pretrained = classmethod(_tiny_config)
    transformers.Wav2Vec2Model.from_pretrained = classmethod(_tiny_model)
''',
}


def write_stubs(d: Path) -> None:
    for rel, src in STUBS.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src.lstrip("\n"), encoding="utf-8")


def clone_working_tree(dst: Path) -> None:
    """git clone (so the notebook's `git pull --ff-only` works) + copy uncommitted changes over."""
    subprocess.run(["git", "clone", "--quiet", str(REPO), str(dst)], check=True)
    changed = subprocess.run(["git", "-C", str(REPO), "ls-files", "--modified", "--others",
                              "--exclude-standard"], capture_output=True, text=True,
                             check=True).stdout.split()
    for rel in changed:
        if (REPO / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dst / rel)
    for rel in subprocess.run(["git", "-C", str(REPO), "ls-files", "--deleted"],
                              capture_output=True, text=True, check=True).stdout.split():
        (dst / rel).unlink(missing_ok=True)


# ---------------------------------------------------------------- notebook execution

def patch_source(src: str, content: Path, subs: list[tuple[str, str]], used: set) -> str:
    for old, new in subs:
        if old in src:
            src = src.replace(old, new)
            used.add(old)
    src = src.replace("/content", str(content))
    out = []
    for line in src.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith(("!pip ", "!apt-get ")):
            indent = line[: len(line) - len(stripped)]
            line = f"{indent}print({('[dry-run] skipped: ' + stripped)!r})"
        out.append(line)
    return "\n".join(out)


def run_notebook(path: Path, content: Path, subs, out_dir: Path, tag: str) -> float:
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    used: set = set()
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = patch_source(c.source, content, subs, used)
    missing = [old for old, _ in subs if old not in used]
    if missing:
        raise SystemExit(f"{path.name}: dry-run substitutions no longer match: {missing}")
    t0 = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                            resources={"metadata": {"path": str(content)}})
    try:
        client.execute()
    finally:
        out = out_dir / f"{tag}.ipynb"
        nbformat.write(nb, out)
    return time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, help="work dir (default: a new temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the work dir")
    args = ap.parse_args(argv)
    work = args.work or Path(tempfile.mkdtemp(prefix="vdetect_colab_dry_run_"))
    work.mkdir(parents=True, exist_ok=True)
    content = work / "content"
    drive_root = content / "drive" / "MyDrive" / "voice-detector-data"
    (drive_root / "raw").mkdir(parents=True, exist_ok=True)
    out_dir = work / "executed"
    out_dir.mkdir(exist_ok=True)
    stubs = work / "stubs"
    write_stubs(stubs)

    sys.path.insert(0, str(REPO / "src"))
    print("building fake raw zips ...", flush=True)
    la, itw = drive_root / "raw" / "LA.zip", drive_root / "raw" / "release_in_the_wild.zip"
    fake_la_zip(la, work / "tmp")
    fake_itw_zip(itw, work / "tmp")
    shutil.rmtree(work / "tmp")
    clone_working_tree(content / "voice-detector")

    os.environ["PYTHONPATH"] = os.pathsep.join([str(stubs), str(content / "voice-detector" / "src")])
    os.environ["VDETECT_DRY_RUN_RANDOM_WHISPER"] = "1"
    os.environ.pop("VDETECT_DATA", None)

    nbs = REPO / "notebooks"
    cpu = [('if not torch.cuda.is_available():\n    raise RuntimeError(',
            'if False:  # [dry-run] CPU machine\n    raise RuntimeError('),
           ("GPU = torch.cuda.get_device_name(0)", 'GPU = "dry-run (CPU)"'),
           ("GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9", "GPU_MEM_GB = 0.0")]
    # 2 seeds in 02 exercise the seed loop; 1 seed in 03 keeps the dry run short
    seeds02 = ("SEEDS = [0, 1, 2]", "SEEDS = [0, 1]")
    seeds03 = ("SEEDS = [0, 1, 2]", "SEEDS = [0]")
    steps = [
        (nbs / "colab_setup.ipynb", [], "colab_setup"),
        (nbs / "01_data_prep.ipynb",
         [('"bytes": 7_640_952_520', f'"bytes": {la.stat().st_size}'),
          ('"bytes": 8_161_489_023', f'"bytes": {itw.stat().st_size}'),
          ("PART_SIZE = 2000", "PART_SIZE = 5")], "01_data_prep"),  # several parts per split
        (nbs / "02_first_experiments.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 2"), seeds02],
         "02_first_experiments_run1"),
        (nbs / "02_first_experiments.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 3"), seeds02],
         "02_first_experiments_run2_resume"),
        (nbs / "03_xlsr_aasist.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 2"),
                                              ("BENCH_RUNS = 20", "BENCH_RUNS = 2"), seeds03],
         "03_xlsr_aasist_run1"),
        (nbs / "03_xlsr_aasist.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 2"),
                                              ("BENCH_RUNS = 20", "BENCH_RUNS = 2"), seeds03],
         "03_xlsr_aasist_run2_rerun"),
        (nbs / "03t_xlsr_aasist_frozen_t4.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 2")],
         "03t_frozen_t4_run1"),
        (nbs / "03t_xlsr_aasist_frozen_t4.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 2")],
         "03t_frozen_t4_run2_rerun"),
        # 04 on E2 ("auto" picks it: finished in 03), reusing 02's Whisper features; a re-run must skip
        (nbs / "04_fusion_e3_e4.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 3"), seeds03],
         "04_fusion_run1"),
        (nbs / "04_fusion_e3_e4.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 3"), seeds03],
         "04_fusion_run2_rerun"),
        # 04 on E2-frozen (03t ran 2 of 8 epochs, so "unfinished": allow it), without E4
        (nbs / "04_fusion_e3_e4.ipynb", cpu + [("EPOCHS = None", "EPOCHS = 3"), seeds03,
                                               ('ACOUSTIC = "auto"', 'ACOUSTIC = "E2-frozen"'),
                                               ("REQUIRE_FINISHED = True", "REQUIRE_FINISHED = False"),
                                               ("RUN_E4 = True", "RUN_E4 = False")],
         "04_fusion_frozen_no_e4"),
    ]
    ok = True
    for path, subs, tag in steps:
        print(f"running {tag} ...", flush=True)
        if path.name.startswith(("03", "04")):  # set before the kernel starts: its sitecustomize reads it
            os.environ["VDETECT_DRY_RUN_RANDOM_XLSR"] = "1"
        try:
            sec = run_notebook(path, content, subs, out_dir, tag)
            print(f"  ok ({sec:.0f} s)", flush=True)
        except Exception as e:  # noqa: BLE001 - report and stop, the executed copy shows the cell
            print(f"  FAILED: {type(e).__name__}: {str(e)[-3000:]}", flush=True)
            ok = False
            break
    if ok:
        ok = check_outputs(drive_root, out_dir)
    print(f"executed notebooks: {out_dir}")
    if not args.keep and ok and not args.work:
        shutil.rmtree(work)
    elif args.keep or not ok:
        print(f"work dir kept: {work}")
    print("DRY RUN PASSED" if ok else "DRY RUN FAILED")
    return 0 if ok else 1


def check_outputs(drive_root: Path, out_dir: Path) -> bool:
    import json
    import nbformat
    problems = []
    for split in ("asvspoof2019_la/train", "asvspoof2019_la/dev", "asvspoof2019_la/eval", "itw/test"):
        if not (drive_root / "processed" / split / "manifest.csv").exists():
            problems.append(f"processed/{split}/manifest.csv missing")
    for split in ("asvspoof2019_la/train", "asvspoof2019_la/dev"):
        d = drive_root / "processed" / split
        if len(list(d.glob("audio_*.zip"))) < 2 or list(d.glob("part_*.csv")):
            problems.append(f"processed/{split}: expected several audio_*.zip parts, no part CSVs")
    for name in ("E1a", "E1a-phone"):
        for seed in (0, 1):
            lines = (drive_root / "checkpoints" / name / f"seed{seed}" / "metrics.jsonl").read_text().splitlines()
            epochs = [json.loads(x)["epoch"] for x in lines]
            if epochs != [0, 1, 2]:
                problems.append(f"{name} seed{seed}: epochs logged {epochs}, expected [0, 1, 2] (2 + 1 resumed)")
    scores = sorted((drive_root / "results").glob("E1a*_itw_*.json"))
    if len(scores) < 12:  # 2 models x 2 seeds x (clean, opus, mulaw) at least; amr_nb needs an ffmpeg with it
        problems.append(f"only {len(scores)} score files: {[p.name for p in scores]}")
    la = sorted((drive_root / "results").glob("E1a*_laeval_clean_*.json"))
    if len(la) != 4:
        problems.append(f"expected 4 E1a LA eval scores (2 models x 2 seeds), got {[p.name for p in la]}")
    probe = list((drive_root / "results").glob("probe_whisper-small_laeval_*.json"))
    if not probe or "la_eval" not in json.loads(probe[0].read_text())["results"]["enc"]:
        problems.append("probe result with la_eval missing")
    sc = list((drive_root / "results").glob("shortcut_check_*.json"))
    if not sc:
        problems.append("shortcut check result missing")
    else:
        r = json.loads(sc[0].read_text())
        if set(r["sets"]) != {"train", "la_dev", "la_eval", "itw"} or not r.get("model_score_correlation"):
            problems.append(f"shortcut check incomplete: sets {sorted(r['sets'])}")
    run2 = nbformat.read(out_dir / "02_first_experiments_run2_resume.ipynb", as_version=4)
    text = "\n".join(o.get("text", "") for c in run2.cells if c.cell_type == "code"
                     for o in c.get("outputs", []))
    for want in ("resumed from", "already scored", "already done", "runtime.unassign()"):
        if want not in text:
            problems.append(f"second 02 run never printed {want!r}")
    import torch
    for name in ("E2", "E2-phone"):
        d = drive_root / "checkpoints" / name / "seed0"
        lines = (d / "metrics.jsonl").read_text().splitlines()
        if [json.loads(x)["epoch"] for x in lines] != [0, 1]:
            problems.append(f"{name}: expected epochs [0, 1] logged once each, got {len(lines)} lines")
        if not torch.load(d / "last.pt", weights_only=False).get("finished"):
            problems.append(f"{name}: last.pt not slimmed after the run finished")
    e2 = sorted((drive_root / "results").glob("E2*_itw_*.json"))
    if len(e2) < 6:
        problems.append(f"only {len(e2)} E2 score files: {[p.name for p in e2]}")
    if not all(list((drive_root / "results").glob(f"{n}_s0_laeval_clean_*.json")) for n in ("E2", "E2-phone")):
        problems.append("E2 / E2-phone LA eval scores missing")
    if not list((drive_root / "results").glob("latency_e2_*.txt")):
        problems.append("E2 latency result missing")
    run2 = nbformat.read(out_dir / "03_xlsr_aasist_run2_rerun.ipynb", as_version=4)
    text = "\n".join(o.get("text", "") for c in run2.cells if c.cell_type == "code"
                     for o in c.get("outputs", []))
    for want in ("already finished", "already scored", "already measured", "runtime.unassign()"):
        if want not in text:
            problems.append(f"second 03 run never printed {want!r}")
    d = drive_root / "checkpoints" / "E2-frozen" / "seed0"
    lines = (d / "metrics.jsonl").read_text().splitlines() if (d / "metrics.jsonl").exists() else []
    if [json.loads(x)["epoch"] for x in lines] != [0, 1]:
        problems.append(f"E2-frozen: expected epochs [0, 1] logged once each, got {len(lines)} lines")
    elif any(k.startswith("ssl.") for k in torch.load(d / "best.pt", weights_only=False)["model"]):
        problems.append("E2-frozen best.pt holds the frozen XLS-R weights (should be AASIST only)")
    for set_tag in ("itw", "laeval"):
        if not list((drive_root / "results").glob(f"E2-frozen_s0_{set_tag}_clean_*.json")):
            problems.append(f"E2-frozen {set_tag} score missing")
    run1 = nbformat.read(out_dir / "03t_frozen_t4_run1.ipynb", as_version=4)
    if "min per epoch" not in "\n".join(o.get("text", "") for c in run1.cells if c.cell_type == "code"
                                         for o in c.get("outputs", [])):
        problems.append("03t speed check printed no estimate")
    run2 = nbformat.read(out_dir / "03t_frozen_t4_run2_rerun.ipynb", as_version=4)
    text = "\n".join(o.get("text", "") for c in run2.cells if c.cell_type == "code"
                     for o in c.get("outputs", []))
    for want in ("resumed from", "already scored", "runtime.unassign()"):
        if want not in text:
            problems.append(f"second 03t run never printed {want!r}")
    res = drive_root / "results"
    for name in ("E2-mlp", "E3", "E4", "E2-frozen-mlp", "E3-frozen"):
        for set_tag in ("itw", "laeval"):
            got = list(res.glob(f"{name}_s0_{set_tag}_clean_*.json"))
            if not got or "eer_file" not in json.loads(got[0].read_text()):
                problems.append(f"{name} {set_tag} fusion score missing")
    if list(res.glob("E4-frozen_*")):
        problems.append("E4-frozen was run although RUN_E4 = False")
    for name in ("E3", "E3-frozen"):
        d = drive_root / "checkpoints" / name / "seed0"
        lines = (d / "metrics.jsonl").read_text().splitlines() if (d / "metrics.jsonl").exists() else []
        if [json.loads(x)["epoch"] for x in lines] != [0, 1, 2]:
            problems.append(f"{name}: expected epochs [0, 1, 2] logged once each, got {len(lines)} lines")
    for split in ("asvspoof2019_la/dev", "asvspoof2019_la/eval", "itw/test"):
        for a in ("E2", "E2-frozen"):
            if not (drive_root / "features" / "acoustic-emb" / a / "seed0" / split / "meta.json").exists():
                problems.append(f"acoustic embeddings {a} {split} missing")
    run2 = nbformat.read(out_dir / "04_fusion_run2_rerun.ipynb", as_version=4)
    text = "\n".join(o.get("text", "") for c in run2.cells if c.cell_type == "code"
                     for o in c.get("outputs", []))
    for want in ("already finished", "already scored", "embeddings already on Drive", "runtime.unassign()"):
        if want not in text:
            problems.append(f"second 04 run never printed {want!r}")
    if "extract_whisper_features.py" in text:
        problems.append("second 04 run re-extracted Whisper features")
    for p in problems:
        print("  PROBLEM:", p)
    return not problems


if __name__ == "__main__":
    raise SystemExit(main())
