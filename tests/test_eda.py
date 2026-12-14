"""EDA (vdetect.eda, scripts/eda.py, notebooks/00_eda.ipynb) on a tiny fake Drive folder.

The fake Drive uses the real archive layouts (scripts/colab_dry_run.py's fake LA.zip and
release_in_the_wild.zip) and processed splits laid out as 01_data_prep.ipynb writes them, with
synthetic audio only. Preprocessing is imitated (edge silence cut), so no silero-vad is needed.
"""
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from vdetect import eda
from vdetect.data import meta
from vdetect.data.windowing import make_windows

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def _write_split(dst: Path, dataset: str, items, skipped=()):
    """items: (rel path, audio, label, speaker). Writes audio_000.zip, manifest.csv, skipped.csv."""
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(dst / "audio_000.zip", "w") as z:
        for rel, audio, label, spk in items:
            buf = io.BytesIO()
            sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
            z.writestr(rel, buf.getvalue())
            rows.append({"path": rel, "label": label, "dataset": dataset, "speaker_id": spk,
                         "duration_s": round(len(audio) / SR, 3)})
    pd.DataFrame(rows).to_csv(dst / "manifest.csv", index=False)
    if skipped:
        pd.DataFrame(skipped, columns=["path", "reason"]).to_csv(dst / "skipped.csv", index=False)


def build_fake_drive(drive_root: Path) -> None:
    from scripts.colab_dry_run import fake_itw_zip, fake_la_zip
    raw, proc, tmp = drive_root / "raw", drive_root / "processed", drive_root.parent / "tmp"
    raw.mkdir(parents=True, exist_ok=True)
    fake_la_zip(raw / "LA.zip", tmp)
    fake_itw_zip(raw / "release_in_the_wild.zip", tmp)
    cut = int(0.5 * SR)  # the fake audio has 0.5 s of silence at both ends: "VAD trim" removes it
    with zipfile.ZipFile(raw / "LA.zip") as z:
        for split in meta.ASVSPOOF_SPLITS:
            lines = z.read(f"LA/{meta.ASVSPOOF_PROTOCOL[split]}").decode().split("\n")
            items = []
            for ln in filter(None, lines):
                spk, utt, _, _, key = ln.split()
                a, _ = sf.read(io.BytesIO(z.read(f"LA/{meta.ASVSPOOF_AUDIO_DIR[split]}/{utt}.flac")),
                               dtype="float32")
                items.append((f"{utt}.wav", a[cut:-cut], meta.ASVSPOOF_KEYS[key], spk))
            _write_split(proc / "asvspoof2019_la" / split, "asvspoof2019_la", items)
    with zipfile.ZipFile(raw / "release_in_the_wild.zip") as z:
        m = pd.read_csv(io.BytesIO(z.read("release_in_the_wild/meta.csv")))
        items, skipped = [], []
        for i, r in m.iterrows():
            if i in (1, 4):  # dropped by "preprocessing"
                skipped.append((r["file"], "no speech detected" if i == 1 else
                                "too short for loudness measurement (0.35 s)"))
                continue
            a, _ = sf.read(io.BytesIO(z.read(f"release_in_the_wild/{r['file']}")), dtype="float32")
            items.append((r["file"], a[cut:-cut], meta.ITW_KEYS[r["label"]], r["speaker"]))
        _write_split(proc / "itw" / "test", "itw", items, skipped)


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    d = tmp_path_factory.mktemp("eda") / "content" / "drive" / "MyDrive" / "voice-detector-data"
    build_fake_drive(d)
    return d


def test_n_windows_matches_make_windows():
    for sec in (0.5, 3.99, 4.0, 4.01, 5.9, 6.0, 6.5, 8.0, 13.37):
        n = int(round(sec * SR))
        assert eda.n_windows(n / SR) == len(make_windows(np.zeros(n, np.float32))), sec


def test_reason_kind_and_sampling():
    assert eda.reason_kind("too short for loudness measurement (0.38 s)") == "too short for loudness measurement"
    assert eda.reason_kind("no speech detected") == "no speech detected"
    df = pd.DataFrame({"set": ["a"] * 10 + ["b"] * 3, "label": [0, 1] * 5 + [0, 0, 1],
                       "path": [f"{i}.wav" for i in range(13)]})
    s1 = eda.sample_rows(df, 2, seed=0)
    s2 = eda.sample_rows(df.sample(frac=1, random_state=3), 2, seed=0)
    assert list(s1["path"]) == list(s2["path"])  # independent of row order
    assert s1.groupby(["set", "label"]).size().max() == 2 and len(s1) == 2 + 2 + 2 + 1


def test_duration_shortcut_direction_fixed_on_reference():
    # reference: spoof is longer; other set: spoof is shorter -> EER there is above 0.5 (flipped)
    ref = pd.DataFrame({"set": "asvspoof2019_la/train", "label": [0, 0, 0, 1, 1, 1],
                        "duration_s": [1, 2, 3, 4, 5, 6]})
    other = pd.DataFrame({"set": "itw/test", "label": [0, 0, 0, 1, 1, 1], "duration_s": [6, 5, 4, 3, 2, 1]})
    r = eda.duration_shortcut(pd.concat([ref, other]))
    assert r["reference"] == "asvspoof2019_la/train" and r["sign"] == 1.0
    assert r["sets"]["asvspoof2019_la/train"]["eer"] == 0.0
    assert r["sets"]["itw/test"]["eer"] == 1.0


def test_eda_end_to_end(drive, tmp_path):
    out = tmp_path / "eda"
    res = eda.run([drive / "processed"], out, raw_dir=drive / "raw", sample=4, seed=0, workers=1,
                  log=lambda m: None)
    for f in ("fig01_class_balance.png", "fig02_durations.png", "fig03_duration_shortcut.png",
              "fig04_attack_systems.png", "fig05_speakers.png", "fig06_vad_drops.png",
              "fig07_audio_stats.png", "fig08_raw_audio.png", "summary.csv", "summary.md", "eda.json",
              "audio_stats.csv", "raw_audio_stats.csv"):
        assert (out / f).stat().st_size > 0, f
    s = pd.read_csv(out / "summary.csv").set_index("folder")
    assert list(s.index) == ["asvspoof2019_la/train", "asvspoof2019_la/dev", "asvspoof2019_la/eval", "itw/test"]
    assert s.loc["asvspoof2019_la/train", "files"] == 24 and s.loc["itw/test", "files"] == 16
    assert s.loc["itw/test", "dropped"] == 2 and s.loc["asvspoof2019_la/train", "dropped"] == 0
    assert s.loc["asvspoof2019_la/train", "attack_types"] == 1  # the fake protocol uses A01 only
    man = pd.read_csv(drive / "processed" / "itw" / "test" / "manifest.csv")
    assert s.loc["itw/test", "windows"] == sum(eda.n_windows(d) for d in man["duration_s"])
    # dropped ITW files got label + speaker from the raw meta.csv
    by_cls = {(r["set"], r["label"]): r["files"] for r in res["dropped_by_class"]}
    assert by_cls == {("itw/test", 0.0): 1, ("itw/test", 1.0): 1}
    assert {a["attack"] for a in res["attacks"] if a["set"].startswith("asvspoof")} == {"A01"}
    assert res["raw_sample_rates"] == {s: [16000] for s in s.index}
    raw = pd.read_csv(out / "raw_audio_stats.csv")
    assert np.allclose(raw["trimmed_s"], 1.0, atol=0.01)  # 0.5 s cut at both ends
    st = pd.read_csv(out / "audio_stats.csv")
    assert st.groupby(["set", "label"]).size().max() <= 4 and st["hf_ratio"].notna().all()


def test_eda_uses_shortcut_cache_and_extra_roots(drive, tmp_path):
    cache = tmp_path / "shortcut"
    cache.mkdir()
    m = pd.read_csv(drive / "processed" / "itw" / "test" / "manifest.csv")
    m.assign(pause_frac=0.1, edge_quiet_s=0.0, noise_floor_db=-30.0, hf_ratio=0.05, lf_ratio=0.0,
             rolloff95_hz=3000.0).to_csv(cache / "itw.csv", index=False)
    extra = tmp_path / "gavinn"  # an extra root with a bona-fide-only set
    _write_split(extra / "cv_id" / "test", "cv_id", [(f"clips/{i}.wav", np.full(SR * 3, 0.01, np.float32),
                                                      0, f"cv_{i % 2}") for i in range(3)])
    out = tmp_path / "eda"
    res = eda.run([drive / "processed", extra], out, shortcut_cache=cache, sample=2, workers=1,
                  log=lambda m: None)
    assert res["audio_stats_n"]["itw/test"] == len(m)          # every file from the cache
    assert res["audio_stats_n"]["asvspoof2019_la/dev"] <= 4     # sample elsewhere
    s = pd.read_csv(out / "summary.csv").set_index("folder")
    assert s.loc["cv_id/test", "set"] == "CV-ID test" and s.loc["cv_id/test", "spoof"] == 0
    assert pd.isna(s.loc["cv_id/test", "duration_only_eer_%"])
    assert "fig04_attack_systems.png" not in res["figures"]     # no raw LA.zip given: no system labels


def test_cli_metadata_only(drive, tmp_path):
    from scripts.eda import main
    out = tmp_path / "eda"
    assert main(["--processed", str(drive / "processed"), str(tmp_path / "missing"),
                 "--out", str(out), "--sample", "0", "--workers", "0"]) == 0
    res = json.loads((out / "eda.json").read_text())
    assert "fig07_audio_stats.png" not in res["figures"] and "fig01_class_balance.png" in res["figures"]


def test_notebook_dry_run(tmp_path):
    """Runs notebooks/00_eda.ipynb in a real kernel against the fake Drive (no Colab, no network)."""
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    from scripts.colab_dry_run import clone_working_tree, run_notebook, write_stubs
    content = tmp_path / "content"
    drive = content / "drive" / "MyDrive" / "voice-detector-data"
    build_fake_drive(drive)
    write_stubs(tmp_path / "stubs")
    clone_working_tree(content / "voice-detector")
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "stubs"), str(content / "voice-detector" / "src")])
    try:
        run_notebook(ROOT / "notebooks" / "00_eda.ipynb", content, [("SAMPLE = 300", "SAMPLE = 3")],
                     tmp_path, "00_eda")
    finally:
        if old is None:
            os.environ.pop("PYTHONPATH")
        else:
            os.environ["PYTHONPATH"] = old
    out = drive / "results" / "eda"
    assert (out / "summary.csv").exists() and len(list(out.glob("fig0*.png"))) == 8
    assert (out / "commit.txt").read_text().strip()


def test_attach_raw_meta_empty_selections():
    """pandas >= 3.1 (Colab) raised TypeError when a masked write selected no rows: LA set present but
    no LA file dropped, or no skipped files at all."""
    files = pd.DataFrame({"path": ["LA_T_1.wav", "LA_T_2.wav", "c.wav"], "label": [1, 0, 0],
                          "dataset": ["asvspoof2019_la", "asvspoof2019_la", "cv_id"],
                          "set": ["asvspoof2019_la/train", "asvspoof2019_la/train", "cv_id/test"],
                          "stem": ["LA_T_1", "LA_T_2", "c"]})
    la = pd.DataFrame({"stem": ["LA_T_1", "LA_T_2"], "label": [1, 0], "speaker_id": ["s1", "s2"],
                       "attack": ["A03", "bona fide"], "split": ["train", "train"]})
    itw = pd.DataFrame({"stem": ["7"], "label": [1], "speaker_id": ["Speaker 7"]})
    skipped = pd.DataFrame({"path": ["7.wav"], "reason": ["no speech detected"], "set": ["itw/test"],
                            "kind": ["no speech detected"], "stem": ["7"]})
    f, k = eda.attach_raw_meta(files, skipped, la, itw)
    assert list(f["attack"]) == ["A03", "bona fide", "bona fide"]
    assert k["label"].tolist() == [1.0] and k["speaker_id"].tolist() == ["Speaker 7"]
    f, k = eda.attach_raw_meta(files, skipped.iloc[:0], la, itw)  # nothing dropped
    assert len(k) == 0 and "label" in k
    f, k = eda.attach_raw_meta(files, skipped, None, None)          # no raw zips
    assert pd.isna(k["label"]).all() and list(f["attack"]) == ["spoof", "bona fide", "bona fide"]
