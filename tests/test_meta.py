import csv

import pytest

from vdetect.data import meta

# Fake protocol lines in the official format (made-up ids).
TRAIN = """LA_0079 LA_T_0000001 - - bonafide
LA_0079 LA_T_0000002 - A01 spoof
LA_0080 LA_T_0000003 - A06 spoof
"""
DEV = """LA_0069 LA_D_0000001 - - bonafide
LA_0070 LA_D_0000002 - A02 spoof
"""
EVAL = """LA_0039 LA_E_0000001 - A11 spoof

LA_0052 LA_E_0000002 - - bonafide
"""


@pytest.fixture
def la_root(tmp_path):
    root = tmp_path / "LA"
    for split, text in (("train", TRAIN), ("dev", DEV), ("eval", EVAL)):
        p = root / meta.ASVSPOOF_PROTOCOL[split]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def test_asvspoof_keeps_official_splits(la_root):
    m = meta.asvspoof_meta(la_root)
    assert list(m) == ["train", "dev", "eval"]
    assert [r["path"] for r in m["train"]] == ["LA_T_0000001.flac", "LA_T_0000002.flac",
                                               "LA_T_0000003.flac"]
    assert all(r["path"].startswith("LA_D_") for r in m["dev"])
    assert all(r["path"].startswith("LA_E_") for r in m["eval"])  # blank line skipped
    assert len(m["eval"]) == 2


def test_asvspoof_labels_and_speakers(la_root):
    rows = meta.asvspoof_meta(la_root)["train"]
    assert [r["label"] for r in rows] == [0, 1, 1]           # bonafide=0, spoof=1
    assert [r["speaker_id"] for r in rows] == ["LA_0079", "LA_0079", "LA_0080"]


def test_asvspoof_members(la_root):
    rows = meta.asvspoof_meta(la_root)["dev"]
    assert meta.asvspoof_members(rows, "dev") == [
        "LA/ASVspoof2019_LA_dev/flac/LA_D_0000001.flac",
        "LA/ASVspoof2019_LA_dev/flac/LA_D_0000002.flac"]


@pytest.mark.parametrize("bad", ["LA_0079 LA_T_0000001 - - genuine\n",   # unknown key
                                 "LA_0079 LA_T_0000001 - bonafide\n",    # 4 fields
                                 TRAIN + "LA_0079 LA_T_0000001 - - bonafide\n"])  # duplicate
def test_asvspoof_rejects_bad_protocol(tmp_path, bad):
    p = tmp_path / "proto.txt"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        meta.parse_asvspoof_protocol(p)


def _itw_csv(tmp_path, body, header="file,speaker,label"):
    p = tmp_path / "meta.csv"
    p.write_text(header + "\n" + body, encoding="utf-8")
    return p


def test_itw_meta(tmp_path):
    p = _itw_csv(tmp_path, "0.wav,Speaker A,spoof\n1.wav,Speaker B,bona-fide\n")
    assert meta.itw_meta(p) == [
        {"path": "0.wav", "label": 1, "speaker_id": "Speaker A"},
        {"path": "1.wav", "label": 0, "speaker_id": "Speaker B"}]


def test_itw_rejects_unknown_label_and_header(tmp_path):
    with pytest.raises(ValueError, match="unknown label"):
        meta.itw_meta(_itw_csv(tmp_path, "0.wav,Speaker A,bonafide\n"))
    with pytest.raises(ValueError, match="columns"):
        meta.itw_meta(_itw_csv(tmp_path, "0.wav,Speaker A,spoof\n", header="file,label,speaker"))


def test_write_meta_matches_preprocess_format(tmp_path, la_root):
    out = tmp_path / "out" / "train_meta.csv"
    meta.write_meta(meta.asvspoof_meta(la_root)["train"], out)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["path", "label", "speaker_id"]
    assert rows[1] == {"path": "LA_T_0000002.flac", "label": "1", "speaker_id": "LA_0079"}


# ---------------------------------------------------------------- open corpora

def test_librispeech_meta(tmp_path):
    for rel in ("1089/134686/1089-134686-0000.flac", "1089/134686/1089-134686-0001.flac",
                "121/121726/121-121726-0000.flac"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    rows = meta.librispeech_meta(tmp_path)
    assert [r["speaker_id"] for r in rows] == ["ls_1089", "ls_1089", "ls_121"]
    assert {r["label"] for r in rows} == {0}
    assert rows[0]["path"] == "1089/134686/1089-134686-0000.flac"


def test_vctk_meta_one_mic(tmp_path):
    d = tmp_path / "wav48_silence_trimmed" / "p225"
    d.mkdir(parents=True)
    for name in ("p225_001_mic1.flac", "p225_001_mic2.flac"):
        (d / name).write_bytes(b"")
    rows = meta.vctk_meta(tmp_path)
    assert rows == [{"path": "wav48_silence_trimmed/p225/p225_001_mic1.flac", "label": 0,
                     "speaker_id": "vctk_p225"}]


def test_commonvoice_meta(tmp_path):
    tsv = tmp_path / "validated.tsv"
    tsv.write_text("client_id\tpath\tsentence\tup_votes\n"
                   "aaaaaaaaaaaaaaaaXXXX\tcv_id_1.mp3\tSaya \"pergi\".\t2\n"
                   "bbbbbbbbbbbbbbbbYYYY\tcv_id_2.mp3\tKami datang.\t3\n", encoding="utf-8")
    rows = meta.commonvoice_meta(tsv)
    assert rows[0] == {"path": "clips/cv_id_1.mp3", "label": 0, "speaker_id": "cv_aaaaaaaaaaaaaaaa"}
    assert len(rows) == 2


def test_split_by_speaker_disjoint_and_stable():
    rows = [{"path": f"{s}_{i}.mp3", "label": 0, "speaker_id": f"cv_{s}"}
            for s in range(200) for i in range(3)]
    a = meta.split_by_speaker(rows, {"calib": 0.5, "test": 0.5})
    spk = {k: {r["speaker_id"] for r in v} for k, v in a.items()}
    assert not spk["calib"] & spk["test"]
    assert sum(len(v) for v in a.values()) == len(rows)
    assert 60 < len(spk["calib"]) < 140
    # adding new speakers never moves existing ones
    more = rows + [{"path": "new.mp3", "label": 0, "speaker_id": "cv_new"}]
    b = meta.split_by_speaker(more, {"calib": 0.5, "test": 0.5})
    assert {r["path"] for r in a["calib"]} <= {r["path"] for r in b["calib"]}
    with pytest.raises(ValueError):
        meta.split_by_speaker(rows, {"calib": 0.5, "test": 0.4})


def test_podcast_meta_requires_source(tmp_path):
    p = tmp_path / "sources.csv"
    p.write_text("file,show,episode_url,speaker,licence_note\n"
                 "a.wav,ShowA,https://example.org/ep1,host,all rights reserved\n", encoding="utf-8")
    assert meta.podcast_meta(p) == [{"path": "a.wav", "label": 0, "speaker_id": "pod_ShowA_host"}]
    p.write_text("file,show,episode_url,speaker,licence_note\na.wav,ShowA,,host,x\n",
                 encoding="utf-8")
    with pytest.raises(ValueError):
        meta.podcast_meta(p)
