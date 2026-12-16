"""Pure helpers of scripts/eda_e6.py (the figures themselves need the data)."""
import importlib.util
import math
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eda_e6.py"
_spec = importlib.util.spec_from_file_location("eda_e6", _SCRIPT)
eda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eda)


def test_letters_and_rate():
    assert eda.letters("Saya siap, Tom!") == 11
    assert eda.chars_per_sec("Saya siap", 2.0) == 4.0
    assert math.isnan(eda.chars_per_sec("Saya", 0))


def test_group_of():
    assert eda.group_of("cv_id", "cv_abc") == eda.REAL
    assert eda.group_of("indo_fake", "omnivoice_f1") == eda.TTS_F
    assert eda.group_of("indo_fake", "omnivoice_m1") == eda.TTS_M
    assert eda.group_of("indo_fake_vc", "knnvc_ls7127") == eda.VC
    with pytest.raises(KeyError):
        eda.group_of("indo_fake", "someone_else")


def test_sample_rows_is_deterministic():
    rows = [{"path": f"p{i}"} for i in range(50)]
    a = eda.sample_rows(rows, 10, 0)
    assert a == eda.sample_rows(list(reversed(rows)), 10, 0) and len(a) == 10
    assert a != eda.sample_rows(rows, 10, 1)
    assert eda.sample_rows(rows[:5], 10, 0) == rows[:5]


def test_buckets():
    assert eda.gender_bucket("male_masculine") == "male"
    assert eda.gender_bucket("female_feminine") == "female"
    assert eda.gender_bucket("") == "not given"
    assert eda.gender_bucket("intersex") == "other"
    assert eda.age_bucket("twenties") == "20s" and eda.age_bucket("") == "not given"


def test_merge_demo_keeps_first_given_value_per_field():
    none = ("not given", "not given")
    assert eda.merge_demo(None, none) == none
    assert eda.merge_demo(none, ("not given", "20s")) == ("not given", "20s")  # age without gender
    assert eda.merge_demo(("male", "not given"), ("not given", "30s")) == ("male", "30s")
    assert eda.merge_demo(("male", "20s"), ("female", "30s")) == ("male", "20s")
