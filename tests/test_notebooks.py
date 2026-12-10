"""Static checks on the Colab notebooks (cheap). The full run is scripts/colab_dry_run.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(NB.glob("*.ipynb"))


def code(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebooks_found():
    assert {p.name for p in NOTEBOOKS} >= {"colab_setup.ipynb", "01_data_prep.ipynb",
                                         "02_first_experiments.ipynb", "03_xlsr_aasist.ipynb"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_token_or_secrets(path):
    """The repo is public: a teammate must be able to Run all without any Colab Secret."""
    src = code(path)
    assert "userdata" not in src and "GITHUB_TOKEN" not in src and "x-access-token" not in src


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_vdetect_importable_after_editable_install(path):
    """`pip install -e .` inside a running kernel does not make `import vdetect` work."""
    src = code(path)
    if "pip install -q -e ." in src or "pip install -q -e . " in src:
        assert 'sys.path.insert(0, f"{REPO_DIR}/src")' in src


@pytest.mark.parametrize("name", ["02_first_experiments.ipynb", "03_xlsr_aasist.ipynb",
                                  "03t_xlsr_aasist_frozen_t4.ipynb", "04_fusion_e3_e4.ipynb"])
def test_scripts_stop_on_failure(name):
    """`!python script.py` ignores a non-zero exit, so a failed step let later cells run on
    missing files. 02 runs every script through run(), which raises."""
    src = code(NB / name)
    assert "!python" not in src
    assert "runtime.unassign()" in src and "flush_and_unmount()" in src


@pytest.mark.skipif(not os.environ.get("VDETECT_DRY_RUN"), reason="set VDETECT_DRY_RUN=1 (~2 min)")
def test_colab_dry_run():
    pytest.importorskip("nbclient")
    script = Path(__file__).resolve().parents[1] / "scripts" / "colab_dry_run.py"
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]


def test_no_model_half():
    """model.half() broke Whisper's LayerNorm on GPU; mixed precision must come from autocast.
    Flags `<model-ish>.half()` calls (not tensors like `mel.half()`) in code, not in comments."""
    import ast
    root = NB.parent
    bad = []
    files = [*NB.glob("*.ipynb"), *(root / "src").rglob("*.py"), *(root / "scripts").glob("*.py")]
    for p in files:
        text = code(p) if p.suffix == ".ipynb" else p.read_text(encoding="utf-8")
        text = "\n".join(l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%"))
                          else l for l in text.splitlines())
        for node in ast.walk(ast.parse(text)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "half"):
                target = ast.unparse(node.func.value)
                if "model" in target or target in ("self", "m", "net") or target.startswith("self."):
                    bad.append(f"{p.name}: {target}.half()")
    assert not bad, bad
