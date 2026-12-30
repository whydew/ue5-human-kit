"""Portability checks for the optional standalone workshop."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1] / "skills/ue5-human/fitting"
EXT = ".exe" if os.name == "nt" else ""
FIT_EXE = ROOT / f"fit{EXT}"
TOPO_EXE = ROOT / f"tools/topology{EXT}"
pytestmark = pytest.mark.skipif(not FIT_EXE.is_file() or os.getenv("UE5_DISABLE_BLOOD") == "1", reason="requires standalone Blood programs")
STEPS = ("05_basis", "20_people", "33_build", "184", "preview")


def _run_fit(*args):
    return subprocess.run([str(FIT_EXE), *map(str, args)], capture_output=True, text=True)


def test_new_workshop(tmp_path, monkeypatch):
    source = tmp_path / "drawings"
    source.mkdir()
    model = tmp_path / "landmarker.task"
    model.touch()
    monkeypatch.chdir(source)
    work = tmp_path / "private work"
    res = _run_fit("init", work, "--id", "test7", "--sheets", source, "--model", model)
    assert res.returncode == 0, res.stderr
    again = _run_fit("init", work, "--id", "other", "--sheets", source, "--model", model)
    assert again.returncode != 0
    assert json.loads((work / "fit.json").read_text())["who"] == "test7"
    assert not list((work / "roster").iterdir())
    for step in STEPS:
        assert (work / "steps" / (step + ".py")).is_file()
    import runpy

    (work / "roster/test7.py").write_text("{'hair_colour': (20, 40, 50)}")
    table = runpy.run_path(str(work / "roster.py"))["table"]
    assert table("hair_colour")["test7"] == (20, 40, 50)
    assert table("asset")["test7"] == "Test7"
    with pytest.raises(LookupError, match="ear_heads"):
        table("ear_heads")["test7"]
    masks = _run_fit("masks", work)
    assert masks.returncode != 0 and "segmenter" in masks.stderr
    assert not list(source.iterdir())


@pytest.mark.parametrize("who", ["../example", "", "a/b", "a_b", "a b"])
def test_id_is_a_filename_component(tmp_path, who):
    model = tmp_path / "m.task"
    model.touch()
    res = _run_fit("init", tmp_path / "unused", "--id", who, "--sheets", tmp_path, "--model", model)
    assert res.returncode != 0


def test_topology(tmp_path):
    import numpy as np

    vertices = np.eye(3, dtype="<f4")
    triangles = np.array([[0, 1, 2]], dtype="<i4")
    vertices.tofile(tmp_path / "combined.bin")
    vertices[::-1].tofile(tmp_path / "body_v.bin")
    triangles.tofile(tmp_path / "body_t.bin")
    subprocess.run([str(TOPO_EXE)], cwd=tmp_path, check=True)
    assert np.load(tmp_path / "topology.npz")["tris"].tolist() == [[2, 1, 0]]

    (vertices + 5).astype("<f4").tofile(tmp_path / "body_v.bin")
    bad = subprocess.run([str(TOPO_EXE)], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode != 0 and "same pose" in bad.stderr
