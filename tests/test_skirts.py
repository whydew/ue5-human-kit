"""Skirts, socks, lace and bows: what needs no Blender."""
import os
import sys

import numpy as np
import pytest

SKILL = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human")
sys.path[:0] = [os.path.join(SKILL, "scripts"), os.path.join(SKILL, "scripts", "engine")]
import human
import person

WEARS = '''skin = "young_asian_female"
face = dict(seed=1)
body = dict(gender=0)
hair = dict(style="bob")
'''


def read(tmp_path, more):
    path = tmp_path / "ada.py"
    path.write_text(WEARS + more, encoding="utf-8")
    return person.load(str(path))[1]


def test_every_skirt_has_a_cut_and_nothing_to_download(tmp_path):
    source = open(os.path.join(SKILL, "scripts", "engine", "skirts.py"), encoding="utf-8").read()
    names = [n for n in person.TROUSERS if n.endswith("_skirt")]
    assert names
    for n in names:
        spec = read(tmp_path, f'trousers = "{n}"\n')
        assert f"    {spec['trousers'].split('/')[-1]}=dict(" in source
        assert not any(pack == "made" for pack, _ in person.packs(spec))


@pytest.mark.parametrize("more, why", [
    ('trousers = "cargo"\nbows = ("back",)', "wear none"), ('trousers = "tiered_skirt"\nbows = ("knee",)', "no place"), ('socks = 2.', "how high"), ('trousers = "pencil_skirt"\nlace = True', "lace goes on"),
    ('hair = {}\nbows = ("hair",)', "needs hair")])
def test_what_cannot_be_worn_is_refused_in_one_sentence(tmp_path, more, why):
    with pytest.raises(person.Wrong, match=why):
        read(tmp_path, more)


def test_trims_go_together(tmp_path):
    spec = read(tmp_path, 'trousers = "ruffled_skirt"\nsocks = .3\nlace = True\nbows = ("back", "hair")\nheaddress = True\n')
    assert spec["socks"] == .3 and spec["lace"] and spec["bows"] == ("back", "hair")


def stamps(spec, hair):
    spec = {k: spec.get(k) for k in ("shirt", "trousers", "bows", "headdress", "lace") if spec.get(k)}
    return human.stamps_open({"unreal": ""}, "ada", dict(body_is=spec, open=dict(face={}, eyes={}, complexion={}, hair=hair)))


def test_only_what_lies_on_the_hair_is_made_anew_with_it(monkeypatch):
    monkeypatch.setattr(human, "rules", lambda p: b"")
    monkeypatch.setattr(human, "version", lambda h: "5.9")
    monkeypatch.setattr(human, "person_file", lambda who: os.path.abspath(__file__))
    plain, bowed = dict(shirt="a", trousers="made/skirts/midi"), dict(shirt="a", trousers="made/skirts/midi", bows=["hair"])
    assert stamps(plain, {"hair": 1})["body"] == stamps(plain, {"hair": 2})["body"]
    assert stamps(bowed, {"hair": 1})["body"] != stamps(bowed, {"hair": 2})["body"]


def test_a_skirt_finds_a_bone_that_the_skin_goes_with():
    pytest.importorskip("bpy")
    import wear
    assert wear.carrier("thigh_l", ["pelvis", "thigh_l"]) == "thigh_l" and wear.carrier("thigh_l", ["pelvis", "thigh_twistCor_01_l"]) == "thigh_twistCor_01_l"
    with pytest.raises(SystemExit):
        wear.carrier("thigh_l", ["pelvis"])
