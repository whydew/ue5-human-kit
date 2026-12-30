"""Rules that must hold for any input. Needs no Blender: python -m pytest tests  (pip install numpy hypothesis pytest)"""
import glob
import importlib.util
import io
import itertools
import json
import os
import re
import sys
import tempfile
import zipfile

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

SKILL = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human")
sys.path[:0] = [os.path.join(SKILL, "scripts"), os.path.join(SKILL, "scripts", "engine")]
import bake
import human
import person
import raster

sheets = st.tuples(st.integers(1, 24), st.integers(1, 24)).flatmap(lambda s: st.tuples(arrays(np.float32, (*s, 3), elements=st.floats(0, 1, width=32)), arrays(bool, s)))


@given(sheets, st.integers(0, 8))
def test_spread_keeps_what_is_known_and_invents_no_colour(sheet, steps):
    image, seen = sheet
    out = raster.spread(image, seen, steps)
    assert np.array_equal(out[seen], image[seen])
    if seen.any() and steps:
        reached = (out != image).any(2)
        assert (out[reached] >= image[seen].min(0) - 1e-5).all() and (out[reached] <= image[seen].max(0) + 1e-5).all()


def slowly(image, seen, steps):
    """What spread means, one pixel at a time."""
    h, w = seen.shape
    image, seen = image.copy(), seen.copy()
    for _ in range(steps):
        was, known = image.copy(), seen.copy()
        for y, x in np.argwhere(~known):
            near = [n for n in (((y - 1) % h, x), ((y + 1) % h, x), (y, (x - 1) % w), (y, (x + 1) % w)) if known[n]]
            if near:
                image[y, x], seen[y, x] = sum(was[n] for n in near) / len(near), True
    return image


@settings(max_examples=40, deadline=None)
@given(sheets, st.integers(0, 5))
def test_spread_is_the_slow_one(sheet, steps):
    assert np.allclose(raster.spread(*sheet, steps), slowly(*sheet, steps), atol=1e-5)


@given(st.integers(0, 99), st.integers(1, 4))
def test_noise_does_not_depend_on_the_company_a_place_keeps(seed, octaves):
    q = np.random.default_rng(seed).random((60001, 3), np.float32)[:: 1 if seed < 3 else 500]
    whole = raster.noise(q, .01, seed, octaves)
    assert np.array_equal(whole[5:12], raster.noise(q[5:12], .01, seed, octaves)) and whole.min() >= 0 and whole.max() <= 1


# --- What Blood does ----------------------------------------------------------------------------------------------------------------------
sums = pytest.mark.skipif(not bake.LIB, reason="bake.dll does not load here")


def both(what):
    """The same call with Blood and with numpy."""
    lib, fast = bake.LIB, what()
    try:
        bake.LIB = None
        return fast, what()
    finally:
        bake.LIB = lib


@sums
@settings(deadline=None)
@given(st.integers(0, 10 ** 6), st.integers(3, 70), st.integers(3, 70), st.integers(1, 4))
def test_blood_paints_what_numpy_does(seed, w, h, deep):
    rng = np.random.default_rng(seed)
    image, xy = rng.random((h, w, deep), np.float32), rng.uniform(-9, 80, (90, 2)).astype(np.float32)
    corners, values, high = np.arange(90).reshape(-1, 3), rng.random((90, deep), np.float32), np.repeat(rng.random(30, np.float32), 3)
    uv, q = rng.uniform(-.1, 1.1, (50, 2)), rng.normal(0, .3, (50, 3))
    for what in (lambda: raster.draw(xy, corners, (w, h), values), lambda: raster.draw(xy, corners, (w, h), values, high), lambda: (raster.spread(image, image[..., 0] > .8, 5),), lambda: (raster.blur(image, 2.2),),
                 lambda: (raster.sample(image, uv), raster.sample(image, uv.astype(np.float32))), lambda: (raster.noise(q, (.01, .02, .3), seed % 99, 3),)):
        for a, b in zip(*both(what)):
            assert np.array_equal(a, b)


@sums
def test_nearest_place():
    rng = np.random.default_rng(1)
    p, corners, spots = rng.random((60, 3), np.float32), rng.integers(0, 60, (200, 3)).astype(np.int32), rng.uniform(-.5, 1.5, (300, 3)).astype(np.float32)
    out = np.empty((300, 4), np.float32)
    bake.call("bake_nearest", p, corners, spots, out)
    shares = rng.dirichlet((.4, .4, .4), 4000)    # no place on any triangle is nearer
    on = (p[corners][:, None] * shares[None, :, :, None]).sum(2).reshape(-1, 3)
    least = np.array([np.linalg.norm(on - s, axis=1).min() for s in spots])
    assert (out[:, 3] <= least + 1e-5).all() and (least - out[:, 3]).max() < .02
    at = (p[corners[out[:, 0].astype(int)]] * np.stack([1 - out[:, 1] - out[:, 2], out[:, 1], out[:, 2]], 1)[..., None]).sum(1)
    assert np.allclose(np.linalg.norm(at - spots, axis=1), out[:, 3], atol=1e-5)
    with pytest.raises(RuntimeError, match="bake_nearest"):    # a fault inside is an error here, not a crash or a wrong answer
        bake.call("bake_nearest", p, corners + 60, spots, out)


# --- Person files -------------------------------------------------------------------------------------------------------------------------
GOOD = dict(source="'" + "a1" * 16 + "'", face="dict(seed=3)", body="dict(gender=0)")


def written(folder, name="ann", **more):
    path = os.path.join(folder, name + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{k} = {v}" for k, v in {**GOOD, **more}.items() if v is not None))
    return path


def test_every_garment_is_complete(tmp_path):
    for table, slot in ((person.SHIRTS, "shirt"), (person.TROUSERS, "trousers"), (person.SHOES, "shoes")):
        for name in table:
            _, spec = person.load(written(tmp_path, **{slot: repr(name)}))
            assert all(set(spec[k]) == {"shirt", "trousers"} for k in ("cloth", "slack", "hem"))
            assert {p for p, _ in person.packs(spec)} <= {"system", *human.KINDS}


@pytest.mark.parametrize("change", (dict(source="'abc'"), dict(body="dict()"), dict(body="dict(gender=0, wieght=1)"), dict(shirt="'cape'"), dict(sirt="'tee'"), dict(head="dict()"), dict(skin="'fair'"), dict(marks="dict(eyes=((1, 2), (3, 4)), waste=3)"),
                                    dict(mud="'lots'"), dict(shirt_colour="'red'"), dict(shirt_colour="(1, 2)"), dict(body="dict(gender=0, race='asian')"), dict(body="dict(gender='woman')"), dict(body="None"), dict(slack="dict(shirt='loose')"), dict(shape="{'x': 'big'}"), dict(shirt_colour="('r', 'g', 'b')")))
def test_a_wrong_file_is_refused_in_one_sentence(tmp_path, change):
    with pytest.raises(person.Wrong) as e:
        person.load(written(tmp_path, **change))
    assert "\n" not in str(e.value) and len(str(e.value)) > 15


# --- Open heads ---------------------------------------------------------------------------------------------------------------------------
OPEN = dict(source=GOOD["source"], face="dict(seed=3)", body="dict(gender=1)")


def opened(folder, **more):
    return written(folder, **{**dict(source=None), **OPEN, **more})


def test_an_open_person_is_read(tmp_path):
    _, spec = person.load(opened(tmp_path, eyes="dict(colour=(.1, .1, .1))", hair="dict(style='side', beard='full')"))
    assert spec["face"]["seed"] == 3 and spec["face"]["apart"] == .0322 and spec["marks"] is None and "head" not in spec
    assert "beard" in spec["hair"]
    _, spec = person.load(opened(tmp_path, source=None, skin="'old_african_female'", body="dict(gender=0)"))
    assert spec["skin"] == "system/skins/old_african_female" and "source" not in spec and spec["face"]["apart"] == .0312
    with pytest.raises(person.Wrong, match="first version"):
        person.load(written(tmp_path, face=None, head="dict(turn=(0, 0, 0))"))


@pytest.mark.parametrize("change", (dict(face="dict()"), dict(face=None), dict(face="dict(seed=-1)"), dict(face="dict(seed=1, own=2)"), dict(face="dict(seed=1, nose_width=40)"), dict(face="dict(seed=1, nose=1)"), dict(face="dict(seed=1, apart=.06)"),
                                    dict(skin="'old_african_female'"), dict(source=None), dict(source=None, skin="'fair'"), dict(source=None, skin="'old_asian_male'", marks="dict(eyes=((1, 2), (3, 4)))"), dict(marks="dict()"), dict(marks="dict(eyes=1)"),
                                    dict(eyes="dict(colour=(1, 2, 3))"), dict(eyes="'blue'"), dict(hair="'bob'"), dict(hair="dict(beard=4)"), dict(complexion="dict(light=9)")))
def test_a_wrong_open_file_is_refused_in_one_sentence(tmp_path, change):
    with pytest.raises(person.Wrong) as e:
        person.load(opened(tmp_path, **change))
    assert "\n" not in str(e.value) and len(str(e.value)) > 15


@pytest.mark.skipif(not os.path.exists(os.path.join(SKILL, "scripts", "engine", "hair.py")), reason="hair.py is not here yet")
@pytest.mark.parametrize("hair", ("dict(style=3)", "dict(style='bob', melanin=2)", "dict(beard=4)", "dict(style='mullet')"))
def test_hair_is_what_hair_py_can_grow(tmp_path, hair):
    with pytest.raises(person.Wrong):
        person.load(opened(tmp_path, hair=hair))


def test_only_an_older_unreal_gets_body_and_clothes_in_one(tmp_path):
    for said, one in ((dict(MajorVersion=5, MinorVersion=6), True), (dict(MajorVersion=5, MinorVersion=8), True), (dict(MajorVersion=5, MinorVersion=9), False), (dict(MajorVersion=5, MinorVersion=10), False)):
        human.save(str(tmp_path / "Engine/Build/Build.version"), said)
        assert human.in_one(dict(unreal=str(tmp_path))) is one
    assert human.in_one({}) is False


def test_how_much_life_a_skin_gets_has_bounds(tmp_path):
    assert person.load(opened(tmp_path))[1]["complexion"]["life"] == 1
    assert person.load(opened(tmp_path, complexion="dict(life=0)"))[1]["complexion"]["life"] == 0
    with pytest.raises(person.Wrong):
        person.load(opened(tmp_path, complexion="dict(life=3)"))


def test_the_head_is_packed_anew_when_its_file_has_a_new_name():
    with open(os.path.join(SKILL, "scripts", "engine", "ict.py"), encoding="utf-8") as f:
        assert f'FILE = "{human.HEAD}"' in f.read()


def test_the_finished_people_are_understood():
    files = glob.glob(os.path.join(SKILL, "people", "open", "*.py"))
    assert len(files) >= 4
    for f in files:
        _, spec = person.load(f)
        assert spec["face"] and {p for p, _ in person.packs(spec)} <= {"system", *human.KINDS}


# --- MetaHuman files ----------------------------------------------------------------------------------------------------------------------
META = dict(preset="'Jelena'", face="dict()", skin="dict(tone=.4)", eyes="dict()", hair="dict(style='Hair_M_BobStraight', melanin=.5, redness=.3, beard='Beard_S_Full', lashes=None)", body="dict(gender=0, height=168)")
KIT = dict(glasses=dict(pack="glasses01", piece="g", where="nose"), sunglasses=dict(pack="glasses02", piece="s", where="nose"), cap=dict(pack="hats01", piece="c", where="skull", hair=("Hair_S_BuzzCut",)))


def meta(folder, **more):
    return written(folder, **{**dict(source=None), **META, **more})


def test_a_metahuman_goes_to_blender_and_to_unreal_as_each_needs_it(tmp_path):
    _, spec = person.load(meta(tmp_path, shirt="'tee'", trousers="'slim_jeans'", shoes="'tennis'"))
    said = spec["person"]
    assert said["preset"] == "Jelena" and said["skin"] == dict(tone=.4) and said["body"]["height"] == 168 and said["shirt"] == "tee" and said["accessories"] == []
    assert spec["body"]["height"] == .5 and spec["shirt"].startswith("shirts01/") and spec["skin"].startswith("system/")    # what body.py reads
    assert spec["grooms"] == dict(Hair="Hair_M_BobStraight", Beard="Beard_S_Full", Mustache=None, Eyelashes=None)    # the brows stay the preset's
    json.dumps(spec)


@pytest.mark.parametrize("off", [c for n in range(4) for c in itertools.combinations(("shirt", "trousers", "shoes"), n)])
def test_any_garment_may_be_left_off(tmp_path, off):
    _, spec = person.load(meta(tmp_path, **dict.fromkeys(off, "None")))
    assert [k for k in ("shirt", "trousers", "shoes") if spec[k] is None] == list(off)
    assert all(set(spec[k]) == {"shirt", "trousers"} - set(off) for k in ("cloth", "slack", "hem"))
    assert len(person.packs(spec)) == 4 - len(off)


def test_no_hair_is_bald(tmp_path):
    for hair in ("dict()", None):
        assert person.load(meta(tmp_path, hair=hair))[1]["grooms"] == dict(Hair=None, Beard=None, Mustache=None)


@pytest.mark.parametrize("change", (dict(preset="3"), dict(preset="''"), dict(preset="'../Ada'"), dict(source="'" + "a1" * 16 + "'"), dict(head="dict()"), dict(body=None), dict(body="dict(gender=0, height=1.68)"), dict(body="dict(gender=0, height=.5)"), dict(face="3"), dict(skin="'fair'"), dict(eyes="None"),
                                    dict(eyes="dict(colour=np.zeros(3))"), dict(face="dict(rule=lambda: 1)"), dict(hair="'long'"), dict(hair="dict(style=3)"), dict(hair="dict(colour=.3)"), dict(hair="dict(melanin=3.)"), dict(hair="dict(beard=dict(length=.3))"), dict(hair="dict(hair='x')"), dict(wrinkles=".3"), dict(shirt="'cape'"),
                                    dict(sirt="None"), dict(shirt_colour="None"), dict(accessories="'glasses'"), dict(accessories="['monocle']"), dict(accessories="[3]"), dict(accessories="['cap', 'cap']"), dict(accessories="['glasses', 'sunglasses']"), dict(accessories="['cap']")))
def test_a_wrong_metahuman_is_refused_in_one_sentence(tmp_path, monkeypatch, change):
    monkeypatch.setattr(person, "wardrobe", lambda: KIT)
    with pytest.raises(person.Wrong) as e:
        person.load(meta(tmp_path, **change))
    assert "\n" not in str(e.value) and len(str(e.value)) > 15


def test_what_looks_knows_is_what_a_file_may_say(tmp_path, monkeypatch):
    monkeypatch.setattr(person, "looks", lambda: dict(face=dict(nose=2.), skin=dict(tone=.3), eyes=dict(iris=3), hair=dict(style="H", melanin=.5, white=.2)))
    person.load(meta(tmp_path, face="dict(nose=-1)", hair="dict(style='H', white=.3, brows=dict(style='B', white=0))"))
    for change in (dict(face="dict(nase=1)"), dict(skin="dict(tone='pale')"), dict(eyes="dict(iris=.5)"), dict(hair="dict(white=2)"), dict(hair="dict(redness=.5)")):
        with pytest.raises(person.Wrong):
            person.load(meta(tmp_path, **{**dict(hair="dict()"), **change}))


def test_accessories_are_known_by_the_wardrobe_there_is(tmp_path, monkeypatch):
    monkeypatch.setattr(person, "wardrobe", lambda: KIT)
    _, spec = person.load(meta(tmp_path, accessories="['glasses', 'cap']", hair="dict(style='Hair_S_BuzzCut')"))
    assert spec["accessories"] == ["glasses", "cap"] and {("glasses01", "g"), ("hats01", "c")} < set(person.packs(spec))
    monkeypatch.setattr(person, "wardrobe", dict)    # a kit without accessories.py
    assert person.load(meta(tmp_path, accessories="[]"))[1]["accessories"] == []
    with pytest.raises(person.Wrong, match="no accessories yet"):
        person.load(meta(tmp_path, accessories="['glasses']"))


# --- Settings, stamps, and what is changed in somebody's project --------------------------------------------------------------------------
def test_the_route_is_metahuman_unless_they_have_people_of_the_old_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(human, "HUMANS", str(tmp_path))
    assert human.route({}) == "metahuman" and human.route(dict(route="open")) == "open"
    written(tmp_path, "old")
    assert human.route({}) == "open" and human.route(dict(route="metahuman")) == "metahuman"
    written(tmp_path, "new", source=None, **META)
    assert human.route({}) == "metahuman" and human.is_meta(str(tmp_path / "new.py")) and not human.is_meta(str(tmp_path / "old.py"))


def test_init_remembers_and_does_not_ask(tmp_path, monkeypatch):
    for k, v in dict(HUMANS=str(tmp_path), SETTINGS=str(tmp_path / "settings.json"), find_blender=lambda said: __file__, find_unreal=lambda said: str(tmp_path), editor=lambda u: u, presets=lambda have: ["Ada"], lacks=lambda have, kind=None: ([], {})).items():
        monkeypatch.setattr(human, k, v)
    monkeypatch.chdir(tmp_path)
    os.makedirs(tmp_path / "assets" / "blender" / "extensions" / "x" / "mpfb"), (tmp_path / "assets" / "skeleton.fbx").write_text("")

    def init(*said):
        monkeypatch.setattr(sys, "argv", ["human.py", "init", "--assets", str(tmp_path / "assets"), *said])
        monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
        human.main()
        have = json.loads((tmp_path / "settings.json").read_text())
        return have["route"], have["quality"]
    assert init() == ("metahuman", "high")
    assert init("--route", "open", "--quality", "light") == ("open", "light") == init()
    (tmp_path / "settings.json").write_text(json.dumps(dict(assets=str(tmp_path / "assets"))))    # from before there was a choice
    written(tmp_path, "old")
    assert init() == ("open", "high")


def test_a_haircut_or_a_shirt_repeats_neither_rig_nor_textures(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "Engine" / "Build"), (tmp_path / "Engine" / "Build" / "Build.version").write_text(json.dumps(dict(MajorVersion=5, MinorVersion=9)))
    APART = ("person", "grooms", "preset", "accessories")
    monkeypatch.setattr(human, "HUMANS", str(tmp_path))

    def stamps(quality="high", **change):
        _, spec = person.load(meta(tmp_path, **change))
        return human.stamps_meta(dict(unreal=str(tmp_path), quality=quality), "ann", dict(person=spec["person"], body_is={k: v for k, v in spec.items() if k not in APART}))
    first = stamps()
    changed = lambda **c: {k for k, v in stamps(**c).items() if v != first[k]}
    assert changed() == set()
    assert changed(mud="0.") == {"outfit", "accessories", "dress", "checked"} and changed(_note="'x'") == {"checked"}    # an edit that builds nothing still has to be looked at
    assert changed(hair="dict(style='Hair_S_BuzzCut')") == {"dress", "checked"} == changed(quality="light")
    assert changed(shirt="'polo'") == {"outfit", "accessories", "dress", "checked"} == changed(shoes="None")
    for c in (dict(preset="'Ada'"), dict(face="dict(jaw_width=.2)"), dict(skin="dict()"), dict(eyes="dict(warm=.3)"), dict(body="dict(gender=0, height=170)")):
        assert changed(**c) == {"body", "outfit", "accessories", "dress", "checked"}


@pytest.mark.parametrize("end", ("\n", "\r\n"))
def test_an_ini_gets_what_it_lacks_and_keeps_the_rest(end):
    head = "[/Script/Engine.RendererSettings]"
    text = end.join(["; mine", "[Other]", "r.SkinCache.CompileShaders=False", "", head, "r.Mine=1", "r.skincache.compileshaders=0", "", "[Last]", "x=1", ""])
    new, lacking = human.with_lines(text, human.RENDERING)
    assert set(lacking) == set(human.RENDERING)
    assert human.with_lines(new, human.RENDERING) == (new, {})
    lines = new.split(end)
    assert lines[:3] == ["; mine", "[Other]", "r.SkinCache.CompileShaders=False"] and "r.Mine=1" in lines and lines[-3:] == ["[Last]", "x=1", ""]
    assert lines.index("r.SkinCache.CompileShaders=True") < lines.index("[Last]") and "0" not in [l.split("=")[-1] for l in lines]
    assert human.with_lines("", human.RENDERING)[0].splitlines()[0] == head
    assert human.with_lines(f"{head}\nr.SkinCache.CompileShaders=1\n", {"r.SkinCache.CompileShaders": "True"})[1] == {}


@settings(deadline=None)
@given(st.integers(0, 5), st.sets(st.integers(0, 4)))
def test_files_are_carried_all_or_none(broken, there):
    with tempfile.TemporaryDirectory() as folder:
        at = lambda *p: os.path.join(folder, *p)
        os.makedirs(at("from")), os.makedirs(at("to"))
        for i in range(5):
            if i != broken:
                with open(at("from", str(i)), "w") as f:
                    f.write(f"new {i}")
        for i in there:
            with open(at("to", str(i)), "w") as f:
                f.write(f"old {i}")
        look = lambda: {os.path.relpath(os.path.join(d, n), at("to")): open(os.path.join(d, n)).read() if n in files else None for d, folders, files in os.walk(at("to")) for n in (*folders, *files)}
        before, moves = look(), [(at("from", str(i)), at("to", str(i))) for i in range(4)] + [(None, at("to", "4"))]
        moves.insert(2, (at("from", str((broken + 1) % 5)), at("to", "new", "deep", "x")))
        if broken < 4:
            with pytest.raises(OSError):
                human.carry(moves, at("spare"))
        else:
            undo = human.carry(moves, at("spare"))
            assert {k: v for k, v in look().items() if not k.startswith("new")} == {str(i): f"new {i}" for i in range(4)} and os.path.exists(at("to", "new", "deep", "x"))
            undo()
        assert look() == before and not os.path.exists(at("spare"))


def test_import_replaces_only_what_it_brought(tmp_path):
    def put(where, **files):
        for name, text in files.items():
            p = tmp_path / where / "Humans" / name.replace("__", "/")
            os.makedirs(p.parent, exist_ok=True), p.write_text(text)
    put("from", ann__a="1", ann__b="1", Shared__x="1", Shared__y="1", Shared__z="1")
    files, where = ["Humans/ann/a", "Humans/ann/b", "Humans/Shared/x", "Humans/Shared/y", "Humans/Shared/z"], (str(tmp_path / "from"), str(tmp_path / "to"))
    moves, kept, theirs = human.plan(files, *where, {}, "ann")
    assert len(moves) == 5 and not kept and not theirs
    put("to", ann__a="0", ann__b="mine", ann__old="0", Shared__x="0", Shared__y="mine", Shared__z="1", bob__c="0")
    was = {f: human.digest(str(tmp_path / "to" / f)) for f in ("Humans/ann/a", "Humans/ann/old", "Humans/Shared/x", "Humans/bob/c")}
    moves, kept, theirs = human.plan(files, *where, was, "ann")
    assert theirs == ["Humans/ann/b"] and kept == ["Humans/Shared/y", "Humans/Shared/z"]
    assert [(bool(a), os.path.relpath(b, where[1]).replace("\\", "/")) for a, b in moves] == [(True, "Humans/ann/a"), (True, "Humans/ann/b"), (True, "Humans/Shared/x"), (False, "Humans/ann/old")]


@pytest.mark.parametrize("words, says", (("LogMemory: x\\nRan out of memory allocating 69324 (0.1 MiB) bytes\\n[Callstack] 0x1", "ran out of memory"), ("Error: appError called: Assertion failed: App.IsValid() [File:D:/x.h] [Line: 3]\\n[Callstack] 0x1", "crashed: Assertion failed: App.IsValid()")))
def test_a_crash_is_told_in_one_sentence(tmp_path, capsys, words, says):
    with pytest.raises(SystemExit) as e:
        human.run([sys.executable, "-c", f"print('{words}'); raise SystemExit(3)"], str(tmp_path / "logs" / "x.log"))
    assert says in str(e.value) and "\n" not in str(e.value) and "Callstack" not in str(e.value) + capsys.readouterr().out


@pytest.mark.parametrize("falls", (0, 1, 2))
def test_a_stage_that_falls_over_by_chance_is_tried_once_more(tmp_path, falls):
    log, tries = tmp_path / "ann_dress.log", []

    def make():
        tries.append(1)
        words = "bulkdata 12 with an invalid payload" if len(tries) <= falls else "all is well"
        human.run([sys.executable, "-c", f"print({words!r}); raise SystemExit({int(len(tries) <= falls)})"], str(log))
    if falls == 2:
        with pytest.raises(SystemExit, match="Run the same command again"):
            human.twice(make, str(log))
    else:
        human.twice(make, str(log))
    assert len(tries) == min(falls + 1, 2) and (tmp_path / "ann_dress_crashed.log").exists() == (falls > 0)


def test_a_fault_of_the_person_file_is_not_tried_again(tmp_path):
    tries = []
    with pytest.raises(SystemExit):
        human.twice(lambda: (tries.append(1), human.run([sys.executable, "-c", "print('STOP: no such hair')"], str(tmp_path / "x.log"))), str(tmp_path / "x.log"))
    assert len(tries) == 1


def test_a_crash_without_a_word_is_told_too():
    assert "crashed without saying why" in human.crash("LogTemp: all is well", 0xC0000005) and human.crash("LogTemp: all is well", 1) is None and human.crash("Traceback (most recent call last)", 3) is None


@pytest.mark.parametrize("why", ("unchecked", "failed", "lacking", "changed"))
def test_a_refused_import_changes_nothing_in_the_project(tmp_path, monkeypatch, why):
    game, humans = tmp_path / "game", tmp_path / "humans"
    os.makedirs(game / "Content" / "Humans" / "ann"), os.makedirs(humans / "ann"), os.makedirs(tmp_path / "Engine" / "Build")
    (tmp_path / "Engine" / "Build" / "Build.version").write_text(json.dumps(dict(MajorVersion=5, MinorVersion=9)))
    (game / "Game.uproject").write_text("{}"), (game / "Content" / "Humans" / "ann" / "BP_ann.uasset").write_text("mine")
    for k, v in dict(HUMANS=str(humans), SETTINGS=str(humans / "settings.json"), WORKSHOP=str(humans / "workshop"), lacks=lambda have, kind=None: (["LiveLink"], {}) if why == "lacking" else ([], {}), stamps_meta=lambda *a: dict(checked="new" if why == "unchecked" else "old"), unreal=lambda *a, **k: pytest.fail("Unreal was started")).items():
        monkeypatch.setattr(human, k, v)
    meta(humans)
    for name, what in {"settings.json": dict(project=str(game / "Game.uproject"), unreal=str(tmp_path)), "ann/ann_said.json": {}, "ann/built.json": dict(checked="old"), "ann/measured.json": [dict(what="layers", ok=why != "failed")], "ann/ann_unreal.json": dict(files=["/Game/Humans/ann/BP_ann"])}.items():
        (humans / name).write_text(json.dumps(what))
    look = lambda: {str(f): f.read_bytes() for f in game.rglob("*") if f.is_file()}
    before = look()
    monkeypatch.setattr(sys, "argv", ["human.py", "import", "ann"])
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    with pytest.raises(SystemExit, match=dict(unchecked="not checked", failed="fails layers", lacking="project-settings", changed="not as import left them")[why]):
        human.main()
    assert look() == before


def test_a_missing_layer_fails():
    spec = dict(grooms=dict(Hair="Hair_S", Beard=None, Eyelashes="Lash_L"))
    came = dict(meshes={"Body": dict(asset="b", triangles=9000), "Face": dict(asset="f", triangles=9000), "x": dict(asset="ann_outfit", triangles=100)}, grooms=dict(Hair="Hair_S", Eyelashes="Lash_L"), layers=["ann_outfit"], files=["/Game/Humans/ann/BP_ann"])
    ok = lambda quality="high", **c: [f["what"] for f in human.judged("ann", spec, quality, {**came, **c}) if not f["ok"]]
    assert ok() == []
    assert ok(layers=["ann_outfit", "ann_cap"]) == ["layers"] == ok(grooms=dict(Hair="Hair_S")) and ok("light", grooms=dict(Hair="Hair_S")) == [] and ok("light", grooms=dict(Eyelashes="Lash_L")) == ["layers"]
    fit = lambda n, quality="high": human.fits(dict(covered=16000, poses=dict(rest=dict(skin=1, seen=0, clothes=0, where={}), run=dict(skin=n, seen=0, clothes=2, where=dict(calf_l=n)))), quality)
    assert fit(500, "light")["ok"] and fit(38)["ok"] and not fit(39)["ok"] and "calf_l" in fit(39)["says"]
    assert ok(files=["/Game/Work/x"]) == ["files"] and ok(meshes=dict(came["meshes"], Body=dict(asset="b", triangles=10 ** 6))) == ["triangles"]


def test_a_hole_in_the_clothes_fails():
    eye = lambda **much: dict(eye=dict(idle={k: dict(cm2=much.get(k, .6), at=[21, -8, 127]) for k in ("skin", "inside", "folded")}))
    assert human.whole(eye())["ok"]
    for k, much in dict(skin=5.8, inside=4, folded=7).items():    # Frank's armpit and Cole's fly, as they were
        found = human.whole(eye(**{k: much}))
        assert not found["ok"] and "[21, -8, 127]" in found["says"]


def test_an_open_persons_clothes_are_whole_in_a_step_too():
    seen = lambda **much: {k: dict(cm2=much.get(k, 0), at=[0, -5, 82]) for k in ("skin", "inside", "folded")}
    fit = lambda **much: dict(covered=4600, eye=dict(rest=seen(skin=50), idle=seen(), stride=seen(**much)), poses=dict(idle=dict(skin=0, seen=0, clothes=1, where={})))
    assert all(f["ok"] for f in human.well_worn(fit()))
    assert all(f["ok"] for f in human.well_worn(fit(inside=9)))    # one looks in at the hem when a leg goes up
    assert [f["what"] for f in human.well_worn(fit(skin=12)) if not f["ok"]] == ["the clothes are whole"]    # Kofi between the legs, as he was


def test_a_tear_counts_for_more_than_a_look_up_a_sleeve():
    fit = lambda **much: dict(covered=4600, poses={p: dict(skin=0, seen=0, clothes=1, where={}) for p in ("idle", "run12")},
                              eye={p: {k: dict(cm2=much.get(k, 0) if p == "run12" else 0, at=[-15, -4, 138]) for k in ("skin", "torn", "inside", "folded")} for p in ("idle", "run12")})
    good = lambda epic=False, **much: all(f["ok"] for f in human.well_worn(fit(**much), "high", epic))
    assert good(skin=7) and not good(skin=7, torn=3) and not good(skin=13.8, torn=13.8)    # Mila's armpit, from below and as it was torn
    assert good(True, skin=8.5, torn=8.5) and not good(True, skin=21, torn=21)    # Irma's knees, which were whole in the game, and Frank's sleeve, which was not


def test_a_garment_may_be_cut_for_both_and_keep_little_of_its_picture():
    look = lambda gender, **worn: person.dressed(dict(dict.fromkeys(("shirt", "trousers", "shoes")), **worn), dict(gender=gender, age=.5, race=(0, 0, 1)))
    assert look(0, shirt="tee")["shirt"].endswith("_female") and look(1, shirt="tee")["shirt"].endswith("_tucked_t-shirt")
    both = look(1, shirt="sweater", trousers="twill")
    assert both["picture"]["shirt"] == both["bumps"]["shirt"] == 0 and 0 < both["picture"]["trousers"] < .5 and 0 < both["folds"]["trousers"] < 1


def test_what_new_writes_is_understood(tmp_path):
    for n, skin in enumerate(('skin = "old_asian_male"', 'source = "' + "a1" * 16 + '"')):
        path = tmp_path / f"ann{n}.py"
        path.write_text(human.OPEN.format(who="ann", skin=skin), encoding="utf-8")
        assert person.load(str(path))[1]["face"]["seed"] == 1 and not re.search(r"[A-Za-z]:[\\/]|/Users/", path.read_text(encoding="utf-8"))


# --- What comes from outside --------------------------------------------------------------------------------------------------------------
@given(st.text("0123456789abcdef", min_size=32, max_size=32), st.sampled_from(("", "https://sketchfab.com/3d-models/", "https://sketchfab.com/3d-models/some-name-")), st.sampled_from(("", "/", "?utm=1", "#x")))
def test_a_model_is_known_by_address_or_id(uid, before, after):
    assert human.model_id(before + uid + after) == uid


@given(st.text(max_size=31))
def test_nothing_else_is_a_model(said):
    with pytest.raises(SystemExit):
        human.model_id(said)


@pytest.mark.parametrize("name", ("../out.txt", "a/../../out.txt", "/out.txt"))
def test_an_archive_cannot_write_outside_its_folder(tmp_path, name):
    z = tmp_path / "z.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(name, "x")
    with pytest.raises(SystemExit):
        human.unpack(str(z), str(tmp_path / "to"))
    assert not (tmp_path / "out.txt").exists() and not (tmp_path / "to").exists()


@pytest.mark.parametrize("licence", ("CC Attribution-NonCommercial", "CC Attribution-NoDerivs", "Free Standard", "none"))
def test_fetch_records_the_supplied_licence(tmp_path, monkeypatch, licence):
    monkeypatch.setattr(human, "ask", lambda *a: dict(name="n", license=dict(label=licence), viewerUrl="u", user=dict(displayName="d")))
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("scene.gltf", "{}")
        z.writestr("textures/baseColor.png", b"color")
    uid = "a1" * 16
    human.fetch(dict(assets=str(tmp_path)), uid, str(archive))
    assert json.loads((tmp_path / "sources" / uid / "source.json").read_text())["licence"] == licence


@pytest.mark.parametrize("licence, author", (("CC-BY", "Ann"), ("CC BY 4.0", "Ann"), ("CC_by", "Ann"), ("CC0", ""), ("CC-BY", ""), ("CC-BY", "unknown"), ("CC-BY-NC", "Ann"), ("CC BY-ND", "Ann"), ("AGPL3", "Ann"), ("", "Ann")))
def test_credits_preserve_available_metadata(tmp_path, licence, author, capsys):
    os.makedirs(tmp_path / "sources" / "s"), os.makedirs(tmp_path / "packs" / "p" / "packs"), os.makedirs(tmp_path / "ict")
    (tmp_path / "ict" / "CREDITS.md").write_text("# Credits\n* Kit Maker\n"), (tmp_path / "ict" / "LICENSE").write_text("MIT License")
    (tmp_path / "sources" / "s" / "source.json").write_text(json.dumps(dict(name="N", author="Head Maker", licence="CC Attribution", url="http://u")))
    (tmp_path / "packs" / "p" / "packs" / "p.json").write_text(json.dumps(dict(x_shirt=dict(author=author, license=licence, source="http://s"))))
    lines, lacking = human.open_credits(dict(assets=str(tmp_path)), dict(source="s", packs=[("p", "x_shirt"), ("p", "y_shoes")]))
    text = "\n".join(lines)
    assert "Head Maker" in text and (licence or "unspecified") in text and (author or "unknown") in text
    assert "p/y_shoes" in lacking
    assert ("p/x_shirt" in lacking) == (not licence or author in ("", "unknown"))
    human.report_missing_credits(lacking)
    assert "p/y_shoes" in capsys.readouterr().out


def test_what_is_the_same_already_is_not_taken_for_a_change(tmp_path):
    for where in ("from", "to"):
        os.makedirs(tmp_path / where / "Humans" / "ann"), (tmp_path / where / "Humans" / "ann" / "a").write_text("1")
    assert human.plan(["Humans/ann/a"], str(tmp_path / "from"), str(tmp_path / "to"), {}, "ann") == ([], [], [])


@pytest.mark.parametrize("encoding", ("utf-8", "utf-8-sig", "utf-16", "cp1252"))
def test_a_project_is_read_and_mended_in_its_own_encoding(tmp_path, encoding):
    project, settings = tmp_path / "Café.uproject", tmp_path / "Config" / "DefaultEngine.ini"
    os.makedirs(settings.parent)
    project.write_bytes('{"Description": "Café", "Plugins": [],}'.encode(encoding)), settings.write_bytes("[X]\r\nName=Café\r\n".encode(encoding))
    assert human.loose(str(project))["Plugins"] == []
    human.mend(str(project), ["Any"], human.RENDERING)
    assert human.loose(str(project))["Plugins"] == [dict(Name="Any", Enabled=True)]
    new = settings.read_bytes()
    assert new.decode(encoding).startswith("[X]\r\nName=Café\r\n") and not human.with_lines(human.ini(str(project))[1], human.RENDERING)[1]
    assert (tmp_path / "Config" / "DefaultEngine.ini.before-human-1").read_bytes() == "[X]\r\nName=Café\r\n".encode(encoding)


def test_a_new_person_file_names_nothing_of_this_computer():
    text = human.META.format(who="ann", preset="Ada", grooms=human.CREATOR + "/Content/Optional/Grooms/Bindings")
    assert not re.search(r"[A-Za-z]:[\\/]|/home/|/Users/", text) and "{" not in text.replace("hair = {}", "")


def test_a_mannequin_without_the_walk_gets_it(tmp_path):
    engine, content = tmp_path / "UE", tmp_path / "Game" / "Content"
    for root, files in ((engine / "Templates/TemplateResources/High/Characters/Content", (human.SKELETON[11:], human.WALK[11:])), (content / "Characters", (human.SKELETON[11:],))):
        for f in files:
            os.makedirs((root / f).parent, exist_ok=True), (root / f).write_text(root.parts[-1])
    human.mannequin(dict(unreal=str(engine), project=str(tmp_path / "Game" / "Game.uproject")), str(content))
    assert (content / human.WALK).exists() and (content / human.SKELETON).read_text() == "Characters"    # theirs stays


@pytest.mark.parametrize("hair", (dict(melanin=.2), dict(style="Hair_S_Casual", brows=dict(melanin=.2)), dict(beard=dict(white=.2))))
def test_a_colour_needs_a_style(hair):
    with pytest.raises(person.Wrong, match="no style"):
        person.grooms(hair)


def test_a_stage_that_is_made_again_takes_the_later_ones_with_it(tmp_path, monkeypatch):
    """The other route wrote files of the same names in between."""
    made = []
    monkeypatch.setattr(human, "twice", lambda make, log: make())
    log = lambda part: str(tmp_path / part)

    def run(now, was):
        made.clear()
        human.staged([(p, lambda p=p: (made.append(p), (tmp_path / p).write_text(p)), [str(tmp_path / p)]) for p in list(now)], was, now, str(tmp_path / "built.json"), log)
        return list(made)
    one, two, was = dict(body="a", outfit="b", dress="c"), dict(body="x", head="y", dress="z"), {}
    assert run(one, was) == ["body", "outfit", "dress"] and run(one, was) == []
    assert run(two, was) == ["body", "head", "dress"] and "outfit" not in was
    assert run(one, was) == ["body", "outfit", "dress"]
    assert run(dict(one, outfit="new"), was) == ["outfit", "dress"]


@pytest.mark.parametrize("off", ("shirt", "trousers", "shoes"))
def test_a_garment_may_be_left_off_on_both_routes(tmp_path, off):
    for path in (written(tmp_path, **{off: "None"}).replace("\\", "/"), written(tmp_path, "bea", source=None, **{**META, off: "None"})):
        _, spec = person.load(path if "bea" in path else rewritten(path, off))
        assert spec[off] is None and off not in spec["cloth"]


def rewritten(path, off):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n{off} = None")
    return path


def test_a_rule_that_marks_lean_on_counts(tmp_path):
    path = tmp_path / "ann.py"

    def rules(dark, seed=1):
        path.write_text(f'"""Ann."""\nsource = "a"\n_dark = {dark}\nmarks = dict(hairy=lambda c, *_: c < _dark)\nface = dict(seed={seed})\nshirt, shirt_colour = "tee", (1, 1, 1)\n', encoding="utf-8")
        return human.rules(str(path))
    assert rules(.3) != rules(.4) and rules(.3) == rules(.3, 2)
    path.write_text('source = "a"\n_x = 1\n', encoding="utf-8")
    assert human.rules(str(path)) == b""


def test_before_5_9_nobody_asks_for_an_outfit_of_its_own():
    spec = dict(body_is=dict(shirt="s", trousers=None, shoes=None), open=dict(hair=dict(hair=None)))
    came = dict(layers=["Body"], morphs=53, triangles=dict(Body=[1000]), files=["/Game/Humans/ann/BP_ann"])
    layers = lambda one: next(f["ok"] for f in human.judged_open("ann", spec, "high", came, one=one) if f["what"] == "layers")
    assert layers(True) and not layers(False)


def test_a_download_that_breaks_off_leaves_nothing_and_tries_the_next(tmp_path, monkeypatch, capsys):
    import http.client

    def broken(*a, **k):
        raise http.client.IncompleteRead(b"")
    monkeypatch.setattr(human.urllib.request, "urlopen", broken)
    with pytest.raises(SystemExit):
        human.download(str(tmp_path / "x.zip"), "http://one", "http://two")
    assert os.listdir(tmp_path) == [] and capsys.readouterr().out.count("fetching") == 2
