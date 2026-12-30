"""People made from pictures: the parts that need neither Blender nor the face finder."""
import os
import sys

import numpy as np
import pytest

SKILL = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human")
sys.path[:0] = [os.path.join(SKILL, "scripts"), os.path.join(SKILL, "scripts", "engine")]
import figure
import likeness
import person

OPEN = '''skin = "young_asian_female"
body = dict(gender=0)
'''


def written(tmp_path, more, *pictures):
    for p in pictures:
        (tmp_path / p).write_bytes(b"x")
    path = tmp_path / "ada.py"
    path.write_text(OPEN + more, encoding="utf-8")
    return str(path)


def test_a_picture_stands_in_for_the_face(tmp_path):
    _, spec = person.load(written(tmp_path, 'pictures = dict(front="a.png", body="b.png")\n', "a.png", "b.png"))
    assert set(spec["pictures"]) == {"front", "body"} and all(os.path.isfile(p) for p in spec["pictures"].values())


def test_people_without_pictures_have_none(tmp_path):
    assert person.load(written(tmp_path, "face = dict(seed=2)\n"))[1]["pictures"] == {}


@pytest.mark.parametrize("more, why", [
    ('pictures = dict(front="gone.png")', "there is no"), ('pictures = dict(side="a.png")\nface = dict(seed=1)', "beside a front"), ('pictures = dict(face="a.png")', "does not know face"),
    ('pictures = dict(front="a.png", body_side="a.png")', "beside body"), ('pictures = "a.png"', "has to be a dict"), ('pictures = dict(front="a.png")\nface = dict(seed=1)', "comes from pictures")])
def test_wrong_pictures_are_refused_in_one_sentence(tmp_path, more, why):
    with pytest.raises(person.Wrong, match=why):
        person.load(written(tmp_path, more, "a.png"))


def test_a_cameras_slopes_are_how_its_pixels_change():
    rng = np.random.default_rng(3)
    p, moves = rng.normal(0, .07, (9, 3)), rng.normal(0, .01, (2, 9, 3))
    view = likeness.View(likeness.spin(np.array((.2, -.1, .5))), 2000, (400, 500), .8)
    J, e = view.slope(p, moves), 1e-5
    for i in range(2):
        assert np.allclose((view(p + e * moves[i])[0] - view(p)[0]) / e, J[i], rtol=1e-3, atol=.05)
    for i in range(6):
        step = e * (np.arange(6) == i)
        assert np.allclose((view.moved(step)(p)[0] - view(p)[0]) / e, J[2 + i], rtol=1e-3, atol=.5)


def test_a_camera_is_found_again():
    p = np.random.default_rng(4).normal(0, .07, (60, 3))
    true = likeness.View(likeness.spin(np.array((.1, .05, .6))), 1800, (300, 420), 50)
    got = likeness.start(true(p)[0], p, np.ones(60), 50)
    assert np.allclose(got.R, true.R, atol=.01) and abs(got.scale / 1800 - 1) < .01 and np.allclose(got.at, (300, 420), atol=2)


def test_the_outline_is_met_straight_out_of_each_point():
    goal, ok = likeness.across(np.array(((10., 0.), (10., 20.))), np.array(((7., 5.), (12., 9.), (7., 40.))), np.array(((1., 0.),) * 3), 6)
    assert ok.tolist() == [True, True, False] and np.allclose(goal[:2], ((10, 5), (10, 9)))


def body(hips):
    """Rows of a paper doll: trunk, two arms held off, two legs."""
    out = []
    for i in range(figure.ROWS):
        q = i / figure.ROWS
        trunk = .05 if q < .14 else .10 if q < .30 else .07 + (hips - .07) * np.clip((q - .36) / .10, 0, 1)
        out.append([(-.09, -.02), (.02, .09)] if q > .50 else [(-.25, -.2), (-trunk, trunk), (.2, .25)] if q > .2 else [(-trunk, trunk)])
    return out


def test_girths_are_read_where_a_body_has_them():
    m = figure.measures(body(.11))
    assert m["bust"] == pytest.approx(20) and m["waist"] == pytest.approx(14, abs=.2) and m["hips"] == pytest.approx(22, abs=.2) and m["thigh"] == pytest.approx(7)
    assert np.isnan(m["hips_deep"])


def test_thighs_that_touch_are_measured_too():
    rows = body(.11)
    for i in range(figure.ROWS // 2, int(figure.ROWS * .64)):
        rows[i] = [(-.09, .09)]
    m = figure.measures(rows)
    assert m["hips"] == pytest.approx(22, abs=.2) and m["thigh"] == pytest.approx(9)


def test_a_body_that_cannot_be_measured_is_never_the_best(monkeypatch):
    whole = figure.measures(body(.10))
    monkeypatch.setattr(figure, "rows", lambda p, t, side=False: float(p[0]))
    monkeypatch.setattr(figure, "measures", lambda f, s=None: None if f < .5 else {**whole, "hips": 20.5})
    weight, _, _ = figure.like(whole, lambda w: (np.array([w]), [np.zeros(1)] * 5, [np.zeros(1)] * 5), None, .1)
    assert weight >= .5


def test_a_skirt_hides_the_legs_and_says_so():
    assert figure.measures([[(-.1, .1)]] * figure.ROWS) is None


def test_the_reader_finds_the_nose_and_the_person():
    cv2 = pytest.importorskip("cv2")
    import pictures
    im = np.full((900, 700, 3), 235, np.uint8)
    cv2.ellipse(im, (330, 420), (190, 270), 0, 0, 360, (90, 110, 160), -1)
    cv2.fillPoly(im, [np.array(((500, 380), (575, 470), (500, 490)))], (90, 110, 160))
    line, side = pictures.side_line(im, "side")
    assert side == 1 and abs(line[:, 0].max() - 575) < 12
    line, side = pictures.side_line(im[:, ::-1].copy(), "side")
    assert side == -1 and abs(line[:, 0].min() - 124) < 12


def test_a_busy_ground_is_refused():
    pytest.importorskip("cv2")
    import pictures
    with pytest.raises(SystemExit, match="not plain"):
        pictures.person(np.random.default_rng(1).integers(0, 255, (400, 300, 3), np.uint8).repeat(4, 0).repeat(4, 1), "body")
