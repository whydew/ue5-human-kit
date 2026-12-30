"""Reads the pictures somebody is to look like: where the points of the face are, the outline from the side, the body's widths, the colours of skin and lips. It writes numbers only.

Runs in a Python of its own, which has mediapipe, numpy and opencv: human.py makes it on first use. The pictures stay where they are and go nowhere.

pictures.py read <face_landmarker.task> <to.json> front=a.png [three=b.png] [side=c.png] [body=d.png] [body_side=e.png]
pictures.py compare <face_landmarker.task> <to.json> <picture> <render> <to.jpg> [<who>_likeness.json]
    lays a render through the picture's own camera beside it, and says how far their points lie apart: the same finder looks at both.
    With a likeness the render is Unreal's, which looks straight ahead: the part that the picture shows is cut out of it
"""
import json
import os
import sys

import cv2
import numpy as np

TOP, CHIN = 10, 152    # the finder's numbers for places of the face
BARE = (50, 205, 117, 187, 280, 425, 346, 411, 151, 108, 337, 69, 299, 200)    # cheeks, forehead and chin
LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
MOUTH = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
SMALL = 250    # pixels from forehead to chin


def stop(why):
    raise SystemExit("STOP: " + why)


def seen(path):
    if not os.path.isfile(path):
        stop(f"there is no picture {path}")
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)    # imread cannot read a path with letters that are not English
    if im is None:
        stop(f"{path} is not a picture that can be read. PNG or JPG will do")
    return im


def kept(path, im):
    cv2.imencode(os.path.splitext(path)[1], im)[1].tofile(path)


class Finder:
    def __init__(self, model):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        with open(model, "rb") as f:    # the bytes, not the path: it cannot open one with letters that are not English
            data = f.read()
        eye = lambda faces, sure: vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=data), num_faces=faces, min_face_detection_confidence=sure,
                                                                                                         min_face_presence_confidence=sure, output_facial_transformation_matrixes=True))
        self.eyes = eye(2, .6), eye(1, .2)    # what is easily seen, then what is not: that one also sees faces in ears, so it may name only one

    def __call__(self, im):
        """The points of the one face there, in pixels, and how far it is turned, in degrees; or None."""
        h, w = im.shape[:2]
        for eye, more in ((e, m) for e in self.eyes for m in (0, .25, .5)):    # a face that fills the picture is found with something round it
            m = int(more * w)
            a = cv2.copyMakeBorder(im, m, m, m, m, cv2.BORDER_REPLICATE)
            r = eye.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(a, cv2.COLOR_BGR2RGB).copy()))
            if len(r.face_landmarks) > 1:
                spots = [np.array([[q.x * a.shape[1], q.y * a.shape[0]] for q in f]) for f in r.face_landmarks]
                sizes = [np.ptp(q, axis=0).max() for q in spots]
                if min(sizes) > .5 * max(sizes) and np.linalg.norm(spots[0].mean(0) - spots[1].mean(0)) > .8 * max(sizes):
                    stop("there are two faces in one picture. Cut it so that each picture shows one view")
                r.face_landmarks.sort(key=lambda f: -np.ptp([q.y for q in f]))
            if r.face_landmarks:
                H, W = a.shape[:2]
                M = r.facial_transformation_matrixes[0]
                return np.array([[q.x * W - m, q.y * H - m] for q in r.face_landmarks[0]]), float(np.degrees(np.arctan2(M[0, 2], M[2, 2])))


def person(im, name):
    """Where somebody is against a plain ground."""
    lab = cv2.cvtColor(cv2.bilateralFilter(im, 7, 20, 5), cv2.COLOR_BGR2LAB).astype(np.float32)
    n = max(4, im.shape[1] // 100)
    edge = np.concatenate([lab[:n].reshape(-1, 3), lab[:, :n].reshape(-1, 3), lab[:, -n:].reshape(-1, 3)])
    ground = np.median(edge, 0)
    if np.percentile(np.abs(edge - ground).sum(1), 60) > 24:
        stop(f"the ground behind the person in the {name} picture is not plain, so their outline cannot be told from it. Use one with a plain ground, or leave it out")
    on = (np.abs(lab - ground) @ np.array((.7, 1.6, 1.6), np.float32) > 24).astype(np.uint8)
    on = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((5, 5)))
    count, which, stats, _ = cv2.connectedComponentsWithStats(on)
    if count < 2:
        stop(f"nobody can be told from the ground in the {name} picture")
    one = (which == 1 + np.argmax(stats[1:, 4])).astype(np.uint8)
    holes = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return cv2.drawContours(np.zeros_like(one), holes, -1, 1, -1) > 0


def light(bgr):
    """sRGB to linear light, red first."""
    a = np.asarray(bgr, float)[..., ::-1] / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def colours(im, at):
    """The skin and the lips, in linear light."""
    h, w = im.shape[:2]
    r = max(2, int(.025 * np.linalg.norm(at[TOP] - at[CHIN])))
    patches = [im[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1].reshape(-1, 3) for x, y in at[list(BARE)]]
    tones = np.array([np.median(p, 0) for p in patches if len(p)])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [at[list(LIPS)].astype(np.int32)], 1)
    cv2.fillPoly(mask, [at[list(MOUTH)].astype(np.int32)], 0)
    lips = im[cv2.erode(mask, np.ones((3, 3))) > 0]
    skin = light(np.median(tones, 0))
    return dict(skin=skin.tolist(), lips=(light(np.median(lips, 0)) if len(lips) > 20 else skin).tolist())


def side_line(im, name):
    """The edge of the face in a side view, top to bottom, and which way it looks: 1 to the right."""
    on = person(im, name)
    y = np.nonzero(on.any(1))[0]
    left, right = on[y].argmax(1), on.shape[1] - on[y][:, ::-1].argmax(1)
    head = slice(0, max(8, int(.75 * len(y))))    # not the shoulders
    rough = lambda e: np.abs(np.diff(e[head].astype(float), 2)).sum() + np.ptp(e[head]) * 0
    k = max(3, len(y) // 60) | 1
    smooth = lambda e: cv2.GaussianBlur(e.astype(np.float32)[:, None], (1, k), 0)[:, 0]
    bends = [np.abs(np.gradient(np.gradient(smooth(e)[head]))).sum() for e in (left, right)]    # a nose, lips and a chin bend more than the back of a head
    side = 1 if bends[1] > bends[0] else -1
    edge = smooth(right if side > 0 else left)
    return np.stack([edge, y + .5], 1), side


def rows(im, name):
    """A standing person's widths: for each of 200 rows, crown to sole, the stretches of them there, in shares of the height from their middle."""
    on = person(im, name)
    y = np.nonzero(on.sum(1) > 2)[0]
    if y[0] < 2 or y[-1] > len(im) - 3:
        stop(f"the {name} picture cuts the person off. Show them from crown to soles with some ground around them")
    tall = y[-1] - y[0] + 1
    if tall < 400:
        stop(f"the person in the {name} picture is only {tall} pixels tall: 400 or more are needed")
    middle = float(np.median(np.nonzero(on[y[0]:y[0] + tall // 8])[1]))
    out = []
    for k in range(200):
        d = np.diff(np.r_[0, on[y[0] + int((k + .5) / 200 * tall)].astype(int), 0])
        out.append([[(a - middle) / tall, (b - middle) / tall] for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b - a > .006 * tall])
    return out


def read(model, to, given):
    find, out = Finder(model), {}
    for name, path in given.items():
        im = seen(path)
        h, w = im.shape[:2]
        if name.startswith("body"):
            out[name] = dict(size=(w, h), rows=rows(im, name))
            print("PICTURE", name, "read")
            continue
        got = find(im)
        if name == "side" and (got is None or abs(got[1]) > 50):
            line, side = side_line(im, name)
            out[name] = dict(size=(w, h), points=None, outline=line.round(2).tolist(), side=side)
            print("PICTURE side: the outline is read, looking", "right" if side > 0 else "left")
            continue
        if got is None:
            stop(f"no face can be found in the {name} picture")
        at, yaw = got
        flip = name != "front" and yaw < 0    # places.npz knows faces that look to the right of the picture
        if flip:
            at, yaw = find(im[:, ::-1].copy()) or stop(f"no face can be found in the {name} picture")
        tall = np.linalg.norm(at[TOP] - at[CHIN])
        if tall < SMALL:
            stop(f"the face in the {name} picture is only {tall:.0f} pixels from forehead to chin: {SMALL} or more are needed")
        if name == "front" and abs(yaw) > 25:
            stop(f"the front picture looks {abs(yaw):.0f} degrees aside. Give one that looks into the camera as front, and this one as three")
        out[name] = dict(size=(w, h), points=at.round(2).tolist(), flip=flip, **colours(im[:, ::-1] if flip else im, at))
        print("PICTURE", f"{name}: the face is found, {tall:.0f} pixels tall, turned about {yaw:+.0f} degrees")
    with open(to, "w", encoding="utf-8") as f:
        json.dump(out, f)


def compare(model, to, picture, render, sheet, likeness=None):
    find = Finder(model)
    a, b = seen(picture), seen(render)
    if likeness:
        with open(likeness, encoding="utf-8") as f:
            c = json.load(f)
        k = c["half"] * c["scale"] * c["far"] / (b.shape[1] / 2)    # pixels of the picture for one of the render's
        b = cv2.warpAffine(b, np.array(((k, 0, c["at"][0] - k * b.shape[1] / 2), (0, k, c["at"][1] - k * b.shape[0] / 2))), a.shape[1::-1], flags=cv2.INTER_CUBIC)
    if a.shape != b.shape:
        b = cv2.resize(b, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    p, q = find(a), find(b)
    out = dict(found=bool(p and q))
    if p and q:
        p, q = p[0], q[0]
        tall = np.linalg.norm(p[TOP] - p[CHIN])
        off = np.linalg.norm(p[:468] - q[:468], axis=1) / tall * 100
        out.update(middle=float(np.median(off)), worst=float(np.percentile(off, 95)))
        lo, hi = p.min(0) - .35 * tall, p.max(0) + .35 * tall
        x0, y0 = np.maximum(lo, 0).astype(int)
        x1, y1 = np.minimum(hi, a.shape[1::-1]).astype(int)
        half = cv2.addWeighted(a, .5, b, .5, 0)
        for r, (dots, colour) in enumerate(((p, (60, 200, 60)), (q, (60, 60, 255)))):
            for x, y in dots[:468]:
                cv2.circle(half, (int(x), int(y)), max(1, int(tall / 300)), colour, -1, cv2.LINE_AA)
        k = 900 / (y1 - y0)
        row = [cv2.resize(i[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC) for i in (a, b, half)]
        kept(sheet, np.concatenate(row, 1))
    with open(to, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("COMPARED", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    do, model, to, *rest = sys.argv[1:]
    if do == "read":
        read(model, to, dict(r.split("=", 1) for r in rest))
    else:
        compare(model, to, *rest)
