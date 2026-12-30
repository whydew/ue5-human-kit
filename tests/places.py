"""Makes scripts/engine/places.npz: where on the kit's head the face finder's 478 points lie, and how the finder draws every face towards an ordinary one.
Heads of known shape are drawn, found, and what was found is laid back on the mesh. Then `try` fits heads that the table never saw and says how far they are off.

Needs mediapipe, numpy and opencv (human.py puts them in <assets>/pictures/env) and a few checked people of the open route, for their skins.
  python tests/places.py draw <assets> <humans> <drawn.npz> [seed] [heads]     about 100 s for 330 heads; several seeds can run side by side
  python tests/places.py make <assets> <drawn.npz> [<drawn.npz> ...]           writes places.npz
  python tests/places.py try  <assets> <drawn.npz> [heads]                     a seed that make did not get
"""
import glob
import os
import sys

import numpy as np

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "ue5-human", "scripts", "engine")
sys.path.insert(0, ENGINE)
import ict
import likeness
from raster import draw, sample

WIDE, ACROSS, FOCAL = 700, .235, 4 * 700    # pixels of a drawing, metres of head in it, and the lens
YAWS = (0, 40)
unit = likeness.unit


def turn(yaw, pitch):
    a, b = np.radians((yaw, pitch))
    return np.array(((1, 0, 0), (0, np.cos(b), -np.sin(b)), (0, np.sin(b), np.cos(b)))) @ np.array(((np.cos(a), -np.sin(a), 0), (np.sin(a), np.cos(a), 0), (0, 0, 1)))


def camera(p, yaw, pitch):
    """Pixels, y down, and nearness."""
    r = (p - (0, -.03, 0)) @ turn(yaw, pitch).T
    d = FOCAL * ACROSS / WIDE + r[:, 1]
    return np.stack([WIDE / 2 + FOCAL * r[:, 0] / d, WIDE / 2 - FOCAL * r[:, 2] / d], 1), -d


class Head:
    def __init__(self, assets):
        self.kit = k = ict.load(os.path.join(assets, "ict", ict.FILE))
        self.V, self.I, names = k["V"].astype(float), k["I"], k["slots"]
        keep = np.isin(k["slot"], [names.index(n) for n in ("face", "back", "mouth", "teeth", "eye")])
        f, uv, slot = k["F"][keep], k["UV"][keep], k["slot"][keep]
        four = f[:, 3] >= 0
        self.tri = np.concatenate([f[:, :3], f[four][:, [0, 2, 3]]])
        self.uv = np.concatenate([uv[:, :3], uv[four][:, [0, 2, 3]]])
        self.slot, self.names = np.concatenate([slot, slot[four]]), names
        self.skin = self.tri[self.slot == names.index("face")]

    def shape(self, w):
        return self.V + np.tensordot(w, self.I, 1)

    def drawn(self, p, skins, yaw, pitch):
        xy, near = camera(p, yaw, pitch)
        t = self.tri.ravel()
        n, c = np.zeros_like(p), np.cross(p[self.tri[:, 1]] - p[self.tri[:, 0]], p[self.tri[:, 2]] - p[self.tri[:, 0]])
        for j in range(3):
            np.add.at(n, self.tri[:, j], c)
        up = np.stack([xy[:, 0], WIDE - xy[:, 1]], 1)
        got, seen = draw(up[t].astype(np.float32), np.arange(len(t)).reshape(-1, 3), (WIDE, WIDE), np.concatenate([self.uv.reshape(-1, 2), np.repeat(self.slot, 3)[:, None], unit(n)[t]], 1).astype(np.float32), near[t].astype(np.float32))
        out, slot = np.full((WIDE, WIDE, 3), .62, np.float32), np.round(got[..., 2]).astype(int)
        light = .72 + .28 * np.clip(got[..., 3:6] @ (np.array((-.3, -.8, .5)) / .99), 0, 1)
        for name, picture in skins.items():
            on = seen & (slot == self.names.index(name))
            out[on] = sample(picture, got[on][:, :2] % 1)[:, :3] * light[on][:, None]
        return np.uint8(np.clip(out[::-1], 0, 1) * 255)

    def under(self, p, at, yaw, pitch):
        """What of the plain head lies under each pixel; nan where nothing does."""
        xy, near = camera(p, yaw, pitch)
        a, b, c = xy[self.skin].transpose(1, 0, 2)
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        area = np.where(np.abs(area) < 1e-9, 1e-9, area)
        out = np.full((len(at), 3), np.nan)
        for i, (x, y) in enumerate(at):
            u = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
            v = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
            hit = np.nonzero((u >= 0) & (v >= 0) & (u + v <= 1))[0]
            if len(hit):
                share = np.stack([u, v, 1 - u - v], 1)[hit]
                k = np.argmax((near[self.skin[hit]] * share).sum(1))
                out[i] = share[k] @ self.V[self.skin[hit[k]]]
        return out

    def laid(self, spots):
        """Triangles and shares for places on the plain head."""
        corners, mid = self.V[self.skin], self.V[self.skin].mean(1)
        tri, share = np.zeros((len(spots), 3), np.int32), np.zeros((len(spots), 3), np.float32)
        for i, x in enumerate(spots):
            best = None
            for t in np.argsort(((mid - x) ** 2).sum(1))[:40]:
                a, b, c = corners[t]
                s = np.linalg.lstsq(np.stack([b - a, c - a], 1), x - a, rcond=None)[0]
                s = np.clip((1 - s.sum(), *s), 0, 1)
                s /= s.sum()
                far = np.linalg.norm(s @ corners[t] - x)
                if best is None or far < best[0]:
                    best = far, self.skin[t], s
            tri[i], share[i] = best[1:]
        return tri, share


def drawn(assets, humans, to, seed=1, heads=330):
    import cv2
    from pictures import Finder
    head, people = Head(assets), []
    for path in sorted(glob.glob(os.path.join(humans, "*", "*_face_colour.png"))):
        skins = {n: cv2.imread(path.replace("_face_colour", f"_{n}_colour")) for n in ("face", "back", "mouth", "teeth", "eye")}
        if all(v is not None for v in skins.values()):
            people.append({n: cv2.resize(v, (1024, 1024), interpolation=cv2.INTER_AREA)[::-1, :, ::-1].astype(np.float32) / 255 for n, v in skins.items()})
    if not people:
        raise SystemExit("no finished open people in " + humans)
    find, rng, out = Finder(os.path.join(assets, "pictures", "face_landmarker.task")), np.random.default_rng(int(seed)), []
    for _ in range(int(heads)):
        w, skins = rng.normal(size=100) * likeness.SPREAD, people[rng.integers(len(people))]
        p = head.shape(w)
        for yaw in YAWS:
            view = yaw + rng.uniform(-5, 5), rng.uniform(-5, 5)
            got = find(head.drawn(p, skins, *view)[..., ::-1].copy())
            if got:
                out.append((w, (yaw, *view), got[0], head.under(p, got[0], *view)))
    np.savez_compressed(to, **{k: np.array([o[i] for o in out], np.float32) for i, k in enumerate(("shape", "view", "found", "place"))})
    print("DRAWN", len(out), "pictures from", len(people), "skins")


def make(assets, *files):
    head, out = Head(assets), []
    d = [np.load(f) for f in files]
    d = {k: np.concatenate([x[k] for x in d]).astype(float) for k in ("shape", "view", "found", "place")}
    for yaw in YAWS:
        on = d["view"][:, 0] == yaw
        place, X = d["place"][on], d["shape"][on]
        gone = np.isnan(place[..., 0]).mean(0)
        tri, share = head.laid(np.nan_to_num(np.nanmedian(place, 0)))
        off = []
        for w, v, found in zip(X, d["view"][on], d["found"][on]):
            q = np.einsum("ijk,ij->ik", head.shape(w)[tri], share)
            off.append((found - camera(q, *v[1:])[0]) * ACROSS / WIDE * (1, -1))
        off = np.array(off)
        mean = off.mean(0)
        lean = np.linalg.solve(X.T @ X + 100 * np.eye(100), X.T @ (off - mean).reshape(len(off), -1)).reshape(100, -1, 2)
        left = np.sqrt(((off - mean - np.tensordot(X, lean, 1)) ** 2).sum(2).mean(0))
        seen = gone < .3
        print("PLACES", f"turned {yaw}: {on.sum()} heads, off by {1000 * np.sqrt((off[:, seen] ** 2).sum(2).mean()):.2f} mm, with the lean taken out {1000 * np.sqrt((left[seen] ** 2).mean()):.2f}")
        out.append((yaw, tri, share, mean, lean * 1000, np.where(gone > .3, 1., left)))    # what mostly falls beside the head tells nothing
    np.savez_compressed(os.path.join(ENGINE, "places.npz"), **{k: np.array([o[i] for o in out]).astype(t) for i, (k, t) in enumerate((("yaw", int), ("tri", np.int32), ("share", np.float32), ("mean", np.float32), ("lean", np.float16), ("left", np.float32)))})


def apart(a, b):
    """Millimetres between two faces laid on each other, size and all: a picture does not tell it."""
    ma, mb = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return 1000 * np.linalg.norm((a - ma) @ (U @ D @ Vt) * ((s * np.diag(D)).sum() / ((a - ma) ** 2).sum()) - (b - mb), axis=1).mean()


def tried(assets, file, heads=8):
    head, d, off = Head(assets), np.load(file), []
    V = head.V[:ict.SKIN]
    face = np.nonzero((V[:, 1] < -.045) & (np.abs(V[:, 2]) < .08))[0]
    firsts = [i for i in range(len(d["view"]) - 1) if d["view"][i, 0] == 0 and d["view"][i + 1, 0] == YAWS[1] and np.array_equal(d["shape"][i], d["shape"][i + 1])]
    for i in firsts[:int(heads)]:
        true = head.shape(d["shape"][i].astype(float))
        pics = [dict(points=d["found"][j].astype(float)) for j in (i, i + 1)]
        off.append([apart(V[face], true[face]), *(apart(head.shape(likeness.Fit(head.kit, ict.SKIN).solve(pics[:k]).w)[face], true[face]) for k in (1, 2))])
    print("TRIED", f"{len(off)} new heads, mean mm off: the plain head %.2f, fitted from the front %.2f, and half turned too %.2f" % tuple(np.mean(off, 0)))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(ENGINE))
    dict(draw=drawn, make=make)[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] != "try" else tried(*sys.argv[2:])
