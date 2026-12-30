"""The build of a body from pictures of somebody standing: how heavy, and how wide at chest, waist, hips, thighs and calves.

Only girths: everybody stands on the mannequin's bones, so how long their limbs are is not up to a picture. The pictures are measured by pictures.py, MakeHuman's body here, both the same way:
an outline cut into ROWS rows from crown to sole, and in each the stretches where there is somebody, in shares of the height from the middle.
"""
import numpy as np

from raster import draw

ROWS = 200
TALL = 1000    # pixels
GIRTHS = ("bust", "waist", "hips", "thigh", "calf")    # MakeHuman's measure targets
WEIGHTS = np.arange(.1, .95, .1)


def stretches(on):
    d = np.diff(np.r_[0, np.asarray(on).astype(int), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def rows(points, tris, side=False):
    """The rows of a body given by its points in metres, seen from the front or from its left."""
    x, z = points[:, 1 if side else 0], points[:, 2]
    k = TALL / np.ptp(z)
    xy = np.stack([(x - x.min()) * k + 5, (z - z.min()) * k], 1).astype(np.float32)
    _, on = draw(xy, tris.astype(np.int32), (int(np.ptp(x) * k) + 10, TALL), np.zeros((len(points), 1), np.float32))
    on = on[::-1]
    middle = np.median(np.nonzero(on[:TALL // 8])[1])
    return [[((a - middle) / TALL, (b - middle) / TALL) for a, b in stretches(on[int((i + .5) / ROWS * TALL)]) if b - a > .006 * TALL] for i in range(ROWS)]


def measures(front, side=None):
    """Widths at the places a body has whatever its proportions, in hundredths of its height; what cannot be seen is nan."""
    at = lambda share: int(share * ROWS)
    trunk = [max((s for s in r if s[0] < .02 and s[1] > -.02), key=lambda s: s[1] - s[0], default=None) for r in front]
    wide = np.array([np.nan if s is None else (s[1] - s[0]) * 100 for s in trunk])

    def split(r):    # nothing in the middle, a leg on either side of it
        return any(-.12 < s[0] and s[1] <= .012 for s in r) and any(s[0] >= -.012 and s[1] < .12 for s in r)
    fork = next((i for i in range(at(.42), at(.85)) if all(split(r) for r in front[i:i + 4])), None)
    if fork is None:
        return None
    fork = min(fork, at(.54))    # thighs that touch part further down than the body ends
    free = [i for i in range(at(.22), fork) if len(front[i]) >= 3 and trunk[i] is not None]    # between the arms
    out = dict.fromkeys(("bust", "waist", "hips", "thigh", "calf", "bust_deep", "waist_deep", "hips_deep"), np.nan)
    leg = lambda i: np.mean([(s[1] - s[0]) * 100 for s in sorted(front[i], key=lambda s: abs(s[0] + s[1]))[:2]]) if split(front[i]) else wide[i] / 2
    out["thigh"], low = leg(at(.57)), [leg(i) for i in range(at(.72), at(.86))]
    out["calf"] = np.nanmax(low) if np.isfinite(low).any() else np.nan
    upper = [i for i in free if i < at(.32)]
    lower = [i for i in free if i >= at(.30)]
    places = {}
    if upper:
        places["bust"] = upper[0] + 1 if upper[0] + 1 in free else upper[0]
    if len(lower) > at(.06):
        places["waist"] = min((i for i in lower if i < fork - at(.05)), key=lambda i: wide[i], default=lower[0])
        places["hips"] = max((i for i in lower if i >= places["waist"]), key=lambda i: wide[i])
    for k, i in places.items():
        out[k] = wide[i]
        if side:
            s = max(side[i], key=lambda s: s[1] - s[0], default=None)
            out[k + "_deep"] = (s[1] - s[0]) * 100 if s else np.nan
    return out


KEYS = ("bust", "waist", "hips", "thigh", "calf", "bust_deep", "waist_deep", "hips_deep")
vector = lambda m: np.full(len(KEYS), np.nan) if m is None else np.array([m[k] for k in KEYS], float)


def like(wanted, body_of, tris, said):
    """wanted: measures of the pictures. body_of(weight): points of the body that heavy, and how each girth's targets move them, smaller and larger. said: the weight in the file.
    Returns the weight, how much of each girth (-1 to 1), and the measures it comes to."""
    goal = vector(wanted)
    use = np.isfinite(goal)
    best = None
    for weight in WEIGHTS:
        base, less, more = body_of(weight)
        got = lambda k: vector(measures(*(rows(base + sum(np.clip(v, 0, 1) * m + np.clip(-v, 0, 1) * l for v, m, l in zip(k, more, less)), tris, s) for s in (False, True))))
        k = np.zeros(len(GIRTHS))
        for turn in range(4):
            now = got(k)
            off = np.where(use & np.isfinite(now), goal - now, 0)
            J = np.zeros((len(k), len(goal)))
            for i in range(len(k)):
                step = .3 if k[i] < .5 else -.3
                J[i] = np.nan_to_num((got(k + step * np.eye(len(k))[i]) - now) / step) * use
            k = np.clip(k + np.linalg.solve(J @ J.T + .05 * np.eye(len(k)), J @ off - .05 * k), -1, 1)
        now = got(k)
        left = np.where(use, np.where(np.isfinite(now), goal - now, 5), 0)    # a body that cannot be measured is no good match
        cost = (left ** 2).sum() + .15 * (k ** 2).sum() + .3 * (weight - said) ** 2
        if best is None or cost < best[0]:
            best = cost, float(weight), k, now
    return best[1], dict(zip(GIRTHS, best[2].round(3).tolist())), dict(zip(KEYS, best[3]))
