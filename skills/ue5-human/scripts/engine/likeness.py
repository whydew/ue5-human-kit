"""The shape of a face from pictures of it: which of ICT-FaceKit's 100 shapes, seen from where, put the head's points on the picture's.

numpy only. pictures.py finds the points; places.npz says where on the head each of them lies, seen from the front and from the side: measured on drawn heads of known shape (tests/places.py).
A picture is a dict: size (w, h), points (478 x, y in its pixels, y down) or None, and outline (x, y of the face's edge in a side view, forehead to throat) or None.
Lengths are metres on the plain head; the face looks to -Y, x is its left, z up.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPREAD = np.concatenate([np.full(20, .85), np.full(80, .5)])    # how far each shape goes in ordinary faces
SIDE = 60    # degrees: past this the far half of the face is gone, and only the outline is to be trusted
FAR = (.6, 1., 2., 8.)    # metres from the lens to the face: a selfie, a portrait, a long lens, a drawing
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def table():
    with np.load(os.path.join(HERE, "places.npz")) as k:
        return dict(k)


def spin(a):
    """A turn by a vector's length about it."""
    angle = np.linalg.norm(a)
    x, y, z = a / max(angle, 1e-12)
    X = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + np.sin(angle) * X + (1 - np.cos(angle)) * X @ X


def yaw_of(R):
    """How far the face is turned, in degrees: above 0 it looks to the right of the picture."""
    d = R @ (0, -1, 0)
    return float(np.degrees(np.arctan2(d[0], -d[1])))


class View:
    """A camera: turned by R, then `scale` pixels a metre at the head's middle, which lies at `at`. far: metres from the lens."""

    def __init__(self, R, scale, at, far):
        self.R, self.scale, self.at, self.far = R, float(scale), np.array(at, float), float(far)

    def __call__(self, p):
        """Pixels, y down, and how near each point is."""
        r = p @ self.R.T
        k = self.far / np.maximum(self.far + r[..., 1], .05)
        return np.stack([self.at[0] + self.scale * r[..., 0] * k, self.at[1] - self.scale * r[..., 2] * k], -1), -r[..., 1]

    def slope(self, p, moves):
        """How the pixels change: by moves (n, points, 3) of the points, then by three turns, the scale and the two ways of the middle."""
        r = p @ self.R.T
        k = self.far / np.maximum(self.far + r[:, 1], .05)

        def seen(d):    # d: moves of the turned points
            fall = -d[..., 1] * k * k / self.far
            return self.scale * np.stack([d[..., 0] * k + r[:, 0] * fall, -(d[..., 2] * k + r[:, 2] * fall)], -1)
        turns = seen(np.stack([np.cross(np.eye(3)[i], r) for i in range(3)]))
        size = np.stack([r[:, 0] * k, -r[:, 2] * k], -1)[None]
        way = np.broadcast_to(np.eye(2)[:, None], (2, len(p), 2))
        return np.concatenate([seen(moves @ self.R.T), turns, size * self.scale, way])

    def moved(self, d):
        return View(spin(d[:3]) @ self.R, self.scale * np.exp(np.clip(d[3], -.3, .3)), self.at + d[4:6], self.far)

    def dict(self):
        return dict(R=self.R.tolist(), scale=self.scale, at=self.at.tolist(), far=self.far)


def start(xy, at3, much, far):
    """The first guess at a camera: the straight map from places to pixels, made into a turn."""
    m = much / much.sum()
    a, b = at3 - m @ at3, xy * (1, -1) - m @ (xy * (1, -1))
    A = np.linalg.lstsq(a * m[:, None] ** .5, b * m[:, None] ** .5, rcond=None)[0].T    # 2 x 3
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    rows = U @ Vt
    R = np.stack([rows[0], -np.cross(rows[0], rows[1]), rows[1]])    # to the right, away, up
    v = View(R, s.mean(), (0, 0), far)
    v.at = m @ (xy - v(at3)[0])
    return v


class Fit:
    """kit: ict.load's. points: how many of the first are skin."""

    def __init__(self, kit, skin):
        self.V, self.I, self.E = kit["V"].astype(float), kit["I"], kit["E"]
        self.names, self.skin, self.table = kit["names"], skin, table()
        F = kit["F"][kit["slot"] < 2]
        self.tri = np.concatenate([F[:, :3], F[F[:, 3] >= 0][:, [0, 2, 3]]])
        self.free = [i for i, n in enumerate(self.names) if not n.startswith("eyeLook")]    # what a face may be doing in the picture, and is not part of its shape
        self.w, self.e, self.views = np.zeros(100), np.zeros(len(self.free)), []

    def places(self, yaw):
        """Points of the head for the finder's, as seen from there: triangles, shares and how sure they are (1 / metres)."""
        t, i = self.table, int(yaw > 20)
        return t["tri"][i], t["share"][i].astype(float), 1 / (t["left"][i] + .0005)

    def lean(self, yaw):
        """The finder draws every face towards an ordinary one: how far its points then lie from their places, in metres to the right and up, and how much further with each of the 100 shapes."""
        t, i = self.table, int(yaw > 20)
        return t["mean"][i].astype(float), t["lean"][i].astype(float) * .001

    def at(self, tri, share, a):
        return np.einsum("...ijk,ij->...ik", a[..., tri, :], share)

    def shape(self, w=None, e=None):
        w, e = self.w if w is None else w, self.e if e is None else e
        return self.V + np.tensordot(w, self.I, 1) + np.tensordot(e, self.E[self.free], 1)

    def front(self, pic, far=None):
        """The camera of a picture whose points were found."""
        xy = np.asarray(pic["points"], float)
        R = None
        for _ in range(3):
            tri, share, sure = self.places(0 if R is None else yaw_of(R))
            v = start(xy, self.at(tri, share, self.shape()), sure, far or 2.)
            R = v.R
        return v

    def rows(self, pic, view):
        """What one picture asks for: how far off (in metres on the head), its slopes, and how sure."""
        P = self.shape()
        moves = np.concatenate([self.I, self.E[self.free]])
        if pic.get("points") is not None and abs(yaw_of(view.R)) < SIDE:
            tri, share, sure = self.places(yaw_of(view.R))
            p = self.at(tri, share, P)
            mean, lean = self.lean(yaw_of(view.R))
            off = (np.asarray(pic["points"], float) - view(p)[0]) / view.scale - (mean + np.tensordot(self.w, lean, 1)) * (1, -1)
            J = view.slope(p, self.at(tri, share, moves)) / view.scale
            J[:100] += lean * (1, -1)
            sure = np.repeat(sure, 2)
            return off.ravel(), J.reshape(len(J), -1), sure / np.sqrt(len(sure) / 2) * 8
        line, normal = self.edge(P, view)
        goal, ok = across(np.asarray(pic["outline"], float), view(P[line])[0], normal, .012 * view.scale)
        off = ((goal - view(P[line])[0]) * normal).sum(1) / view.scale
        J = (view.slope(P[line], moves[:, line]) * normal).sum(2) / view.scale
        return off, J, ok / .0012 / np.sqrt(max(ok.sum(), 1)) * 6

    def edge(self, P, view):
        """The points that draw the face's outline in a side view, from forehead to throat, and which way out is."""
        side = np.sign((view.R @ (0, -1, 0))[0])
        xy, _ = view(P[:self.skin])
        up = self.V[:self.skin]
        band = np.nonzero((up[:, 2] < .085) & (up[:, 2] > -.085) & (up[:, 1] < -.05) & (np.abs(up[:, 0]) < .035))[0]
        cell = np.round((up[band, 2] + .085) / .0025).astype(int)
        line = np.array([band[cell == c][np.argmax(side * xy[band[cell == c], 0])] for c in np.unique(cell)])
        line = line[np.argsort(xy[line, 1])]
        d = np.gradient(xy[line], axis=0)
        n = unit(np.stack([d[:, 1], -d[:, 0]], 1))
        return line, n * np.sign(n[:, :1] * side + 1e-9)

    def solve(self, pics, turns=24):
        """All pictures together. Those with points place themselves; a side view is laid on the outline that the others give."""
        order = sorted(range(len(pics)), key=lambda i: pics[i].get("points") is None)
        best = None
        first = pics[order[0]]
        if first.get("points") is None:
            raise ValueError("no picture shows the face from the front")
        for far in FAR:    # the nearer the lens, the larger the nose: the one that explains the points best
            self.w[:], self.e[:] = 0, 0
            self.views = [self.front(first, far)]
            cost = self.steps([first], 10)
            if best is None or cost < best[0] * .97:
                best = cost, far, self.w.copy(), self.e.copy(), self.views
        _, far, self.w, self.e, self.views = best
        used = [first]
        for i in order[1:]:
            self.views.append(self.front(pics[i], far) if pics[i].get("points") is not None else self.aside(pics[i], far))
            used.append(pics[i])
        self.steps(used, turns)
        self.views = [self.views[order.index(i)] for i in range(len(pics))]
        return self

    def steps(self, pics, turns):
        n = 100 + len(self.free)
        for turn in range(turns):
            A, g, cost = np.zeros((n + 6 * len(pics),) * 2), np.zeros(n + 6 * len(pics)), 0.
            for k, (pic, view) in enumerate(zip(pics, self.views)):
                off, J, sure = self.rows(pic, view)
                scaled = np.abs(off) / .004
                much = sure ** 2 / np.maximum(scaled, 1)    # beyond 4 mm something hides the place: a strand, a hat, a beard
                own = np.r_[np.arange(n), n + 6 * k + np.arange(6)]
                A[np.ix_(own, own)] += (J * much) @ J.T
                g[own] += (J * much) @ off
                cost += float((much * off * off).sum())
            hold = np.r_[SPREAD ** -2, np.full(len(self.free), .12 ** -2)]
            A[np.arange(n), np.arange(n)] += hold
            g[:n] -= hold * np.r_[self.w, self.e]
            A[np.arange(len(A)), np.arange(len(A))] += 1e-9
            d = np.linalg.solve(A, g)
            self.w = np.clip(self.w + d[:100], -3, 3)
            self.e = np.clip(self.e + d[100:n], 0, 1)
            self.views = [v.moved(d[n + 6 * k:n + 6 * k + 6]) for k, v in enumerate(self.views)]
            if np.abs(d[:n]).max() < 1e-3:
                break
        return cost + float((hold * np.r_[self.w, self.e] ** 2).sum())

    def aside(self, pic, far):
        """A camera for a side view: the outline tells its size, tilt and place, by trying. Hair, a collar or a chest beside the face spoil part of it, so what counts is how well the better two thirds lie."""
        line, side = np.asarray(pic["outline"], float), np.sign(pic["side"])
        level = np.array(((0, -side, 0), (side, 0, 0), (0, 0, 1.)))    # looking to -Y becomes looking aside
        P, best = self.shape(), None
        whole = np.ptp(line[:, 1])
        for tilt in np.radians(np.arange(-25, 26, 5)):
            R = spin(np.array((0, tilt, 0))) @ level
            view = View(R, 1., (0, 0), far)
            own = view(P[self.edge(P, view)[0]])[0]
            tall = np.ptp(own[:, 1])
            for scale in np.geomspace(whole * .12, whole * .95, 50) / tall:
                q = own * scale
                for top in np.arange(line[0, 1], line[-1, 1] - .9 * scale * tall, max(2., .012 * scale * tall)):
                    y = q[:, 1] - q[:, 1].min() + top
                    x = np.interp(y, line[:, 1], line[:, 0]) - q[:, 0]
                    miss = np.sort(np.abs(x - np.median(x)))[:len(x) * 2 // 3].mean() / scale + .0004 * abs(tilt)
                    if best is None or miss < best[0]:
                        best = miss, R, scale, (np.median(x), top - q[:, 1].min())
        if best is None or best[0] > .003:
            raise ValueError("the outline of the side view does not look like a face: hair, a hand or a collar may hide it. Use another, or leave side out")
        return View(*best[1:], far)

    def rest(self, pics, stiff=.6):
        """What the 100 shapes could not reach: moves of the skin's points, smooth, that take the head the rest of the way. In the plain head's own places."""
        P, spots, moves, sure = self.shape(), [], [], []
        for pic, view in zip(pics, self.views):
            if pic.get("points") is None or abs(yaw_of(view.R)) > 25:    # from aside the places slide along the cheek
                continue
            tri, share, much = self.places(yaw_of(view.R))
            p = self.at(tri, share, P)
            mean, lean = self.lean(yaw_of(view.R))
            off = (np.asarray(pic["points"], float) - view(p)[0]) / view.scale - (mean + np.tensordot(self.w, lean, 1)) * (1, -1)
            spots.append(self.at(tri, share, self.V))
            moves.append(np.stack([off[:, 0], 0 * off[:, 0], -off[:, 1]], 1) @ view.R)
            sure.append(much * .0010 * (np.linalg.norm(off, axis=1) < .006))
        out = np.zeros((self.skin, 3))
        if not spots:
            return out
        spots, moves, sure = np.concatenate(spots), np.concatenate(moves), np.concatenate(sure)
        ok = sure > .15
        spots, moves, sure = spots[ok], moves[ok], sure[ok]
        near = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / (2 * .011 ** 2))
        K = near(spots, spots) + np.diag(stiff / sure ** 2)
        return near(self.V[:self.skin], spots) @ np.linalg.solve(K, moves)

    def off(self, pics, P):
        """How far each picture's points lie from the head's, in millimetres: the middle one and the worst tenth."""
        out = []
        for pic, view in zip(pics, self.views):
            if pic.get("points") is not None and abs(yaw_of(view.R)) < SIDE:
                tri, share, sure = self.places(yaw_of(view.R))
                mean, lean = self.lean(yaw_of(view.R))
                d = np.linalg.norm((np.asarray(pic["points"], float) - view(self.at(tri, share, P))[0]) / view.scale - (mean + np.tensordot(self.w, lean, 1)) * (1, -1), axis=1)[sure > 400]
            else:
                line, normal = self.edge(P, view)
                xy = view(P[line])[0]
                goal, ok = across(np.asarray(pic["outline"], float), xy, normal, .02 * view.scale)
                d = np.abs(((goal - xy) * normal).sum(1))[ok] / view.scale
            out.append((float(np.median(d) * 1000), float(np.percentile(d, 90) * 1000)) if len(d) else (99., 99.))
        return out


def across(line, at, normal, most):
    """Where the drawn line crosses the way straight out of each point, and whether it does within `most` pixels."""
    a, b = line[:-1], line[1:]
    d = b - a
    goal, ok = at.copy(), np.zeros(len(at), bool)
    for i, (p, n) in enumerate(zip(at, normal)):
        det = d[:, 0] * -n[1] + d[:, 1] * n[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = p - a
            u = (r[:, 0] * -n[1] + r[:, 1] * n[0]) / det
            t = (d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / det
        hit = np.nonzero((u >= 0) & (u <= 1) & (np.abs(t) < most))[0]
        if len(hit):
            goal[i], ok[i] = p + n * t[hit[np.argmin(np.abs(t[hit]))]], True
    return goal, ok
