"""Skirts, made here round whoever wears them: nobody's model, nothing to download or credit.

A skirt is a few sheets, each a loop of cloth from the waist or a hem down. The loop lies on the body where the body is widest and falls straight or flared from there, and folds are
laid on it. They are elastica: the curve that a strip of cloth takes when it is pushed together from both ends. Pushed a little it is a soft wave, pushed further it opens into pipes.
Metres, z up, the face to -Y. It goes with the pelvis at the top and with both thighs further down, as cloth does that hangs over them.
"""
import math

import bmesh
import bpy
import numpy as np

from mesh import note, places, put
from paint import step

# length: from the waist down. flare: how far it leaves the straight fall, metres a metre. folds: how many round the hem, and deep: how deep, in metres. gathers: fine ones at the waist.
# ruffle: a frill as wide as that under the hem. tiers: where along the length each ends; the lower ones come out from under the upper.
STYLES = dict(
    pencil=dict(length=.50, flare=0., folds=0, deep=0., gathers=0),
    straight=dict(length=.48, flare=.10, folds=9, deep=.006, gathers=0),
    skater=dict(length=.42, flare=.42, folds=15, deep=.017, gathers=44),
    midi=dict(length=.68, flare=.26, folds=16, deep=.018, gathers=48),
    ruffled=dict(length=.36, flare=.38, folds=16, deep=.013, gathers=52, ruffle=.055),
    tiered=dict(length=.44, flare=.36, folds=16, deep=.012, gathers=52, ruffle=.045, tiers=(.52, 1.)),
)
WAIST = 1.045    # how high it sits, on everybody: the mannequin's waist
CLEAR = .014    # from the skin, with the tail of a shirt between
WAYS = 144


def elastica(many=65):
    """One fold for each amount of gathering (the steepest angle of the cloth, 0 to 2 radians): how far along, 0 to 1, and how far out, both in widths of the fold."""
    s = np.linspace(0, 1, many)
    steep = np.linspace(0, 2., 101)
    a = steep[:, None] * np.sin(2 * np.pi * s)[None]
    run = lambda f: np.concatenate([np.zeros((101, 1)), np.cumsum((f[:, 1:] + f[:, :-1]) / 2, 1)], 1) / (many - 1)
    x, y = run(np.cos(a)), run(np.sin(a))
    return steep, x / x[:, -1:], y / x[:, -1:]


STEEP, ALONG, OUT = elastica()


def folded(u, crests, push, rng):
    """Where each place u (0 to 1 round the loop) comes to, and how high on its fold it stands, 0 to 1. push: 0 to 2, how far the cloth is pushed together."""
    wide = rng.uniform(.75, 1.25, crests)
    edge = np.r_[0, np.cumsum(wide) / wide.sum()]
    tall = rng.uniform(.7, 1., crests)
    k = np.clip(np.searchsorted(edge, u % 1, "right") - 1, 0, crests - 1)
    t = (u % 1 - edge[k]) / (edge[k + 1] - edge[k])
    row = np.clip(push, 0, 1.98) / .02
    i, f = int(row), row % 1
    at = np.linspace(0, 1, ALONG.shape[1])
    x, y = (np.interp(t, at, T[i] * (1 - f) + T[i + 1] * f) for T in (ALONG, OUT))
    return edge[k] + (edge[k + 1] - edge[k]) * x + np.floor(u), y / max(y.max(), 1e-9) * tall[k]


def outline(p, heights, thick=.025):
    """How far a band stretched round these points reaches from the middle, at each height and in WAYS directions."""
    turn = np.arange(WAYS) / WAYS * math.tau
    way = np.stack([np.cos(turn), np.sin(turn)], 1)
    lean = np.cos(turn[:, None] - turn[None])
    out = np.zeros((len(heights), WAYS))
    for i, z in enumerate(heights):
        q = p[abs(p[:, 2] - z) < thick, :2]
        if len(q) < 8:
            out[i] = out[i - 1] if i else .1
            continue
        reach = (q @ way.T).max(0)
        out[i] = np.where(lean > .15, reach[None] / np.maximum(lean, .15), 9).min(1)
    return out


def even(a, turns):
    """Smoothed round about."""
    for _ in range(turns):
        a = (np.roll(a, 1, 1) + 2 * a + np.roll(a, -1, 1)) / 4
    return a


class Fall:
    """How the plain skirt hangs: from the waist down, never nearer to the axis than the body, and leaving it by `flare`."""

    def __init__(self, flesh, style):
        ring = flesh[abs(flesh[:, 2] - WAIST) < .02, 1]
        self.middle = np.array((0, (ring.min() + ring.max()) / 2))
        p = flesh - (*self.middle, 0)
        self.long, self.style = style["length"], style
        self.z = WAIST - np.linspace(0, self.long, 60)
        self.high = np.arange(WAIST - .10, WAIST + .16, .01)
        raw = outline(p, self.high)
        self.trunk = np.maximum(raw, even(raw, 4))
        body = even(outline(p, self.z), 4) + CLEAR
        r, drop = body.copy(), self.long / 59
        for i in range(1, 60):
            r[i] = np.maximum(body[i], r[i - 1] + (style["flare"] * min(1, i / 14) - (.12 if not style["flare"] else 0)) * drop)    # a pencil skirt draws in again below the hips
        self.r = even(r, 6)
        self.r = np.maximum(self.r, body)

    def tuck(self, o, arm):
        """A shirt worn inside the skirt: its tail ends below the waistband, and it is drawn in to the body there and falls loose again above."""
        p = places(o)
        mine = np.nonzero((arm < .3) & (p[:, 2] < WAIST + .15) & (abs(p[:, 0]) < .27))[0]
        off = p[mine, :2] - self.middle
        r, a = np.linalg.norm(off, axis=1), np.arctan2(off[:, 1], off[:, 0]) / math.tau % 1 * WAYS
        row = np.clip((p[mine, 2] - self.high[0]) / .01, 0, len(self.high) - 1.001)
        i, j = a.astype(int) % WAYS, row.astype(int)
        f, g = a % 1, row % 1
        body = sum(self.trunk[j + n, (i + m) % WAYS] * (g if n else 1 - g) * (f if m else 1 - f) for n in (0, 1) for m in (0, 1))
        most = body + .008 + .09 * np.clip((p[mine, 2] - WAIST) / .13, 0, 1) ** 1.6
        p[mine, :2] = self.middle + off * (np.clip(r, body + .006, most) / np.maximum(r, 1e-6))[:, None]
        put(o, p)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.verts.ensure_lookup_table()
        body_ = {bm.verts[k] for k in mine}
        faces = [f for f in bm.faces if all(v in body_ for v in f.verts)]
        end = WAIST - .03    # further down it would come out through the skirt at every step
        bmesh.ops.bisect_plane(bm, geom=[*faces, *{e for f in faces for e in f.edges}, *{v for f in faces for v in f.verts}], plane_co=(0, 0, end), plane_no=(0, 0, 1))    # cut across: its faces are large, and taking points away left holes
        low = [f for f in bm.faces if f.calc_center_median().z < end and abs(f.calc_center_median().x) < .27 and all(v.co.z < end + 1e-5 for v in f.verts)]
        bmesh.ops.delete(bm, geom=low, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.to_mesh(o.data)
        bm.free()
        print("SKIRT over the shirt:", len(low), "faces of its tail cut off")

    def edge(self, side):
        """The middle of the waistband behind (side 1) or in front (-1), and the way out."""
        return np.array((0, self.middle[1] + side * (self.r[1, (WAYS // 4 * (1 if side > 0 else 3))] + .012), WAIST - .045)), np.array((0, float(side), 0))

    def at(self, u, v):
        """The place and the way out for u round (0 is the middle of the back) and v down, 0 to 1."""
        a = (u * WAYS + WAYS / 4) % WAYS
        i, f = a.astype(int) % WAYS, a % 1
        j = min(int(v * 59), 58)
        g = v * 59 - j
        row = self.r[j] * (1 - g) + self.r[j + 1] * g
        r = row[i] * (1 - f) + row[(i + 1) % WAYS] * f
        turn = a / WAYS * math.tau
        way = np.stack([np.cos(turn), np.sin(turn)], 1)
        return self.middle + way * r[:, None], way, float(np.median(row))


def sheet(fall, style, top, low, many, rows, seed, under=0., ruffle=False):
    """Rings of points from one place down to another. under: how far inside the sheet over it."""
    u = np.arange(many) / many
    rings = []
    for v in np.linspace(0, 1, rows):
        rng = np.random.default_rng(seed)    # the same folds in every ring
        down = min(1., top + (low - top) * v)
        loose = v if ruffle else step(.10, 1., np.float64(down))
        place, high = u, np.zeros(many)
        if style["folds"]:
            count = int(style["folds"] * (2.1 if ruffle else 1))
            place, high = folded(u, count, (.5 + 1.1 * loose) if ruffle else .15 + 1.15 * loose, rng)
        q, way, _ = fall.at(place, down)
        off = high * style["deep"] * ((.25 + .6 * loose) if ruffle else loose ** .8) - under * (1 - .6 * v if ruffle else 1)
        if ruffle:
            off = off + .30 * style["ruffle"] * v ** 1.5
        elif style["gathers"]:
            off = off + folded(u, style["gathers"], 1.2, np.random.default_rng(seed + 9))[1] * .0035 * step(.0, .02, np.float64(down)) * step(.45, .06, np.float64(down))
        z = WAIST - fall.long * low - style["ruffle"] * v if ruffle else WAIST - fall.long * down
        if ruffle:
            z = z + style["ruffle"] * .10 * (1 - v)    # sewn inside the hem
        rings.append(np.c_[q + way * off[:, None], np.full(many, z) + .008 * loose * (high - .5) * (style["folds"] > 0)])
    return np.array(rings)


def sheets(fall, style, many, rows):
    """All of one skirt's: [(rings, where on the picture its top and its hem lie)]"""
    out, last, tiers = [], 0., style.get("tiers", (1.,))
    parts = len(tiers) * (2 if style.get("ruffle") else 1)
    for k, low in enumerate(tiers):
        lower = len(tiers) - 1 - k    # the upper lies over the lower
        out.append(sheet(fall, style, max(0, last - .10), low, many, rows, 5 + k))
        if k + 1 < len(tiers):
            out[-1][..., :2] += (out[-1][..., :2] - fall.middle) * .055 * np.linspace(0, 1, rows)[:, None, None]
        if style.get("ruffle"):
            frill = sheet(fall, style, low, low, many * 3 // 2, max(4, rows // 3), 25 + k, under=.005, ruffle=True)
            if lower:
                frill[..., :2] += (frill[..., :2] - fall.middle) * np.linspace(.055, .13, len(frill))[:, None, None]    # it lies on the tier below
            out.append(frill)
        last = low
    share = np.array([1. if i % 2 == 0 or not style.get("ruffle") else .35 for i in range(parts)])
    edge = 1 - np.r_[0, np.cumsum(share) / share.sum()] * .98 - .01
    return [(r, (edge[i] - .004, edge[i + 1] + .004)) for i, r in enumerate(out)]


def cloth(name, made, names):
    """One object of all sheets: its points, faces that look out, their places on the picture, and which bones they go with."""
    p, faces, uvs, at = [], [], [], 0
    for rings, (high, low) in made:
        rows, many = rings.shape[:2]
        i, j = np.mgrid[0:rows - 1, 0:many]
        n = (j + 1) % many
        quad = np.stack([i * many + j, (i + 1) * many + j, (i + 1) * many + n, i * many + n], -1).reshape(-1, 4) + at
        across, up = np.stack([j, j, j + 1, j + 1], -1).reshape(-1, 4) / many, high + (low - high) * np.stack([i, i + 1, i + 1, i], -1).reshape(-1, 4) / (rows - 1)
        p.append(rings.reshape(-1, 3))
        faces.append(quad)
        uvs.append(np.stack([across * .99 + .005, up], -1))
        at += rows * many
    p, faces, uvs = np.concatenate(p), np.concatenate(faces), np.concatenate(uvs)
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], faces.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype(np.float32).ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    flags = np.zeros((len(p), 4), np.float32)
    flags[:, 1] = 1    # it is what trousers are to the rest of the kit
    me.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", flags.ravel())
    note(o, "Skirt", np.ones((len(p), 3)))
    for n, w in zip(names, pulls(p)):
        g = o.vertex_groups.new(name=n)
        for v in np.nonzero(w > .004)[0]:
            g.add([int(v)], float(w[v]), "REPLACE")
    me.shade_smooth()
    o["facing"] = 0.
    return o


BONES = ("pelvis", "thigh_l", "thigh_r")


def pulls(p):
    """How much of each point goes with the pelvis and with either thigh. In front and at the sides a thigh carries the cloth; between the legs both share it. Less than that,
    and a thigh comes through it in a run."""
    x, y, z = p.T
    down = step(WAIST - .06, WAIST - .22, z)
    k = down * np.clip(.74 + .24 * step(.06, -.06, y) + .10 * step(.08, .20, abs(x)), 0, .98)
    left = step(-.055, .055, x)
    return 1 - k, k * left, k * (1 - left)


def lace(fall, style, left):
    """The ruffles as lace, in the trims' colour: apart from the cloth, for they have a picture of their own."""
    import trims
    made = [r for i, (r, _) in enumerate(sheets(fall, style, 168, 15)) if i % 2]
    bones = lambda p: dict(zip(BONES, pulls(p)))
    return trims.made("skirt_lace", [(r, True, trims.of_lace) for r in made], bones, left, False)


def sew(flesh, arm, style, laced=False):
    """The skirt as it is worn, its fine twin, whose folds are painted, and how it falls. flesh: the body to dress; arm: how far each of its points is of an arm. laced: without its ruffles, which lace() makes."""
    style = STYLES[style]
    fall = Fall(places(flesh)[arm < .3], style)
    laced = laced and bool(style.get("ruffle"))
    low, fine = (cloth("skirt" + tail, sheets(fall, style, many, rows)[::2 if laced else 1], BONES) for tail, many, rows in (("", 168, 15), ("_fine", 504, 40)))
    p = places(low)
    print("SKIRT", len(low.data.polygons) * 2, "triangles, waist", round(float(p[:, 2].max()), 2), "hem", round(float(p[:, 2].min()), 2), "m, round the hem", round(float(np.linalg.norm(np.diff(sheets(fall, style, 504, 2)[-1][0][-1], axis=0), axis=1).sum()), 2), "m")
    return low, fine, fall
