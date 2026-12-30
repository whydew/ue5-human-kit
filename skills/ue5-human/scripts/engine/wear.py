"""Clothes that keep to the body in them, for both routes: how a garment comes to a body, which bones it goes with, where it is let out, and what an eye would find wrong with it in any pose.
metahuman.py brings a MetaHuman's body to it, body.py an open person's own.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import poses
from mesh import covered, limit, nearest, noted, places, put, soft, triangles
from raster import draw

WIDE = .55    # the same for an open person, whose skin is only drawn round the openings: Unreal bends skin and cloth a little unlike Blender, and with .1 there were flecks
OVER = .3    # centimetres that cloth lies over the skin at least, in every pose of FIT
EDGE = 1.5    # skin this near to where a garment ends may show
LOOSE = 7.    # a hem this near to the trousers hangs over them, however loose
DEEP = 4.    # and this far from there, if no look past the cloth reaches it, it may be left out while the clothes are worn
STANDING = 8    # turns more, at most, for somebody whose skin is still seen when they stand: steps pull the cloth in a fold every way, and that is how one is looked at longest
COLLAR = 4.5    # and into a collar
INSIDE = 8.    # and this far even where a look from the side might reach it, up a sleeve or a hem
UNDER = .1    # and one layer over another
NEAR = 6.5    # and how far round a place that is let out the cloth goes along
FOLD = 2.    # with other skin or cloth this near before it, skin is in a fold (an armpit, the back of a bent knee), where nobody sees it
SOLE = .005    # metres from the foot down to the ground: a foot's own sole is on the floor, so a shoe's goes that much below
KNOWN = ("walk6", "walk18", "run6", "run48")    # both ends of the longest step in walk and run
FIT = ("rest", *poses.GAME, "sit", "reach")    # reach: arms up


def joints(rig, scale=1.):
    return {b.name: b.head_local * scale for b in rig.data.bones}


def pulls(o):
    w = np.zeros((len(o.data.vertices), len(o.vertex_groups)), np.float32)
    for v in o.data.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9), [g.name for g in o.vertex_groups]


def carriers(names, moves, parents):
    """A 4x4 for every name. A bone that has no move of its own goes with the next one up that has."""
    def of(n):
        while n and n not in moves:
            n = parents.get(n)
        return np.array(moves[n or "pelvis"], np.float32)
    return np.stack([of(n) for n in names])


def ups(rig):
    return {b.name: b.parent and b.parent.name for b in rig.data.bones}


def tree(p):
    t = KDTree(len(p))
    for i, v in enumerate(p):
        t.insert(v, i)
    t.balance()
    return t


ARM = ("upperarm", "lowerarm", "hand", "wrist", "thumb", "index_", "middle_", "ring_", "pinky")


def in_arm(w, names):
    """How far each point is of an arm, by its weights."""
    return w[:, [i for i, n in enumerate(names) if n.startswith(ARM)]].sum(1)


def legs(w, names):
    """How far each point is of the left leg and of the right one, by its weights."""
    return [w[:, [i for i, n in enumerate(names) if n.startswith(("thigh", "calf", "foot", "ball", "ankle")) and n.endswith(side)]].sum(1) for side in ("_l", "_r")]


def in_leg(w, names):
    """Which leg each point is of: 1 left, -1 right, 0 neither."""
    left, right = legs(w, names)
    return np.sign(np.round(left - right, 3))


def parting(p, tri):
    """How high the legs of a body part: the lowest place where its skin runs across the middle. Thighs that touch there lie at the middle too, but each is a skin of its own."""
    x, tall = p[tri, 0], p[:, 2].max()
    low, high = np.full(len(p), np.inf), np.full(len(p), -np.inf)
    np.minimum.at(low, tri, x.min(1, keepdims=True))
    np.maximum.at(high, tri, x.max(1, keepdims=True))
    across = (low < -.002 * tall) & (high > .002 * tall) & (abs(p[:, 0]) < .006 * tall) & (p[:, 2] > .35 * tall)
    return float(p[across, 2].min())


def limbs(p, split, w=None, names=None):
    """Which skin a point of cloth belongs to, as regions() names them: 1 the left leg, -1 the right, below where the two part, and 2 an arm. Else 0. Where limbs touch, the
    nearest skin is often another limb's, and thighs press over the middle, so what the cloth goes with counts first (w: its weights), and then where it lies."""
    side = np.sign(p[:, 0]) if w is None else np.where(in_leg(w, names), in_leg(w, names), np.sign(p[:, 0]))
    out = np.where(p[:, 2] < split, side, 0).astype(int)
    return out if w is None else np.where((out == 0) & (in_arm(w, names) > .5), 2, out)


def regions(p, tri, w, names):
    """The triangles of the skin that cloth of each limb goes by. Cloth round one thigh lies inside the other where they touch, and is right there. None is all of it, and
    never the head: a collar keeps clear of the neck, not of the chin."""
    arm, head = in_arm(w, names)[tri], w[:, names.index("head")][tri].max(1) > .75
    leg = lambda k: tri[(p[tri, 0] * k > -.002 * p[:, 2].max()).all(1)]
    return {None: tri[~head], 0: tri[~head & (arm < .7).all(1)], 2: tri[(arm > .3).all(1)], 1: leg(1), -1: leg(-1)}


def off_fold(p, at, unit=1.):
    """How far points are from the middle of an armpit, or of the place between the legs: less than 1 is about there."""
    middles = [np.array(at["upperarm" + t]) - (0, 0, 9 * unit) for t in ("_l", "_r")] + [np.array((0, at["thigh_l"].y, at["thigh_l"].z - 18 * unit))]
    return np.min([np.linalg.norm(p - q, axis=1) / wide for q, wide in zip(middles, (12 * unit, 12 * unit, 15 * unit))], 0)


def between(p, at, unit=1.):
    """Which points of a garment lie about the armpits or between the legs. There it goes in between two limbs: a face as wide as the gap cannot keep clear of both."""
    return off_fold(p, at, unit) < 1


def walls(side, gap):
    """What moves together when cloth is pushed. In a fold each limb's cloth by itself, for the two walls go opposite ways; but over the shoulder sleeve and back are one,
    or there is a step. The legs are always two."""
    return np.where((side == 2) & ~gap, 0, side)


def eased(w, names, p, e, reach=.12, jump=.3):
    """Where one point of the cloth goes with a limb and the next with another, the edge between them was torn open: from 3 to 34 cm between the thighs, in a run. There the
    cloth passes from one to the other little by little, along itself, for `reach` metres to either side. Everywhere else it keeps the weights of its skin."""
    limb = np.stack([*legs(w, names), in_arm(w, names)], 1)
    apart = np.abs(limb[e[:, 0]] - limb[e[:, 1]]).max(1) > jump
    far, long = np.full(len(p), reach), np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    far[e[apart].ravel()] = 0
    for _ in range(60):    # how far each point is from such an edge, along the cloth
        near = far.copy()
        np.minimum.at(near, e[:, 0], far[e[:, 1]] + long)
        np.minimum.at(near, e[:, 1], far[e[:, 0]] + long)
        if (near == far).all():
            break
        far = near
    much = np.clip(1.5 * (1 - far / reach), 0, 1) * .5
    print("WEAR points eased from limb to limb:", int((much > 0).sum()), "round", int(apart.sum()), "edges")
    out, some = w.copy(), np.nonzero(w[much > 0].any(0))[0]
    near = e[(much[e] > 0).any(1)]
    count = np.maximum(np.bincount(near.ravel(), minlength=len(p)), 1)
    for j in some:
        a = w[:, j].astype(float)
        for _ in range(80):
            a += much * ((np.bincount(near[:, 0], a[near[:, 1]], len(p)) + np.bincount(near[:, 1], a[near[:, 0]], len(p))) / count - a)
        out[:, j] = a
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


def carrier(bone, names):
    """The bone among `names`, those the skin goes with, that turns as this one does. A MetaHuman's skin leaves out the thigh itself: it hangs on helpers round it."""
    found = next((n for n in (bone, bone[:-2] + "_twistCor_01" + bone[-2:], bone[:-2] + "_twist_01" + bone[-2:]) if n in names), None)
    if not found:
        raise SystemExit(f"STOP: no bone of this body can carry what hangs on {bone}")
    return found


def skirted(o):
    """Which points of what is worn are of a skirt (skirts.py): it goes with both legs, one may look in from below, and there it is right."""
    return noted(o, "Skirt")[:, 0] > .5 if "Skirt" in o.data.attributes else np.zeros(len(o.data.vertices), bool)


def trees(p, parts):
    return {k: BVHTree.FromPolygons(p.tolist(), t.tolist()) for k, t in parts.items()}


def drawn(p, ids, push, wide):
    """What pushes (vectors) at some points come to at every point round them: as they go there, less and less further out, or the cloth would frill."""
    out, near = np.zeros_like(p), tree(p[ids])
    for i, v in enumerate(p):
        n = near.find_n(v, 32)
        far = np.array([x[2] for x in n])
        if far[0] < wide:
            a = 1 / (far + wide / 5) ** 2
            out[i] = (a[:, None] * push[[x[1] for x in n]]).sum(0) / a.sum() * (1 - (far[0] / wide) ** 2) ** 2
    return out


class Wearer:
    """Somebody to dress, standing as the mannequin: `flesh` is their skin there, in metres. body and rig: how they rest, in metres; carry: {bone: 4x4} from there to the mannequin."""

    def __init__(s, body, rig, skeleton, carry):
        s.body, s.rig, s.skeleton = body, rig, skeleton
        s.rest = places(s.body)
        s.w, s.names = pulls(s.body)
        s.flesh = s.body.copy()
        s.flesh.data = s.body.data.copy()
        s.flesh.name = "flesh"
        bpy.context.scene.collection.objects.link(s.flesh)
        s.moved = carriers(s.names, carry, ups(s.rig))
        p = np.einsum("vb,bij,vj->vi", s.w, s.moved, np.c_[s.rest, np.ones(len(s.rest))])[:, :3]
        s.flesh.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        s.flesh.data.update()
        s.split = parting(p, triangles(s.flesh)[0])
        print("WEAR legs part at", round(s.split, 3), "m")
        s.parts = regions(p, triangles(s.flesh)[0], s.w, s.names)
        s.clear = trees(p, s.parts)
        s.body.hide_set(True)

    def shift(s, body):
        """How far MakeHuman's body is from this one, all over it: garments cut for the one move by it to fit the other."""
        p, side = places(body), s.limb(body)
        move = np.zeros_like(p)
        e = np.array([x.vertices for x in body.data.edges])
        high = np.clip((1.62 - p[:, 2]) / .04, 0, 1)[:, None]    # not the head
        for turn in range(6):    # again from where that took it: the nearest place is not the right one while the two are far apart
            left = np.zeros_like(p)
            for i, v in enumerate(p + move):
                q, _, _, d = s.clear[side[i]].find_nearest(Vector(v))
                if d < .08 and high[i]:
                    left[i] = np.array(q) - v
            move += soft(left * high, e, 20)    # its breadth, not its every muscle
            print("WEAR the body is off by", round(float(np.linalg.norm(left, axis=1).mean()), 4), "m on average, at most", round(float(np.linalg.norm(left, axis=1).max()), 3))
        s.moves = {k: move[side == k] for k in np.unique(side)}
        s.near = {k: tree(p[side == k]) for k in s.moves}

    def pits(s, p):
        return between(p, joints(s.skeleton, .01), .01)

    def calm(s, p):
        """0 in an armpit and between the legs, 1 well away from them."""
        return np.clip((off_fold(p, joints(s.skeleton, .01), .01) - 1) / .6, 0, 1)

    def finer(s, o, long=.018):
        """Splits what is wide there, before it is hung."""
        for _ in range(3):
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.verts.ensure_lookup_table()
            fine = s.pits(places(o))
            wide = [e for e in bm.edges if fine[e.verts[0].index] and fine[e.verts[1].index] and e.calc_length() > long]
            if wide:
                bmesh.ops.subdivide_edges(bm, edges=wide, cuts=1, use_grid_fill=True)
                bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
            bm.to_mesh(o.data)
            bm.free()
            if not wide:
                break
        print("WEAR finer between the limbs:", o.name, len(o.data.vertices), "points")

    def limb(s, o):
        """limbs(), for a garment or a body as it stands here."""
        return limbs(places(o), s.split, *pulls(o))

    def follow(s, o):
        """Where a garment comes to on this body: every point goes as what is near it on MakeHuman's went, on its own limb."""
        q, out = places(o), places(o)
        for i, (v, k) in enumerate(zip(q, s.limb(o))):
            n = s.near[k].find_n(v, 16)
            d = np.array([x[2] for x in n])
            a = np.exp(-(d / (d[0] + .02)) ** 2)
            out[i] += (a[:, None] * s.moves[k][[x[1] for x in n]]).sum(0) / a.sum()
        put(o, out)
        s.outside(o)

    def fall(s, o, slack, top=1.30):
        """A shirt is not cut to a waist: from the chest and the back it falls to the hem in a line. follow() has drawn it in wherever this body is narrow. The looser
        it is cut (slack), the straighter it falls; .075 is a man's shirt."""
        p = places(o)
        mine = np.nonzero((in_arm(*pulls(o)) < .3) & (p[:, 2] < top))[0]
        q = p[mine]
        middle = np.array((0, (q[:, 1].max() + q[:, 1].min()) / 2))
        off = q[:, :2] - middle
        far = np.linalg.norm(off, axis=1)
        parts, low = 36, q[:, 2].min()
        turn = (np.arctan2(off[:, 1], off[:, 0]) / math.tau % 1) * parts
        high = ((q[:, 2] - low) / .02).astype(int)
        rows = high.max() + 1
        wide = np.zeros((rows, parts))
        np.maximum.at(wide, (high, turn.astype(int)), far)
        more = np.zeros_like(wide)
        for k in range(parts):
            at = np.nonzero(wide[:, k])[0]
            for a, b in ((a, b) for a in at for b in at if b > a + 1):    # the straight lines between any two heights: the furthest out counts
                between = np.arange(a + 1, b)
                line = wide[a, k] + (wide[b, k] - wide[a, k]) * (between - a) / (b - a)
                more[between, k] = np.maximum(more[between, k], line - np.where(wide[between, k] > 0, wide[between, k], line))
        for _ in range(4):    # even, round about and up and down
            more = (np.roll(more, 1, 1) + 2 * more + np.roll(more, -1, 1)) / 4
            tall = np.pad(more, ((1, 1), (0, 0)), mode="edge")
            more = (tall[:-2] + 2 * more + tall[2:]) / 4
        a, b = turn - .5, np.clip((q[:, 2] - low) / .02 - .5, 0, rows - 1)
        i, j = np.floor(a).astype(int), np.minimum(b.astype(int), rows - 2)
        u, v = a - i, b - j
        much = (more[j, i % parts] * (1 - u) + more[j, (i + 1) % parts] * u) * (1 - v) + (more[j + 1, i % parts] * (1 - u) + more[j + 1, (i + 1) % parts] * u) * v
        k = min(1, slack / .075)
        p[mine, :2] += off / far[:, None] * (much * k)[:, None]
        put(o, p)
        print("WEAR falls from the chest: out by up to", round(float(much.max() * k), 3), "m at the waist")

    def outside(s, o):
        """Puts cloth outside the skin before it is hung, or it stays inside: what lies too deep, and the cloth round it along with it."""
        out, side = places(o), s.limb(o)
        wall = walls(side, s.pits(out))
        for _ in range(3):
            deep = {}
            for i, v in enumerate(out):
                q, n, _, d = s.clear[side[i]].find_nearest(Vector(v))
                if d < .06 and (Vector(v) - q).dot(n) < .004:
                    deep[i] = np.array(n) * (.005 - (Vector(v) - q).dot(n))
            if not deep:
                break
            ids, push = np.array(list(deep)), np.array(list(deep.values()))
            for k in np.unique(wall):
                mine, theirs = wall == k, wall[ids] == k
                if theirs.any():
                    out[mine] += drawn(out[mine], (np.cumsum(mine) - 1)[ids[theirs]], push[theirs], .06)
        put(o, out)

    def shoe(s, p, feet):
        """Shoes cut for other feet (`feet`: points of MakeHuman's, bare, in the same place), made over these: as much longer, and at every place along them as much
        wider and higher, as these feet are."""
        at, mine, out = joints(s.skeleton, .01), places(s.flesh), p.copy()
        step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
        for t, sign in (("_l", 1), ("_r", -1)):
            d = at["ball" + t] - at["foot" + t]
            ahead = np.array((d.x, d.y)) / math.hypot(d.x, d.y)
            axes = np.stack([ahead, (-ahead[1], ahead[0])], 1)
            old, new = ((lambda q: np.c_[q[:, :2] @ axes, q[:, 2]])(q[(q[:, 0] * sign > 0) & (q[:, 2] < .16)]) for q in (feet, mine))
            shoe = p[:, 0] * sign > 0
            q = np.c_[p[shoe, :2] @ axes, p[shoe, 2]]
            along, rows = np.linspace(0, 1, 13), []
            for foot in (old, new):    # heel to toe, side to side, and how high the instep is
                low = foot[foot[:, 2] < .05]
                heel, toe = low[:, 0].min(), low[:, 0].max()
                k = (foot[:, 0] - heel) / (toe - heel)
                cut = [(foot[:, 2] < .07) & (abs(k - x) < .07) for x in along]
                rows.append((heel, toe, np.array([(foot[c, 1].min(), foot[c, 1].max()) for c in cut]), np.array([foot[c, 2].max() if x > .55 else 0 for c, x in zip([abs(k - x) < .05 for x in along], along)])))
            (h0, t0, w0, up0), (h1, t1, w1, up1) = rows
            tall = np.where(up0 > 0, up1 / np.maximum(up0, 1e-6), 0)
            tall = np.where(tall > 0, tall, np.interp(along, (0, .6), (1, tall[tall > 0][0])))
            tall = np.convolve(np.pad(tall, 1, mode="edge"), (.25, .5, .25), "valid").clip(.8, 1.5)
            k = (q[:, 0] - h0) / (t0 - h0)
            side = [np.stack([np.interp(k, along, w[:, j]) for j in (0, 1)], 1) for w in (w0, w1)]
            across = (q[:, 1] - side[0].mean(1)) * np.ptp(side[1], axis=1) / np.ptp(side[0], axis=1) + side[1].mean(1)
            high = q[:, 2] * np.interp(k, along, tall)
            print("WEAR shoe" + t, "longer by", round((t1 - h1) / (t0 - h0), 3), "wider", (np.ptp(w1, axis=1) / np.ptp(w0, axis=1))[2:12:3].round(2).tolist(), "higher", tall[2:12:3].round(2).tolist())
            out[shoe, :2] = np.c_[h1 + k * (t1 - h1), across] @ axes.T
            out[shoe, 2] = high - SOLE * (1 - step(.0, .03, high))
        return out

    def own(s, p, w, names):
        """The bones that points beside this skin go with. Right on it: exactly those of the skin there, or it comes through where a limb bends. Further out a mean of
        what is near. It asks its own limb only: see limbs()."""
        side = limbs(p, s.split, w, names)
        out = s.beside(p, side)
        left, right = legs(w, names)    # trousers hang lower between the legs than the body ends there: that part goes with both, or it is torn in two
        share = np.where(side == 1, right, left) / np.maximum(left + right, 1e-6)
        both = np.nonzero((abs(side) == 1) & (share > .02))[0]
        if len(both):
            out[both] += share[both, None] * (s.beside(p[both], -side[both]) - out[both])
        return out

    def beside(s, p, side):
        """The weights of the skin beside each point, on the limb it is told."""
        out = np.zeros((len(p), len(s.names)), np.float32)
        q = places(s.flesh)
        w = s.w[:len(q)]
        for k in np.unique(side):
            mine = np.nonzero(side == k)[0]
            here = s.parts[k]
            t, share, far = nearest(q, here, p[mine].astype(np.float32))
            out[mine] = (w[here[t]] * share[..., None]).sum(1)
            points = np.unique(here)
            near = tree(q[points])
            for i, d in zip(mine, far):
                loose = min(1, (d - .008) / .03)
                if loose > 0:
                    n = near.find_n(p[i], 24)
                    d = np.array([x[2] for x in n])
                    a = np.exp(-(d ** 2 - d[0] ** 2) / (.008 + .5 * d[0]) ** 2)
                    out[i] += loose * ((a[:, None] * w[points[[x[1] for x in n]]]).sum(0) / a.sum() - out[i])
        return out

    def back(s, whole):
        """From the joined person (centimetres, on the mannequin) only what is worn, resting as the MetaHuman rests and on its bones. Centimetres again."""
        slots = [m.name for m in whole.data.materials]
        slot = np.zeros(len(whole.data.vertices), int)
        for f in whole.data.polygons:
            slot[list(f.vertices)] = f.material_index
        shoes, worn = slot == (slots.index("shoes") if "shoes" in slots else -1), slot != slots.index("skin")
        # Cloth goes with the skin beside it: by the same bones, and back by the very way that skin came.
        p, own = places(whole) * .01, np.zeros((len(whole.data.vertices), len(s.names)), np.float32)
        was, bones = pulls(whole)
        own[worn] = s.own(p[worn], was[worn], bones)
        hangs = skirted(whole)
        beside, free = own[hangs], np.zeros((int(hangs.sum()), len(s.names)), np.float32)
        for j, n in enumerate(bones):
            if was[hangs, j].any():
                free[:, s.names.index(carrier(n, s.names))] += was[hangs, j]
        still = noted(whole, "Still")[hangs, 0] > .5 if "Still" in whole.data.attributes else np.zeros(len(free), bool)
        waist = np.where(still, 0, np.clip((p[hangs, 2] - .80) / .17, 0, 1))[:, None]    # about the hips it goes as the skin does, like trousers, or a hip comes out when the leg swings back; further down it hangs
        waist = waist * waist * (3 - 2 * waist)
        own[hangs] = beside * waist + free * (1 - waist)
        feet = [[s.names.index(n + t) for n in ("foot", "ball")] for t in ("_l", "_r")]
        bare = own.copy()
        for (j, _), sign in zip(feet, (1, -1)):
            mine = shoes & (p[:, 0] * sign > 0)
            own[mine] = 0
            own[mine, j] = 1
        there = np.einsum("vb,bij->vij", own[worn], s.moved)
        p[worn] = np.linalg.solve(there, np.c_[p[worn], np.ones(worn.sum())][..., None])[:, :3, 0]
        e = np.array([x.vertices for x in whole.data.edges])    # only now: it is to lie as its skin does, and only to move otherwise
        own = eased(own, s.names, p, e[(worn & ~shoes)[e].all(1)]).astype(np.float32)
        there = joints(s.rig)
        for (j, k), t, sign in zip(feet, ("_l", "_r"), (1, -1)):    # a shoe is stiff and bends in one place only; its shaft goes with the leg in it
            mine = shoes & (p[:, 0] * sign > 0)
            toe = np.clip((there["ball" + t].y + .01 - p[mine, 1]) / .03, 0, 1)
            stiff = np.zeros((mine.sum(), len(s.names)), np.float32)
            stiff[:, j], stiff[:, k] = 1 - toe, toe
            leg = np.clip((p[mine, 2] - .08) / .05, 0, 1)[:, None]
            own[mine] = stiff * (1 - leg) + bare[mine] * leg
        own = limit(own, 8)
        whole.parent = None
        whole.modifiers.clear()
        whole.vertex_groups.clear()
        whole.data.vertices.foreach_set("co", (p * 100).astype(np.float32).ravel())
        for j in np.nonzero((own > .004).any(0))[0]:
            g = whole.vertex_groups.new(name=s.names[j])
            for i in np.nonzero(own[:, j] > .004)[0]:
                g.add([int(i)], float(own[i, j]), "REPLACE")
        bm = bmesh.new()
        bm.from_mesh(whole.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~worn)[0]], context="VERTS")
        bm.to_mesh(whole.data)
        bm.free()
        whole.data.materials.pop(index=slots.index("skin"))
        for o in (s.rig, s.body):
            o.data.transform(Matrix.Scale(100, 4))
        whole.parent = s.rig
        whole.modifiers.new("Armature", "ARMATURE").object = s.rig
        bpy.data.objects.remove(s.flesh)
        bpy.data.objects.remove(s.skeleton)
        s.rig.name = s.rig.data.name = "root"
        cut_shafts(whole)
        own = "narrow" in s.rig    # what is left out of an open person is settled before cloth is let out: only what stays has to be cleared, and just that
        s.unseen = hidden_skin(s.rig, s.body, whole) if own else None
        if own:    # marked by points: a triangle goes only if all three of its are, so a rim round what nobody sees is drawn, and has to be cleared too
            tri, s.marked = triangles(s.body)[0], np.ones(len(s.body.data.vertices), bool)
            s.marked[tri[~s.unseen]] = False
            s.unseen = s.marked[tri].all(1)
        let_out(s.rig, s.body, whole, s.unseen)
        keep_knees(s.rig, whole)
        if not own:
            s.unseen = hidden_skin(s.rig, s.body, whole)
        s.body.hide_set(False)
        return whole


class Own(Wearer):
    """Somebody of the open route: the body is the kit's own, and rests as the mannequin already."""

    def __init__(s, body, skeleton, narrow):
        rig = skeleton.copy()
        rig.data = skeleton.data.copy()
        bpy.context.scene.collection.objects.link(rig)
        rig.data.transform(Matrix.Scale(.01, 4))
        rig["narrow"] = narrow * 100
        super().__init__(body, rig, skeleton, {b.name: Matrix() for b in rig.data.bones})

    def moved_by(s, o, was):
        """What was done to the body since the garments were cut for it (`was`: its points then) is done to them in follow()."""
        side, move = limbs(was, s.split, *pulls(o)), places(o) - was
        s.moves = {k: move[side == k] for k in np.unique(side)}
        s.near = {k: tree(was[side == k]) for k in s.moves}

    def shoe(s, p, feet):
        return p    # they were cut for these feet


def zip_up(o, top=.25, wide=.045):
    """Closes the slits at the ankles of slim trousers, which gape on another leg: joins their two sides, from the top down."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    rim, to = {v for v in bm.verts if v.is_boundary and v.co.z < top}, {}
    while rim:
        ring = [max(rim, key=lambda v: v.co.z)]    # from its highest point, which is where a slit ends
        rim.discard(ring[0])
        while step := next((e.other_vert(ring[-1]) for e in ring[-1].link_edges if e.is_boundary and e.other_vert(ring[-1]) in rim), None):
            ring.append(step)
            rim.discard(step)
        if len(ring) > 8 and ring[0].co.z - np.median([v.co.z for v in ring]) > .02:
            for a, b in zip(ring[1:len(ring) // 2], ring[:len(ring) // 2:-1]):
                steep = min(ring[0].co.z - v.co.z for v in (a, b)) > .4 * max((ring[0].co - v.co).length for v in (a, b))
                if (a.co - b.co).length > wide or not steep:
                    break
                a.co = (a.co + b.co) / 2
                to[b] = a
    if to:
        bmesh.ops.weld_verts(bm, targetmap=to)
    print("WEAR zipped", o.name, len(to))
    bm.to_mesh(o.data)
    bm.free()


def through(p, ways, q, faces, reach, fold):
    """Points that have come out through the cloth (q, faces): there is none before them, along their own way out, and some behind. As (point, face, how far out)."""
    near, share, far = nearest(q.astype(np.float32), faces.astype(np.int32), p.astype(np.float32))    # most lie well under it, and that is told at once
    a, b, c = (q[faces[near, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    out_ = ((p - (np.stack([a, b, c], 1) * share[..., None]).sum(1)) * n).sum(1) / (np.linalg.norm(n, axis=1) + 1e-12)
    maybe = np.nonzero((far < 2 * reach) & ~((out_ < -.02) & (out_ < -.5 * far)))[0]
    if not len(maybe):
        return []
    tree, out = BVHTree.FromPolygons(q.tolist(), faces.tolist()), []
    for i in maybe:
        v, w = Vector(p[i]), Vector(ways[i])
        _, n, f, behind = tree.ray_cast(v, -w, reach)
        if n and n.dot(w) > .2:
            _, n, _, far = tree.ray_cast(v, w, reach * 2)
            if not (n and (n.dot(w) > 0 or far < fold[i])):
                out.append((i, f, behind))
    return out


def normals(p, tri):
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    out = np.stack([np.bincount(tri.ravel(), np.repeat(n[:, j], 3), len(p)) for j in range(3)], 1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def bent(rig, names, pose):
    """What a pose does to what each bone carries, as 4x4 matrices."""
    poses.bend(rig, pose)
    out = np.stack([np.array(rig.pose.bones[n].matrix @ rig.pose.bones[n].bone.matrix_local.inverted()) for n in names])
    poses.bend(rig, "rest")
    return out


class Dressed:
    """A MetaHuman and what it wears, in centimetres, to be looked at in any pose: what lies under what, and what comes out through it."""

    def __init__(s, rig, body, worn, moves=None, reach=3., edge=EDGE):
        s.few, s.flesh, s.guess = {}, {}, "narrow" not in rig and moves is None    # a MetaHuman's helper bones, which here only go along with the others
        s.names, s.reach, s.at = [b.name for b in rig.data.bones], reach, joints(rig)
        s.moves = {p: bent(rig, s.names, p) for p in (FIT if moves is None else ("rest",))}
        s.moves.update({k: np.stack([m.get(n, np.eye(4)) for n in s.names]) for k, m in (moves or {}).items()})
        s.skin, s.cloth = triangles(body)[0], triangles(worn)[0]
        kind = np.empty(len(worn.data.loop_triangles), int)
        worn.data.loop_triangles.foreach_get("material_index", kind)
        slots = [m.name for m in worn.data.materials]
        part = np.zeros(len(worn.data.vertices), int)    # 0 shirt, 1 trousers, 2 shoes
        part[np.array([c.color[1] for c in worn.data.color_attributes["Parts"].data]) > .5] = 1
        if "shoes" in slots:
            part[np.unique(s.cloth[kind == slots.index("shoes")])] = 2
        s.part, s.kind = part, part[s.cloth[:, 0]]
        s.hangs = skirted(worn)
        s.p, s.q = places(body).astype(float), places(worn).astype(float)
        s.wp, s.wq = s.pulls(body), s.pulls(worn)
        s.split = parting(s.p, s.skin)
        s.away, s.gone = np.zeros(len(s.skin), bool), np.zeros(len(s.p), bool)    # the skin that is not drawn while this is worn: triangles, and points
        s.stood = {k: s.bend(s.p, s.wp, m) for k, m in s.moves.items()}
        s.ways = {k: normals(p, s.skin) for k, p in s.stood.items()}
        # Who lies under something: cloth before them, or already behind.
        every, n, m = s.tree(s.q), s.ways["rest"], normals(s.q, s.cloth)
        hit = lambda t, v, w, r: (lambda h: h[1] is not None and h[1].dot(Vector(w)) > 0)(t.ray_cast(Vector(v), Vector(w), r))
        back = lambda t, v, w, r: (lambda h: h[1] is not None and h[1].dot(Vector(w)) > 0)(t.ray_cast(Vector(v), -Vector(w), r))
        ends = s.open = s.openings()
        shown = lambda v: ends and ends.find(v)[2] < edge
        s.under = {"skin": np.array([i for i, (v, w) in enumerate(zip(s.p, n)) if (hit(every, v, w, 6.) or back(every, v, w, reach)) and not shown(v)], int)}
        if "narrow" in rig:    # MakeHuman's thighs touch, and no look from there meets the cloth: what is not under it, but is only a patch far from any opening, is under it too
            s.under["skin"] = np.nonzero(s.closed(np.isin(np.arange(len(s.p)), s.under["skin"]), edge))[0]
        for a, b in ((2, 1), (1, 0), (0, 1)):    # shoes under trousers, trousers under a shirt, or the shirt tucked into them
            t, hem = s.tree(s.q, s.kind == b), s.ends(s.kind == b) if a == 2 else None
            s.under[a, b] = np.array([i for i in np.nonzero(part == a)[0] if t and (hit(t, s.q[i], m[i], 6.) or hem and hem.find(s.q[i])[2] > reach and back(t, s.q[i], m[i], reach))], int)    # a boot may be out already; right at the hem it is to be seen

    def closed(s, out, edge):
        """Which points of the skin are under cloth, out being those that were found so: bare skin borders on an opening."""
        near = np.array([s.open.find(v)[2] < edge for v in s.p]) if s.open else np.zeros(len(s.p), bool)
        e = np.sort(np.concatenate([s.skin[:, k] for k in ([0, 1], [1, 2], [2, 0])]), 1)
        e = np.unique(e[~out[e].any(1)], axis=0)
        label = islands(len(s.p), e)
        bare = np.zeros(len(s.p), bool)
        np.logical_or.at(bare, label, near | (s.p[:, 2] > s.p[:, 2].max() * .87))    # nor the head
        return out | ~bare[label] & (np.bincount(label, minlength=len(label))[label] < .05 * len(s.p))    # a large one is a limb with nothing on

    def pulls(s, o):
        w, groups = pulls(o)
        out = np.zeros((len(w), len(s.names)), np.float32)
        for j, g in enumerate(groups):
            if g in s.names:
                out[:, s.names.index(g)] = w[:, j]
        return out

    def guessed(s, pose):
        """Steps with a knee bent so far that where a MetaHuman's legs are is a guess: it said that skin came out which did not, and trousers got a lump above the knee."""
        return s.guess and pose.startswith(("walk", "run")) and pose not in KNOWN

    def turned(s, w, move):
        """What a pose does to each point, as 4x4 matrices. Of some hundred bones a dozen at most hold a point."""
        if id(w) not in s.few:
            many = max(1, int((w > 0).sum(1).max()))
            at = np.argpartition(-w, many - 1, 1)[:, :many] if many < w.shape[1] else np.tile(np.arange(many), (len(w), 1))
            s.few[id(w)] = at, np.take_along_axis(w, at, 1), w    # w too, or its number may be given to another
        at, much, _ = s.few[id(w)]
        return np.einsum("vk,vkij->vij", much, move.astype(np.float32)[at], optimize=True).astype(float)

    def bend(s, p, w, move):
        m = s.turned(w, move)
        return np.einsum("vij,vj->vi", m[:, :3, :3], p) + m[:, :3, 3]

    def rim(s, which):
        """The points on the open edges of some of the cloth, but not of its buttons and the like."""
        e = np.sort(np.concatenate([s.cloth[which][:, k] for k in ([0, 1], [1, 2], [2, 0])]), 1)
        e, times = np.unique(e, axis=0, return_counts=True)
        e = e[times == 1]
        ids, label = np.unique(e), islands(len(s.q), e)
        return np.array([i for k in np.unique(label[ids]) if np.ptp(s.q[ids[label[ids] == k]], axis=0).max() > 3 for i in ids[label[ids] == k]], int)

    def ends(s, which):
        ids = s.rim(which)
        return tree(s.q[ids]) if len(ids) else None

    def openings(s):
        """Where one can look in: the edges of what is worn, but not a hem over trousers, nor the waistband under it, nor a boot inside them. Of shoes only the top: their soles and laces are
        full of edges."""
        out = []
        for a, b in ((0, 1), (1, 0), (2, 1)):
            ids, other, its = s.rim((s.kind == a) & (a < 2 or s.q[s.cloth, 2].min(1) > 6)), s.tree(s.q, s.kind == b), s.ends(s.kind == b)
            for i in ids:
                q = other and other.find_nearest(Vector(s.q[i]))
                if not (q and q[3] < LOOSE and (not its or its.find(q[0])[2] > EDGE)):
                    out.append([i])
        out = np.concatenate(out).astype(int)
        if len(out):    # one or two points alone are no opening
            all_ = tree(s.q[out])
            out = np.array([i for i in out if len(all_.find_range(s.q[i], 5.)) > 4], int)
        return tree(s.q[out]) if len(out) else None

    def tree(s, q, which=None):
        faces = s.cloth if which is None else s.cloth[which]
        return BVHTree.FromPolygons(q.tolist(), faces.tolist()) if len(faces) else None

    def look(s, pose, over=0., under=0.):
        """What comes out in a pose, or comes nearer than `over` (skin and shoes) or `under` (a shirt and trousers): {who: [(point, face, how far)]}"""
        q = s.bend(s.q, s.wq, s.moves[pose])
        m = normals(q, s.cloth)
        out = {}
        for who, ids in s.under.items():
            if who == "skin" and s.guessed(pose):
                ids = ids[s.p[ids, 2] > s.at["thigh_l"].z - 12]
            if who == "skin":
                ids = ids[~s.gone[ids]] if pose not in ("rest", "idle") else ids
            p, n = (s.stood[pose][ids], s.ways[pose][ids]) if who == "skin" else (q[ids], m[ids])
            faces = np.arange(len(s.cloth)) if who == "skin" else np.nonzero(s.kind == who[1])[0]
            if len(ids) and len(faces):
                here = s.p[ids] if who == "skin" else s.q[ids]
                fold = np.where(between(here, s.at), 0, FOLD) if over else np.full(len(ids), FOLD)    # when it is let out, a fold between two limbs counts too: it opens in another pose
                out[who] = [(ids[i], faces[f], d) for i, f, d in through(p + n * (over if who == "skin" else min(over, OVER) if who == (2, 1) else under), n, q, s.cloth[faces], s.reach, fold)]
        if "skin" in out:    # deeper, it is not the shoe that skin came through, but the sole under what a low shoe leaves bare
            out["skin"] = [h for h in out["skin"] if s.kind[h[1]] != 2 or h[2] < 1.5]
        if out.get("skin"):
            if pose not in s.flesh:
                s.flesh[pose] = BVHTree.FromPolygons(s.stood[pose].tolist(), s.skin.tolist())
            flesh = s.flesh[pose]
            open_ = between(s.p, s.at) if over else np.zeros(len(s.p), bool)
            out["skin"] = [h for h in out["skin"] if open_[h[0]] or flesh.ray_cast(Vector(s.stood[pose][h[0]] + s.ways[pose][h[0]] * .05), Vector(s.ways[pose][h[0]]), FOLD)[1] is None]
        return out

    def sight(s, pose, grid=.5, sides=12, fold=False):
        """What an eye sees that it should not, from all round, and how much of it, in square centimetres, from the side where it is most: `skin` under the clothes and the
        `inside` of cloth, through a hole; `torn`, the part of that skin that has come out through the cloth, and is not only looked at up a sleeve; with fold also trousers `folded` over themselves, a flap with a dark pocket behind it (a shirt does that in every armpit). Near an edge one
        may look in, and in a step a cuff rides up the shin. Returns {what: (cm2, where, at rest)}."""
        if not hasattr(s, "plain"):    # which faces count: 1 skin that should be hidden, 2 cloth away from its edges
            hidden = np.zeros(len(s.p), bool)
            hidden[s.under["skin"]] = True
            if s.open:
                hidden &= np.array([s.open.find(v)[2] > DEEP for v in s.p])
            if s.hangs.any():    # under the hem that a step lifts, legs are to be seen up to the hip, and the lap of who sits. What comes through the cloth look() counts everywhere
                hidden &= s.p[:, 2] > s.at["thigh_l"].z + 6
            edge = tree(s.q[s.rim(s.kind < 2)]) if (s.kind < 2).any() else None
            neck = s.at["neck_01"].z - 1    # a wide neckline shows the inside of its own back
            inner = np.array([k < 2 and edge.find(v)[2] > DEEP and not (v[2] > neck and abs(v[0]) < 11) for k, v in zip(s.kind, s.q[s.cloth].mean(1))], bool)
            drawn_ = np.nonzero(~s.away)[0]
            inner &= ~s.hangs[s.cloth].any(1)
            s.faces = np.concatenate([s.skin[drawn_], s.cloth + len(s.p)])
            s.plain = np.concatenate([hidden[s.skin[drawn_]].all(1) * 1, inner * 2])
            s.lie = np.concatenate([s.p[s.skin[drawn_]].mean(1), s.q[s.cloth].mean(1)])
        stood = np.concatenate([s.stood[pose], s.bend(s.q, s.wq, s.moves[pose])])
        corner = stood[s.faces]
        ways = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        ways /= np.linalg.norm(ways, axis=1, keepdims=True) + 1e-12
        counts = s.plain if pose in ("rest", "idle") else s.plain * (s.lie[:, 2] > 40)
        if s.guessed(pose):
            counts = np.where((s.plain == 1) & (s.lie[:, 2] < s.at["thigh_l"].z - 12), 0, counts)
        if pose == "reach" and s.away.any():    # let_out() does not lift an open person's collar for that
            counts = counts * (s.lie[:, 2] < 140)
        low, high = stood[len(s.p):].min(0) - 1, stood[len(s.p):].max(0) + 1
        middle, wide = (low + high) / 2, np.linalg.norm((high - low)[:2]) / 2
        size = int(2 * wide / grid) + 1, int((high[2] - low[2]) / grid) + 1
        ids, order = np.repeat(np.arange(len(s.faces), dtype=np.float32), 3)[:, None], np.arange(3 * len(s.faces)).reshape(-1, 3)
        through_ = np.zeros(len(stood), bool)
        through_[[h[0] for h in s.look(pose).get("skin", [])]] = True
        through_ = through_[s.faces].any(1)
        out = {k: (0., None) for k in ("skin", "torn", "inside", *(("folded",) if fold else ()))}
        for k in range(sides):
            a = k / sides * math.tau
            ahead, across = np.array((math.sin(a), -math.cos(a), 0)), np.array((math.cos(a), math.sin(a), 0))
            at = np.stack([((corner - middle) @ across + wide) / grid, (corner[..., 2] - low[2]) / grid], 2)
            got, on = draw(at.reshape(-1, 2).astype(np.float32), order, size, ids, ((corner - middle) @ ahead).ravel().astype(np.float32))    # the nearest face at every spot, as on a screen
            f = np.round(got[on][:, 0]).astype(int)
            seen = dict(skin=f[counts[f] == 1], torn=f[(counts[f] == 1) & through_[f]], inside=f[(counts[f] == 2) & ((ways @ ahead)[f] < -.1)])
            if fold:
                y, x = np.nonzero(on)
                eyes = (middle * (1, 1, 0) + ahead * 200) + across * ((x + .5) * grid - wide)[:, None] + np.array((0, 0, 1)) * (low[2] + (y + .5) * grid)[:, None]
                seen["folded"] = s.flaps(corner, ways, ahead, f, eyes)
            for what, v in seen.items():
                if len(v) * grid ** 2 > out[what][0]:    # in one place: what lies within a hand's breadth
                    faces, many = np.unique(v, return_counts=True)
                    near = tree(s.lie[faces])
                    much, i = max((sum(many[j] for _, j, _ in near.find_range(s.lie[faces[i]], 5.)), i) for i in np.argsort(-many)[:40])
                    if much * grid ** 2 > out[what][0]:
                        out[what] = round(float(much) * grid ** 2, 1), s.lie[faces[i]].round(0).tolist()
        return out

    def flaps(s, corner, ways, ahead, f, eyes):
        """Of the faces f, one for every spot of the view (eyes: where each is looked at from), those of trousers that have behind their front their back, and close behind that the front
        of the same garment again. Loose cloth lies in folds on a shin. Spot by spot: a face told by its middle alone made the answer 2 or 7 cm2 by the grid."""
        part = np.concatenate([np.full(len(s.faces) - len(s.cloth), -1), np.where(s.hangs[s.cloth[:, 0]], -1, s.kind)])    # tiers lie over one another
        cloth = BVHTree.FromPolygons(corner.reshape(-1, 3).tolist(), np.arange(corner.size // 3).reshape(-1, 3).tolist())
        down, bad = Vector(-ahead), np.zeros(len(f), bool)
        for i in np.nonzero((part[f] == 1) & (s.lie[f][:, 2] > 55) & ((ways @ ahead)[f] > .35))[0]:
            at, far = cloth.ray_cast(Vector(eyes[i]), down)[0], 4.
            for want in (-1, 1):
                at, _, g, _ = cloth.ray_cast(at + down * .02, down, far) if at else (None,) * 4
                if g is None or part[g] != 1 or ways[g] @ ahead * want < (.35 if want < 0 else 0):
                    break
            else:
                bad[i] = True
        return f[bad]


def cut_shafts(whole, inside=5.):
    """Takes away what of a boot stands inside a trouser leg, but for `inside` centimetres above the hem: nobody sees it, and it came through at the calf."""
    slots, slot = [m.name for m in whole.data.materials], np.zeros(len(whole.data.vertices), int)
    if not {"clothes", "shoes"} <= set(slots):
        return
    for f in whole.data.polygons:
        slot[list(f.vertices)] = f.material_index
    p, second = places(whole), np.array([c.color[1] for c in whole.data.color_attributes["Parts"].data]) > .5
    gone = np.zeros(len(p), bool)
    for sign in (1, -1):
        low = (p[:, 0] * sign > 0) & (p[:, 2] < 60)
        boot, leg = np.nonzero(low & (slot == slots.index("shoes")))[0], np.nonzero(low & (slot == slots.index("clothes")) & second & ~skirted(whole))[0]
        if not len(boot) or not len(leg):
            continue
        middle = (p[leg, :2].max(0) + p[leg, :2].min(0)) / 2
        turn = lambda q: ((np.arctan2(*(q[:, :2] - middle).T[::-1]) / math.tau + 1) * 12).astype(int) % 12
        hem = np.array([p[leg[turn(p[leg]) == k], 2].min(initial=60.) for k in range(12)])
        hem = np.max([np.roll(hem, k) for k in (-1, 0, 1)], 0)
        gone[boot] = p[boot, 2] > hem[turn(p[boot])] + inside
    bm = bmesh.new()
    bm.from_mesh(whole.data)
    bm.verts.ensure_lookup_table()
    faces = [f for f in bm.faces if all(gone[v.index] for v in f.verts)]
    print("WEAR shafts:", len(faces), "faces of the shoes stood inside the trousers")
    bmesh.ops.delete(bm, geom=faces, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(whole.data)
    bm.free()


def keep_knees(rig, whole, above=12., below=9.):
    """Marks the front of the knees, in blue: Unreal's coarser levels keep every point whose neighbour has another colour (bLockColorBounaries). It thins cloth as it
    rests, where a knee is flat, and then the bent knee came through. Red goes: on shoes it differs from point to point, and would hold them all."""
    p, colours = places(whole), whole.data.color_attributes["Parts"].data
    c = np.empty(len(p) * 4, np.float32)
    colours.foreach_get("color", c)
    c = c.reshape(-1, 4)
    c[:, 0] = c[:, 2] = 0
    held = np.zeros(len(p), bool)
    for t, sign in (("_l", 1), ("_r", -1)):
        knee = rig.data.bones["calf" + t].head_local
        held |= (c[:, 1] > .5) & ~skirted(whole) & (p[:, 0] * sign > 0) & (p[:, 2] < knee.z + above) & (p[:, 2] > knee.z - below) & (p[:, 1] < knee.y + 1)
    if "Trim" in whole.data.attributes:    # red once more: lace and satin, in their own colour
        c[:, 0] = noted(whole, "Trim")[:, 0] > .5
    c[held, 2] = np.random.default_rng(1).uniform(.2, 1, held.sum())
    colours.foreach_set("color", c.ravel())
    print("WEAR points held at the knees:", int(held.sum()))


def around(a, e):
    """For every point the mean of its neighbours."""
    count = np.maximum(np.bincount(e.ravel(), minlength=len(a)), 1)
    return np.stack([np.bincount(e.ravel(), a[e[:, ::-1].ravel(), j], len(a)) for j in range(3)], 1) / count[:, None]


def over_it(p, hem, cloth, unit, inner=None):
    """Points of a shirt, those about its hem put outside the trousers and the shirt above along with them: a close one drew in its hem behind the waistband, which came out over it in jags.
    Looked for from outside, for a fly and a pocket lie over other cloth. inner: which points are of the hem's inner side."""
    if not hem.any():
        return p
    push, middle = {}, np.array((0, (p[hem, 1].max() + p[hem, 1].min()) / 2, 0))
    for i in np.nonzero(hem)[0]:
        away = (p[i] - middle) * (1, 1, 0)
        away /= max(np.linalg.norm(away), 1e-9)
        beside, clear = np.array((-away[1], away[0], 0)), (.009 if inner is None or not inner[i] else .007) * unit
        out = min((.06 * unit - hit[3] for s in (-.009, -.006, -.003, 0, .003, .006, .009) for z in (-.008, -.004, 0, .004) if (hit := cloth.ray_cast(Vector(p[i] + away * .06 * unit + beside * s * unit + (0, 0, z * unit)), Vector(-away), .11 * unit))[3] is not None), key=lambda x: -x, default=None)
        if out is not None and out > -.003 * unit:    # only where it is needed: a hem that stands off all round balls up
            push[i] = away * (out + clear)
    return p + drawn(p, np.array(list(push)), np.array(list(push.values())), .05 * unit) if push else p


def lost(d, cut):
    """Which points of the skin are not drawn while the clothes are on. cut: the triangles that are left out."""
    out = np.ones(len(d.p), bool)
    out[d.skin[~cut]] = False
    return out


def collar_in(o, q, head, head_tri, body, body_tri, gap=.6, parts=36):
    """Draws an open person's collar in to their neck, in centimetres: shirts are cut wide of it, and it gets thinner where the head is sewn on. All layers of a collar go
    together, by the direction they lie in, and the shirt round it less and less."""
    shirt = np.array([c.color[1] < .5 and c.color[3] < .5 for c in o.data.color_attributes["Parts"].data])
    mine = shirt & (q[:, 2] > 135) & (abs(q[:, 0]) < 22)
    if not mine.any():
        return q
    skin = [BVHTree.FromPolygons(a.tolist(), t.tolist()) for a, t in ((head, head_tri), (body, body_tri))]
    beside = lambda v: min((t.find_nearest(Vector(v)) for t in skin), key=lambda h: h[3])
    tri = triangles(o)[0]
    e, times = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.unique(e[times == 1])
    rim = rim[mine[rim] & (q[rim, 2] > 142) & (abs(q[rim, 0]) < 14)]
    if len(rim) < 12:
        return q
    middle = np.array((0, (q[rim, 1].max() + q[rim, 1].min()) / 2))
    way = lambda v: np.arctan2(*(v[:, :2] - middle).T[::-1]) / math.tau % 1 * parts
    wide, high, sector = np.full(parts, np.nan), np.full(parts, np.nan), way(q[rim]).astype(int) % parts
    for k in np.unique(sector):    # the nearest to the neck of each direction: the others are its folded layers
        far = [(beside(q[i])[3], q[i, 2]) for i in rim[sector == k]]
        wide[k], high[k] = min(far)
    known, at = ~np.isnan(wide), np.arange(parts)
    wide, high = (np.interp(at, at[known], x[known], period=parts) for x in (np.maximum(wide - gap, 0), high))
    for _ in range(3):
        wide, high = ((np.roll(x, 1) + 2 * x + np.roll(x, -1)) / 4 for x in (wide, high))
    turn = way(q)
    much, top = (np.interp(turn, at + .5, x, period=parts) for x in (wide, high))
    off = q[:, :2] - middle
    round_ = np.interp(turn, at + .5, np.interp(at, at[known], [np.linalg.norm(q[rim[sector == k], :2] - middle, axis=1).min() for k in at[known]], period=parts), period=parts)
    out, along = q.copy(), np.linalg.norm(off, axis=1)
    k = mine * np.clip(1 - np.hypot(np.maximum(along - round_, 0) / 9, np.minimum(q[:, 2] - top, 0) / 9), 0, 1) ** 1.5
    out[:, :2] -= off / np.maximum(along, 1e-6)[:, None] * (much * k)[:, None]
    for i in np.nonzero(k)[0]:    # where the shoulder rises to the neck it goes up with it, and nowhere into the skin
        for _ in range(2):
            h = beside(out[i])
            was = beside(q[i])
            least = min(.35, (Vector(q[i]) - was[0]).dot(was[1]))
            deep = least - (Vector(out[i]) - h[0]).dot(h[1])
            if h[3] < 3 and deep > 0:
                out[i] += np.array(h[1]) * deep
    print("COLLAR drawn in by up to", round(float((much * k).max()), 1), "cm; it was off the neck by", (wide + gap).round(1)[::3].tolist())
    return out


def let_out(rig, body, worn, cut=None, turns=18, step=.5, most=4.):
    """Lets the clothes out where something under them comes through in one of the poses, or nearly, and the cloth round it along with it, or it would frill."""
    d = Dressed(rig, body, worn, edge=0)
    rest = d.q.copy()
    side, clear = limbs(d.q, d.split, d.wq, d.names), trees(d.p, regions(d.p, d.skin, d.wp, d.names))
    ways = np.array([clear[k].find_nearest(Vector(v))[1] for v, k in zip(d.q, side)])
    hidden = np.concatenate([d.under[1, 0], d.under[0, 1]])    # a waistband under a shirt, or the tail in the trousers
    free = np.ones(len(d.q), bool)
    free[hidden] = False
    gap = between(rest, joints(rig))
    wall = walls(side, gap)
    sheet = (d.part == 1) & gap & (abs(normals(rest, d.cloth)[:, 0]) < .8)
    crotch = sheet | (d.part == 1) & gap & (abs(rest[:, 0]) < 3)
    wall[sheet] = 0    # the trousers' front and back are one sheet, only what goes in between the legs is two: pushed apart it folded over itself
    edges = np.array([x.vertices for x in worn.data.edges])
    brim = tree(rest[d.rim(d.kind < 2)])
    inland = np.array([d.part[i] < 2 and brim.find(v)[2] > 2.5 for i, v in enumerate(rest)], float)    # hems stay as they are
    spreads = inland * np.clip(3 * (1 - off_fold(rest, joints(rig))), 0, 1)
    if cut is not None:    # cloth let out for skin that is not there stands on the shoulders like a hanger
        d.gone = lost(d, cut)
    over = OVER if cut is None else WIDE
    every, torn = list(d.moves), set()    # torn: where it was really through at the last look, not only near
    for turn in range(turns + STANDING):
        if turn >= turns and not d.sight("idle")["torn"][0]:
            break
        looks = ("rest", "idle") if turn >= turns else every if turn in (0, turns - 2, turns - 1) else [p for k, p in enumerate(every) if k % 2 == turn % 2 or p in torn]
        if turn == turns - 8:    # in a fold, pushed from both sides, it stands up in points
            for part, much in ((1, 8), (0, 3)):
                d.q = soft(d.q, edges, much, .5, ~(gap & (d.part == part)))
        need, toward, lie = np.zeros(len(d.q)), np.zeros_like(d.q), normals(d.q, d.cloth)
        for pose, move in ((p, d.moves[p]) for p in looks):
            if pose == "reach":
                turned = d.turned(d.wq, move)[:, :3, :3]
                of_cloth = normals(d.bend(d.q, d.wq, move), d.cloth)
            found = d.look(pose, over, UNDER)
            (torn.add if any(h[2] > over + .1 for h in found.get("skin", [])) else torn.discard)(pose)
            for who, hits in found.items():
                for i, f, far in hits:
                    high = rest[d.cloth[f], 2].mean()    # what bunches beside the neck when arms go straight up, or folds over the hips of who sits, need not hold cloth off somebody who stands
                    if (pose == "reach" and cut is not None and high > 140 or pose == "sit" and cut is not None and high > 80) and np.linalg.norm((d.q - rest)[d.cloth[f]], axis=1).max() > 1:
                        continue
                    much = min(step, far + .02)    # a single deep one is a ray gone astray: a little each turn
                    need[d.cloth[f]] = np.maximum(need[d.cloth[f]], much)
                    if pose == "reach":    # there an arm turns so far that its cloth, eased between arm and ribs, does not go along: seen in the pose, and turned back by what that does to the cloth
                        way = np.linalg.solve(turned[d.cloth[f]], np.tile(d.ways[pose][i] if who == "skin" else of_cloth[i], (3, 1))[..., None])[..., 0]
                        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
                    else:
                        way = d.ways["rest"][i] if who == "skin" else lie[i]
                    toward[d.cloth[f]] += much * way    # the way out of what came through: in a fold the skin nearest to the cloth is often the other wall
        boots = d.tree(d.q, d.kind == 2)
        for i in np.setdiff1d(np.nonzero(d.part < 2)[0], hidden):    # and no hem dips under between two points of the skin, or of a shoe
            for t in (clear[side[i]], boots if d.part[i] == 1 and d.q[i, 2] < 25 else None):
                q, n, _, far = t.find_nearest(Vector(d.q[i])) if t else (None, None, None, 9)
                if far < 2:
                    far = OVER - (Vector(d.q[i]) - q).dot(n)
                    if .02 < far < 2:
                        need[i] = max(need[i], min(step, far))
        print("WEAR let out", int((need > 0).sum()), "points of", len(need), "by up to", round(float(need.max()), 2), "cm")
        size = np.linalg.norm(toward, axis=1, keepdims=True)
        size[d.part == 2] = 0    # but a shoe swells
        push = np.where(size > 1e-6, toward / np.maximum(size, 1e-6), ways) * need[:, None]
        for part, k in [(part, k) for part in range(3) for k in np.unique(wall)]:
            these = np.nonzero((d.part == part) & free & (wall == k))[0]
            much = np.nonzero(need[these])[0]
            if len(much):
                push[these] = drawn(rest[these], much, push[these][much], NEAR)
        d.q += push
        n, to = normals(d.q, d.cloth), around(d.q, edges) - d.q    # and in a fold it spreads along itself: a face pushed out alone is drawn out like a rag. Elsewhere that would warp the pattern
        d.q += .5 * (to - n * (to * n).sum(1, keepdims=True)) * spreads[:, None]
        d.q = soft(d.q, edges, 2, .5, ~crotch)    # pressed flat every time, or it crumples in front
        off = d.q - rest
        far = np.where((d.part == 1) & (rest[:, 2] < 25), 2.5, most)    # a cuff goes round a shoe that was made longer and wider
        d.q = rest + off * np.minimum(1, far / np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
    if cut is not None:    # the end of a sleeve goes as the sleeve does: let out point by point it flared like a frill
        sleeve = (d.part == 0) & (in_arm(d.wq, d.names) > .5) & np.array([brim.find(v)[2] < 4 for v in rest])
        d.q = rest + soft(d.q - rest, edges, 12, .5, ~sleeve)
    inner, outer = (1, 0) if len(d.under[1, 0]) >= len(d.under[0, 1]) else (0, 1)
    close = "narrow" in rig and outer == 0 and (d.kind == 0).any() and (d.kind == 1).any()

    def hem():
        low = (d.part == 0) & (rest[:, 2] < 115) & (abs(rest[:, 0]) < 24) & np.array([brim.find(v)[2] < 6 for v in rest])
        inner = (normals(d.q, d.cloth)[:, :2] * (d.q[:, :2] - (0, d.at["pelvis"].y))).sum(1) < 0
        at = d.q.copy()
        at[d.part != 0] += 1e4    # only the shirt goes along
        d.q[d.part == 0] = over_it(at, low, d.tree(d.q, d.kind == 1), 100., inner)[d.part == 0]
    if close:
        hem()
    hidden, deep = set(hidden.tolist()), .6 if "narrow" in rig else 2 * UNDER    # there faces are larger, and stick out between points that are under
    for pose in ("rest", "idle") if (d.kind == outer).any() else ():    # last of all what is under stays under, lying and standing
        q_, turned = d.bend(d.q, d.wq, d.moves[pose]), d.turned(d.wq, d.moves[pose])[:, :3, :3]
        over, beside = d.tree(q_, d.kind == outer), tree(q_[d.part == outer])
        for i in np.nonzero(d.part == inner)[0]:
            q, n, _, far = over.find_nearest(Vector(q_[i]))
            out = (Vector(q_[i]) - q).dot(n)
            if far >= 2:
                continue
            if i not in hidden and q_[i, 2] < min(x[0].z for x in beside.find_n(q, 30)) + .2:    # past the hem: it is seen, and stays
                continue
            if abs(out) > .8 * far and out > -deep:
                d.q[i] -= np.linalg.solve(turned[i], np.array(n)) * (out + deep)
    for _ in range(20):    # no face is left turned over against the cloth round it: the smallest spoils the light on all its neighbours
        n = np.cross(d.q[d.cloth[:, 1]] - d.q[d.cloth[:, 0]], d.q[d.cloth[:, 2]] - d.q[d.cloth[:, 0]])
        at = np.stack([np.bincount(d.cloth.ravel(), np.repeat(n[:, j], 3), len(d.q)) for j in range(3)], 1)
        at = (at + around(at, edges))[d.cloth].sum(1)
        wrong = np.unique(d.cloth[(n * at).sum(1) < .2 * np.linalg.norm(n, axis=1) * np.linalg.norm(at, axis=1)])
        wrong = wrong[inland[wrong] > 0]
        if not len(wrong):
            break
        d.q[wrong] += .7 * (around(d.q, edges) - d.q)[wrong]
    if close:
        hem()
    if cut is not None:    # nor does a face on the trunk lean out of the cloth round it, below an armpit where that was let out
        trunk = (inland > 0) & (d.part == 0) & (in_arm(d.wq, d.names) < .3) & (rest[:, 2] > 100) & (off_fold(rest, joints(rig)) > .8)
        for _ in range(12):
            n = np.cross(d.q[d.cloth[:, 1]] - d.q[d.cloth[:, 0]], d.q[d.cloth[:, 2]] - d.q[d.cloth[:, 0]])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            leans = (n * normals(d.q, d.cloth)[d.cloth].mean(1)).sum(1) < .94
            on = np.zeros(len(d.q), bool)
            on[d.cloth[leans]] = True
            on &= trunk
            if not on.any():
                break
            d.q[on] += .5 * (around(d.q, edges) - d.q)[on]
        print("WEAR leaning faces on the trunk:", int((leans & trunk[d.cloth].all(1)).sum()), "left")
    if "Still" in worn.data.attributes:
        still = noted(worn, "Still")[:, 0] > .5
        d.q[still] = rest[still]
    worn.data.vertices.foreach_set("co", d.q.astype(np.float32).ravel())
    worn.data.update()


def islands(n, e):
    """A number for each of n points, the same for all that the edges e join."""
    label = np.arange(n)
    while True:    # every point takes the smallest among its neighbours, until each island has one
        new = label.copy()
        np.minimum.at(new, e[:, 0], label[e[:, 1]])
        np.minimum.at(new, e[:, 1], label[e[:, 0]])
        new = new[new]
        if (new == label).all():
            return label
        label = new


def hidden_skin(rig, body, worn):
    """Which triangles of the skin nobody can see while this is worn: well under it, and far from where it ends."""
    d = Dressed(rig, body, worn, {}, edge=DEEP)
    ids, out = d.under["skin"], np.zeros(len(d.p), bool)
    ways = d.ways["rest"]
    out[ids] = covered(d.p[ids] - ways[ids] * .3, ways[ids], d.tree(d.q), 15.)
    if "narrow" in rig and d.open:    # an open person's is only left out while they are dressed, and nobody looks in so far
        out[ids] |= np.array([d.open.find(v)[2] > (INSIDE if v[2] < 138 else COLLAR) for v in d.p[ids]])
    if d.hangs.any():    # but no leg under a skirt
        return (d.closed(out, DEEP) & (d.p[:, 2] > d.split + 4))[d.skin].all(1)
    return d.closed(out, DEEP)[d.skin].all(1)    # what is left as an island far from any opening is under cloth too, though it may have come through: an armpit


def fit(rig, body, worn, moves=None, unseen=None, cut=None):
    """How many points of the skin under the clothes come out through them when the MetaHuman moves, and of clothes under others. moves: {pose: {bone: 4x4}} to count in
    those instead of the kit's own. unseen: the triangles that hidden_skin() found. cut: those that
    are left out while this is worn, as on an open person: they do not count. Returns {covered: points of skin, poses: {pose: {skin, clothes: points, seen: those of
    skin that are left when the unseen is cut away, deepest: cm, where: {bone: points of skin}}}, eye: {pose: what sight() finds}}."""
    d, out = Dressed(rig, body, worn, moves), {}
    left = np.unique(d.skin if unseen is None else d.skin[~unseen])
    if cut is not None:
        d.away, d.gone = cut, lost(d, cut)
    for pose in d.moves:
        hits = d.look(pose)
        skin, rest = [h for h in hits.pop("skin", []) if not d.gone[h[0]] and not (cut is not None and pose == "reach" and d.p[h[0], 2] > 140)], [h for x in hits.values() for h in x]
        bones, count = np.unique(np.array(d.names)[d.wp[[h[0] for h in skin]].argmax(1)] if skin else np.array([], str), return_counts=True)
        out[pose] = dict(skin=len(skin), seen=int(np.isin([h[0] for h in skin], left).sum()), clothes=len(rest), deepest=round(max([h[2] for h in skin + rest], default=0), 2), where={str(bones[i]): int(count[i]) for i in np.argsort(-count)[:6]})
    eye = {pose: {k: dict(cm2=float(much), at=where) for k, (much, where) in d.sight(pose, fold=pose == "idle").items()} for pose in d.moves}
    return dict(eye=eye, covered=len(d.under["skin"]), covered_clothes=sum(len(v) for k, v in d.under.items() if k != "skin"), poses=out)
