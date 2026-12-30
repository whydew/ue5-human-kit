"""An open head on the body body.py made: ICT-FaceKit's (ict.py), bent on to a source to take its skin, then made into somebody else.

The source is a head from Sketchfab or MakeHuman's own with one of its skins. Its hair, cloth, painted eyes and painted light stay behind. The head is sewn to the body
at the shoulders, takes the body's colour there and gives the body its own everywhere else.

Run by human.py: blender -b --factory-startup -P face.py -- <assets folder> <out folder> <person file>
Reads <out>/<who>_body.blend. Writes <who>.blend; <who>.fbx (skin and head, with the expressions as morph targets) and <who>_outfit.fbx (clothes and shoes); <who>_face.npz, which
hair.py grows from; with HUMAN_WHOLE set also <who>_whole.fbx, both in one, for Unreal before 5.9; and the pictures <who>_{face,back,mouth,teeth}_{colour,normal,masks}.png, <who>_{eye,lash,shade}_colour.png. masks: roughness, how far light goes in, shade.
"""
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(line_buffering=True)
import ict
import likeness
import paint
import person
import sources
import wear
from ict import FACE, SKIN
from mesh import alone, corners, corners_of, covered, edges, export, limit, nearest, pieces, pixels, places, point_colour, put, soft, tree_from, triangles
from raster import blur, draw, noise, sample, spread

FOLDER, OUT, FILE = sys.argv[sys.argv.index("--") + 1:]
WHO, SPEC = person.load(FILE)
LOOK, TONE = SPEC["face"], SPEC["complexion"]
EYES = person.EYES
BEGAN = time.time()
ease = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
grey = lambda a: a @ np.array((.2126, .7152, .0722), np.float32)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def told(*words):
    print(f"[{time.time() - BEGAN:.0f} s]", *words)


# --- The source ---------------------------------------------------------------------------------------------------------------------------

class Source:
    """Somebody to copy the skin from, their pupils where this person's are. o: the mesh, its picture's layer called "src"; hairy: 0 to 1 a point, what is no skin."""

    def __init__(self, o, pupils, folder, hairy=None, painted=False, dressed=False):
        self.o, self.painted, self.dressed, self.pictures = o, painted, dressed, folder
        p = places(o).astype(float)
        k = 2 * LOOK["apart"] / np.linalg.norm(pupils[0] - pupils[1])
        self.at = (p - (pupils[0] + pupils[1]) / 2) * k + EYES
        put(o, self.at)
        o.data.shade_smooth()
        self.hairy = np.zeros(len(p)) if hairy is None else hairy(self) if callable(hairy) else hairy
        self.tris = triangles(o)[0]
        n = np.empty(len(p) * 3, np.float32)
        o.data.vertices.foreach_get("normal", n)
        self.normals = n.reshape(-1, 3)
        told("SOURCE", o.name, len(p), "points, scaled by", round(k, 4), "eyes painted on" if painted else "eyes of its own")

    def picture(self, *kinds):
        """The largest of its pictures of that kind that belongs to the skin."""
        return next((pixels(self.pictures[k]) for k in kinds if k in self.pictures), None)


def pictures_of(folder, material):
    """The files of one material of a gltf, by what they are for."""
    import json
    g = json.load(open(os.path.join(folder, "scene.gltf"), encoding="utf-8"))
    m = next((m for m in g["materials"] if m.get("name") == material), g["materials"][0])
    pbr = m.get("pbrMetallicRoughness", {})
    out = {}
    for kind, t in (("colour", pbr.get("baseColorTexture")), ("rough", pbr.get("metallicRoughnessTexture")), ("normal", m.get("normalTexture"))):
        if t:
            path = os.path.join(folder, g["images"][g["textures"][t["index"]]["source"]]["uri"])
            if os.path.realpath(path).startswith(os.path.realpath(folder) + os.sep):
                out[kind] = path
    if "colour" not in out:
        raise SystemExit(f"STOP: the skin of this source has no colour picture. Pick another model")
    return out


def from_sketchfab(folder, marks):
    if marks:    # a whole figure, stood upright by its marks
        src = sources.load(folder, marks["turn"])
        tree = tree_from(src)

        def ahead(px, pz):
            hit = tree.ray_cast(Vector(((px - 500) * sources.STEP, -1, 1.62 + (500 - pz) * sources.STEP)), Vector((0, 1, 0)))[0]
            if hit is None:
                raise SystemExit(f"STOP: the eye at {px, pz} is not on the face: read it off marks_front.jpg again")
            return np.array(hit)
        pupils = np.array([ahead(*m) for m in marks["eyes"]])
        pupils = pupils[np.argsort(-pupils[:, 0])]

        def hairy(s):
            c = point_colour(src, os.path.join(folder, "textures"))
            top, sat = c.max(1), (c.max(1) - c.min(1)) / np.maximum(c.max(1), .01)
            x, y, z = s.at.T
            out = np.zeros(len(x), bool)
            for k in ("hairy", "waste"):
                if k in marks:
                    out |= marks[k](top, sat, x, y, z)
            face = (np.abs(x) < .058) & (y < -.05) & (z < EYES[2] + .03) & (z > EYES[2] - .09)    # brows and lashes stay with the skin
            return soft(1. * (out & ~(face & (z > EYES[2] - .012))), edges(src), 2)
        pic = next(os.path.join(folder, "textures", f) for f in sorted(os.listdir(os.path.join(folder, "textures"))) if "baseColor" in f)
        found = {k: next((os.path.join(folder, "textures", f) for f in sorted(os.listdir(os.path.join(folder, "textures"))) if w in f), None) for k, w in (("rough", "metallicRoughness"), ("normal", "normal"))}
        return Source(src, pupils, dict(colour=pic, **{k: v for k, v in found.items() if v}), hairy, painted=True, dressed=True)
    was = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(folder, "scene.gltf"))
    bpy.context.view_layer.update()
    new = set(bpy.data.objects) - was
    found = [o for o in new if o.type == "MESH"]
    for o in found:
        o.data.transform(o.matrix_world)
    for o in found:
        o.parent = None
        o.matrix_world = Matrix()
    pupils = sources.own_eyes(found)
    if pupils is None:
        raise SystemExit("STOP: this source has no eyes of its own to go by. Give the file marks: turn, and eyes read off marks_front.jpg")
    src = max(found, key=lambda o: np.prod(np.ptp(places(o), axis=0)))
    material = src.data.materials[0].name if src.data.materials else ""
    for o in new - {src}:
        bpy.data.objects.remove(o)
    while len(src.data.uv_layers) > 1:
        src.data.uv_layers.remove(src.data.uv_layers[1])
    src.data.uv_layers[0].name = "src"
    return Source(src, pupils, pictures_of(folder, material))


def from_makehuman(skin):
    """MakeHuman's own head as it comes, before any of its sliders: its skins are painted for it."""
    base = next(iter(glob.glob(os.path.join(FOLDER, "blender", "extensions", "*", "mpfb", "data", "3dobjs", "base.obj"))), None)
    if not base:
        raise SystemExit("STOP: MakeHuman's base mesh is not there. Run human.py init again")
    v, vt, F, FT, name = [], [], [], [], ""
    with open(base, encoding="utf-8") as f:
        for l in f:
            if l.startswith("v "):
                v.append([float(x) for x in l.split()[1:4]])
            elif l.startswith("vt "):
                vt.append([float(x) for x in l.split()[1:3]])
            elif l.startswith("g "):
                name = l.split()[1]
            elif l.startswith("f ") and name == "body":
                c = [x.split("/") for x in l.split()[1:]]
                F.append([int(x[0]) - 1 for x in c])
                FT.append([int(x[1]) - 1 for x in c])
    v = np.array(v)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1) * .1    # decimetres, y up
    eyes = v[14598:14670], v[14670:14742]
    pupils = np.array([((q[:, 0].min() + q[:, 0].max()) / 2, q[:, 1].min(), (q[:, 2].min() + q[:, 2].max()) / 2) for q in eyes])
    pupils = pupils[np.argsort(-pupils[:, 0])]
    low = pupils[0, 2] - .26
    keep = [i for i, f in enumerate(F) if v[f][:, 2].min() > low]
    used, back = np.unique(np.concatenate([F[i] for i in keep]), return_inverse=True)
    me = bpy.data.meshes.new("makehuman")
    n = [len(F[i]) for i in keep]
    me.from_pydata(v[used].tolist(), [], [list(map(int, q)) for q in np.split(back, np.cumsum(n)[:-1])])
    me.uv_layers.new(name="src").data.foreach_set("uv", np.array(vt, np.float32)[np.concatenate([FT[i] for i in keep])].ravel())
    o = bpy.data.objects.new("makehuman", me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new("s", "SUBSURF")
    m.levels, m.uv_smooth = 1, "PRESERVE_BOUNDARIES"
    alone(o)
    bpy.ops.object.modifier_apply(modifier="s")
    picture = next(iter(sorted(glob.glob(os.path.join(FOLDER, "packs", skin, "*diffuse*.png")))), None)
    if not picture:
        raise SystemExit(f"STOP: no picture in packs/{skin}")
    return Source(o, pupils, dict(colour=picture), painted=True)


def the_source():
    if "source" in SPEC:
        return from_sketchfab(os.path.join(FOLDER, "sources", SPEC["source"]), SPEC["marks"])
    return from_makehuman(SPEC["skin"])


# --- The head, bent on to the source ------------------------------------------------------------------------------------------------------

KIT = ict.load(os.path.join(FOLDER, "ict", ict.FILE))
V, I, E, F, UV, SLOT = (KIT[k] for k in ("V", "I", "E", "F", "UV", "slot"))
V = V.astype(float)
N, SLOTS = len(V), KIT["slots"]
MARK = V[KIT["marks"]]    # the 68 places of a face, on the plain head
of = lambda *names: np.unique(np.concatenate([F[SLOT == SLOTS.index(n)].ravel() for n in names]))
points_of = lambda *names: (lambda v: v[v >= SKIN])(of(*names))
TRI = np.concatenate([F[:, :3], F[F[:, 3] >= 0][:, [0, 2, 3]]])
TRI_SLOT = np.concatenate([SLOT, SLOT[F[:, 3] >= 0]])
SKIN_TRI = TRI[TRI_SLOT < 2].astype(np.int32)
NET = np.unique(np.sort(np.concatenate([SKIN_TRI[:, [0, 1]], SKIN_TRI[:, [1, 2]], SKIN_TRI[:, [2, 0]]]), 1), axis=0)    # its edges


def balls(p):
    """The two eyeballs, left then right: the points of each, its middle and its radius."""
    out = []
    for sign in (1, -1):
        own = of("eye")
        own = own[V[own, 0] * sign > 0]
        q = p[own]
        c = np.linalg.lstsq(np.concatenate([2 * q, np.ones((len(q), 1))], 1), (q ** 2).sum(1), rcond=None)[0]
        shell = of("cornea")
        out.append((np.concatenate([own, shell[V[shell, 0] * sign > 0]]), c[:3], math.sqrt(c[3] + (c[:3] ** 2).sum())))
    return out


EYE_AT = np.zeros((N, 2))
EYE_AT[F[SLOT == SLOTS.index("eye")][F[SLOT == SLOTS.index("eye")] >= 0]] = UV[SLOT == SLOTS.index("eye")][F[SLOT == SLOTS.index("eye")] >= 0]
PUPILS = [[i for i in of("eye") if V[i, 0] * sign > 0 and np.hypot(*(EYE_AT[i] - .5)) < .095] for sign in (1, -1)]    # the points round each, in the middle of its sheet


def pupils_of(p):
    return np.array([p[own].mean(0) for own in PUPILS])


def normals(p):
    n = np.zeros((SKIN, 3))
    c = np.cross(p[SKIN_TRI[:, 1]] - p[SKIN_TRI[:, 0]], p[SKIN_TRI[:, 2]] - p[SKIN_TRI[:, 0]])
    for j in range(3):
        for k in range(3):
            n[:, k] += np.bincount(SKIN_TRI[:, j], c[:, k], SKIN)
    return unit(n)


def bent(at, tris, normal, hairy, want, use, turns=40):
    """Size, place, turn and the 100 shapes of a face that lay the plain head on a surface: point to plane, the pupils held. want: where they go, or None."""
    pupils = pupils_of(V)
    pupil_moves = np.stack([pupils_of(I[k]) for k in range(100)])
    w, R = np.zeros(100), np.eye(3)
    s, t = 1., np.zeros(3)
    if want is not None:
        s = np.linalg.norm(want[0] - want[1]) / np.linalg.norm(pupils[0] - pupils[1])
        t = want.mean(0) - s * pupils.mean(0)
    at = at.astype(np.float32)
    for turn in range(turns):
        p = V[:SKIN] + np.tensordot(w, I[:, :SKIN], 1)
        q = s * p @ R.T + t
        n = normals(q)[use]
        q = q[use]
        tri, b, off = nearest(at, tris, q.astype(np.float32))
        goal, nn, hair = ((x[tris[tri]] * b.reshape(len(b), 3, *[1] * (x.ndim - 1))).sum(1) for x in (at, normal, hairy))
        far = np.interp(turn, (0, .6 * turns), (.02, .005))
        ok = ((n * nn).sum(1) > .6) & (off < far) & (hair < .3)
        much = ok * (1 - (off / far) ** 2)
        J = np.concatenate([np.einsum("kvi,vi->vk", s * (I[:, use] @ R.T), nn), np.cross(q, nn), nn, ((q - t) * nn).sum(1)[:, None] / s], 1)
        A, g = (J * much[:, None]).T @ J, (J * much[:, None]).T @ ((goal - q) * nn).sum(1)
        for k in range(2) if want is not None else ():
            here = s * R @ (pupils[k] + w @ pupil_moves[:, k]) + t
            for ax in range(3):
                j = np.zeros(107)
                j[:100] = s * (pupil_moves[:, k] @ R.T)[:, ax]
                j[100:103], j[103 + ax], j[106] = np.cross(here, np.eye(3)[ax]), 1, (here - t)[ax] / s
                hold = 40 if ax == 1 else 400
                A += hold * np.outer(j, j)
                g += hold * j * (want[k, ax] - here[ax])
        stiff = np.interp(turn, (0, .6 * turns), (3e-3, 2e-4)) * len(use) / FACE
        A[np.arange(100), np.arange(100)] += stiff
        g[:100] -= stiff * w
        d = np.linalg.solve(A + 1e-9 * np.eye(107), g)
        w = np.clip(w + d[:100], -3, 3)
        a = d[100:103]
        angle = np.linalg.norm(a)
        x, y, z = a / max(angle, 1e-12)
        X = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
        turned = np.eye(3) + math.sin(angle) * X + (1 - math.cos(angle)) * X @ X
        R, t, s = turned @ R, turned @ t + d[103:106], s + d[106]
    print("BENT", f"{1000 * np.median(off[ok]):.2f} mm off, {ok.sum()} points used, scale {s:.3f}, strongest shape {np.abs(w).max():.2f}, turned {np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))):.1f} degrees")
    return w, s, R, t


def laid(p, src):
    """The rest of the way: pulled smoothly on to the source itself."""
    p = p.copy()
    calm = soft(1. * (np.arange(SKIN) < 6706), NET, 25)    # the narrow face, not ears and neck
    rim = np.linalg.norm(V[:SKIN, None] - MARK[36:48][None], axis=2).min(1)
    calm *= ease(.011, .022, rim)    # lids belong to the eyes
    for _ in range(6):
        tri, b, off = nearest(src.at.astype(np.float32), src.tris, p[:SKIN].astype(np.float32))
        goal, nn, hair = ((x[src.tris[tri]] * b.reshape(len(b), 3, *[1] * (x.ndim - 1))).sum(1) for x in (src.at, src.normals, src.hairy))
        ok = ((normals(p) * nn).sum(1) > .5) & (off < .008) & (hair < .3)
        p[:SKIN] += soft(np.where(ok[:, None], goal - p[:SKIN], 0) * calm[:, None], NET, 12)
    print("LAID", f"{1000 * off[ok].mean():.2f} mm off")
    return p


# --- Somebody else ------------------------------------------------------------------------------------------------------------------------

def hollows(p):
    """How far each point of the skin lies in a hollow, 0 to 1: how much of what it looks at, close by, is skin again."""
    n = normals(p)
    tree = BVHTree.FromPolygons([Vector(v) for v in p[:SKIN]], SKIN_TRI.tolist())
    a = unit(np.cross(n, np.where(np.abs(n[:, 2:]) < .9, (0, 0, 1.), (1., 0, 0))))
    b = np.cross(n, a)
    ways = [(0, 0)] + [(tilt, turn + tilt) for tilt in (.55, 1.0) for turn in np.arange(6) * math.tau / 6]
    hit = np.zeros(SKIN)
    for tilt, turn in ways:
        d = n * math.cos(tilt) + (a * math.cos(turn) + b * math.sin(turn)) * math.sin(tilt)
        hit += [tree.ray_cast(Vector(o), Vector(w), .020)[0] is not None for o, w in zip(p[:SKIN] + n * .0004, d)]
    return soft(hit / len(ways), NET, 1)


def features(p):
    """What the file asks for by name, in millimetres, as moves of every point near it. Measured on the plain head, so that a nose is a nose on everybody."""
    x, y, z = V.T
    out, side, side_x = np.zeros_like(V), np.sign(x), np.abs(x)
    spot = lambda i, wide: np.exp(-(((np.stack([side_x, y, z], 1) - MARK[i] * (np.sign(MARK[i][0]) or 1, 1, 1)) / np.array(wide)) ** 2).sum(1))
    tip, mouth, jaw, brow = MARK[30], MARK[[48, 54]].mean(0), MARK[12], MARK[24]
    say = lambda k: LOOK.get(k, 0) * .001
    out[:, 0] += side * say("nose_width") * .5 * spot(35, (.010, .016, .012)) * 1.4
    low = np.exp(-((z - tip[2] + .006) / .012) ** 2) * ease(-.095, -.112, y) * ease(.024, .010, side_x)
    out[:, 2] -= say("nose_length") * low
    out[:, 1] -= say("nose_bridge") * np.exp(-((z - MARK[28][2]) / .014) ** 2) * ease(.016, .003, side_x) * ease(-.085, -.105, y)
    lips = np.exp(-((z - mouth[2]) / .013) ** 2) * ease(-.080, -.095, y)
    out[:, 0] += x / MARK[54][0] * say("mouth_width") * .5 * lips * ease(.045, .028, side_x)
    full = ease(.030, .018, side_x) * ease(-.085, -.100, y)
    out[:, 1] -= say("lips") * .6 * full * np.exp(-((z - mouth[2]) / .008) ** 2)
    out[:, 2] += say("lips") * .5 * full * (np.exp(-((z - MARK[51][2]) / .005) ** 2) - np.exp(-((z - MARK[57][2]) / .006) ** 2))
    out[:, 0] += side * say("jaw_width") * .5 * spot(12, (.030, .035, .028)) * 1.2
    out[:, 1] -= say("chin") * spot(8, (.020, .022, .016))
    out[:, 0] += side * say("cheekbones") * .5 * np.exp(-(((side_x - .058) / .018) ** 2 + ((y + .070) / .03) ** 2 + ((z - .010) / .016) ** 2))
    fat = np.exp(-(((side_x - .045) / .018) ** 2 + ((y + .075) / .03) ** 2 + ((z + .025) / .022) ** 2))
    out += (np.stack([side * .7, 0 * x - .7, 0 * x], 1) * (say("cheeks") * fat)[:, None])
    out[:, 1] -= say("brow") * np.exp(-((z - brow[2]) / .010) ** 2) * ease(.060, .035, side_x) * ease(-.070, -.090, y)
    ear = ease(.070, .080, side_x) * ease(-.050, -.040, y) * np.exp(-((z - .020) / .045) ** 2)
    out[:, 0] += side * say("ears") * ear
    if LOOK.get("eye_size"):    # the lids open wider, over the same eyes
        up = z - MARK[42:48, 2].mean()
        out[:, 2] += np.sign(up) * say("eye_size") * .5 * np.exp(-((side_x - .0315) / .011) ** 2 - ((np.abs(up) - .004) / .006) ** 2) * ease(-.075, -.085, y)
    return out


def bound(p_skin, moved):
    """What lashes, tear line, mouth and teeth do when the skin beside them has been moved: moved per skin point."""
    out = np.zeros((N, 3))
    out[:SKIN] = moved
    own = points_of("lash", "wet", "shade")
    face_tri = SKIN_TRI[(SKIN_TRI < FACE).all(1)]
    tri, b, _ = nearest(V.astype(np.float32), face_tri, V[ROOT[own]].astype(np.float32))
    out[own] = (moved[face_tri[tri]] * b[..., None]).sum(1)
    lip = np.linalg.norm(V[:FACE, None] - MARK[60:68][None], axis=2).min(1) < .006
    whole = moved[:FACE][lip].mean(0)
    mouth = points_of("mouth")
    tri, b, off = nearest(V.astype(np.float32), face_tri, V[mouth].astype(np.float32))
    close = ease(.012, .001, off)[:, None]
    out[mouth] = (moved[face_tri[tri]] * b[..., None]).sum(1) * close + whole * (1 - close)
    out[points_of("teeth")] = whole
    return out


def lash_roots():
    """For every point its own number, for a lash's the point of its strip where it leaves the lid; and how far out along the lash each one is, 0 to 1."""
    root, along = np.arange(N), np.zeros(N)
    f, uv = F[SLOT == SLOTS.index("lash")], UV[SLOT == SLOTS.index("lash")]
    at = np.zeros((N, 2))
    at[f[f >= 0]] = uv[f >= 0]
    own = of("lash")
    strip = np.floor((at[own, 1] - .001) / (1 / 6)).astype(int) * 2 + (at[own, 0] > .5)
    for k in np.unique(strip):
        mine = own[strip == k]
        high, low = at[mine, 1].max(), at[mine, 1].min()
        first = mine[at[mine, 1] > high - .002]
        root[mine] = first[np.abs(at[mine, 0][:, None] - at[first, 0][None]).argmin(1)]
        along[mine] = (high - at[mine, 1]) / (high - low)
    return root, along


ROOT, ALONG = lash_roots()


def gripped(p):
    """The eyeballs set so that the lids just touch them, wherever the lids have gone."""
    for (own, c, r), marks in zip(balls(p), (MARK[42:48], MARK[36:42])):
        edge = np.nonzero(np.linalg.norm(V[:FACE, None] - marks[None], axis=2).min(1) < .0035)[0]
        gap = np.linalg.norm(p[edge] - c, axis=1) - r
        shift = np.percentile(gap, 12) - .0002
        p[own, 1] -= np.clip(shift, -.003, .003)
        print("EYE", "gap to the lids", f"{1000 * np.percentile(gap, 12):.2f} mm, moved by {1000 * shift:.2f}", "middle", c.round(4), "radius", round(r, 4))
    return p


def somebody(w, s, R, t, laid_at, like):
    """The finished shape: the plain head with other shapes, a little of the source's, a little of the body's own look, and no two sides alike."""
    rng = np.random.default_rng(LOOK["seed"])
    own, body = LOOK["own"], 0 if like is None else LOOK["like_body"]
    loose = rng.normal(size=100) * np.concatenate([np.full(20, .85), np.full(80, .5)]) * (1 if like is None else .8)
    mix = np.clip(w * own + loose * (1 - .5 * own) + (0 if like is None else like * body), -2.2, 2.2)
    place = lambda q: s * q @ R.T + t
    p = place(V + np.tensordot(mix, I, 1))
    kept = (laid_at - place(V + np.tensordot(w, I, 1)))[:SKIN] * own
    about = ease(.034, .020, np.linalg.norm(V[:SKIN, None] - MARK[36:48][None], axis=2).min(1))[:, None]    # round the eyes only its broad shape: the skin over a lid lies in folds, which a rough pull lays one over the other
    kept = kept * (1 - about) + soft(kept, NET, 60) * about
    kept += features(p)[:SKIN] * s @ R.T
    q = V[:SKIN]
    wave = np.stack([noise(q + (k, 0, 0), .07, 40 + LOOK["seed"] % 1000 + k, 2) - noise(q * (-1, 1, 1) + (k, 0, 0), .07, 40 + LOOK["seed"] % 1000 + k, 2) for k in range(3)], 1)
    kept += wave * .0045 * LOOK["uneven"] * ease(-.14, -.09, q[:, 2])[:, None]
    p += bound(q, kept)
    lash = of("lash")
    upper = V[ROOT[lash], 2] > MARK[42:48, 2].mean() - .0005
    outer = ease(.036, .046, np.abs(V[ROOT[lash], 0]))
    p[lash] = p[ROOT[lash]] + (p[lash] - p[ROOT[lash]]) * (np.where(upper, .80, .55) * (1 - .35 * outer))[:, None]
    p += EYES + (0, 0, 0) - pupils_of(p).mean(0)
    return gripped(rested(bitten(p), s, R))


def painted(seen):
    """The colour skin has to be painted to look like this in a photograph, where light and film make it paler: measured on seven people of the kit, dark to fair, in Unreal's daylight."""
    return np.exp(np.log(np.maximum(seen, 1e-3)) * (1.66, 1.53, 1.55) + (.23, -.06, -.06))


class Pictured:
    """Somebody by their pictures: the shape that lies on the points found there, where each picture was taken from, and its colours."""

    def __init__(self):
        with open(os.path.join(OUT, WHO + "_pictures.json"), encoding="utf-8") as f:
            self.read = {k: v for k, v in json.load(f).items() if not k.startswith("body")}
        self.order = [k for k in ("front", "three", "side") if k in self.read]
        pics = [self.read[k] for k in self.order]
        self.fit = likeness.Fit(KIT, SKIN)
        try:
            self.fit.solve(pics)
        except ValueError as e:
            raise SystemExit(f"STOP: {e}")
        e = dict(zip((KIT["names"][i] for i in self.fit.free), self.fit.e))
        lids = [KIT["names"].index(n + k) for n in ("eyeBlink_", "eyeSquint_", "eyeWide_") for k in "LR"]    # how open their eyes are is theirs; a smile is only the picture's
        self.shut = e["eyeBlink_L"], e["eyeBlink_R"]
        self.shape = V + np.tensordot(self.fit.w, I, 1) + sum(e[KIT["names"][i]] * E[i] for i in lids)
        self.rest = self.fit.rest(pics)
        for k, (mid, worst) in zip(self.order, self.fit.off(pics, self.fit.shape() + bound(V[:SKIN], self.rest))):
            print("LIKE", f"{k}: the points lie {mid:.1f} mm apart, nine tenths of them less than {worst:.1f}; seen from {self.fit.views[self.order.index(k)].far} m, turned {likeness.yaw_of(self.fit.views[self.order.index(k)].R):.0f} degrees")
        self.skin, self.lips = (np.array(self.read["front"][k]) for k in ("skin", "lips"))
        self.paint, self.lip_paint = painted(self.skin), painted(self.lips)

    def seen_at(self):
        """For every point, where the front picture shows it (0 to 1, v up) and how squarely."""
        q, view, (w, h) = self.fit.shape(), self.fit.views[0], self.read["front"]["size"]
        xy, _ = view(q)
        square = np.zeros(N)
        square[:SKIN] = -(normals(q) @ view.R.T)[:, 1]
        return np.stack([xy[:, 0] / w, 1 - xy[:, 1] / h, square], 1)

    def make_up(self):
        """The front picture as colours against the skin of its cheeks, slow ones only: rouge and shadow, not pores and light."""
        a = pixels(SPEC["pictures"]["front"])[..., :3]
        at = np.array(self.read["front"]["points"])
        return blur(paint.to_light(a) / np.maximum(self.skin, 1e-3), max(1, int(.012 * np.linalg.norm(at[10] - at[152])))).astype(np.float32)


def as_pictured(like):
    """The finished shape of somebody who has pictures. Their size cannot be told from one: half of it is what their pupils say, half the plain head's."""
    s = 2 * LOOK["apart"] / math.sqrt(np.linalg.norm(np.subtract(*pupils_of(like.shape))) * np.linalg.norm(np.subtract(*pupils_of(V))))
    p = s * like.shape
    kept = like.rest * s + features(p)[:SKIN] * s
    p += bound(V[:SKIN], kept)
    shift = EYES - pupils_of(p).mean(0)
    p += shift
    like.place = s, shift
    p = gripped(rested(bitten(p), s, np.eye(3)))
    for side in (0, 1):
        REST[side] = min(.5, REST[side] + float(like.shut[side]))
    return p, s, np.eye(3)


def drawn_beside(like, p):
    """The finished head, still bald, drawn through the front picture's own camera, and that camera for whoever photographs them later."""
    s, shift = like.place
    view, (w, h) = like.fit.views[0], like.read["front"]["size"]
    with open(os.path.join(OUT, WHO + "_likeness.json"), "w") as f:    # metres in the finished person's own space
        json.dump(dict(view.dict(), scale=view.scale / s, far=view.far * s, middle=shift.tolist(), size=[w, h]), f)
    k = min(1, 1600 / max(w, h))
    size = int(w * k), int(h * k)
    xy, near = view((p - shift) / s)
    xy = np.stack([xy[:, 0] * k, (h - xy[:, 1]) * k], 1)
    quad = F[:, 3] >= 0
    uv = np.concatenate([UV[:, :3], UV[quad][:, [0, 2, 3]]])
    show = np.isin(TRI_SLOT, [SLOTS.index(n) for n in ("face", "back", "mouth", "teeth", "eye")])
    corner = TRI[show].ravel()
    n = np.zeros((N, 3))
    n[:, 1] = -1
    n[:SKIN] = normals(p)
    values = np.concatenate([uv[show].reshape(-1, 2), np.repeat(TRI_SLOT[show], 3)[:, None], n[corner]], 1).astype(np.float32)
    got, seen = draw(xy[corner].astype(np.float32), np.arange(len(corner)).reshape(-1, 3), size, values, near[corner].astype(np.float32))
    out = np.full((size[1], size[0], 3), .62, np.float32)
    slot = np.round(got[..., 2]).astype(int)
    bright = .78 + .22 * np.clip(got[..., 3:6] @ np.array((0, -.95, .3), np.float32), 0, 1)
    for name in ("face", "back", "mouth", "teeth", "eye"):
        on = seen & (slot == SLOTS.index(name))
        out[on] = sample(pixels(os.path.join(OUT, f"{WHO}_{name}_colour.png"))[..., :3], got[on][:, :2] % 1) * bright[on][:, None]
    paint.save(OUT, WHO + "_beside", out)


def of_the_jaw():
    """0 what belongs to the skull, 1 to the lower jaw, for every point."""
    far = np.linalg.norm(E[KIT["names"].index("jawOpen")], axis=1)
    return np.clip(far / far[of("teeth")].max() * 1.5, 0, 1)


JAW = of_the_jaw()


def bitten(p):
    """Teeth set by the lips, which are everybody's own: the upper ones reach a little below the line between them, the lower ones stay behind the lower lip, or in speech only those would show."""
    teeth, mouth = of("teeth"), points_of("mouth")
    down = JAW
    front = teeth[(np.abs(V[teeth, 0]) < .009) & (V[teeth, 1] < -.095)]
    over, under = front[down[front] < .3], front[down[front] > .6]
    lip, lower = p[KIT["marks"][62]], p[KIT["marks"][66]]
    rise = lip[2] - .0030 - p[over, 2].min(), lower[2] - .0030 - p[under, 2].max()
    ahead = -np.clip(p[over, 1].min() - lip[1] - .0040, 0, .003)
    face_tri = SKIN_TRI[(SKIN_TRI < FACE).all(1)]
    off = nearest(V.astype(np.float32), face_tri, V[mouth].astype(np.float32))[2]
    for own, much in ((teeth, 1), (mouth, ease(.001, .010, off))):
        k = down[own]
        p[own] += np.stack([0 * k, 0 * k + ahead, rise[0] * (1 - k) + rise[1] * k], 1) * np.reshape(much, (-1, 1) if np.ndim(much) else ())
    print("TEETH", f"upper {1000 * rise[0]:+.1f} mm, lower {1000 * rise[1]:+.1f}, {-1000 * ahead:.1f} forward")
    return p


REST = [0., 0.]    # how far each upper lid is let down already, as a share of its blink


def rested(p, s, R):
    """Lids as they are at rest: the upper one covers the top of the iris, the lower one touches it below. More white than that is a stare. By parts of the kit's own blink and squint."""
    names, pupils = KIT["names"], pupils_of(p)
    for side, k in enumerate("LR"):
        ring = KIT["marks"][42:48] if k == "L" else KIT["marks"][36:42]
        high, low = ring[np.argsort(-V[ring, 2])[:2]], ring[np.argsort(V[ring, 2])[:2]]
        blink, squint = (s * E[names.index(n + k)] @ R.T for n in ("eyeBlink_", "eyeSquint_"))
        above, below = p[high, 2].mean() - pupils[side, 2], pupils[side, 2] - p[low, 2].mean()
        want = np.array((max(0, above - .0029), max(0, below - .0049)))
        A = np.array(((-blink[high, 2].mean(), -squint[high, 2].mean()), (blink[low, 2].mean(), squint[low, 2].mean())))
        much = np.clip(np.linalg.lstsq(A, want, rcond=None)[0], 0, (.30, 1.)) if want.any() else np.zeros(2)
        p = p + much[0] * blink + much[1] * squint
        REST[side] = float(much[0])
        print("LIDS", k, f"{1000 * above:.1f} mm above the pupil and {1000 * below:.1f} below, now {1000 * (p[high, 2].mean() - pupils[side, 2]):.1f} and {1000 * (pupils[side, 2] - p[low, 2].mean()):.1f}")
    return p


def like_their_body(at, tris):
    """The shapes that come nearest to the head MakeHuman gave this body: its age, sex and descent."""
    high = at[:, 2] > 1.54
    keep = high[tris].all(1)
    if keep.sum() < 500:
        return None
    n = np.zeros_like(at)
    c = np.cross(at[tris[:, 1]] - at[tris[:, 0]], at[tris[:, 2]] - at[tris[:, 0]])
    for j in range(3):
        np.add.at(n, tris[:, j], c)
    want = MAKEHUMAN_EYES(at)
    w, *_ = bent(at, tris[keep].astype(np.int32), unit(n), np.zeros(len(at)), want, np.arange(0, 6706, 2), 22)
    return np.clip(w, -2, 2)


def MAKEHUMAN_EYES(at):
    """Where the pupils of the body's old head were: the deepest lids are at their height; it stands with its eyes a little below ours."""
    front = at[(np.abs(at[:, 0]) < .004) & (at[:, 2] > 1.58) & (at[:, 2] < 1.70)]
    tip = front[front[:, 1].argmin()]
    return np.array([(sign * .0315, tip[1] + .036, tip[2] + .034) for sign in (1, -1)])


# --- The body it goes on ------------------------------------------------------------------------------------------------------------------

def the_body():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, WHO + "_body.blend"))
    her, skeleton = bpy.data.objects[WHO], bpy.data.objects["root"]
    for o in [o for o in bpy.data.objects if o not in (her, skeleton)]:
        bpy.data.objects.remove(o)
    return her, skeleton


def rim_of(tris, count):
    """The points along the open edge of a mesh, in order round it; the longest edge if there are more."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    one, many = np.unique(e, axis=0, return_counts=True)
    beside = {}
    for a, b in one[many == 1]:
        beside.setdefault(int(a), []).append(int(b))
        beside.setdefault(int(b), []).append(int(a))
    loops, left = [], set(beside)
    while left:
        at = min(left)
        loop = [at]
        left.discard(at)
        while True:
            at = next((b for b in beside[at] if b in left), None)
            if at is None:
                break
            loop.append(at)
            left.discard(at)
        loops.append(loop)
    return loops


def sloped(p, at, skins, rim):
    """A neck that runs into its shoulders. MakeHuman's stand level, and the neck stood on them like a post with a ring at its foot. From a place deep in the chest every direction meets the skin
    once: so its outline is measured, a curve is drawn from the neck to the shoulder, long at the sides, where the muscle lies that carries the arms, short at the throat, and everything is moved
    along these directions, head, body and clothes alike. Nothing tears, and a collar lies as it lay. at: all points of the body and what it wears. Gives both anew."""
    head, build = p[:SKIN], SPEC["body"]
    points = np.concatenate([head, at])
    chin = np.interp(V[:SKIN, 1], (-.075, -.045, .015), (-.096, -.068, -.017))    # on the plain head: above it are jaw, ears and the back of the head, which stay as they are
    only_neck = V[:SKIN, 2] < chin
    tri, b, off = nearest(head.astype(np.float32), SKIN_TRI, at[skins].mean(1).astype(np.float32))
    inner = (b * ~np.isin(SKIN_TRI[tri], rim)).sum(1) > .02    # over it lies the head, not just its edge
    stays = ~(inner & (off < .05)) & (at[skins][:, :, 2] < 1.55).all(1)    # of the body: neither the old neck inside the new one nor the old head
    tree = BVHTree.FromPolygons([Vector(v) for v in points], np.concatenate([SKIN_TRI[only_neck[SKIN_TRI].all(1)], skins[stays] + SKIN]).tolist())
    ways, middle = 96, np.array((0, -.016, 1.42))
    rise = np.radians(np.arange(-16, 82, 1.))
    far, last = np.zeros((ways, len(rise))), np.zeros(ways, int)
    for k in range(ways):
        a = k * math.tau / ways
        for j, f in enumerate(rise):
            d, o, gone = Vector((math.sin(a) * math.cos(f), -math.cos(a) * math.cos(f), math.sin(f))), Vector(middle), 0
            while True:
                hit = tree.ray_cast(o, d, .30 - gone)[3]
                if hit is None:
                    break
                gone += hit + 1e-4
                o = Vector(middle) + d * gone
            far[k, j] = gone or np.nan
        ok = np.isfinite(far[k])
        far[k], last[k] = np.interp(rise, rise[ok], far[k][ok]), np.nonzero(ok)[0][-1]

    def evened(a, round_, along_):
        for _ in range(round_):
            a = a * .5 + (np.roll(a, 1, 0) + np.roll(a, -1, 0)) * .25
        for _ in range(along_):
            a = np.concatenate([a[:, :1], a[:, 1:-1] * .5 + (a[:, 2:] + a[:, :-2]) * .25, a[:, -1:]], 1)
        return a
    calm = evened(far, 4, 24)    # without the ring
    turn = np.degrees(np.abs((np.arange(ways) * math.tau / ways + math.pi) % math.tau - math.pi))    # 0 in front, 180 behind
    at_turn = lambda *v: np.interp(turn, (0, 30, 55, 80, 105, 130, 155, 180), v)
    strong = .85 + .4 * build["muscle"] + .2 * build["weight"] - .12 * (build["gender"] < .5)
    wide, tall = at_turn(.026, .034, .065, .105, .110, .095, .080, .070) * strong, at_turn(.022, .028, .045, .058, .060, .060, .058, .055) * strong    # how far it reaches out on the shoulder, and up the neck
    want, sure = calm.copy(), np.zeros_like(calm)
    out, high = calm * np.cos(rise), middle[2] + calm * np.sin(rise)
    foot = np.zeros((ways, 2))
    for k in range(ways):
        neck = out[k][(high[k] > 1.52) & (np.arange(len(rise)) <= last[k])].min(initial=.075)
        beyond = np.nonzero(out[k] > neck + .020)[0]
        foot[k] = neck, high[k][beyond[-1]] if len(beyond) else 1.48
    foot = evened(foot, 6, 0)
    for k in range(ways):
        neck, shoulder = foot[k]
        i, j = int(np.argmin(np.abs(high[k] - shoulder - tall[k]) + 9 * ((out[k] > neck + .03) | (np.arange(len(rise)) > last[k] - 3)))), int(np.argmin(np.abs(out[k] - neck - wide[k])))
        j = max(j, int(np.argmin(np.abs(high[k] - max(shoulder, 1.475) + .030))) if turn[k] > 110 or turn[k] < 40 else 0)    # a back and a chest go down, not out: there it is short
        if i <= j + 2:
            continue
        A, B, C = (np.array(x) for x in ((out[k, i], high[k, i]), (out[k, j], high[k, j]), (neck, max(shoulder, high[k, j]))))
        t = np.linspace(0, 1, 60)[:, None]
        curve = A * (1 - t) ** 2 + C * 2 * t * (1 - t) + B * t ** 2 - (0, middle[2])
        angle, length = np.arctan2(curve[:, 1], curve[:, 0]), np.hypot(*curve.T)
        order = np.argsort(angle)
        inside = (rise > rise[j]) & (rise < rise[i])
        want[k][inside] = np.maximum(calm[k], np.interp(rise, angle[order], length[order]))[inside]
        sure[k] = ease(rise[last[k]] - .02, rise[last[k]] - .10, rise) * ease(rise[0], rise[0] + .40, rise) * ease(rise[j] - .16, rise[j], rise) * ease(rise[i] + .12, rise[i], rise)
    pit = np.exp(-((turn[:, None] - 46) / 14) ** 2 - ((out - foot[:, :1] - .022) / .014) ** 2) * (.0050 - .003 * build["weight"])    # the hollows over the collarbones
    want = evened(want, 4, 4) - pit
    sure *= ease(.145, .100, out)    # not as far as the seam of a sleeve
    more = evened((want - far) * sure, 1, 0)
    q = points - middle
    flat = np.hypot(q[:, 0], q[:, 1])
    up, r = np.arctan2(q[:, 2], flat), np.linalg.norm(q, axis=1)
    x, y = (np.arctan2(q[:, 0], -q[:, 1]) / math.tau * ways) % ways, np.clip((up - rise[0]) / (rise[1] - rise[0]), 0, len(rise) - 1.001)
    i, j = x.astype(int) % ways, y.astype(int)
    fx, fy = x % 1, y - j
    on = lambda a: (a[i, j] * (1 - fx) + a[(i + 1) % ways, j] * fx) * (1 - fy) + (a[i, j + 1] * (1 - fx) + a[(i + 1) % ways, j + 1] * fx) * fy
    much = on(more)    # clothes go with the skin under them, and the skin of head and body goes on to one and the same surface: one of them lay under the other
    bare = np.concatenate([np.arange(SKIN), SKIN + np.unique(skins)])
    much[bare] = np.clip(on(want) - r, -.03, .03)[bare] * on(sure)[bare]
    much *= (up > rise[0]) * (up < rise[-1]) * (r > .02) * (r < .30)
    much[:SKIN] *= soft(ease(chin, chin - .022, V[:SKIN, 2]), NET, 3)
    much[SKIN:] *= ease(1.60, 1.57, at[:, 2])
    moved = points + unit(q) * much[:, None]
    print("SLOPE", f"up to {1000 * much[:SKIN].max():.0f} mm; neck {200 * foot[:, 0].mean():.1f} cm wide, shoulders from {100 * foot[[ways // 4, 3 * ways // 4], 1].mean():.1f} cm")
    p = p.copy()
    p[:SKIN] = moved[:SKIN]
    return p, moved[SKIN:]


def necked(p, at, tris, cloth):
    """The head's neck laid on the body's: at the shoulders and round the throat it is the body's, under the jaw its own, and between them it goes over evenly.
    Gives the points, how far each is the body's, and the open edge at the shoulders."""
    rim = np.array(max((l for l in rim_of(SKIN_TRI, SKIN) if V[l, 2].mean() < -.12), key=len))
    far = np.min([np.linalg.norm(V[:SKIN] - V[i], axis=1) for i in rim], axis=0)
    q = p[:SKIN].copy()
    move, held = np.zeros((SKIN, 3)), np.zeros(SKIN, bool)
    edge = np.nonzero(far < .004)[0]
    tri, b, _ = nearest(at.astype(np.float32), tris.astype(np.int32), q[edge].astype(np.float32))
    move[edge], held[edge] = (at[tris[tri]] * b[..., None]).sum(1) - q[edge], True
    skin = BVHTree.FromPolygons([Vector(v) for v in at], tris.tolist())
    axis = lambda z: np.interp(z, (1.36, 1.40, 1.50, 1.56, 1.60), (.0, -.005, -.010, -.018, -.022))

    def out_at(i):
        """From the middle of the neck to a point: where from, which way and how far."""
        o = np.array((0, axis(q[i, 2]), q[i, 2]))
        r = np.linalg.norm(q[i] - o)
        return o, (q[i] - o) / max(r, 1e-6), r
    back = ease(-.045, .015, V[:SKIN, 1])
    top = EYES[2] - .143 + .030 * back    # as high as the body's neck is only neck: in front its jaw is in the way
    throat = (V[:SKIN, 2] < -.05) & (far > .030)
    for i in np.nonzero(throat & (q[:, 2] < top) & (q[:, 2] > top - .040))[0]:
        o, d, r = out_at(i)
        hit = skin.ray_cast(Vector(o + d * .032), Vector(d), .06)[0]
        if hit is not None and r < .095:
            move[i], held[i] = np.array(hit) - q[i], True
    free = (q[:, 2] > top + .040 + .030 * back) | (V[:SKIN, 2] > -.05 + .045 * back)
    held |= free
    move = soft(move, NET, 500, still=held)
    move = soft(move, NET, 25, still=(q[:, 2] > top + .055 + .030 * back) | (far < .004))
    q += move
    near = np.nonzero(far < .030)[0]    # there it lies on the body itself, or a crease runs along the seam
    tri, b, off = nearest(at.astype(np.float32), tris.astype(np.int32), q[near].astype(np.float32))
    pull = np.zeros((SKIN, 3))
    pull[near] = ((at[tris[tri]] * b[..., None]).sum(1) - q[near]) * (ease(.030, .010, far[near]) * (off < .015))[:, None]
    q += soft(pull, NET, 4, still=far < .004)
    less = np.zeros(SKIN)    # and nowhere out through the collar
    for i in np.nonzero(throat & (q[:, 2] < EYES[2] - .085))[0]:
        o, d, r = out_at(i)
        hit = cloth.ray_cast(Vector(o + d * .035), Vector(d), .12)[0]
        if hit is not None and r < .10:
            less[i] = np.clip(r - (np.linalg.norm(np.array(hit) - o) - .006), 0, .020)
    less = np.maximum(less, soft(less, NET, 10))
    less *= ease(.75, .40, soft(np.abs(normals(q)[:, 2]), NET, 6)) * ease(.012, .045, far)    # what stands, not what lies on the shoulders: there it tore a step
    q[:, :2] -= unit(q - np.stack([0 * less, axis(q[:, 2]), q[:, 2]], 1))[:, :2] * less[:, None]
    print("NECK moved by up to", f"{1000 * np.linalg.norm(move, axis=1).max():.1f} mm; {held.sum() - free.sum()} points held; under the collar by {1000 * less.max():.1f}")
    out = p.copy()
    out[:SKIN] = q
    return out, ease(.055, .008, far), rim


# --- The skin -----------------------------------------------------------------------------------------------------------------------------

def object_of(p, faces, name):
    """Some faces of the head as a mesh in Blender, with their sheet."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], [[int(i) for i in f if i >= 0] for f in F[faces]])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[faces][F[faces] >= 0].astype(np.float32).ravel())
    for n in SLOTS:
        me.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    me.polygons.foreach_set("material_index", SLOT[faces].astype(np.int32))
    me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def waves(n):
    """The nine slow waves of light over a ball."""
    x, y, z = n.T
    return np.stack([0 * x + 1, x, y, z, x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1], 1)


def zone(q):
    """What lies where on the plain head, for places q on it: 0 to 1 each."""
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]

    def line(points, q):
        best = np.full(len(q), 1., np.float32)
        for a, b in zip(points, points[1:]):
            d = b - a
            t = np.clip(((q - a) @ d) / (d @ d), 0, 1)
            best = np.minimum(best, np.linalg.norm(q - a - t[:, None] * d, axis=1))
        return best
    m = np.stack([x, y, z], 1).astype(np.float32)
    front = y < -.045
    out = dict(eye=np.full(len(q), 1.), brow=np.full(len(q), 1.), lip=np.full(len(q), 1.))
    near = front & (z > .01) & (z < .085)
    ring = MARK[[42, 43, 44, 45, 46, 47, 42]].astype(np.float32)
    out["eye"][near] = line(ring, m[near])
    out["brow"][near] = line(MARK[22:27].astype(np.float32), m[near])
    near = front & (z < 0) & (z > -.06) & (x < .04)
    out["lip"][near] = line(MARK[51:58].astype(np.float32), m[near])    # their outline
    c = MARK[[51, 57]].mean(0)
    wide = MARK[54][0]
    out["lips"] = np.where(near, ease(1.12, .92, np.hypot(x / (wide * 1.05), (z - np.interp(x, (0, wide), (c[2], MARK[54][2]))) / np.interp(x, (0, wide * .5, wide), (.0100, .0085, .0035)))), 0)
    nose = np.exp(-((x / .020) ** 2 + ((z - .006) / .022) ** 2)) * (y < -.09)
    out["nose"] = nose
    turn = np.degrees(np.arctan2(x, -(y + .01)))    # 0 in front, 180 behind
    hairline = np.interp(turn, (0, 25, 42, 55, 66, 78, 92, 108, 125, 150, 180), (.098, .098, .094, .078, .052, .030, .040, .030, -.012, -.040, -.045))
    ear = (x > .066) & (y > -.024) & (y < .025) & (z > -.025) & (z < .048)
    out["scalp"] = ease(-.004, .006, z - hairline) * (1 - ear * ease(.066, .072, x))
    out["ear"] = 1. * ear
    return out


class Sheet:
    """One sheet of the head and what lies on it: the kit's place, the source's colour and how sure it is that this is skin. k: 0 the face, 1 the back of it."""

    def __init__(self, k, plain, src, size, more):
        self.k, self.size = k, size
        c = corners_of(plain, "UVMap")
        pick = np.nonzero(np.repeat(c["part"] == k, 3))[0]
        index = c["vertex_index"][pick]
        values = np.concatenate([c["at"][pick], c["normal"][pick], c["tangent"][pick], c["bitangent_sign"][pick][:, None], V[index], more[index]], 1).astype(np.float32)
        self.uv, self.index = c["uv"][pick], index
        got, self.seen = draw(self.uv * size, np.arange(len(pick)).reshape(-1, 3), (size, size), values)
        q = got[self.seen]
        self.at, self.n, self.t, self.sign, self.home, self.more = q[:, :3], unit(q[:, 3:6]), q[:, 6:9], q[:, 9:10], q[:, 10:13], q[:, 13:]
        self.few = max(1, size // 1024)    # what changes slowly is worked out on fewer places
        self.homes = spread(got[::self.few, ::self.few, 10:13], self.seen[::self.few, ::self.few], 4)
        y, x = np.nonzero(self.seen)
        self.places = np.stack([(x + .5) / size, (y + .5) / size], 1).astype(np.float32)
        s = src.corners
        self.tri, self.b, self.off = nearest(s["at"].astype(np.float32), np.arange(len(s["at"])).reshape(-1, 3), self.at)
        self.source_uv = self.take(s["uv"]) % 1
        self.rgb = paint.to_light(sample(src.colour, self.source_uv))
        self.where = {name: self.wide(v) for name, v in zone(self.homes.reshape(-1, 3)).items()}

    def take(self, a):
        return sum(a[self.tri * 3 + j] * self.b[:, j, None] for j in range(3)).astype(np.float32)

    def wide(self, few):
        return sample(few.reshape(*self.homes.shape[:2], -1).astype(np.float32), self.places)[:, 0]

    def wide_many(self, few):
        return sample(few.reshape(*self.homes.shape[:2], -1).astype(np.float32), self.places)

    def slow(self, cell, seed, octaves):
        """Noise with lumps so wide that few places will do."""
        return self.wide(noise(self.homes.reshape(-1, 3), cell, seed, octaves))

    def back(self, v, blank=0.):
        a = np.full((self.size, self.size, *v.shape[1:]), blank, np.float32)
        a[self.seen] = v
        return a

    def pixels(self, at_2048):
        return self.size / 2048 * at_2048


def judged(sheet, src):
    """How sure it is that each place shows skin: not hair or cloth, nothing far from the source, nothing darker or of another colour than the skin about it."""
    where, home, k = sheet.where, sheet.home, sheet.k
    hair = sheet.take(src.hairy[src.corners["vertex_index"]][:, None])[:, 0]
    dark = np.log(np.maximum(grey(sheet.rgb), 1e-4))
    same = (unit(sheet.take(src.corners["normal"])) * sheet.n).sum(1)    # not the inside of a lid, a lip or a nostril
    sure = ease(.10, .02, hair) * ease(.006, .003, sheet.off) * ease(.25, .60, same)
    if not hasattr(src, "tone"):
        cheek = (sure > .9) & (np.abs(home[:, 0]) < .055) & (home[:, 1] < -.05) & (home[:, 2] < .022) & (home[:, 2] > -.05) & (where["eye"] > .016) & (where["lip"] > .010) & (where["lips"] < .1) & (where["nose"] < .1)
        src.tone, src.level = np.median(sheet.rgb[cheek], 0), np.median(dark[cheek])
    if k == 0 and not hasattr(src, "brows"):    # hair.py grows brows: the source's stay under them if they are clear, and go altogether if they are faint or have loose hair about them
        darker = src.level - np.percentile(dark[(where["brow"] < .008) & (where["eye"] > .009)], 15)
        src.brows = not src.dressed and darker > .6
        print("BROWS", "kept" if src.brows else "taken away", f"darker than the skin by {darker:.2f}")
    brow = ease(.012, .007, where["brow"]) if src.brows else 0
    meant = np.maximum.reduce([ease(*((.011, .007) if src.dressed else (.016, .009)), where["eye"]), brow * ease(.060, .054, np.abs(home[:, 0])), where["lips"], ease(.010, .004, where["lip"]) * (not src.dressed), where["nose"] ** (4 if src.dressed else 1)])    # dark or red by right
    red = sheet.rgb / np.maximum(sheet.rgb.sum(1, keepdims=True), 1e-4) - src.tone / src.tone.sum()
    strange = np.maximum(ease(.55, 1.0, np.abs(dark - src.level)), ease(.10, .18, np.abs(red).max(1)))
    around = blur(sheet.back(np.stack([dark * sure, sure], 1)), sheet.pixels(12))[sheet.seen]
    uneven = np.abs(dark - around[:, 0] / np.maximum(around[:, 1], 1e-3))
    edge = np.maximum(ease(.040, .050, np.abs(home[:, 0])) * ease(.010, .025, home[:, 2]), where["scalp"]) * (1 - where["ear"]) if k == 0 else 1.    # where hair begins
    if src.dressed:    # loose strands and smeared paint may lie anywhere
        edge, strange = 1., np.maximum(strange, ease(.045, .09, np.abs(red).max(1)))
    strange = np.maximum(strange, ease(*((.08, .18) if src.dressed else (.16, .32)), uneven) * edge)
    strange = ease(.06, .25, blur(sheet.back(strange * (1 - meant)), sheet.pixels(5))[sheet.seen]) * (1 - meant)    # and what lies close to it
    bald = (sure * (1 - strange) * where["scalp"]).sum() / max(where["scalp"].sum(), 1)
    if not hasattr(src, "bald"):
        src.bald = bald > .9
        print("SKIN tone", src.tone.round(3), "bald" if src.bald else "with hair", f"{bald:.2f}")
    sure = sure * (1 - strange)
    if not src.brows:
        sure = sure * ease(.0075, .0115, where["brow"])
    if not src.bald:    # nothing under hair is worth keeping
        sure = sure * (1 - where["scalp"])
        burns = ease(.056, .061, np.abs(home[:, 0])) * ease(-.066, -.058, home[:, 1]) * ease(-.014, -.024, home[:, 1]) * ease(-.010, .004, home[:, 2]) if k == 0 else 0
        sure = sure * (1 - burns)    # and before the ears
    if "source" in SPEC and not src.bald:    # below the jaw it is a collar, its shadow or the end of a bust
        sure = sure * ease(-.082, -.070, home[:, 2] + .25 * np.maximum(0, home[:, 1] + .075))
    sure = sure * ease(*((.0060, .0090) if src.dressed else (.0032, .0055) if src.painted else (.0035, .0080)), where["eye"])    # at the lids lie painted whites and lashes, or the shadow and the folds of another eye
    return np.clip(sure, 0, 1), meant


def as_skin(tone, asian=0.):
    """What brings a tone, in linear light, to one that skin can have: an over-lit photograph is lighter than any and has the blood bleached out of it, a painted one may be as red as brick."""
    light_ = float(grey(tone))
    red, blue = tone[0] / tone[1], tone[1] / tone[2]
    better = np.clip(red, 2.07 - .20 * asian, np.interp(light_, (.05, .25), (3.1, 2.35))), np.clip(blue, 1.25 + .12 * asian, np.interp(light_, (.05, .25), (2.15, 1.72)))
    g = (red / better[0]) ** .87
    out = np.array((1, g, g * (blue / better[1]) ** .87))
    out *= light_ / float(grey(tone * out)) if better[0] < red else 1    # less red is no darker
    return out * min(1, .47 / (tone[0] * out[0]))


def surveyed(plain, src):
    """Once over the whole head, small and quick: its tone, the light that is painted in, and per point of the skin the colour that belongs under what does not count."""
    colour, known = np.zeros((SKIN, 3)), np.zeros(SKIN)
    for k in (0, 1):
        sheet = Sheet(k, plain, src, 1024, np.zeros((N, 1)))
        sure, meant = judged(sheet, src)
        if k == 0:    # slow waves over the turn of the surface
            fit = (sure > .9) & (meant < .1)
            dark = np.log(np.maximum(grey(sheet.rgb), 1e-4))
            W = waves(sheet.n[fit])
            reg = np.eye(9) * len(W) * .002
            reg[0, 0] = 0
            src.lit = np.linalg.solve(W.T @ W + reg, W.T @ dark[fit])
            src.lit[0] = 0
            src.middle = np.median(W @ src.lit)
        rgb = unlit(sheet, src)
        if k == 0:
            src.tone = np.median(rgb[fit], 0)
            tone = src.like.paint if src.like else src.tone
            src.gain = as_skin(tone, SPEC["body"]["race"][1]) * tone / src.tone
            low = fit & (sheet.home[:, 2] < 0) & (sheet.home[:, 1] > -.10)
            src.jaw = np.median(rgb[low if low.sum() > 1000 else fit], 0)
        w = sure * (1 - meant)
        grid = blur(sheet.back(np.concatenate([rgb * w[:, None], w[:, None]], 1)), 3)
        got = sample(grid, sheet.uv)
        for j in range(3):
            colour[:, j] += np.bincount(sheet.index, got[:, j], SKIN)
        known += np.bincount(sheet.index, got[:, 3], SKIN)
    count = np.maximum(1, np.bincount(F[SLOT < 2][F[SLOT < 2] >= 0], minlength=SKIN))
    on = known / count > .6
    colour = np.where(on[:, None], colour / np.maximum(known, 1e-6)[:, None], src.tone)
    start = soft(colour, NET, 700, still=on)
    src.under = soft(start, NET, 6)
    print("SKIN kept on", f"{on.mean():.2f} of the points; colour times {src.gain.round(2)}")


def unlit(sheet, src):
    lit = waves(sheet.n) @ src.lit - src.middle
    return sheet.rgb * np.exp(-np.clip(lit, -.9, .6) * TONE["even"])[:, None]


def tile(k, plain, src, size, body_at, hollow, p):
    """One sheet of the head, copied off the source and cleaned. plain: the head as it lies on the source. body_at: per point, the body's own colour there and how much of it counts. p: where the points are in the end."""
    sheet = Sheet(k, plain, src, size, np.concatenate([body_at, np.pad(np.concatenate([src.under, hollow[:, None]], 1), ((0, N - SKIN), (0, 0))), p, np.pad(src.even, ((0, N - SKIN), (0, 0))), *([src.like.seen_at()] if src.like else [])], 1))
    told("tile", k, sheet.seen.sum(), "texels copied")
    where, home, n = sheet.where, sheet.home, sheet.n
    theirs, share, under = sheet.more[:, :3], sheet.more[:, 3:4], sheet.more[:, 4:7]
    deep = ease(.35, .95, sheet.more[:, 7]) * np.where(where["eye"] < .004, .3, 1)    # nostrils, behind the ears
    sure, meant = judged(sheet, src)
    known = sheet.back(sure)
    known = np.minimum(known, ease(.45, 1, blur(known, sheet.pixels(14))))    # a soft edge that lies inside
    w = known[sheet.seen][:, None]
    fine, pits, creased = noise(home, .0011, 2, 2) - .5, noise(home, .00085, 11, 2), noise(home, (.0016, .0016, .0011), 12, 2) - .5
    grain = (fine * .16 + (sheet.slow(.012, 7, 3) - .5) * .16)[:, None] * np.array((.7, 1, 1), np.float32)
    done = unlit(sheet, src) * w + under * (1 + grain) * (1 - w)
    if k == 0:
        src.lacks = lacking(sheet, src, done, w[:, 0], meant)
    lacks = [TONE["life"] * (x * w[:, 0].mean() + 1 - w[:, 0].mean()) if k else TONE["life"] * x for x in src.lacks]    # the back is mostly filled in
    alive, bumps, glossy = living(sheet, *lacks, float(grey(src.tone * src.gain)))
    lines, dent = years(sheet)
    bare = 1 - share[:, 0]
    wrinkled = TONE["lines"] * (1 if src.normal is None else .15)    # a scan has its own
    done = done * (1 + (alive - 1) * bare[:, None]) * (1 - .22 * wrinkled * OLD * dent[:, None] * np.array((.8, 1, 1), np.float32))
    blood = ease(.012, .004, where["eye"])[:, None] * (home[:, 2] > MARK[42:48, 2].mean())[:, None]
    done = done * (1 - blood * np.array((0, .07, .09)))    # an upper lid is thin: it is redder than the skin about it
    if src.painted:
        lid = ease(.0014, .0002, where["eye"])[:, None]
        done = done * (1 - lid * np.array((.22, .38, .38)))
    done = done * src.gain * (1 + TONE["red"] * np.array((.10, -.10, -.08))) * TONE["light"]
    if k == 0:    # a photograph under soft light, and a source's own make-up, leave lips pale: they are redder and deeper than the skin about them, on everybody
        inner = where["lips"] > .8
        gain = np.clip(src.tone * src.gain * TONE["light"] * np.array((.84, .60, .64)) / np.maximum(np.median(done[inner], 0), 1e-3), .4, 1.15) ** .65
        done = done * (1 + where["lips"][:, None] * (gain - 1))
        over = np.minimum(1, .72 * grey(src.tone * src.gain) * TONE["light"] / np.maximum(grey(done), 1e-3)) ** .75    # and the lower one, which caught the light, not brighter than the rest
        done = done * (1 + where["lips"] * (over - 1))[:, None]
        told("lips", "by", gain.round(2))
        if src.like:
            plain_ = (w[:, 0] > .5) & (where["eye"] > .018) & (where["lip"] > .010) & (where["brow"] > .008) & (where["nose"] < .1) & (where["scalp"] < .1) & (home[:, 1] < -.045) & (home[:, 2] > -.06)
            src.mend = np.clip(src.tone * src.gain * TONE["light"] / np.maximum(np.median(done[plain_], 0), 1e-3), .7, 1.4)    # blood and lines have made it another colour than the picture's
            told("skin", (src.tone * src.gain).round(3), "wanted", src.like.paint.round(3), "mended by", src.mend.round(2))
            done = done * src.mend
            if TONE["makeup"]:
                done = made_up(sheet, src, done)
    elif src.like:
        done = done * src.mend
    # The surface.
    s, normal = src.corners, n
    if src.normal is not None:
        sn, st = unit(sheet.take(s["normal"])), sheet.take(s["tangent"])
        bump = sample(src.normal, sheet.source_uv) * 2 - 1
        full = sn * bump[:, 2:] + st * bump[:, :1] + np.cross(sn, st) * s["bitangent_sign"][sheet.tri * 3][:, None] * bump[:, 1:2]
        normal = unit(n + (unit(full) - n) * w * np.clip(TONE["lines"], 0, 1.5))
    t = unit(sheet.t - n * (n * sheet.t).sum(1, keepdims=True))
    side = np.cross(n, t) * np.sign(sheet.sign)
    slope = np.stack([(normal * t).sum(1), (normal * side).sum(1)], 1) / np.maximum((normal * n).sum(1), .3)[:, None]
    slope = np.clip(slope, -1.2, 1.2)
    oily = np.maximum(where["nose"], np.exp(-((np.abs(home[:, 0]) - .035) / .02) ** 2 - ((home[:, 2] - .002) / .02) ** 2)) if k == 0 else 0 * where["nose"]
    height = np.zeros(len(home), np.float32)
    if src.normal is None:    # wrinkles as they are painted
        light_ = sheet.back(np.log(np.maximum(grey(done), 1e-3)), src.level)
        painted = np.clip(blur(light_, sheet.pixels(1.2 + 1.2 * OLD)) - blur(light_, sheet.pixels(9)), -.35, .2)[sheet.seen]
        height += painted * .0009 * (1 + .5 * OLD) * min(1, grey(src.tone) / .25) ** .5 * TONE["lines"] * w[:, 0] * (1 - .8 * where["lips"]) * ease(.006, .012, where["brow"])
    much = TONE["pores"] * (1 if src.normal is None else .35 * w[:, 0] + (1 - w[:, 0])) * (1 - .7 * where["lips"])
    height += (np.minimum(pits - .52, 0) * (.00011 + .00012 * oily) + creased * .00009) * much
    height += bumps + lines * wrinkled
    slope = slope + paint.slopes(sheet.back(height), sheet.back(sheet.at), sheet.seen)[sheet.seen]
    slope = slope * (1 - share * .7)
    # Gloss: the source's own where it has it, else what skin does.
    plain_rough = .52 - .09 * oily - .12 * where["lips"] + .10 * (sheet.slow(.02, 31, 2) - .5) + .10 * fine
    rough = plain_rough
    if src.rough is not None:
        own = np.clip(sample(src.rough, sheet.source_uv)[:, 1], .42, .75)
        if k == 0:
            src.gloss = np.median(own[sure > .9]) - .52
        rough = own * w[:, 0] + (plain_rough + src.gloss) * (1 - w[:, 0])
    rough = rough + glossy
    rough = np.where(where["lips"] > 0, rough + where["lips"] * (np.minimum(rough, .40 + .10 * fine) - rough), rough)    # never dry
    rough = rough - .22 * ease(.0016, .0004, where["eye"])    # the wet edge of the lids
    rough = rough * (1 - share[:, 0]) + .56 * share[:, 0]
    if TONE["freckles"] and k == 0:
        spot = ease(.68, .80, noise(home, .0032, 51, 2)) * ease(.35, .65, sheet.slow(.025, 52, 2)) * np.exp(-((home[:, 2] - .010) / .028) ** 2) * (home[:, 1] < -.04) * TONE["freckles"]
        done = done * (1 - spot[:, None] * np.array((.22, .40, .50)))
    done = done * sheet.more[:, 11:14]
    done = done * (1 - share) + theirs * (1 + grain * .6) * share
    nostril = ease(.10, .40, sheet.more[:, 7]) * np.exp(-(((np.abs(home[:, 0]) - .0068) / .0065) ** 2 + ((home[:, 1] + .110) / .012) ** 2 + ((home[:, 2] + .0085) / .0065) ** 2)) if k == 0 else 0 * deep
    deep = np.maximum(deep, np.clip(1.5 * nostril, 0, 1))    # the sun shines into it, and its wall glowed
    done = done * (1 - deep[:, None] * np.array((.62, .74, .76)))
    masks = np.stack([np.clip(rough, .22, .9), .75 * (1 - .8 * deep), 1 - .8 * deep], 1)
    if SPEC["body"]["gender"] < .5:    # the straps of her top go over the shoulder, which is the head's as far as the neck is
        place = sheet.more[:, 8:11]
        on, cloth, height = paint.jersey(*paint.underwear(place, 0, False, not SPEC.get("wide_neck")), noise(place, .0022, 61, 1), noise(place, .06, 62, 2))
        on = (on * (place[:, 2] < 1.56))[:, None]
        done = done * (1 - on) + cloth * on
        slope = slope * (1 - on) + paint.slopes(sheet.back(height.astype(np.float32)), sheet.back(sheet.at), sheet.seen)[sheet.seen] * (on > 0)
        masks = masks * (1 - on) + np.array((.88, 0, 1)) * on
    save_tile(("face", "back")[k], sheet, done.astype(np.float32), slope.astype(np.float32), masks.astype(np.float32))
    told("tile", k, "painted")


BLOOD, BROWN, COOL = np.array((-.05, -1, -.82), np.float32), np.array((-.62, -1, -1.35), np.float32), np.array((-1, -.45, .10), np.float32)    # what more of each does to red, green and blue, as logarithms
OLD = float(np.interp(SPEC["body"]["age"], (.50, .62, .75, .90), (0, .32, .65, 1)))    # 0 up to 25 years, 1 from 75
DICE = LOOK["seed"] % 100003


def lacking(sheet, src, rgb, w, meant):
    """How much a skin wants of what living skin has, 0 to 1: colour that changes from place to place, and grain. A good scan has both."""
    calm = (w > .9) & (meant < .1) & (sheet.where["scalp"] < .1) & (np.abs(sheet.home[:, 0]) < .06) & (sheet.home[:, 1] < -.05)
    red = blur(sheet.back(np.stack([(np.log(np.maximum(rgb[:, 0], 1e-4)) - np.log(np.maximum(rgb[:, 1], 1e-4))) * calm, calm], 1)), sheet.pixels(22))[sheet.seen]
    dark = blur(sheet.back(np.stack([np.log(np.maximum(grey(rgb), 1e-4)) * calm, calm], 1)), sheet.pixels(2.5))[sheet.seen]
    red, soft_ = (a[calm, 0] / np.maximum(a[calm, 1], 1e-3) for a in (red, dark))
    colour, grain = red.std(), (np.log(np.maximum(grey(rgb[calm]), 1e-4)) - soft_).std()
    out = float(ease(.078, .059, colour)), float(ease(.060, .022, grain))
    print("LIVING", f"colour changes by {colour:.3f}, grain {grain:.3f}: it lacks {out[0]:.2f} and {out[1]:.2f}")
    return out


def living(sheet, colour, grain, light_):
    """What a soft picture leaves out of a skin: blood in nose, cheeks, ears and lids, a cooler jaw, blotches, small veins, moles, the lines of their years and an uneven gloss.
    By places on the plain head, so a nose is a nose on everybody, and by their seed, so that no two are alike. Gives a colour to multiply with, a height in metres and more or less roughness."""
    home, where, rng = sheet.home, sheet.where, np.random.default_rng(DICE * 7 + 5)
    few = sheet.homes.reshape(-1, 3)
    own = lambda low, high: rng.uniform(low, high)
    on = lambda q, at, wide: np.exp(-(((np.stack([np.abs(q[:, 0]), q[:, 1], q[:, 2]], 1) - np.array(at, np.float32)) / np.array(wide, np.float32)) ** 2).sum(1))
    spot = lambda at, wide: on(few, at, wide)
    mist = lambda cell, k, octaves=2: noise(few, cell, DICE + 100 * k, octaves) - .5
    much = colour * min(1, max(.45, light_ / .20))    # brown skin shows less of its blood
    nose, cheeks = spot((0, -.128, .002), (.013, .022, .013)), spot((.043, -.082, -.002), (.019, .030, .017))
    jaw = np.maximum(spot((.045, -.070, -.050), (.026, .035, .020)), .7 * spot((0, -.10, -.066), (.022, .03, .012)))
    temples = spot((.062, -.055, .055), (.014, .030, .022))
    x, y, z = np.abs(few[:, 0]), few[:, 1], few[:, 2]
    ear = ease(.068, .077, x) * ease(-.032, -.018, y) * ease(.032, .018, y) * ease(-.032, -.018, z) * ease(.058, .044, z)
    blotch, wide_ = mist(.0050, 1), mist(.017, 2)
    blood = nose * own(.20, .36) + spot((.0145, -.110, -.003), (.007, .014, .009)) * own(.16, .28) + cheeks * own(.16, .32) * (1 - .3 * SPEC["body"]["race"][1]) * (1 + 1.6 * wide_) + ear * own(.18, .32) + spot((0, -.105, -.068), (.013, .03, .010)) * own(.04, .12)
    blood += spot((.032, -.09, .040), (.017, .03, .007)) * own(.10, .18) - (jaw + temples) * own(.05, .10) + .40 * wide_ + .30 * blotch
    brown = spot((.031, -.09, .0225), (.014, .03, .0055)) * own(.07, .17) * (1 + OLD) + spot((0, -.10, .085), (.045, .04, .02)) * own(0, .07) + .16 * mist(.030, 3) + .12 * mist(.0065, 4)
    cool = jaw * own(.02, .06) + temples * own(.02, .06)
    vein = ease(.020, .002, np.abs(mist(.0085, 5, 3))) * np.maximum(spot((.016, -.108, .000), (.010, .02, .013)), cheeks * .7) * own(.05, .16) * (1 + 1.8 * OLD)
    tint = sheet.wide_many(np.concatenate([(blood + vein)[:, None] * BLOOD + brown[:, None] * BROWN + cool[:, None] * COOL], 1)) * much
    lips = where["lips"][:, None]
    tint *= 1 - .8 * lips
    height, rough = np.zeros(len(home), np.float32), np.zeros(len(home), np.float32)
    amount = grain * TONE["pores"]
    pits = np.minimum(noise(home, .00100, DICE + 11, 2) - .50, 0)
    open_ = sheet.wide(np.maximum(spot((0, -.12, .008), (.016, .03, .020)), .75 * spot((.026, -.100, .002), (.016, .03, .016))) + .35)
    speck = noise(home, (.0021, .0021, .0017), DICE + 13, 2) - .5
    tint += ((pits * open_ * .85 + speck * .12) * amount)[:, None] * np.array((.75, 1, 1), np.float32) * (1 - lips)
    height += pits * open_ * .00026 * amount
    # Moles, a freckled skin now and then, and the spots of age.
    face = np.nonzero((V[:SKIN, 1] < -.02) & (V[:SKIN, 2] < .085) & (V[:SKIN, 2] > -.13) & (np.linalg.norm(V[:SKIN, None] - MARK[36:68][None], axis=2).min(1) > .010))[0]
    if sheet.k == 0:
        for _ in range(int(rng.integers(5, 12))):
            at, wide, deep = V[rng.choice(face)], own(.0004, .0011) * (1.5 if rng.random() < .12 else 1), own(.25, .8)
            d = np.linalg.norm(home - at, axis=1)
            near = np.nonzero(d < .004)[0]
            if len(near):
                on_it = ease(1.25, .55, d[near] / wide + .5 * (noise(home[near], .0011, DICE + 21, 2) - .5))
                tint[near] += on_it[:, None] * BROWN * deep * max(colour, grain)
                height[near] += on_it * .00010 * max(colour, grain)
        freckled = max(0, own(-.9, 1)) * ease(.10, .22, light_)
        if freckled > .05:
            tint += (ease(.66, .80, noise(home, .0030, DICE + 31, 2)) * sheet.wide(np.maximum(cheeks, nose * .8) * (.6 + 1.2 * mist(.02, 6))) * freckled * .42 * colour)[:, None] * BROWN
        for _ in range(int(16 * OLD)):
            at, wide, deep = V[rng.choice(face)], own(.0014, .0042), own(.10, .30)
            d = np.linalg.norm(home - at, axis=1)
            near = np.nonzero(d < .010)[0]
            tint[near] += (ease(1.4, .5, d[near] / wide + .9 * (noise(home[near], .0035, DICE + 22, 2) - .5)) * deep)[:, None] * BROWN * max(colour, .4)
        # Gloss: brow, nose and chin shine, cheeks and temples do not.
        shine = sheet.wide(np.maximum.reduce([spot((0, -.10, .080), (.034, .04, .017)), spot((0, -.125, .012), (.013, .03, .024)), .5 * spot((0, -.11, -.066), (.012, .03, .010)), .6 * spot((.030, -.095, .042), (.016, .03, .006))]))
        rough += (.07 * sheet.wide(cheeks) - .15 * shine) * max(colour, grain)
    rough += (.13 * sheet.wide(mist(.0095, 7)) + .16 * speck) * max(colour, grain) * (1 - .5 * where["lips"])
    return np.exp(tint), height, rough


def years(sheet):
    """The lines of a face of their age, as a height in metres: the folds one has always, the wrinkles from thirty on. How deep each is differs from one to the next."""
    q, rng = sheet.home, np.random.default_rng(DICE * 11 + 3)
    own = lambda: rng.uniform(.6, 1.3)
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    wob = .0024 * sheet.wide(noise(sheet.homes.reshape(-1, 3), .016, DICE + 41, 2) - .5)
    broken = lambda k, cell=.012: ease(.28, .56, sheet.wide(noise(sheet.homes.reshape(-1, 3), cell, DICE + 42 + k, 1)))
    groove = lambda d, wide: np.exp(-(d / wide) ** 2)
    front = ease(-.030, -.055, y)

    def along(points, wide, thin=.3):
        """A fold along a path of (x, z): deepest in the middle."""
        out = np.zeros(len(q), np.float32)
        total = len(points) - 1
        for i, ((a0, b0), (a1, b1)) in enumerate(zip(points, points[1:])):
            t = np.clip(((x + wob - a0) * (a1 - a0) + (z + wob - b0) * (b1 - b0)) / ((a1 - a0) ** 2 + (b1 - b0) ** 2), 0, 1)
            much = np.sin(np.pi * np.clip((i + t) / total * .9 + .05, 0, 1)) * (1 - thin) + thin * (t > 0) * (t < 1)
            out = np.maximum(out, groove(np.hypot(x + wob - a0 - t * (a1 - a0), z + wob - b0 - t * (b1 - b0)), wide) * much)
        return out
    fold = OLD * .9 + .05
    tall = along([(.0170, -.001), (.0235, -.014), (.0300, -.028), (.0325, -.040)], .0017) * .00065 * fold * own()    # nose to mouth
    tall += along([(.0290, -.041), (.0315, -.051), (.0320, -.063)], .0014) * .00050 * OLD * own()
    for k, up in enumerate((.0705, .0775, .0845, .0915)):    # across the forehead
        tall += groove(z + 1.6 * wob - up + 3.5 * x ** 2, .00095) * ease(.046, .026, x) * (.25 + .75 * broken(k, .024)) * .00026 * (OLD * .9 + .03) * own()
    tall += groove(x - .0068 - .08 * (z - .050) + wob, .0009) * ease(.044, .050, z) * ease(.066, .058, z) * .00028 * (OLD + .03) * own()    # between the brows
    for k, a in enumerate((-.62, -.30, .02, .34, .62)):    # beside the eyes
        tall += groove(z + wob - .0345 - a * (x - .0465), .00075) * ease(.0475, .0510, x) * ease(.0680, .0570, x) * .00030 * (OLD + .05) * own()
    eye = ease(.0175, .010, np.abs(x - .0315))
    for down, wide, deep in ((.0125, .0011, .00040), (.0088, .0008, .00020), (.0165, .0011, .00016)):    # under them
        tall += groove(z + wob - .0335 + down - 9 * (x - .0315) ** 2, wide) * eye * deep * (OLD + .06) * own()
    above = ease(-.0125, -.0165, z) * ease(-.0300, -.0270, z)
    tall += ease(.30, .0, np.abs(np.sin((x + 1.5 * wob) / .0034 * np.pi))) * above * ease(.022, .015, x) * .00013 * OLD * broken(7, .006)    # over the lips
    tall = tall * front
    neck = ease(-.080, -.095, z) * ease(.0, -.03, y)
    for k, up in enumerate((-.098, -.121, -.146)):
        tall += groove(z + 2.5 * wob - up - .10 * (y + .05), .0024) * neck * (.35 + .65 * broken(8 + k, .035)) * .00030 * (OLD + .12) * own()
    crepe = noise(q, (.0024, .0024, .0011), DICE + 61, 2) - .5
    return -tall + crepe * .00005 * OLD * (sheet.where["scalp"] < .5), np.clip(tall / .0006, 0, 1)


def save_tile(name, sheet, colour, slope, masks):
    back, seen = sheet.back, sheet.seen
    paint.save(OUT, f"{WHO}_{name}_colour", spread(paint.to_srgb(back(colour)), seen, 16))
    paint.save(OUT, f"{WHO}_{name}_normal", spread(paint.packed(back(slope)), seen, 16))
    m = spread(back(masks), seen, 16)
    paint.save(OUT, f"{WHO}_{name}_masks", m if len(m) <= 2048 else (m[::2, ::2] + m[1::2, ::2] + m[::2, 1::2] + m[1::2, 1::2]) / 4)


def years_of_body(at, seen, bare, much):
    """What the years, and blood under it, do to the skin of a body: a colour to multiply with and a height in metres. at: where in space each place of the sheet is."""
    q = at[seen]
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    mist = lambda cell, k, octaves=2: noise(q, cell, DICE + 200 + k, octaves) - .5
    arms, shins, chest = ease(.30, .45, x), ease(.55, .40, z) * (x < .4), ease(1.22, 1.34, z) * ease(.02, -.04, y) * ease(.24, .14, x)
    tint = ((.20 * mist(.055, 1) + .16 * mist(.014, 2))[:, None] * BLOOD + (.12 * mist(.09, 3))[:, None] * BROWN) * much
    if OLD > .05:
        spots = ease(.62, .72, mist(.0058, 4) + .5) * ease(.40, .58, mist(.045, 5) + .5) * np.maximum.reduce([arms, .7 * chest, .45 * shins])
        vein = ease(.030, .004, np.abs(mist((.022, .022, .040), 6, 3))) * np.maximum(ease(.45, .58, x), .8 * shins)
        tint += OLD * (spots[:, None] * BROWN * .36 + vein[:, None] * (COOL * .16 + BLOOD * .05) + (.12 * chest + .06 * arms)[:, None] * BLOOD * (1 + 3 * mist(.020, 7))[:, None])
    height = (mist((.0085, .0085, .0042), 8) * .00055 + mist(.022, 9) * .0011) * OLD + ease(.10, .0, np.abs(np.sin((x + .004 * mist(.03, 10)) / .0075 * np.pi))) * -.00035 * chest * ease(.055, .035, x) * OLD
    colour, relief = np.ones((*seen.shape, 3), np.float32), np.zeros(seen.shape, np.float32)
    colour[seen], relief[seen] = np.exp(tint), height
    return colour * bare + 1 - bare, relief * bare[..., 0]


def as_body_left_it(path):
    """The body's picture before this script had its hands on it: kept beside the new one, for the next time."""
    plain, mark = path.replace("_colour.png", ".png").replace(".png", "_plain.png"), path.replace("_colour.png", ".png").replace(".png", "_plain.txt")
    sum_of = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    if not (os.path.exists(plain) and os.path.exists(mark) and open(mark).read() == sum_of(path)):
        shutil.copyfile(path, plain)

    def done():
        with open(mark, "w") as f:
            f.write(sum_of(path))
    return plain, done


def toned(skin, normal, tone, P, skins, uv, bare, joints, lacks, seam):
    """The body's picture brought to the face's tone, its own spots and veins kept, with blood in knuckles and elbows. What is painted on it that is no skin
    stays as it is. bare: 1 skin, 0 not. joints: (where, how wide, how much). normal: the picture of its relief, which the years go into too.
    seam: points along the edge where the head is sewn on. Towards it spots and grain fade, as they do on the head's side, or one sees where they begin."""
    size = len(skin)
    at, seen = draw((uv.reshape(-1, 2) * size).astype(np.float32), np.arange(skins.size).reshape(-1, 3), (size, size), P[skins].reshape(-1, 3).astype(np.float32))
    bare = (bare * seen)[..., None]
    slow = blur(np.concatenate([skin * bare, bare], 2).astype(np.float32), size / 2048 * 26)
    slow = slow[..., :3] / np.maximum(slow[..., 3:], 1e-3)
    want = tone * (1 - ease(.25, .65, np.abs(at[..., 0]))[..., None] * np.array((.07, .08, .08)))    # hands and arms see more sun than a throat
    done = np.where(seen[..., None], skin * (want / np.maximum(slow, 1e-3)) * (np.maximum(slow, 1e-3) / np.median(slow[seen & (bare[..., 0] > .5)], 0)) ** (.04 * ease(.08, .25, at[..., 2])[..., None]), skin).astype(np.float32)
    for where, wide, much in joints:
        d = ((at - where.astype(np.float32)) ** 2).sum(2)
        done *= np.exp(np.exp(-d / wide ** 2)[..., None] * BLOOD * much * lacks)
    aged, relief = years_of_body(at, seen, bare, lacks)
    done = done * aged * bare + skin * (1 - bare)
    beside = np.zeros((size, size, 1), np.float32)
    y, x = np.nonzero(seen & (at[..., 2] > seam[:, 2].min() - .06) & (np.abs(at[..., 0]) < .22))
    beside[y, x, 0] = ease(.050, .006, np.min([np.linalg.norm(at[y, x] - v, axis=1) for v in seam.astype(np.float32)], axis=0))
    beside = beside * bare    # a strap that crosses the seam keeps its edge
    even = blur(np.concatenate([done * bare, bare], 2).astype(np.float32), size / 2048 * 9)
    done = done * (1 - beside) + even[..., :3] / np.maximum(even[..., 3:], 1e-3) * beside
    n = normal * 2 - 1
    slope = (n[..., :2] / np.maximum(n[..., 2:], .3) + paint.slopes(blur(relief, .6), at, seen)) * (1 - .9 * beside)
    normal = np.where(seen[..., None], paint.packed(slope), normal).astype(np.float32)
    done = spread(done, seen, 16)    # or its old colour shines through at every seam
    return spread(np.where(seen[..., None], done * matched(done, skins, uv, bare[..., 0]), done), seen, 16), spread(normal, seen, 16)


def matched(skin, skins, uv, bare):
    """What evens out the seams of the body's sheet, for every spot of it: a foot is painted apart from its leg, and in another tone. At a seam both sides go to the middle,
    and less and less further in."""
    size, at = len(skin), uv.reshape(-1, 2)
    keys = np.stack([skins.ravel(), *np.round(at * 4000).astype(int).T], 1)
    _, first, node = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    node, point = node.ravel(), skins.ravel()[first]    # a point on two islands is two nodes
    slow = sample(blur(np.concatenate([skin * bare[..., None], bare[..., None]], 2).astype(np.float32), size / 2048 * 5), at[first])
    is_skin = slow[:, 3] > .3
    tone = np.log(np.maximum(slow[:, :3] / np.maximum(slow[:, 3:], 1e-3), 1e-3))
    many = np.bincount(point, is_skin)
    middle = np.stack([np.bincount(point, tone[:, k] * is_skin) for k in range(3)], 1) / np.maximum(many, 1)[:, None]
    seam = (np.bincount(point)[point] > 1)
    off = np.where((seam & is_skin & (many[point] > 1))[:, None], np.clip(middle[point] - tone, -.8, .8), 0)
    tri = node.reshape(-1, 3)
    net = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    for _ in range(40):
        off = np.where(seam[:, None], off, soft(off, net, 1, 1.) * .94)
    much, _ = draw((at * size).astype(np.float32), np.arange(skins.size).reshape(-1, 3), (size, size), off[node].astype(np.float32))
    return np.exp(much * bare[..., None])


# --- Eyes, lashes, mouth ------------------------------------------------------------------------------------------------------------------

def made_up(sheet, src, done):
    """Lips, rouge and the colour round the eyes as the front picture has them. Of the picture's light and dark only the lips' are taken: the rest may be shadow."""
    where, home, at = sheet.where, sheet.home, sheet.more[:, 14:17]
    skin = src.tone * src.gain * TONE["light"]
    inner = where["lips"] > .8
    want = skin * np.clip(src.like.lip_paint / src.like.paint, .15, 1.6)
    lips = np.clip(want / np.maximum(np.median(done[inner], 0), 1e-3), .25, 1.8)
    done = done * (1 + where["lips"][:, None] * TONE["makeup"] * (lips - 1))
    if not hasattr(src, "paint"):
        src.paint = src.like.make_up()
    ratio = sample(src.paint, np.clip(at[:, :2], 0, 1))
    tint = np.clip(ratio / np.maximum(grey(ratio), 1e-3)[:, None], .88, 1.12)
    eye = ease(.0015, .004, where["eye"]) * ease(.017, .009, where["eye"]) * ease(.004, .008, where["brow"])
    cheek = np.exp(-((np.abs(home[:, 0]) - .042) / .017) ** 2 - ((home[:, 2] + .006) / .020) ** 2) * (home[:, 1] < -.045)
    much = np.maximum(eye, cheek) * ease(.35, .7, at[:, 2]) * (1 - where["lips"]) * TONE["makeup"]
    told("made up", "lips by", lips.round(2))
    return done * (1 + much[:, None] * (tint - 1))


def paint_eye(size=1024):
    """One sheet for both eyes: white with veins, an iris with threads, a pupil. Measured on the plain head, in millimetres from the middle of the pupil."""
    f = np.nonzero(SLOT == SLOTS.index("eye"))[0]
    f = f[V[F[f][:, 0], 0] > 0]
    tri = np.concatenate([np.stack([F[f][:, j], *(F[f][:, k] for k in ks)], 1) for j, ks in ((0, (1, 2)),)] + [F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
    uv = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
    mid = pupils_of(V)[0]
    got, seen = draw((uv * size).astype(np.float32), np.arange(len(uv)).reshape(-1, 3), (size, size), V[tri.reshape(-1)].astype(np.float32))
    x, z = (got[..., 0] - mid[0]) * 1000, (got[..., 2] - mid[2]) * 1000
    r, turn = np.hypot(x, z), np.arctan2(z, x)
    rng = np.random.default_rng(9)
    threads = sum(rng.uniform(.5, 1) * np.sin(turn * k + rng.uniform(0, 6.28) + .35 * r * rng.uniform(-1, 1)) for k in rng.integers(18, 150, 26)) / 5
    threads = np.clip(threads, -1.4, 1.4)[..., None]
    base = np.array(SPEC["eyes"]["colour"])
    inner = ease(3.4, 2.2, r)[..., None]
    iris = base * (1 + .45 * threads) * (1 + .5 * ease(2.6, 5.1, r)[..., None]) * (1 - inner * .35) + inner * base * (.6, .35, .1)
    iris *= (1 - .86 * ease(4.8, 6.0, r))[..., None]
    white = np.array((.80, .725, .67)) * SPEC["eyes"]["white"] * (1 - .45 * ease(6.5, 12, r))[..., None]
    q = np.stack([x, z, 0 * x], 2).reshape(-1, 3) * .001
    veins = ease(.035, .0, np.abs(noise(q, .0045, 3, 3) - .5)).reshape(size, size) * ease(6.5, 11, r) * noise(q, .006, 4, 1).reshape(size, size)
    white = white * (1 - veins[..., None] * np.array((.10, .42, .42)))
    rim = ease(5.65, 6.45, r + .12 * threads[..., 0])[..., None]
    out = (iris * (1 - rim) + white * rim) * (.02 + .98 * ease(1.75, 2.05, r)[..., None])
    paint.save(OUT, WHO + "_eye_colour", spread(paint.to_srgb(out.astype(np.float32)), seen, 12))


def paint_lash(size=1024):
    """Six rows of lashes, each from its lid downwards: the three upper rows of both eyes, then the three lower."""
    a, rng = np.zeros((size, size), np.float32), np.random.default_rng(5)
    f = F[SLOT == SLOTS.index("lash")]
    uv = UV[SLOT == SLOTS.index("lash")][f >= 0]
    rows = np.floor((uv[:, 1] - .001) * 6).astype(int)
    yy = np.arange(size)
    for row in range(6):
        high, low = uv[rows == row, 1].max() * size, uv[rows == row, 1].min() * size
        upper = row >= 3
        for u0 in np.arange(4, size - 4, 9. if upper else 15.):
            long = rng.uniform(.55, .98) * (high - low)
            u, lean, wide = u0 + rng.normal(0, 2.5), rng.normal(0, 7), rng.uniform(1.0, 1.5) * (1 if upper else .8)
            pull = 6 * math.sin(u0 / 13 + row)    # they stand in small bunches
            for y in yy[int(max(0, high - long)):int(high) + 1]:
                g = (high - y) / long
                x = u + lean * g * g + pull * g * (1 if upper else .5)
                w = wide * max(0, 1 - g) ** .6
                xs = np.arange(int(x - w - 1), int(x + w + 2)).clip(0, size - 1)
                a[y, xs] = np.maximum(a[y, xs], np.clip(w + .5 - np.abs(xs + .5 - x), 0, 1) * min(1, 2.4 * (1 - g)))
    hair = SPEC["hair"].get("hair") or {}
    dark = np.array((.016, .011, .009)) * (1 + 2 * (hair.get("white") or 0))
    paint.save(OUT, WHO + "_lash_colour", np.concatenate([np.broadcast_to(paint.to_srgb(dark), (size, size, 3)), a[..., None]], 2).astype(np.float32))


def paint_mouth():
    """Gums and tongue on the left half of a sheet, the dark inside of the cheeks on the right; and the teeth."""
    for name, size in (("mouth", 1024), ("teeth", 512)):
        f = np.nonzero(SLOT == SLOTS.index(name))[0]
        tri = np.concatenate([F[f][:, :3], F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
        uv = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
        got, seen = draw((uv * size).astype(np.float32), np.arange(len(uv)).reshape(-1, 3), (size, size), np.concatenate([V, JAW[:, None]], 1)[tri.reshape(-1)].astype(np.float32))
        q, jaw = got[seen][:, :3], got[seen][:, 3:]
        deep = ease(-.095, -.060, q[:, 1])
        if name == "mouth":
            inside = np.nonzero(seen)[1] > size * .5
            c = np.where(inside[:, None], (.22, .055, .050), (.40, .125, .115)) * (1 + .3 * (noise(q, .003, 6, 2) - .5))[:, None]
            rough, light_ = np.full(len(q), .34), .8
        else:
            edge = ease(.006, .0, np.abs(q[:, 2] + .034))[:, None]    # clearer towards their edge
            c = np.array((.56, .475, .37)) * (1 - .42 * jaw) * (1 - .10 * edge) * (1 + .10 * (noise(q, (.004, .004, .001), 6, 2) - .5))[:, None]
            rough, light_ = np.full(len(q), .26), .5
        shade = (1 - .75 * deep) * (1 - .25 * jaw[:, 0])    # the upper ones stand in the shade of the lip, and still they are what one sees of a mouth: the lower ones hold back
        back = lambda v: (lambda a: (a.__setitem__(seen, v), a)[1])(np.zeros((size, size, v.shape[1]), np.float32))
        paint.save(OUT, f"{WHO}_{name}_colour", spread(paint.to_srgb(back(c * (.35 + .65 * shade)[:, None])), seen, 12))
        paint.save(OUT, f"{WHO}_{name}_masks", spread(back(np.stack([rough, np.full(len(q), light_), shade], 1)), seen, 12))
    y, x = np.mgrid[0:256, 0:256] / 255.
    return x, y


def paint_shade(size=256):
    """The soft shadow of the lids on the eye, on a strip that lies over it: dark at the lids, clear in the middle."""
    f = SLOT == SLOTS.index("shade")
    v, uv = F[f][F[f] >= 0], UV[f][F[f] >= 0]
    lid = np.linalg.norm(V[v][:, None] - V[:FACE][np.linalg.norm(V[:FACE, None] - MARK[36:48][None], axis=2).min(1) < .003][None], axis=2).min(1)
    f3 = np.concatenate([F[f][:, :3], F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
    far = np.zeros(N, np.float32)
    far[v] = lid
    uv3 = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
    got, seen = draw((uv3 * size).astype(np.float32), np.arange(len(uv3)).reshape(-1, 3), (size, size), far[f3.reshape(-1)][:, None])
    a = np.where(seen, .60 * ease(.0024, .0, got[..., 0]), 0)
    paint.save(OUT, WHO + "_shade_colour", np.concatenate([np.broadcast_to(paint.to_srgb(np.array((.10, .03, .025))), (size, size, 3)), spread(a[..., None].astype(np.float32), seen, 8)], 2).astype(np.float32))


# --- Expressions --------------------------------------------------------------------------------------------------------------------------

LOOKS_AT = dict(eyeLookUp=(20, 0), eyeLookDown=(-24, 0), eyeLookIn=(0, -26), eyeLookOut=(0, 26))    # degrees up, and out from the nose: as far as the lids go with them


def shut(p, move, eye):
    """A blink that closes: the kit's fits its plain face, and on others a slit stays. The upper lid goes the rest of the way, and none of it into the eye. move: how far a blink takes every point; changed in place."""
    own, c, r = eye
    roots = np.unique(ROOT[of("lash")])    # they stand along the edges of the lids
    roots = roots[V[roots, 0] * c[0] > 0]
    high = V[roots, 2] > MARK[42:48, 2].mean() - .0005
    upper, lower = (roots[k][np.argsort(V[roots[k], 0])] for k in (high, ~high))
    move = move.copy()
    share = np.clip(-move[:SKIN, 2], 0, None)
    share = np.minimum(1, share / np.percentile(-move[upper, 2], 80))
    near = (np.abs(p[:SKIN, 0] - c[0]) < .024) & (np.abs(p[:SKIN, 2] - c[2]) < .022) & (p[:SKIN, 1] < c[1] + .004)

    def slit():
        q = p + move
        i, j = np.argsort(q[upper, 0]), np.argsort(q[lower, 0])
        at = np.linspace(max(q[upper, 0].min(), q[lower, 0].min()) + .002, min(q[upper, 0].max(), q[lower, 0].max()) - .002, 24)
        return at, np.interp(at, q[upper, 0][i], q[upper, 2][i]) - np.interp(at, q[lower, 0][j], q[lower, 2][j])
    before = slit()[1].max()
    for _ in range(3):
        at, gap = slit()
        more = lambda x: np.interp(x, at, np.maximum(0, gap + .0012)) * ease(at[0] - .0020, at[0] + .0004, x) * ease(at[-1] + .0020, at[-1] - .0004, x)    # the corners stay where they are
        move[:SKIN, 2] -= more(p[:SKIN, 0] + move[:SKIN, 0]) * share * near
        move[upper, 2] -= more(p[upper, 0] + move[upper, 0])
    bulge = max(0, c[1] - p[own][:, 1].min() - r)    # the front of the eye bulges: a lid slides over it, not through it, at every moment
    first = np.linalg.norm(p[:SKIN] - c, axis=1)
    most = 0
    for part in (.4, .6, .8, 1):
        d = p[:SKIN] + move[:SKIN] * part - c
        off = np.linalg.norm(d, axis=1)
        least = np.minimum(r + .0004 + bulge * ease(.0072, .0030, np.hypot(d[:, 0], d[:, 2])), first)    # the inner edge of a lid lies deeper by right
        push = np.where(near & (share > .05) & (off > .8 * r) & (d[:, 1] < -.4 * r), np.maximum(0, least - off), 0) / part
        most = max(most, push.max())
        move[:SKIN] += (d / off[:, None]) * np.maximum(push, soft(push, NET, 2))[:, None]
    # The lower lid comes up and forward to meet it, or one looks down into the slit between them.
    edge = np.linalg.norm(V[:SKIN, None] - V[lower][None], axis=2)
    meet = ease(.0055, .0008, edge.min(1)) * (V[:SKIN, 2] < MARK[42:48, 2].mean()) * (share < .3)
    q = p + move
    i, x = np.argsort(q[upper, 0]), q[:SKIN, 0]
    ahead = np.clip(np.interp(x, q[upper, 0][i], q[upper, 1][i]) + .0002 - q[lower[edge.argmin(1)], 1], -.0016, 0)
    ends = ease(at[0] - .0020, at[0] + .0015, x) * ease(at[-1] + .0020, at[-1] - .0015, x)
    move[:SKIN] += np.stack([0 * x, ahead, 0 * x + .0007], 1) * soft(meet * ends, NET, 1)[:, None]
    print("BLINK", f"left open by {1000 * before:.2f} mm, now {1000 * slit()[1].max():.2f}; pushed out of the eye by {1000 * most:.2f}")
    return move[:SKIN]


def expressions(p, s, R, still):
    """How far each of the 53 moves every point. The kit moves the lids when the eyes turn, but not the eyes: they are turned here."""
    out = s * (E @ R.T)
    out[:, :SKIN] *= (1 - still)[None, :, None]    # the seam to the body stands still
    clear = of("wet", "shade")
    for side, name in enumerate(("eyeBlink_L", "eyeBlink_R")):
        i = KIT["names"].index(name)
        out[i] *= 1 - REST[side]
        was = out[i, :SKIN].copy()
        out[i, :SKIN] = shut(p, out[i], balls(p)[side])
        out[i] += bound(p, out[i, :SKIN] - was) * (np.arange(N) >= SKIN)[:, None] * np.isin(np.arange(N), of("lash", "wet", "shade"))[:, None]
        over = clear[p[clear, 0] * (1 - 2 * side) > 0]    # what lies over the open eye goes into it, behind the lids
        out[i, over] = (balls(p)[side][1] - p[over]) * .4
    lash = of("lash")
    out[:, lash] = out[:, ROOT[lash]] + (out[:, lash] - out[:, ROOT[lash]]) * .8    # they are shorter now
    eyes = balls(p)
    for i, name in enumerate(KIT["names"]):
        kind, _, side = name.partition("_")
        if kind in LOOKS_AT:
            own, c, _ = eyes[side == "R"]
            up, away = (math.radians(a) for a in LOOKS_AT[kind])
            away *= 1 if side == "L" else -1
            Rx = np.array(((1, 0, 0), (0, math.cos(up), math.sin(up)), (0, -math.sin(up), math.cos(up))))
            Rz = np.array(((math.cos(away), -math.sin(away), 0), (math.sin(away), math.cos(away), 0), (0, 0, 1)))
            out[i, own] = (p[own] - c) @ (Rz @ Rx).T - (p[own] - c)
    return out


# --- On to the body -----------------------------------------------------------------------------------------------------------------------

def zipped(a, b, p, normal):
    """Triangles between two rings of points about the neck, each in order round it: of all ways to sew them, the one with the least cloth, and none of it folded over. normal: which way the surface looks at a place."""
    middle = p[a, 1].mean()

    def round_it(ring):
        t = np.unwrap(np.arctan2(p[ring, 0], -(p[ring, 1] - middle)))
        return ring[::-1] if t[-1] < t[0] else ring
    a, b = round_it(np.asarray(a)), round_it(np.asarray(b))
    a = np.roll(a, -int(np.argmin(np.abs(p[a, 0]) + 9 * (p[a, 1] > middle))))    # they begin in front, at two points that lie together
    b = np.roll(b, -int(np.argmin(np.linalg.norm(p[b] - p[a[0]], axis=1))))
    a, b = np.append(a, a[0]), np.append(b, b[0])
    A, B = p[a], p[b]
    n, m = len(a) - 1, len(b) - 1

    def price(x, y, z):
        cross = np.cross(y - x, z - x)
        size, up = np.linalg.norm(cross, axis=-1), normal(((x + y + z) / 3).reshape(-1, 3)).reshape(x.shape)
        return size, (cross * up).sum(-1) / np.maximum(size, 1e-12)
    wide = lambda q, k: np.broadcast_to(q[:, None] if k else q[None], (n + 1, m + 1, 3))
    corner, other = wide(A, 1), wide(B, 0)
    along_a, facing_a = price(corner[:-1], other[:-1], corner[1:])
    along_b, facing_b = price(corner[:, :-1], other[:, :-1], other[:, 1:])
    side = np.sign(np.median(facing_a[np.arange(n), np.minimum(np.arange(n) * m // n, m)]))
    along_a, along_b = (size + .01 * (facing * side < .35) + 1e-6 for size, facing in ((along_a, facing_a), (along_b, facing_b)))    # a fold costs as much as a palm of cloth
    best, came = np.full((n + 1, m + 1), np.inf), np.zeros((n + 1, m + 1), int)
    best[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and best[i - 1, j] + along_a[i - 1, j] < best[i, j]:
                best[i, j], came[i, j] = best[i - 1, j] + along_a[i - 1, j], 1
            if j and best[i, j - 1] + along_b[i, j - 1] < best[i, j]:
                best[i, j], came[i, j] = best[i, j - 1] + along_b[i, j - 1], 2
    out, i, j = [], n, m
    while i or j:
        if came[i, j] == 1:
            i -= 1
            out.append((a[i], b[j], a[i + 1]))
        else:
            j -= 1
            out.append((a[i], b[j], b[j + 1]))
    print("ZIPPED with", int(best[n, m] // .01), "folds")
    return out[::-1]


def in_one(her, outfit, skeleton):
    """<who>_whole.fbx: the clothes as more slots of the body, which keeps its morph targets."""
    both = []
    for o in (her, outfit):
        new = o.copy()
        new.data = o.data.copy()
        bpy.context.scene.collection.objects.link(new)
        both.append(new)
    count = len(both[0].data.vertices)
    n = [np.empty(len(o.data.loops) * 3, np.float32) for o in both]
    for o, a in zip(both, n):
        o.data.corner_normals.foreach_get("vector", a)
    alone(both[1], both[0])
    bpy.ops.object.join()
    whole = both[0]
    whole.name = whole.data.name = WHO + "_whole"
    whole.data.normals_split_custom_set(np.concatenate(n).reshape(-1, 3))
    export(OUT, WHO + "_whole", whole, skeleton)
    os.remove(os.path.join(OUT, WHO + "_whole.blend"))
    print("WHOLE", count, "points and the clothes'", len(whole.data.vertices) - count, [m.name for m in whole.data.materials], len(whole.data.shape_keys.key_blocks) - 1, "expressions")
    bpy.data.objects.remove(whole)


def main():
    os.makedirs(OUT, exist_ok=True)
    her, skeleton = the_body()
    P = places(her).astype(float) / 100
    slots = [m.name.split(".")[0] for m in her.data.materials]
    T, L = triangles(her)
    of_slot = np.empty(len(T), int)
    her.data.loop_triangles.foreach_get("material_index", of_slot)
    skins, cloths = T[of_slot == slots.index("skin")], T[of_slot != slots.index("skin")]
    skin_uv = corners(her, "UVMap")[L[of_slot == slots.index("skin")]]    # per corner of each triangle: at a seam one point has two places
    cloth_tree = BVHTree.FromPolygons([Vector(v) for v in P], [list(map(int, t)) for t in cloths]) if len(cloths) else BVHTree.FromPolygons([Vector((0, 0, -9)), Vector((1, 0, -9)), Vector((0, 1, -9))], [(0, 1, 2)])

    # The shape.
    src = the_source()
    src.colour, src.normal, src.rough = (src.picture(k) for k in ("colour", "normal", "rough"))
    want = np.array(((LOOK["apart"], 0, 0), (-LOOK["apart"], 0, 0))) + EYES
    w, s, R, t = bent(src.at, src.tris, src.normals, src.hairy, want, np.arange(0, FACE, 2), 28)
    lying = laid(s * (V + np.tensordot(w, I, 1)) @ R.T + t, src)
    told("the source is measured")
    src.like = Pictured() if "front" in (SPEC["pictures"] or {}) else None
    if src.like:
        p, s, R = as_pictured(src.like)
    else:
        like = like_their_body(P, skins) if LOOK["like_body"] else None
        p = somebody(w, s, R, t, lying, like)
    p, theirs, rim = necked(p, P, skins, cloth_tree)
    level = P
    p, P = sloped(p, P, skins, rim)
    cloth_tree = BVHTree.FromPolygons([Vector(v) for v in P], cloths.tolist()) if len(cloths) else cloth_tree
    put(her, P * 100)
    lifted = P[np.linalg.norm(P - level, axis=1) > 2e-4]
    told("the shape is made")

    # The colours. First the face, then the body in its tone, then the neck, which goes over from one to the other.
    size = 4096 if src.colour.shape[0] >= 4096 else 2048
    plain = object_of(lying, np.nonzero(SLOT < 2)[0], "plain")
    src.corners = corners_of(src.o, "src")
    surveyed(plain, src)
    path = os.path.join(OUT, WHO + "_skin_colour.png")
    jaw = src.tone / grey(src.tone) * (grey(src.jaw) * grey(src.tone)) ** .5 * .5 + src.jaw * .5    # the jaw alone has beard and shade in it: arms came out greyer than the face
    was, finished = as_body_left_it(path)
    joints = [(np.array(b.head_local) / 100, *((.0095, .30) if "_01_" in b.name else (.0085, .34) if "_02_" in b.name else (.0110, .24))) for b in skeleton.data.bones if re.fullmatch(r"(index|middle|ring|pinky|thumb)_0[123]_[lr]", b.name)]
    joints += [(np.array(b.head_local) / 100 + (0, .02, 0), .030, .16) for b in skeleton.data.bones if b.name in ("lowerarm_l", "lowerarm_r")]
    bare = ease(.05, .6, pixels(os.path.join(OUT, WHO + "_skin_masks.png"))[..., 1])    # no light goes into cloth
    path = os.path.join(OUT, WHO + "_skin_normal.png")
    flat, settled = as_body_left_it(path)
    skin, relief = toned(paint.to_light(pixels(was)), pixels(flat), jaw * src.gain * TONE["light"], P, skins, skin_uv, bare, joints, TONE["life"] * min(1, max(.45, float(grey(src.tone * src.gain)) / .20)), p[rim])
    paint.save(OUT, WHO + "_skin_colour", paint.to_srgb(skin))
    finished()
    paint.save(OUT, WHO + "_skin_normal", relief)
    settled()
    tri, b, _ = nearest(P.astype(np.float32), skins.astype(np.int32), p[:SKIN].astype(np.float32))
    alone_ = np.concatenate([skin * bare[..., None], bare[..., None]], 2).astype(np.float32)
    beside = sample(sum(blur(alone_, wide) * k for wide, k in ((8, 1.), (40, 1e-2), (120, 1e-4))), (skin_uv[tri] * b[..., None]).sum(1))    # the skin's, not that of a strap on it
    beside = beside[:, :3] / np.maximum(beside[:, 3:], 1e-9)
    fade = theirs.copy()
    even = ease(-.070, -.135, V[:SKIN, 2] + .12 * np.maximum(0, V[:SKIN, 1] + .03))[:, None]    # below the jaw a scan's own tone goes over into that of the body, long before the seam
    even = np.exp(np.log(np.maximum(beside, 1e-3) / np.maximum(src.under * src.gain * TONE["light"], 1e-3)).clip(-.7, .7) * even)
    brow = .55 * ease(.045, .080, V[:SKIN, 2]) * (src.normal is not None)    # and a forehead that was lit by a bluer light comes back to the colour of the cheeks, not to their brightness
    red = np.log(np.maximum(src.tone, 1e-3)) - np.log(np.maximum(src.under, 1e-3))
    even = even * np.exp((red - .35 * red.mean(1, keepdims=True)).clip(-.5, .5) * np.reshape(brow, (-1, 1)))
    src.even = even.astype(np.float32)
    fade[rim] = 1
    blend = np.pad(np.concatenate([beside, fade[:, None]], 1), ((0, N - SKIN), (0, 0)))
    hollow = hollows(p)
    for k in (0, 1):
        tile(k, plain, src, size if k == 0 else 2048, blend, hollow, p)
    paint_eye()
    paint_lash()
    paint_mouth()
    paint_shade()
    if src.like:
        drawn_beside(src.like, p)
    for o in (plain, src.o):
        bpy.data.objects.remove(o)
    told("the pictures are painted")

    # One mesh: the body without its old head, the new one, and a ring of triangles between them.
    names = [g.name for g in her.vertex_groups]
    pull_old = np.zeros((len(P), len(names)))
    for v in her.data.vertices:
        for g in v.groups:
            pull_old[v.index, g.group] = g.weight
    tree = KDTree(len(np.unique(skins)))
    for n in np.unique(skins):
        tree.insert(P[n], int(n))
    tree.balance()
    pull = np.zeros((N, len(names)))
    for n in range(SKIN):
        near = tree.find_n(p[n], 4)
        k = np.array([1 / (d + .002) for *_, d in near])
        pull[n] = (pull_old[[j for _, j, _ in near]] * k[:, None]).sum(0) / k.sum()
    pull[:SKIN] = soft(pull[:SKIN], NET, 4)
    whole = np.ones(N)
    whole[:SKIN] = ease(-.030, .010, p[:SKIN, 2] - (1.558 + .25 * np.clip(p[:SKIN, 1], -.1, .05)))
    pull *= 1 - whole[:, None]
    pull[:, names.index("head")] += whole
    pull = limit(pull / np.maximum(pull.sum(1, keepdims=True), 1e-6))

    outfit = her.copy()
    outfit.data = her.data.copy()
    bpy.context.scene.collection.objects.link(outfit)
    outfit.name = outfit.data.name = WHO + "_outfit"

    def only(o, wanted):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if (slots[f.material_index] in ("clothes", "shoes")) != wanted], context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.to_mesh(o.data)
        bm.free()
        for i in reversed(range(len(o.data.materials))):
            if (slots[i] in ("clothes", "shoes")) != wanted:
                o.data.materials.pop(index=i)
    only(outfit, True)
    only(her, False)
    put(outfit, wear.collar_in(outfit, places(outfit).astype(float), p[:SKIN] * 100, SKIN_TRI, places(her) * 1., triangles(her)[0]))

    q = places(her).astype(float) / 100
    tri, b, off = nearest(p[:SKIN].astype(np.float32), SKIN_TRI, q.astype(np.float32))
    on_rim = np.isin(SKIN_TRI[tri], rim)
    line = np.concatenate([p[rim] * (1 - t) + p[np.roll(rim, -1)] * t for t in (0, .25, .5, .75)])
    beside_rim = np.min([np.linalg.norm(q - v, axis=1) for v in line], axis=0) < .010    # nor slivers along the seam
    under = ((b * ~on_rim).sum(1) > .02) & (off < .05) | beside_rim | (q[:, 2] > 1.58)
    bm = bmesh.new()
    bm.from_mesh(her.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(under & (q[:, 2] > 1.38) & (np.abs(q[:, 0]) < .16))[0]], context="VERTS")
    for _ in range(20):    # where the edge touches itself it cannot be sewn
        bad = [v for v in bm.verts if v.co.z > 130 and (not v.link_faces or sum(e.is_boundary for e in v.link_edges) > 2)]
        if not bad:
            break
        bmesh.ops.delete(bm, geom=bad, context="VERTS")
    islands = sorted(pieces(bm), key=len)
    bmesh.ops.delete(bm, geom=[v for i in islands[:-1] if min(v.co.z for v in i) > 130 for v in i], context="VERTS")
    bm.to_mesh(her.data)
    bm.free()
    count = len(her.data.vertices)

    head = object_of(p, np.arange(len(F)), "head")
    put(head, p * 100)
    morphs = expressions(p, s, R, theirs)
    head.shape_key_add(name="Basis")
    for name, d in zip(KIT["names"], morphs):
        key = head.shape_key_add(name=name)
        key.data.foreach_set("co", ((p + d) * 100).astype(np.float32).ravel())
        key.value = 0
    for j, n in enumerate(names):
        g = head.vertex_groups.new(name=n)
        for v in np.nonzero(pull[:, j] > .004)[0]:
            g.add([int(v)], float(pull[v, j]), "REPLACE")
    parts = np.tile((0., 0, 0, 1), (N, 1))
    low = np.nonzero(p[:SKIN, 2] < 1.58)[0]
    parts[low, 0] = covered(p[low], normals(p)[low], cloth_tree)
    head.data.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", parts.astype(np.float32).ravel())
    her.shape_key_add(name="Basis")
    custom = np.empty(len(her.data.loops) * 3, np.float32)
    her.data.corner_normals.foreach_get("vector", custom)
    alone(head, her)
    bpy.ops.object.join()
    q = places(her).astype(float) / 100
    new = np.arange(N) + count
    assert np.allclose(q[new], p, atol=1e-4), "the head's points have moved in the list"
    body_tri = triangles(her)[0]
    body_tri = body_tri[(body_tri < count).all(1)]
    loops = [l for l in rim_of(body_tri, count) if q[l, 2].mean() > 1.36 and np.abs(q[l, 0]).max() < .25]
    if not loops:
        raise SystemExit("STOP: the body has no open neck to sew the head to")
    ring = np.array(max(loops, key=len))
    turn = np.cross(P[skins[:, 1]] - P[skins[:, 0]], P[skins[:, 2]] - P[skins[:, 0]])
    band = zipped(new[rim], ring, q, lambda at: unit(turn[nearest(P.astype(np.float32), skins.astype(np.int32), at.astype(np.float32))[0]]))
    bm = bmesh.new()
    bm.from_mesh(her.data)
    bm.verts.ensure_lookup_table()
    uv, slot = bm.loops.layers.uv["UVMap"], [m.name.split(".")[0] for m in her.data.materials].index("skin")
    middle = np.array([q[list(v)].mean(0) for v in band])
    under_it = nearest(P.astype(np.float32), skins.astype(np.int32), middle.astype(np.float32))[0]

    # Which part of the sheet each of the body's triangles lies on: past a seam lies another.
    corner = np.unique(np.concatenate([skins.reshape(-1, 1), np.round(skin_uv.reshape(-1, 2) * 1e5).astype(int)], 1), axis=0, return_inverse=True)[1].reshape(-1, 3)
    sheet = ict.apart(np.concatenate([corner, np.full((len(corner), 1), -1)], 1), corner.max() + 1)[corner[:, 0]]
    exact = {}
    for k in np.unique(sheet[under_it]):
        mine = np.nonzero(sheet == k)[0]
        ends = np.unique([i for v, t in zip(band, under_it) if sheet[t] == k for i in v])
        t, b, far = nearest(P.astype(np.float32), skins[mine].astype(np.int32), q[ends].astype(np.float32))
        exact.update({(k, int(i)): u for i, u, d in zip(ends, (skin_uv[mine[t]] * b[..., None]).sum(1), far) if d < .006})

    def on_sheet(v, t):
        """Places on the body's sheet for a triangle beside one of the body's own: where its corners lie, or the same shape shrunk until it lies inside that one."""
        there = [exact.get((sheet[t], int(i))) for i in v]
        if all(u is not None for u in there) and abs(np.linalg.det([there[1] - there[0], there[2] - there[0]])) > 1e-9:
            return dict(zip(v, there))
        A, B, C = P[skins[t]]
        shares = np.linalg.lstsq(np.stack([B - A, C - A], 1), (q[list(v)] - A).T, rcond=None)[0].T
        off = shares - shares.mean(0)
        shares = 1 / 3 + off / max(1e-9, 3.2 * max(-off.min(), off.sum(1).max()))
        return dict(zip(v, skin_uv[t, 0] + shares @ (skin_uv[t, 1:] - skin_uv[t, 0])))
    ids = np.unique(np.array(band))
    t, b, _ = nearest(P.astype(np.float32), skins.astype(np.int32), q[ids].astype(np.float32))
    where = dict(zip(ids.tolist(), (skin_uv[t] * b[..., None]).sum(1)))    # where the old body had that place, on its sheet
    round_ = {(l.vert.index, l.link_loop_next.vert.index) for f in bm.faces for l in f.loops}
    for v, tri in zip(band, under_it):    # it faces as its neighbour on the head or the body does. By where it lies one cannot tell: some stand on edge
        v = v[::-1] if any(e in round_ for e in ((v[0], v[1]), (v[1], v[2]), (v[2], v[0]))) else v
        try:
            f = bm.faces.new([bm.verts[int(i)] for i in v])
        except ValueError:
            continue
        f.material_index, f.smooth = slot, True
        spots = {i: where[i] for i in v}
        long = max(np.linalg.norm(q[a] - q[b]) for a, b in zip(v, (v[1], v[2], v[0])))
        if np.ptp(np.array(list(spots.values())), axis=0).max() > long:    # its corners lie on different parts of the sheet
            spots = on_sheet(v, tri)
        for l in f.loops:
            l[uv].uv = spots[l.vert.index]
    bm.to_mesh(her.data)
    bm.free()
    print("SEWN", len(rim), "points to", len(ring), "with", len(band), "triangles")

    # The body keeps the shading it had, the head its own, and at the seam it is one surface.
    her.data.update()
    flat = np.empty(len(her.data.vertices) * 3, np.float32)
    her.data.vertices.foreach_get("normal", flat)
    flat = flat.reshape(-1, 3)
    at = np.empty(len(her.data.loops), int)
    her.data.loops.foreach_get("vertex_index", at)
    shading = flat[at].copy()
    first = len(custom) // 3
    old = np.ones(len(at), bool)
    old[first:] = False
    risen = np.zeros(len(flat), bool)    # and where it was given its slope
    if len(lifted):
        tree = KDTree(len(lifted))
        for i, v in enumerate(lifted):
            tree.insert(v, i)
        tree.balance()
        risen[:count] = [tree.find(v)[2] < 1e-5 for v in q[:count]]
    near_ring = np.isin(at, ring) | risen[at]
    shading[:first] = np.where(near_ring[:first, None], shading[:first], custom.reshape(-1, 3))
    her.data.normals_split_custom_set(unit(shading))
    for key in her.data.shape_keys.key_blocks:
        key.value = 0

    order = ["skin", *SLOTS]
    mats = [m.name.split(".")[0] for m in her.data.materials]
    index = np.empty(len(her.data.polygons), np.int32)
    her.data.polygons.foreach_get("material_index", index)
    index = np.array([order.index(m) for m in mats])[index]
    her.data.materials.clear()
    for n in order:
        her.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    her.data.polygons.foreach_set("material_index", index.astype(np.int32))
    for o in (her, outfit):
        o.parent = skeleton
        o.modifiers.clear()
        o.modifiers.new("Armature", "ARMATURE").object = skeleton

    region = zone(V[:SKIN])
    region = np.stack([region["scalp"], ease(.009, .004, region["brow"]), region["lips"], region["ear"], ease(.005, .001, region["eye"])], 1)
    np.savez_compressed(os.path.join(OUT, WHO + "_face.npz"), P=p.astype(np.float32), F=F, UV=UV, tile=np.where(SLOT < 2, SLOT, -1), part=SLOT, names=SLOTS, region=region.astype(np.float32), regions=("scalp", "brows", "lips", "ears", "lids"),
                        plain=V.astype(np.float32), normal=normals(p).astype(np.float32))
    if outfit.data.polygons:
        export(OUT, WHO + "_outfit", outfit, skeleton)
        os.remove(os.path.join(OUT, WHO + "_outfit.blend"))
    else:    # they wear nothing: no file says so, nor one from the last time
        bpy.data.objects.remove(outfit)
        outfit = None
        if os.path.exists(os.path.join(OUT, WHO + "_outfit.fbx")):
            os.remove(os.path.join(OUT, WHO + "_outfit.fbx"))
    export(OUT, WHO, her, skeleton)
    if outfit and os.environ.get("HUMAN_WHOLE"):    # Unreal before 5.9 wants body and clothes in one mesh
        in_one(her, outfit, skeleton)
    tris = {m: 0 for m in order}
    for f in her.data.polygons:
        tris[order[f.material_index]] += len(f.vertices) - 2
    told("FACE", WHO, "head", sum(v for k, v in tris.items() if k != "skin"), "triangles", tris, "expressions", len(her.data.shape_keys.key_blocks) - 1)


if __name__ == "__main__":
    main()
