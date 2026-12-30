"""Makes a person's body: a MakeHuman body in MakeHuman community clothes, standing exactly as Unreal's mannequin does so its animations fit.
The clothes are hung on it by a cloth simulation. It has no head worth keeping: face.py gives it one.

Run by human.py: blender -b -P body.py -- <assets folder> <out folder> <person file> [<bare body of a MetaHuman, .fbx>]
An open person's body is whole, feet and all, in painted underwear, for everything they wear can be taken off.
Writes <who>_body.blend, the maps of skin, clothes and shoes, and <who>_body.json, what the materials need to know.

Slot 0 is skin and slot 1 is shirt and trousers, with textures of the person's own: a sheet of skin and one of clothes, the shirt on the top three fifths and the
trousers below. Vertex colours: R 1 on skin that clothes cover, G 0 shirt or 1 trousers, A 1 skin or 0 cloth.
The clothes sheet holds how much of the shirt or trouser colour each spot gets, divided by six.
"""
import glob
import json
import math
import os
import re
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake
import cloth
import metahuman
import figure
import paint
import person
import skirts
import trims
import wear
from poses import ARMS_DOWN
from mesh import attribute, corners, export, limit, pieces, places, read, soft, tree_of, triangles
from raster import draw, spread

FOLDER, OUT, FILE, *BARE = sys.argv[sys.argv.index("--") + 1:]    # BARE: a MetaHuman's body from Unreal, to dress that one instead
PACKS = os.path.join(FOLDER, "packs")
SLOTS = ["skin", "clothes", "shoes"]
SPLIT = .4  # the trousers' share of the clothes sheet, and beside them a strip for whatever is worn underneath
STRIP = .84
FRAMES = 32  # how long the clothes get to settle


def services():
    import importlib
    base = [k for k in sys.modules if k.endswith(".mpfb")][0]
    return (importlib.import_module(base + ".services.humanservice").HumanService,
            importlib.import_module(base + ".services.targetservice").TargetService)


def find(path):
    if os.path.isdir(os.path.join(PACKS, path)):
        return os.path.join(PACKS, path)
    raise SystemExit("missing " + path)


def maps(folder, kind=".mhmat"):
    """The colour and normal textures that an asset names."""
    found = {}
    for f in sorted(glob.glob(os.path.join(folder, "*" + kind))):
        for line in open(f, encoding="utf-8", errors="ignore"):
            m = re.match(r"\s*(diffuse|normalmap)Texture\s+(.+?)\s*$", line)
            if m:
                p = os.path.join(folder, os.path.basename(m[2]))
                if os.path.exists(p):
                    found.setdefault(m[1], p)
        break
    if folder.endswith("polo_shirt"):
        found["normalmap"] = os.path.join(folder, "Polo_Normal_OpenGL.png")
    return found



def mannequin():
    """Unreal's skeleton, in centimetres, as an armature called root."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=os.path.join(FOLDER, "skeleton.fbx"))
    new = set(bpy.data.objects) - before
    rig = next(o for o in new if o.type == "ARMATURE")
    world = rig.matrix_world.copy()
    for o in new:
        if o is not rig:
            bpy.data.objects.remove(o)
    rig.parent = None
    rig.matrix_world = Matrix()
    rig.data.transform(Matrix.Scale(100, 4) @ world)
    rig.name = rig.data.name = "root"
    return rig


def frame(along, side):
    along = along.normalized()
    side = (side - along * side.dot(along)).normalized()
    return Matrix((along, side, along.cross(side))).transposed()


def stand(rig, skeleton, narrow):
    """Where each MakeHuman bone has to go for its joints to land on the mannequin's. Returns {bone: 4x4 matrix}, metres."""
    here = {b.name: b.head_local.copy() for b in rig.data.bones}
    there = {b.name: b.head_local / 100 for b in skeleton.data.bones}
    for s, sign in (("l", 1), ("r", -1)):
        for n in there:
            if n.endswith("_" + s) and n.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")):
                there[n] = there[n] - Vector((sign * narrow, 0, 0))

    def spine(z):
        """The mannequin's back at a height."""
        line = [there[n] for n in ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head")]
        for a, b in zip(line, line[1:]):
            if z <= b.z:
                return a.lerp(b, max(0, (z - a.z) / (b.z - a.z)))
        return line[-1]

    low, high = here["pelvis"].z, here["neck_01"].z
    goal = dict(there)
    for n in ("spine_01", "spine_02", "spine_03"):
        goal[n] = spine(there["pelvis"].z + (here[n].z - low) / (high - low) * (there["neck_01"].z - there["pelvis"].z))
    # MakeHuman's back runs elsewhere inside the body than the mannequin's, so keep the body where it is, front to back.
    hips = (here["thigh_l"] + here["thigh_r"]) / 2
    goal_hips = (there["thigh_l"] + there["thigh_r"]) / 2
    out = {}
    shift = goal_hips - hips
    out["pelvis"] = Matrix.Translation(shift)
    chain = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck_01", "neck_01": "head"}
    lean = {}
    for n in ("spine_01", "spine_02", "spine_03", "neck_01", "head"):
        lean[n] = Vector((0, here[n].y + shift.y, goal[n].z))
    lean["head"].y = there["head"].y + .004
    lean["neck_01"].y = (lean["neck_01"].y + there["neck_01"].y) / 2
    for a, b in list(chain.items())[1:]:
        d, g = here[b] - here[a], lean[b] - lean[a]
        out[a] = Matrix.Translation(lean[a]) @ (d.rotation_difference(g).to_matrix() @ stretch(d, g.length / d.length)).to_4x4() @ Matrix.Translation(-here[a])
    out["head"] = Matrix.Translation(lean["head"] - here["head"])
    for s in "lr":
        for a, b in (("clavicle", "upperarm"), ("upperarm", "lowerarm"), ("lowerarm", "hand"), ("thigh", "calf"), ("calf", "foot"), ("foot", "ball")):
            a, b = f"{a}_{s}", f"{b}_{s}"
            d, g = here[b] - here[a], goal[b] - goal[a]
            if a.startswith("foot"):  # the sole stays flat
                turn = Matrix.Rotation(math.atan2(g.y, g.x) - math.atan2(d.y, d.x), 3, "Z")
                out[a] = Matrix.Translation(Vector((goal[a].x, goal[a].y, here[a].z))) @ turn.to_4x4() @ Matrix.Translation(-here[a])
                continue
            out[a] = Matrix.Translation(goal[a]) @ (d.rotation_difference(g).to_matrix() @ stretch(d, g.length / d.length)).to_4x4() @ Matrix.Translation(-here[a])
        out[f"ball_{s}"] = out[f"foot_{s}"]
        h, m, i, p = (f"{n}_{s}" for n in ("hand", "middle_01", "index_01", "pinky_01"))
        turn = frame(goal[m] - goal[h], goal[i] - goal[p]) @ frame(here[m] - here[h], here[i] - here[p]).transposed()
        size = (goal[m] - goal[h]).length / (here[m] - here[h]).length
        out[h] = Matrix.Translation(goal[h]) @ (turn * size).to_4x4() @ Matrix.Translation(-here[h])
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            names = [f"{f}_0{k}_{s}" for k in (1, 2, 3)]
            for a, b in ((0, 1), (1, 2), (2, None)):
                a = names[a]
                if b is None:
                    d, g = here[names[2]] - here[names[1]], goal[names[2]] - goal[names[1]]
                else:
                    d, g = here[names[b]] - here[a], goal[names[b]] - goal[a]
                spun = turn @ d
                r = spun.rotation_difference(g).to_matrix() @ turn
                out[a] = Matrix.Translation(goal[a]) @ (r @ stretch(d, g.length / d.length)).to_4x4() @ Matrix.Translation(-here[a])
    return out


def stretch(along, k):
    a = along.normalized()
    return Matrix.Identity(3) + (k - 1) * Matrix([[a[i] * a[j] for j in range(3)] for i in range(3)])


def weights(o, bones):
    index = {g.index: bones.index(g.name) for g in o.vertex_groups if g.name in bones}
    out = np.zeros((len(o.data.vertices), len(bones)), np.float32)
    for v in o.data.vertices:
        for g in v.groups:
            if g.group in index:
                out[v.index, index[g.group]] = g.weight
    total = out.sum(1, keepdims=True)
    out[total[:, 0] < 1e-4, bones.index("spine_03")] = 1
    return out / np.maximum(1e-4, out.sum(1, keepdims=True))


def share(w, bones, where, skeleton):
    """Spreads MakeHuman's weights over the mannequin's extra bones: five in the back, two in the neck and the twists in the limbs."""
    names = [b.name for b in skeleton.data.bones]
    head = {b.name: np.array(b.head_local) / 100 for b in skeleton.data.bones}
    out = np.zeros((len(w), len(names)), np.float32)

    def spread(amount, chain, at, levels):
        k = np.interp(at, levels, np.arange(len(chain)))
        low = np.clip(np.floor(k).astype(int), 0, len(chain) - 1)
        high = np.minimum(low + 1, len(chain) - 1)
        for i, n in enumerate(chain):
            out[:, names.index(n)] += amount * ((low == i) * (1 - (k - low)) + (high == i) * (k - low))

    back = [f"spine_0{i}" for i in range(1, 6)]
    twists = {"upperarm": ("lowerarm", ("upperarm_twist_01", "upperarm_twist_02"), 0), "lowerarm": ("hand", ("lowerarm_twist_02", "lowerarm_twist_01"), 1),
              "thigh": ("calf", ("thigh_twist_01", "thigh_twist_02"), 0), "calf": ("foot", ("calf_twist_02", "calf_twist_01"), 1)}
    for i, n in enumerate(bones):
        if n in ("spine_01", "spine_02", "spine_03"):
            middles = [(head[a][2] + head[b][2]) / 2 for a, b in zip(back, back[1:] + ["neck_01"])]
            spread(w[:, i], back, where[:, 2], middles)
        elif n == "neck_01":
            spread(w[:, i], ["neck_01", "neck_02"], where[:, 2], [head["neck_01"][2] + .015, head["neck_02"][2] + .02])
        elif n[:-2] in twists:
            end, (one, two), _ = twists[n[:-2]]
            s = n[-2:]
            a, b = head[n], head[end + s]
            t = ((where - a) @ (b - a)) / ((b - a) @ (b - a))
            spread(w[:, i], [n, one + s, two + s], t, [.16, .5, .84])
        elif n in names:
            out[:, names.index(n)] += w[:, i]
        else:
            out[:, names.index("pelvis")] += w[:, i]
    return names, out


def subdivide(o, levels):
    m = o.modifiers.new("Smooth", "SUBSURF")
    m.levels = levels
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier="Smooth")


def spread_skin(uv, faces, loops_of):
    """MakeHuman's skin layout, with more room for the feet and less for the head, which is not to be seen. uv per corner; loops_of: corners of each face."""
    root = {}

    def find_(k):
        while root.setdefault(k, k) != k:
            root[k] = root[root[k]]
            k = root[k]
        return k
    keys = [(v, round(uv[l, 0] * 4000), round(uv[l, 1] * 4000)) for f, ls in zip(faces, loops_of) for v, l in zip(f, ls)]
    i = 0
    for ls in loops_of:
        first = find_(keys[i])
        for k in range(1, len(ls)):
            root[find_(keys[i + k])] = first
        i += len(ls)
    island, order = {}, [l for ls in loops_of for l in ls]
    for k, l in zip(keys, order):
        island.setdefault(find_(k), []).append(l)
    out = np.empty_like(uv)
    for ls in island.values():
        ls = np.unique(ls)
        u, v = uv[ls, 0], uv[ls, 1]
        if u.max() > .93 and v.max() - v.min() > .4:  # the head
            out[ls, 0] = np.interp(u, [.635, .79, 1.0], [.505, .64, .998])
            out[ls, 1] = np.interp(v, [.145, .365, .605, .825], [.30, .50, .82, .996])
        elif v.max() < .22 and u.min() > .36 and u.max() < .80:  # hands
            out[ls, 0], out[ls, 1] = u - .37, v
        elif v.max() < .22 and u.max() < .40:  # feet
            out[ls, 0], out[ls, 1] = .51 + u * 1.25, .01 + v * 1.25
        elif u.min() > .70 and v.max() < .2:  # the tongue
            out[ls, 0], out[ls, 1] = .44 + (u - .74) * .3, .10 + v * .3
        else:
            out[ls, 0], out[ls, 1] = np.interp(u, [0, .765], [.002, .495]), v
    return out


def one_layer(o, body):
    """Some garments have an inside as well, lying on the same spots of their texture. It would fight with the outside, so it goes."""
    uv = corners(o, 0)
    polys = o.data.polygons
    mid = np.array([p.center[:] for p in polys])
    skin = tree_of(body)
    out = []  # how squarely each face looks away from the skin
    for p in polys:
        q, n, _, gap = skin.find_nearest(p.center)
        out.append(p.normal.dot(p.center - q) / gap if gap > .003 and (p.center - q).dot(n) > 0 else p.normal.dot(n))
    t = np.array([uv[list(p.loop_indices)].mean(0) for p in polys])
    tree = KDTree(len(t))
    for i, (u, v) in enumerate(t):
        tree.insert((u, v, 0), i)
    tree.balance()
    gone = set()
    for i, (u, v) in enumerate(t):
        for _, j, _ in tree.find_range((u, v, 0), .0015):
            if j != i and i not in gone and j not in gone and np.linalg.norm(mid[i] - mid[j]) < .02:
                gone.add(i if out[i] < out[j] else j)
    print("ONE LAYER", o.name, len(gone), "of", len(polys))
    if len(gone) > len(polys) * .25:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in gone], context="FACES")
        bm.to_mesh(o.data)
        bm.free()


def weld(o, distance=.0006):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=distance)
    bm.to_mesh(o.data)
    bm.free()


def sew(o, reach=.012, top=1.42, seams=False):
    """Joins open edges that lie side by side: some garments come with an open inseam, or a hem that hangs on nothing."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    big = set().union(*[p for p in pieces(bm) if len(p) >= .06 * len(bm.verts)])
    rim = [v for v in bm.verts if v.is_boundary and v in big and v.co.z < top]
    if seams:  # only edges that run up and down: an inseam, not a cuff
        rim = [v for v in rim if any(e.is_boundary and abs(e.verts[0].co.z - e.verts[1].co.z) > .7 * e.calc_length() for e in v.link_edges)]
    tree = KDTree(len(rim))
    for i, v in enumerate(rim):
        tree.insert(v.co, i)
    tree.balance()
    pairs = []
    for i, v in enumerate(rim):
        ring, close = {v}, {v}
        for _ in range(4):
            ring = {e.other_vert(x) for x in ring for e in x.link_edges} - close
            close |= ring
        for _, j, d in tree.find_range(v.co, reach):
            if rim[j] not in close:
                pairs.append((d, i, j))
    to, used = {}, set()
    for d, i, j in sorted(pairs):
        if i not in used and j not in used:
            to[rim[i]] = rim[j]
            used |= {i, j}
    for d, i, j in sorted(pairs):  # one edge may have more points than the other
        if i not in used:
            to[rim[i]] = to.get(rim[j], rim[j])
            used.add(i)
    if to:
        bmesh.ops.weld_verts(bm, targetmap=to)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
    print("SEW", o.name, len(rim), "loose edge points,", len(to), "sewn")
    bm.to_mesh(o.data)
    bm.free()


def rims(o, top=1.40):
    """The open edges of the big pieces below the collar: the vertices, and for each its neighbours along the edge."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    big = set().union(*[p for p in pieces(bm) if len(p) >= .06 * len(bm.verts)])
    out = {v.index: [e.other_vert(v).index for e in v.link_edges if e.is_boundary] for v in bm.verts if v.is_boundary and v in big and v.co.z < top}
    bm.free()
    return out


def straighten(p, edge, reach=.05):
    """Hems hang in soft curves, not in frills: evens out the open edges and takes the cloth beside them along."""
    ids = [i for i in edge if len(edge[i]) == 2 and all(j in edge for j in edge[i])]
    if not ids:
        return p
    q = p.copy()
    a, b = np.array([edge[i][0] for i in ids]), np.array([edge[i][1] for i in ids])
    for _ in range(30):
        for k in (.5, -.505):
            q[ids] += k * ((q[a] + q[b]) / 2 - q[ids])
    move = q - p
    tree = KDTree(len(ids))
    for i in ids:
        tree.insert(p[i], i)
    tree.balance()
    out = p.copy()
    for i, v in enumerate(p):
        near = tree.find_n(v, 3)
        if near[0][2] < reach:
            w = np.array([1 / (n[2] + .001) for n in near])
            out[i] = v + (move[[n[1] for n in near]] * w[:, None]).sum(0) / w.sum() * float(paint.step(reach, 0, near[0][2]))
    out[ids] = q[ids]
    return out


def thin(o, weight, target):
    """Takes triangles out until `target` are left, only where weight is over 0."""
    total = sum(len(f.vertices) - 2 for f in o.data.polygons)
    if target >= total:
        return
    g = o.vertex_groups.new(name="Thin")
    for i in np.nonzero(weight > 0)[0]:
        g.add([int(i)], float(weight[i]), "REPLACE")
    before = places(o)
    m = o.modifiers.new("Fewer", "DECIMATE")
    m.ratio, m.vertex_group = target / total, "Thin"
    tree = tree_of(o)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier="Fewer")
    o.vertex_groups.remove(o.vertex_groups["Thin"])
    p = places(o)
    far = 0
    for i, v in enumerate(p):  # nothing may leave the surface it came from
        q, _, _, d = tree.find_nearest(Vector(v))
        if d > .003:
            p[i] = q
            far += 1
    o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    o.data.update()
    print("THIN", o.name, total, "->", sum(len(f.vertices) - 2 for f in o.data.polygons), "put back", far)


def tuck(shirt, deep=.035):
    """Pulls the tail of a tucked shirt down inside the waistband, or daylight shows between the two."""
    bm = bmesh.new()
    bm.from_mesh(shirt.data)
    big = max(pieces(bm), key=len)  # not the tie
    low = [v for v in big if v.co.z < 1.16 and abs(v.co.x) < .26]
    turn = lambda v: int((math.atan2(v.co.y, v.co.x) / math.tau + 1) * 36) % 36
    hem = {}
    for v in low:
        hem[turn(v)] = min(hem.get(turn(v), 9), v.co.z)
    for v in low:
        k = float(paint.step(.035, .010, v.co.z - hem[turn(v)]) * (paint.step(.06, .11, abs(v.co.x)) if v.co.y < 0 else 1))  # the front is in already, behind the buckle
        flat = Vector((v.co.x, v.co.y, 0))
        v.co += Vector((0, 0, -deep * k)) - flat.normalized() * .007 * k
    print("TUCK", shirt.name, len(low))
    bm.to_mesh(shirt.data)
    bm.free()


def mend(o, most=.06):
    """Closes small holes in a shirt, such as an eyelet or a slit at the chest: one would look through the person there. Not a neck or a hem, which are wider,
    nor a cuff, which is out on the arm, nor the rim of a pocket or a button, which are pieces of their own."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    big = set().union(*[p for p in pieces(bm) if len(p) >= .06 * len(bm.verts)])
    layer, left, closed = bm.loops.layers.uv[0], {e for e in bm.edges if e.is_boundary and e.verts[0] in big}, 0
    while left:
        todo, ring = [left.pop()], []
        while todo:
            e = todo.pop()
            ring.append(e)
            for v in e.verts:
                for x in v.link_edges:
                    if x in left:
                        left.discard(x)
                        todo.append(x)
        at = np.array([v.co for e in ring for v in e.verts])
        if len(ring) > 2 and np.linalg.norm(at.max(0) - at.min(0)) < most and abs(at[:, 0].mean()) < .22 and all(sum(x in ring for x in v.link_edges) == 2 for e in ring for v in e.verts):
            uv = {v: next(l[layer].uv.copy() for l in v.link_loops) for e in ring for v in e.verts}
            new = bmesh.ops.holes_fill(bm, edges=ring, sides=0)["faces"]
            for f in new:    # before they are cut in triangles, which take it over
                f.smooth = True
                for l in f.loops:
                    l[layer].uv = uv[l.vert]
            bmesh.ops.triangulate(bm, faces=new)
            closed += len(new) > 0
    print("MENDED", o.name, closed)
    bm.to_mesh(o.data)
    bm.free()


def park_buttons(o):
    """Buttons share their spot of the texture with cloth. They move to a corner of their own, which paint_clothes colours."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    layer = bm.loops.layers.uv[0]
    for p in pieces(bm):
        size = max(max(v.co[i] for v in p) - min(v.co[i] for v in p) for i in range(3))
        if size < .022:
            for v in p:
                for l in v.link_loops:
                    l[layer].uv = (.990 + l[layer].uv.x * .006, .004 + l[layer].uv.y * .004)
    bm.to_mesh(o.data)
    bm.free()


def in_blender(sim, colliders, hold, more, slack, trousers):
    """What cloth.settle does, by Blender's own cloth: ten times slower, for computers that cannot run ours."""
    scene = bpy.context.scene
    held, arms = sim.vertex_groups.new(name="held"), sim.vertex_groups.new(name="arms")
    for group, much in ((held, hold), (arms, more)):
        for i in np.nonzero(much > .01)[0]:
            group.add([int(i)], float(much[i]), "REPLACE")
    for c in colliders:
        c.modifiers.new("Collision", "COLLISION")
        c.collision.thickness_outer = .002
        c.collision.cloth_friction = 12
    m = sim.modifiers.new("Cloth", "CLOTH")
    k = m.settings
    k.quality = 5
    k.mass = .25
    k.air_damping = 2
    k.tension_stiffness = k.compression_stiffness = 25
    k.tension_damping = k.compression_damping = 8
    k.shear_stiffness = 5
    k.bending_model = "ANGULAR"
    k.bending_stiffness = 1.2 if trousers else .5
    k.bending_damping = .5
    k.vertex_group_mass = "held"
    k.vertex_group_shrink = "arms"
    k.shrink_min, k.shrink_max = -slack, -slack * 1.6 - .02
    m.collision_settings.distance_min = .0025
    m.collision_settings.collision_quality = 2
    m.collision_settings.use_self_collision = not trousers
    m.collision_settings.self_distance_min = .002
    m.point_cache.frame_start, m.point_cache.frame_end = 1, FRAMES
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
    after = sim.evaluated_get(bpy.context.evaluated_depsgraph_get())
    q = np.empty(len(hold) * 3, np.float32)
    after.data.vertices.foreach_get("co", q)
    for c in colliders:
        c.modifiers.remove(c.modifiers["Collision"])
    scene.frame_set(1)
    return q.reshape(-1, 3)


def hang(hi, colliders, trousers, slack, buttoned):
    """Lets a garment, cut too big by `slack`, settle on the body, so it folds as cloth does. Everything is in metres here."""
    scene, began = bpy.context.scene, time.time()
    bm = bmesh.new()
    bm.from_mesh(hi.data)
    small = [v for p in pieces(bm) if len(p) < .06 * len(bm.verts) for v in p]
    loose = np.zeros(len(bm.verts), bool)
    loose[[v.index for v in small]] = True
    bmesh.ops.delete(bm, geom=small, context="VERTS")
    mesh = bpy.data.meshes.new("sim")
    bm.to_mesh(mesh)
    bm.free()
    sim = bpy.data.objects.new("sim", mesh)
    scene.collection.objects.link(sim)
    r = places(sim)
    if trousers:
        foot = r[:, 2].min()
        hold = np.clip((r[:, 2] - .96) / .03, 0, 1) + np.clip((foot + .020 - r[:, 2]) / .015, 0, 1)
    else:
        reach = np.abs(r[:, 0]).max()
        hold = np.clip((r[:, 2] - 1.445) / .03, 0, 1) * (np.abs(r[:, 0]) < .13) + np.clip((np.abs(r[:, 0]) - (reach - .022)) / .012, 0, 1)
        if buttoned:  # the front stays shut
            hold = np.maximum(hold, .5 * (np.abs(r[:, 0]) < .028) * (r[:, 1] < -.03))
    hold = np.clip(hold, 0, 1)
    more = paint.step(.55, .30, r[:, 2]) if trousers else paint.step(.22, .34, np.abs(r[:, 0]))  # sleeves and shins get more, to bunch up
    move = (cloth.settle if bake.LIB else in_blender)(sim, colliders, hold, more, slack, trousers) - r
    far = np.linalg.norm(move, axis=1)
    if bake.LIB and not far.max() < .20:    # seen once in 170 times: some points flew off, and the same again went well
        print("HANG", hi.name, "went wrong, by", round(float(far.max()), 2), "m: once more")
        move = cloth.settle(sim, colliders, hold, more, slack, trousers) - r
        far = np.linalg.norm(move, axis=1)
    print("HANG", hi.name, "mean", round(float(far.mean()), 4), "most", round(float(far.max()), 3), "over 7 cm", int((far > .07).sum()), "of", len(r), "took", round(time.time() - began), "s")
    move *= np.minimum(1, .07 / np.maximum(far, 1e-6))[:, None]
    # Take the grain of the simulation off, then move buttons and other loose bits with the cloth beside them.
    e = np.array([x.vertices for x in sim.data.edges])
    p = r + move
    for amount in (.5, -.52, .5, -.52):
        total, count = np.zeros_like(p), np.bincount(e.ravel(), minlength=len(p))[:, None]
        np.add.at(total, e[:, 0], p[e[:, 1]])
        np.add.at(total, e[:, 1], p[e[:, 0]])
        p = p + amount * (total / np.maximum(count, 1) - p)
    size = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)  # where the mesh is finest it creases finest, so even that out
    near = np.zeros(len(p))
    np.add.at(near, e[:, 0], size)
    np.add.at(near, e[:, 1], size)
    near = near / np.maximum(np.bincount(e.ravel(), minlength=len(p)), 1)
    dense = np.clip(1.6 - 2 * near / np.median(near), 0, 1)[:, None]
    for _ in range(10):
        total, count = np.zeros_like(p), np.bincount(e.ravel(), minlength=len(p))[:, None]
        np.add.at(total, e[:, 0], p[e[:, 1]])
        np.add.at(total, e[:, 1], p[e[:, 0]])
        p = p + .5 * dense * (total / np.maximum(count, 1) - p)
    p = straighten(p, rims(sim))
    out = places(hi)
    old = out.copy()
    out[~loose] = p
    if loose.any():
        tree = KDTree(len(r))
        for i, v in enumerate(r):
            tree.insert(v, i)
        tree.balance()
        for i in np.nonzero(loose)[0]:
            near = tree.find_n(old[i], 6)
            out[i] = old[i] + np.mean([p[n[1]] - r[n[1]] for n in near], 0)
    hi.data.vertices.foreach_set("co", out.astype(np.float32).ravel())
    hi.data.update()
    bpy.data.objects.remove(sim)


def lines(o):
    """For each vertex of a welded garment: how far from an opening, how far from a seam, how far along the nearer of them, and is it a loose bit."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    layer = bm.loops.layers.uv[0]
    loose = np.zeros(len(bm.verts), np.float32)
    for p in pieces(bm):
        if len(p) < .06 * len(bm.verts):
            loose[[v.index for v in p]] = 1
    rims, seams = [], []
    for e in bm.edges:
        if loose[e.verts[0].index]:
            continue
        if e.is_boundary:
            rims.append(e)
        elif len(e.link_loops) == 2:
            a, b = e.link_loops
            if (a[layer].uv - b.link_loop_next[layer].uv).length > .004 or (a.link_loop_next[layer].uv - b[layer].uv).length > .004:
                seams.append(e)
    at = places(o)

    def walk(edges):
        near, length = {}, {}
        for e in edges:
            for v in e.verts:
                near.setdefault(v.index, []).append(e)
        for start in near:
            if start in length:
                continue
            length[start], todo = 0., [start]
            while todo:
                v = todo.pop()
                for e in near[v]:
                    w = e.other_vert(bm.verts[v]).index
                    if w not in length:
                        length[w] = length[v] + float(np.linalg.norm(at[v] - at[w]))
                        todo.append(w)
        return length
    out = []
    for edges in (rims, seams):
        length = walk(edges)
        d, along = np.full(len(at), 1., np.float32), np.zeros(len(at), np.float32)
        if length:
            tree = KDTree(len(length))
            for i in length:
                tree.insert(at[i], i)
            tree.balance()
            for i, p in enumerate(at):
                _, j, gap = tree.find(p)
                d[i], along[i] = gap, length[j]
        out += [d, along]
    bm.free()
    rim, a, seam, b = out
    rim[loose > 0], seam[loose > 0] = 1, 1
    return rim, seam, np.where(rim < seam * 1.5, a, b), loose


def bend(o):
    """How hollow (over 0) or proud (under 0) a mesh is at each vertex, evened out."""
    p = places(o)
    e = np.array([x.vertices for x in o.data.edges])
    n = np.empty(len(p) * 3, np.float32)
    o.data.vertices.foreach_get("normal", n)
    n = n.reshape(-1, 3)
    count = np.bincount(e.ravel(), minlength=len(p))[:, None]

    def mean(a):
        total = np.zeros_like(a)
        np.add.at(total, e[:, 0], a[e[:, 1]])
        np.add.at(total, e[:, 1], a[e[:, 0]])
        return total / np.maximum(count, 1)
    q = p
    for _ in range(8):
        q = mean(q)
    h = ((q - p) * n).sum(1)[:, None]
    for _ in range(2):
        h = mean(h)
    return np.clip(h[:, 0] / .0035, -1, 1)


def sheet_uv(uv, part):
    low, high, wide = (SPLIT, 1., 1.) if part == "shirt" else (0., SPLIT, STRIP)
    return np.stack([np.clip(uv[:, 0], 0, 1) * wide, low + np.clip(uv[:, 1], 0, 1) * (high - low)], 1)


def flats(o):
    """The mesh's own shading: normal, tangent and its sign at every corner, as Unreal will work them out."""
    o.data.calc_tangents()
    n = len(o.data.loops)
    out = np.empty((n, 7), np.float32)
    for name, a, b in (("normal", 0, 3), ("tangent", 3, 6)):
        t = np.empty(n * 3, np.float32)
        o.data.loops.foreach_get(name, t)
        out[:, a:b] = t.reshape(-1, 3)
    t = np.empty(n, np.float32)
    o.data.loops.foreach_get("bitangent_sign", t)
    out[:, 6] = t
    o.data.free_tangents()
    return out


def paint_clothes(name, spec, made, meta):
    """made: {part: (what is worn, its fine folded twin, the folder it came from)}. No fold is painted into an armpit or between the legs."""
    size = paint.SIZE
    colour = np.full((size, size, 4), (.16, .16, .16, 1), np.float32)
    normal = np.full((size, size, 3), (.5, .5, 1), np.float32)
    masks = np.full((size, size, 3), (.9, 1, 0), np.float32)
    scales = {}
    for part, (low, hi, folder) in made.items():
        w, y0, y1 = (size, int(size * SPLIT), size) if part == "shirt" else (int(size * STRIP), 0, int(size * SPLIT))
        h = y1 - y0
        uv = corners(hi, 0)
        v, l = triangles(hi)
        p = places(hi)
        # How many metres the sheet is across and up, so the weave is the size it should be.
        a, b = uv[l[:, 1]] - uv[l[:, 0]], uv[l[:, 2]] - uv[l[:, 0]]
        d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        ok = abs(d) > 1e-9
        e, f = p[v[:, 1]] - p[v[:, 0]], p[v[:, 2]] - p[v[:, 0]]
        weight = np.linalg.norm(np.cross(e, f), axis=1)[ok]
        across = np.linalg.norm((e * b[:, 1:2] - f * a[:, 1:2])[ok] / d[ok, None], axis=1)
        up = np.linalg.norm((f * a[:, 0:1] - e * b[:, 0:1])[ok] / d[ok, None], axis=1)

        def middle(x):
            k = np.argsort(x)
            return float(x[k][np.searchsorted(np.cumsum(weight[k]), weight.sum() / 2)])
        mu, mv = middle(across), middle(up)
        scales[part] = (mu / (w / size), mv / (h / size))
        rim, seam, along, loose = lines(hi)
        n = np.empty(len(p) * 3, np.float32)
        hi.data.vertices.foreach_get("normal", n)
        per = np.concatenate([p, n.reshape(-1, 3), bend(hi)[:, None], rim[:, None], seam[:, None], along[:, None], loose[:, None]], 1)
        flat = l.ravel()
        values = np.concatenate([uv[flat], per[v.ravel()]], 1).astype(np.float32)
        corner = np.arange(len(flat)).reshape(-1, 3)
        first = np.repeat((p[v].mean(1)[:, 0] > 0) * 1. + p[v].mean(1)[:, 2] * .1, 3).astype(np.float32)
        fine, seen = draw(uv[flat] * (w, h), corner, (w, h), values, depth=first)
        other, _ = draw(uv[flat] * (w, h), corner, (w, h), values[:, 2:5], depth=-first)
        shared = paint.blur((np.linalg.norm(other - fine[..., 2:5], axis=2) > .012).astype(np.float32), 3)
        _, ll = triangles(low)
        own = corners(low, 0)
        lv, _ = triangles(low)
        first = places(low)[lv].mean(1)
        shade, _ = draw(own[ll.ravel()] * (w, h), np.arange(ll.size).reshape(-1, 3), (w, h), flats(low)[ll.ravel()], depth=np.repeat((first[:, 0] > 0) * 1. + first[:, 2] * .1, 3).astype(np.float32))
        N, T, S = shade[..., :3], shade[..., 3:6], np.where(shade[..., 6:] < 0, -1, 1)
        N = N / (np.linalg.norm(N, axis=2, keepdims=True) + 1e-9)
        T = T - N * (T * N).sum(2, keepdims=True)
        T = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-9)
        B = np.cross(N, T) * S
        f = fine[..., 5:8]
        f = f / (np.linalg.norm(f, axis=2, keepdims=True) + 1e-9)
        z = np.maximum((f * N).sum(2), .25)
        folds = np.stack([(f * T).sum(2) / z, (f * B).sum(2) / z], 2) * (seen * np.clip(1 - 1.5 * shared, 0, 1))[..., None]
        metres = np.stack([fine[..., 0] * mu, fine[..., 1] * mv], 2)
        fine[..., 8] *= np.clip(1 - 1.5 * shared, 0, 1)
        calm = np.zeros(seen.shape, np.float32)    # crumpled while the arm hung there: let out and drawn open by a run it looks torn, however smooth the cloth itself is
        calm[seen] = meta.calm(fine[..., 2:5][seen])
        folds *= calm[..., None]
        if part == "trousers":    # nor a stitched seam: some trousers have next to no room on their sheet there, and it came out as a wide pale stripe
            fine[..., 10] = np.where(calm < .5, 1, fine[..., 10])
        fine[..., 8] *= calm
        at = np.concatenate([fine[..., :5], folds, fine[..., 8:12], metres], 2)
        files = maps(folder) if folder else {}
        rgb, slope, mask = paint.cloth(at, seen, files.get("diffuse"), files.get("normalmap"), spec, part)
        colour[y0:y1, :w] = spread(np.concatenate([paint.to_srgb(rgb[..., :3]), rgb[..., 3:]], 2), seen)
        normal[y0:y1, :w] = spread(paint.packed(slope), seen)
        masks[y0:y1, :w] = spread(mask.astype(np.float32), seen)
        print("CLOTH", name, part, "metres across the sheet", [round(x, 2) for x in scales[part]], "folds", round(float(np.abs(folds[seen]).mean()), 3))
        k = slice(y0, y0 + int(h * .012)), slice(int(w * .984), w)  # buttons
        colour[k], normal[k], masks[k] = (*paint.to_srgb(np.array([1.5, 1.35, 1.1] if spec["cloth"][part] == "flannel" else [.35] * 3) / 6), 1), (.5, .5, 1), (.35, 1, 0)
    strip = int(size * STRIP) + 8
    colour[:int(size * SPLIT), strip:, :3] = paint.to_srgb((np.array([1.9, 2.2, 1.9])).astype(np.float32) / 6)
    if trim(spec):
        trims.paint_corner(colour, normal, masks, strip)
    paint.save(OUT, f"{name}_clothes_colour", colour)
    paint.save(OUT, f"{name}_clothes_normal", normal)
    paint.save(OUT, f"{name}_clothes_masks", masks)
    with open(os.path.join(OUT, name + "_body.json"), "w") as f:  # each weave, and how many metres the sheet is across and up
        json.dump({part: dict(weave=spec["cloth"][part], metres=scales[part]) for part in ("shirt", "trousers") if part in made}, f)


def trim(spec):
    """Whether they wear anything of trims.py's."""
    return bool(spec.get("lace") or spec.get("bows") or spec.get("headdress"))


def hemline(s):
    """How low a shirt (its points) hangs in each of 24 directions, and what gives a point's direction."""
    turn = lambda v: ((np.arctan2(v[:, 1], v[:, 0]) / math.tau + 1) * 24).astype(int) % 24
    low = (abs(s[:, 0]) < .20) & (s[:, 2] < 1.25)
    hem = np.array([s[low & (turn(s) == k), 2].min(initial=1.2) for k in range(24)])
    return np.max([np.roll(hem, k) for k in (-1, 0, 1)], 0), turn


def level(shirt, high=.30, parts=48):
    """Draws a hem that is cut in arches to one height all round, and the cloth above it along with it, less and less."""
    p, edge = places(shirt), rims(shirt, 9)
    body = abs(p[:, 0]) < .24
    rim = np.array([i for i in edge if body[i] and p[i, 2] < 1.10])
    middle = np.array((0, (p[rim, 1].max() + p[rim, 1].min()) / 2))
    way = lambda q: np.arctan2(*(q[:, :2] - middle).T[::-1]) / math.tau % 1 * parts
    at = np.arange(parts) + .5
    order = np.argsort(way(p[rim]))
    hem = np.interp(at, way(p[rim])[order], p[rim][order, 2], period=parts)
    for _ in range(2):
        hem = (np.roll(hem, 1) + 2 * hem + np.roll(hem, -1)) / 4
    here, goal = np.interp(way(p), at, hem, period=parts), max(hem.mean() - .01, FORK[1] + .055)    # below the legs' parting its far side hung like a flap in a run
    print("LEVEL", shirt.name, "hem from", hem.min().round(3), "to", hem.max().round(3), "now", round(float(goal), 3))
    p[:, 2] += body * (goal - here) * np.clip(1 - (p[:, 2] - here) / high, 0, 1)
    shirt.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    shirt.data.update()


def padded(flesh, trousers, shirt):
    """What a shirt hangs over: the body, as much thicker as the trousers make it, and from the shirt's hem up less and less, for tidy() takes the waistband off later.
    Hung over that, a shirt stood out as if on a shelf; and over a shortened one its hem caught on the edge."""
    o = flesh.copy()
    o.data = flesh.data.copy()
    bpy.context.scene.collection.objects.link(o)
    (hem, turn), p, cloth = hemline(places(shirt)), places(o), tree_of(trousers)
    n = np.empty(len(p) * 3, np.float32)
    o.data.vertices.foreach_get("normal", n)
    n, thick = n.reshape(-1, 3), np.zeros(len(p))
    height = p[:, 2] - hem[turn(p)]
    for i in np.nonzero((height < .08) & (height > -.30))[0]:
        while (far := cloth.ray_cast(Vector(p[i] + n[i] * (thick[i] + .0005)), Vector(n[i]), .06 - thick[i])[3]) is not None:    # the outermost: a pocket's flap
            thick[i] += far + .0005
    thick = np.maximum(thick, soft(thick, np.array([e.vertices for e in o.data.edges]), 6))
    p += n * (thick * paint.step(.06, .01, height))[:, None]
    o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    o.data.update()
    return o


def over_the_waist(shirt, trousers):
    p = places(shirt)
    hem, turn = hemline(p)
    shirt.data.vertices.foreach_set("co", wear.over_it(p, (p[:, 2] < hem[turn(p)] + .06) & (abs(p[:, 0]) < .24), tree_of(trousers), 1.).astype(np.float32).ravel())
    shirt.data.update()


def tidy(done, kinds, tucked):
    """Takes away what trousers have too much under a shirt, once everything has its final shape."""
    part = dict(zip(kinds, done))
    shirt, trousers = part.get("shirt"), part.get("trousers")
    if shirt and trousers and not tucked:  # nothing of the trousers is left a hand's width above the shirt's hem
        p, s = places(trousers), places(shirt)
        hem, turn = hemline(s)
        left = .09    # a raised thigh lifts the shirt of a heavy man, and one looks in past the waistband
        gone = p[:, 2] > hem[turn(p)] + left
        bm = bmesh.new()
        bm.from_mesh(trousers.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if gone[v.index] and all(gone[w.index] for f in v.link_faces for w in f.verts)], context="VERTS")  # a point takes its faces along, and large ones reach below the hem
        bm.to_mesh(trousers.data)
        bm.free()
        p, over = places(trousers), tree_of(shirt)
        for i in np.nonzero(p[:, 2] > hem[turn(p)] - .01)[0]:  # and what is left there lies under the shirt
            q, n, _, d = over.find_nearest(Vector(p[i]))
            out = (Vector(p[i]) - q).dot(n)
            deep = .015 if p[i, 2] > hem[turn(p[i:i + 1])[0]] + left else .005  # the ragged top edge well under
            if d < .03 and out > -deep:
                p[i] -= np.array(n) * (out + deep)
        trousers.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        trousers.data.update()


def hems(o, deep=.012, thick=.0022, neck=None):
    """Turns the cloth's open edges inwards, so sleeves and shirt tails have a thickness. neck: how deep at a neckline, where one looks at it from above: it was a black band there."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.normal_update()
    big = set().union(*[p for p in pieces(bm) if len(p) >= .06 * len(bm.verts)])
    rim = [e for e in bm.edges if e.is_boundary and e.verts[0] in big]
    into, normal, ends = {}, {}, []
    layer = bm.loops.layers.uv[0]
    for e in rim:
        f = e.link_faces[0]
        way = f.calc_center_median() - (e.verts[0].co + e.verts[1].co) / 2
        along = (e.verts[1].co - e.verts[0].co).normalized()
        way = (way - along * way.dot(along)).normalized()
        for v in e.verts:
            into[v] = into.get(v, Vector()) + way
            normal[v] = v.normal.copy()
        loop = next(l for l in f.loops if l.edge == e)
        ends.append((loop.vert, loop.link_loop_next.vert, loop[layer].uv.copy(), loop.link_loop_next[layer].uv.copy(), f.material_index))
    beside = {v: [] for v in into}
    for e in rim:
        beside[e.verts[0]].append(e.verts[1])
        beside[e.verts[1]].append(e.verts[0])
    for _ in range(5):  # evened out along the edge, or the lining comes through in little spikes
        for way in (into, normal):
            new = {v: way[v].normalized() + sum((way[w].normalized() for w in beside[v]), Vector()) for v in way}
            way.update({v: d.normalized() for v, d in new.items()})
    last = {v: v for v in into}
    for back, inward in ((0, thick), (deep, thick * 1.6)):
        made = {}
        for v in into:
            made[v] = bm.verts.new(v.co - normal[v] * inward + into[v].normalized() * (min(back, neck) if neck is not None and v.co.z > 1.40 and abs(v.co.x) < .16 else back), v)
        for a, b, ua, ub, material in ends:
            f = bm.faces.new((last[b], last[a], made[a], made[b]))
            f.smooth, f.material_index = True, material
            for l, uv in zip(f.loops, (ub, ua, ua, ub)):
                l[layer].uv = uv
        last = made
    bm.to_mesh(o.data)
    bm.free()


def coarsen(o, first):
    """Takes the subdividing back out. Vertices from `first` on are the ones it added."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    middles = [v for v in bm.verts if v.index >= first and all(e.other_vert(v).index >= first for e in v.link_edges)]
    halves = {v for v in bm.verts if v.index >= first} - set(middles)
    bmesh.ops.dissolve_verts(bm, verts=middles)
    bmesh.ops.dissolve_verts(bm, verts=[v for v in halves if v.is_valid and len(v.link_edges) == 2])
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(o.data)
    bm.free()


def sheet_file(name, kind):
    f = os.path.join(OUT, f"{name}_clothes_{kind}.png")
    return f if os.path.exists(f) else os.path.join(OUT, "tex", f"{name}_clothes_{kind}.png")


def buttons(name, spec, shirt, spots, wide=.0056):
    """Real ones: a dished disc with a rim and a cross of thread. spots: places in front of the shirt, each finds the cloth behind it."""
    tree = tree_of(shirt)
    size, y0 = paint.SIZE, int(paint.SIZE * SPLIT)
    bright, dark = ((size - 25) / size, (y0 + 7) / size), ((size - 8) / size, (y0 + 7) / size)  # the corner paint_clothes keeps for them
    dye = np.maximum(np.array(spec.get("shirt_colour", (.2, .2, .2))), .02)
    colour = paint.load(sheet_file(name, "colour"))
    colour[y0:y0 + 14, size - 33:] = (*paint.to_srgb(np.array(spec.get("button", (.5, .46, .38))) / dye / 6), 1)
    colour[y0:y0 + 14, size - 16:] = (*paint.to_srgb(np.array((.05, .045, .04)) / dye / 6), 1)
    paint.save(OUT, f"{name}_clothes_colour", colour)
    v, f, uv, near = [], [], [], []
    n = 14
    for x, z in spots:
        hit, out, face, _ = tree.ray_cast(Vector((x, -.6, z)), Vector((0, 1, 0)))
        if hit is None:
            continue
        out = Vector((out.x * .5, out.y, out.z * .6)).normalized()
        if out.y > 0:
            out.negate()
        side = Vector((0, 0, 1)).cross(out).normalized()
        up = out.cross(side)
        base = len(v)
        rings = ((wide * .96, -.0008), (wide, .0012), (wide * .88, .0024), (wide * .66, .0023), (wide * .58, .0015))
        for radius, high in rings:
            v += [hit + (side * math.cos(k * math.tau / n) + up * math.sin(k * math.tau / n)) * radius + out * high for k in range(n)]
        for a in range(len(rings) - 1):
            f += [(base + a * n + k, base + a * n + (k + 1) % n, base + (a + 1) * n + (k + 1) % n, base + (a + 1) * n + k) for k in range(n)]
            uv += [bright] * n
        v.append(hit + out * .0015)
        f += [(base + (len(rings) - 1) * n + k, base + (len(rings) - 1) * n + (k + 1) % n, len(v) - 1) for k in range(n)]
        uv += [bright] * n
        for d in (1, -1):  # thread
            along, over = (side + up * d).normalized() * wide * .34, (side - up * d).normalized() * .0005
            b = len(v)
            v += [hit + out * .0021 + q for q in (-along - over, along - over, along + over, -along + over)]
            f.append((b, b + 1, b + 2, b + 3))
            uv.append(dark)
        near += [shirt.data.polygons[face].vertices[0]] * (len(v) - base)
    return patch(shirt, "buttons", v, f, [[c] * len(q) for q, c in zip(f, uv)], near)


def patch(shirt, called, v, f, uv, near):
    """A new bit of clothing that moves with the shirt's vertices `near`: one for each of its own, or several to take the mean of."""
    me = bpy.data.meshes.new(called)
    me.from_pydata(v, [], f)
    o = bpy.data.objects.new(called, me)
    bpy.context.scene.collection.objects.link(o)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array([c for q in uv for c in q], np.float32).ravel())
    me.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.zeros(len(v) * 4, np.float32))
    groups = {g.index: g.name for g in shirt.vertex_groups}
    for i, ks in enumerate(near):
        ks, pull = ks if isinstance(ks, (list, tuple)) else [ks], {}
        for k in ks:
            for g in shirt.data.vertices[k].groups:
                pull[groups[g.group]] = pull.get(groups[g.group], 0) + g.weight / len(ks)
        most = sorted(pull, key=pull.get)[-4:]
        for n in most:
            (o.vertex_groups.get(n) or o.vertex_groups.new(name=n)).add([i], pull[n] / sum(pull[m] for m in most), "REPLACE")
    return o


def unline(o, body, most=4):
    """Takes off what a garment has turned in at its openings: cloth that is put outside the skin turned that out again, as a frill. hems() gives it an edge of its own."""
    skin, gone = tree_of(body), 0
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for _ in range(most):
        bm.normal_update()
        inner = [f for f in bm.faces if any(e.is_boundary for e in f.edges) and f.normal.dot(skin.find_nearest(f.calc_center_median())[1]) < .1]
        if len(inner) < 10:    # not a ring of them: a face that happens to lie askew
            break
        gone += len(inner)
        bmesh.ops.delete(bm, geom=inner, context="FACES")
    print("LINING", o.name, gone, "faces taken off")
    bm.to_mesh(o.data)
    bm.free()


def drop_cuff_buttons(shirt):
    """Those of the sleeves: once the cuff has moved they hang in the air beside the wrist."""
    bm = bmesh.new()
    bm.from_mesh(shirt.data)
    small = [q for q in pieces(bm) if abs(sum(v.co.x for v in q) / len(q)) > .25 and max(max(v.co[i] for v in q) - min(v.co[i] for v in q) for i in range(3)) < .035]
    print("CUFF BUTTONS", shirt.name, [(len(q), round(sum(v.co.x for v in q) / len(q), 2)) for q in small])
    bmesh.ops.delete(bm, geom=[v for q in small for v in q], context="VERTS")
    bm.to_mesh(shirt.data)
    bm.free()


def drop_buttons(shirt, wide=.022):
    """Takes the garment's own buttons off, all loose bits less than `wide` metres: they lie edge on. Says where down the front they were."""
    bm = bmesh.new()
    bm.from_mesh(shirt.data)
    spots, gone = [], []
    for q in pieces(bm):
        size = max(max(v.co[i] for v in q) - min(v.co[i] for v in q) for i in range(3))
        c = sum((v.co for v in q), Vector()) / len(q)
        if size < wide:
            gone += q
            if abs(c.x) < .035 and c.y < 0:
                spots.append((c.x, c.z))
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    bm.to_mesh(shirt.data)
    bm.free()
    spots.sort(key=lambda c: -c[1])
    out = []
    for c in spots:
        if not out or out[-1][1] - c[1] > .03:
            out.append(c)
    print("BUTTONS", shirt.name, [tuple(round(x, 3) for x in c) for c in out])
    return out


def smooth_part(shirt, which, turns, lift=0.):
    """Evens out some of a garment's vertices, edges along the edge, and lifts them off what is beneath."""
    p = places(shirt)
    e = np.array([x.vertices for x in shirt.data.edges])
    edge = rims(shirt, 9)
    n = np.empty(len(p) * 3, np.float32)
    shirt.data.vertices.foreach_get("normal", n)
    w = np.asarray(which, float)[:, None]
    ids = [i for i in edge if len(edge[i]) == 2]
    for _ in range(turns):
        total, count = np.zeros_like(p), np.bincount(e.ravel(), minlength=len(p))[:, None]
        np.add.at(total, e[:, 0], p[e[:, 1]])
        np.add.at(total, e[:, 1], p[e[:, 0]])
        goal = total / np.maximum(count, 1)
        if ids:
            goal[ids] = (p[[edge[i][0] for i in ids]] + p[[edge[i][1] for i in ids]]) / 2
        p = p + .5 * w * (goal - p)
    p = p + n.reshape(-1, 3) * lift * w
    shirt.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    shirt.data.update()


def hold(o, w, only=""):
    """Gives the points of a mesh their weights, w, one row a point: of all its bones, or of those whose name begins so."""
    for i, g in enumerate(o.vertex_groups):
        if g.name.startswith(only):
            g.remove([int(v) for v in np.nonzero(w[:, i] <= .004)[0]])
            for v in np.nonzero(w[:, i] > .004)[0]:
                g.add([int(v)], float(w[v, i]), "REPLACE")


def even_pulls(o, turns=10):
    """MakeHuman lets one point go with one leg and the next with the other: in a run the skin stood between the thighs like a web, outside the trousers, and cloth lost
    hold of the shoulders. Here one limb goes over into the next little by little. The hands keep theirs."""
    w, names = wear.pulls(o)
    hand = w[:, [i for i, n in enumerate(names) if n.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1) > .02
    e, p = np.array([e.vertices for e in o.data.edges]), places(o)
    fork = (abs(p[:, 0]) < .10) & (abs(p[:, 2] - .85) < .10)
    w = soft(soft(w, e, turns, still=hand), e, 3 * turns, still=~fork)
    w = limit(w.astype(np.float32), 8)
    hold(o, w)


def fitted(p, tri, ids, axis, wide):
    """Where points come to, moved along one axis (1 back, 2 up) on to the plane that fits what lies round them. Not the mean of their neighbours: MakeHuman's mesh is finest where it
    has a tip or a pocket, so there that changes nothing."""
    area, out = np.zeros(len(p)), p.copy()
    np.add.at(area, tri, np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1)[:, None])
    near = np.nonzero(np.linalg.norm(p - p[ids].mean(0), axis=1) < .30)[0]
    flat = [k for k in range(3) if k != axis]
    for i in ids:
        d = p[near] - p[i]
        k = area[near] * np.exp(-(d ** 2).sum(1) / wide ** 2)
        a = np.c_[np.ones(len(d)), d[:, flat]]
        out[i, axis] += np.linalg.solve((a * k[:, None]).T @ a, (a * k[:, None]).T @ d[:, axis])[0]
    return out


def plain(o, man):
    """No nipples, on the skin or through a shirt: a woman's chest as a plain top holds it, and a man's flat, for MakeHuman's comes to a point. And nothing between the legs."""
    uv, v = np.zeros((len(o.data.vertices), 2)), np.empty(len(o.data.loops), np.int32)
    o.data.loops.foreach_get("vertex_index", v)
    uv[v] = corners(o, "Old")
    p, tri = places(o).astype(float), triangles(o)[0]
    for at in paint.NIPPLES:
        far = np.hypot(*(uv - at).T)
        k = paint.step(.110, .050, far) if man else paint.step(.080, .030, far)
        p += (fitted(p, tri, np.nonzero(k)[0], 1, .050 if man else .024) - p) * k[:, None]
    x, y, z = p.T
    thighs = (abs(abs(x) - .043) < .010) & (y < -.04) & (z > .78) & (z < .97)    # and in front cloth spans from one to the other: MakeHuman's body has a shelf there, which faces the floor and is black in any light from above
    at = np.arange(.79, .96, .01)
    front = np.array([y[thighs & (abs(z - h) < .012)].min() for h in at])
    front = np.convolve(np.pad(front, 1, mode="edge"), (.25, .5, .25), "valid") + (.002 if man else .003)
    k = paint.step(.052, .030, abs(x)) * paint.step(.800, .836, z) * paint.step(.950, .890, z) * paint.step(-.050, -.080, y)
    p[:, 1] += np.minimum(np.interp(z, at, front) - y, 0) * k
    far = np.linalg.norm((p - (0, FORK[0], FORK[1])) / (.035, .070, .030), axis=1)
    k = paint.step(1, .6, far)
    p += (fitted(p, tri, np.nonzero(k)[0], 2, .020) - p) * k[:, None]
    o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    o.data.update()


FORK = -.050, .846    # how far back and how high it is between the legs, in metres


def finish_shirt(name, spec, shirt, wide):
    """Collars, buttons and drape that the simulation leaves untidy. Returns what it adds."""
    if not spec.get("buttons"):
        return []
    spots = drop_buttons(shirt, wide)
    p = places(shirt)
    smooth_part(shirt, paint.step(1.425, 1.445, p[:, 2]) * (abs(p[:, 0]) < .13) * (p[:, 1] < .02), 3, .0025)
    x = float(np.median([c[0] for c in spots]))
    return [buttons(name, spec, shirt, [(x, c[1]) for c in spots if c[1] < 1.49])]


def paint_skin(name, spec, body):
    v, l = triangles(body)
    f, i = v.ravel(), l.ravel()
    values = np.concatenate([corners(body, "Old")[i], read(body, "Mean")[f], places(body)[f], soft(wear.in_arm(*wear.pulls(body)), np.array([e.vertices for e in body.data.edges]), 12)[f, None]], 1).astype(np.float32)
    at = draw(corners(body, "UVMap")[i] * paint.SIZE, np.arange(len(f)).reshape(-1, 3), (paint.SIZE, paint.SIZE), values)
    if spec.get("socks"):    # on MakeHuman's sheet the nails of fingers and toes share one place: that is the fingers', for a sock is in a shoe
        hand = np.nonzero(values[:, 8].reshape(-1, 3).min(1) > .5)[0]
        _, theirs = draw(corners(body, "UVMap")[i] * paint.SIZE, np.arange(len(f)).reshape(-1, 3)[hand], (paint.SIZE, paint.SIZE), values[:, :1])
        at[0][theirs & (at[0][..., 7] < .06), 8] = 1
    paint.skin(OUT, name, at, spec, maps(find(spec["skin"]))["diffuse"])


def middling(humans, targets):
    """Where every point lies on MakeHuman's average body. The painting finds the chest and the neck by it, whatever the person's own build."""
    info = targets.get_default_macro_info_dict()
    info.update(gender=1, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=dict(african=0, asian=0, caucasian=1))
    o = humans.create_human(mask_helpers=True, macro_detail_dict=info)
    key = o.shape_key_add(name="all", from_mix=True)
    at = np.empty(len(o.data.vertices) * 3, np.float32)
    key.data.foreach_get("co", at)
    bpy.data.objects.remove(o)
    return at.reshape(-1, 3)


def pictured(name, spec, humans, targets):
    """Their weight and girths by the pictures of them standing, put into what the file says."""
    with open(os.path.join(OUT, name + "_pictures.json"), encoding="utf-8") as f:
        read = json.load(f)
    wanted = figure.measures(read["body"]["rows"], read.get("body_side", {}).get("rows"))
    if wanted is None or np.isnan([wanted[k] for k in ("waist", "hips")]).all():
        raise SystemExit("STOP: the body picture does not show legs apart and arms held away from the trunk, so there is nothing to measure. Use one that does, or leave it out")
    tris = []

    def points(weight, target=None):
        o = humans.create_human(mask_helpers=True, macro_detail_dict=macros(dict(spec["body"], weight=float(weight)), spec, targets))
        if target:
            targets.load_target(o, targets.target_full_path(target), weight=1, name=target)
        key = o.shape_key_add(name="all", from_mix=True)
        at = np.empty(len(o.data.vertices) * 3, np.float32)
        key.data.foreach_get("co", at)
        if not tris:
            g = o.vertex_groups["body"].index
            flesh = np.array([any(x.group == g for x in v.groups) for v in o.data.vertices])
            t = triangles(o)[0]
            t = t[flesh[t].all(1)]
            used, back = np.unique(t, return_inverse=True)
            tris.extend((used, back.reshape(-1, 3)))
        bpy.data.objects.remove(o)
        return at.reshape(-1, 3)[tris[0]].astype(float)
    mid = points(.5)
    less, more = ([points(.5, f"measure-{g}-circ-{way}") - mid for g in figure.GIRTHS] for way in ("decr", "incr"))
    weight, girths, came = figure.like(wanted, lambda w: (points(w), less, more), tris[1], spec["body"]["weight"])
    print("LIKE", f"weight {weight:.1f},", ", ".join(f"{k} {v:+.2f}" for k, v in girths.items()))
    print("LIKE", "in hundredths of the height, in the picture and here:", ", ".join(f"{k} {wanted[k]:.1f} {came[k]:.1f}" for k in figure.KEYS if not np.isnan(wanted[k])))
    shape = {f"measure-{k}-circ-{'incr' if v > 0 else 'decr'}": abs(v) for k, v in girths.items() if abs(v) > .02}
    return dict(spec, body=dict(spec["body"], weight=weight), shape={**shape, **spec.get("shape", {})})


def macros(b, spec, targets):
    info = targets.get_default_macro_info_dict()
    for k, v in b.items():
        if k == "race":
            info["race"] = dict(zip(("african", "asian", "caucasian"), v))
        else:
            info[k] = v
    if b["gender"] == 0:
        info["cupsize"], info["firmness"] = spec.get("cup", (.45, .45))
    return info


def make(name, spec, humans, targets):
    b = spec["body"]
    info = macros(b, spec, targets)
    mean = middling(humans, targets)
    body = humans.create_human(mask_helpers=True, macro_detail_dict=info)
    body.name = "body"
    for t, much in spec.get("shape", {}).items():  # finer than the macros: MakeHuman's own targets, a limb's on both sides
        for t in ([side + t[5:] for side in ("l-", "r-")] if t.startswith("both-") else [t]):
            targets.load_target(body, targets.target_full_path(t), weight=much, name=t)
    rig = humans.add_builtin_rig(body, "game_engine")
    parts = []  # object, slot, folder
    for path, slot in ((spec["trousers"], "trousers"), (spec["shirt"], "shirt"), (spec["shoes"], "shoes")):
        if not path:    # goes without
            continue
        if path.startswith("made/"):
            parts.append((None, slot, path))
            continue
        folder = find(path)
        o = humans.add_mhclo_asset(sorted(glob.glob(os.path.join(folder, "*.mhclo")))[0], body, asset_type="Clothes", subdiv_levels=0)
        parts.append((o, slot, folder))
    shod, shoes = np.zeros(len(body.data.vertices), bool), spec["shoes"] and os.path.basename(spec["shoes"]).split("_", 1)[1]
    for m in list(body.modifiers):    # with which the clothes would take away the skin under them
        if m.type == "MASK" and m.name != "Hide helpers":
            g = body.vertex_groups.get(m.vertex_group)
            if g and BARE and shoes and shoes in g.name:    # there MakeHuman's body only shows the clothes the way to the MetaHuman's, and its feet would lead cuffs astray
                shod |= [any(x.group == g.index and x.weight > .5 for x in v.groups) for v in body.data.vertices]
            body.modifiers.remove(m)
    # Freeze the shape keys and drop the helper geometry.
    flesh = np.zeros(len(body.data.vertices), bool)
    g = body.vertex_groups["body"].index
    for v in body.data.vertices:
        flesh[v.index] = any(x.group == g for x in v.groups)
    opened = not BARE
    if body.data.shape_keys:
        bpy.context.view_layer.objects.active = body
        body.shape_key_add(name="all", from_mix=True)
        body.active_shape_key_index = 0
        for k in list(body.data.shape_keys.key_blocks)[:-1]:
            body.shape_key_remove(k)
        body.shape_key_remove(body.data.shape_keys.key_blocks[0])
    attribute(body, "Mean", mean)
    skeleton = mannequin()
    narrow = .020 if b["gender"] < .5 else .012
    bones = [x.name for x in rig.data.bones]
    moves = stand(rig, skeleton, narrow)
    # MakeHuman's heads are small on the mannequin's shoulders.
    pivot = rig.data.bones["head"].head_local
    moves["head"] = moves["head"] @ Matrix.Translation(pivot) @ Matrix.Scale(1.06, 4) @ Matrix.Translation(-pivot)
    every = np.stack([np.array(moves.get(n, moves["pelvis"]), np.float32) for n in bones])
    if narrow:  # the mannequin's own joints follow, so her arms still turn where they should
        bpy.context.view_layer.objects.active = skeleton
        bpy.ops.object.mode_set(mode="EDIT")
        arm = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")
        for e in skeleton.data.edit_bones:
            if e.name.endswith(("_l", "_r")) and e.name.startswith(arm):
                e.use_connect = False
        for e in skeleton.data.edit_bones:
            for s, sign in (("_l", 1), ("_r", -1)):
                if e.name.endswith(s) and e.name.startswith(arm):
                    e.head.x -= sign * narrow * 100
                    e.tail.x -= sign * narrow * 100
        bpy.ops.object.mode_set(mode="OBJECT")

    meta = metahuman.Meta(BARE[0], skeleton) if BARE else None    # or the open person's own, as soon as their body is finished
    done, kinds, worn = [], [], {}
    skirt = None
    tucked = bool(spec["shirt"] and (spec.get("tucked") or (spec["trousers"] or "").startswith("made/skirts/")))
    for o, slot, folder in [(body, "skin", None), *parts]:
        if o is None:    # a skirt is made round the finished body: there is nothing to fit or to hang
            low, hi, skirt = skirts.sew(meta.flesh, wear.in_arm(meta.w, meta.names), folder.split("/")[-1], bool(spec.get("lace")))
            worn[slot] = (low, hi, None)
            kinds.append(slot)
            done.append(low)
            continue
        if o is not body:
            o.data.transform(o.matrix_basis)
            o.matrix_basis = Matrix()
        w = weights(o, bones)
        p = places(o)
        q = np.einsum("vb,bij,vj->vi", w, every, np.concatenate([p, np.ones((len(p), 1), np.float32)], 1))[:, :3]
        flags = np.zeros((len(p), 4), np.float32)
        flags[:, 3] = slot not in ("shirt", "trousers")
        if slot == "shoes":  # tuck the tops of boots into the trousers
            for sign in (1, -1):
                mine = (q[:, 0] * sign > 0) & (q[:, 2] > .085)
                middle = np.array([sign * .141, .012])
                closer = np.clip((q[:, 2] - .085) / .03, 0, 1) * .30
                q[mine, :2] += (middle - q[mine, :2]) * closer[mine, None]
        if o is body:
            e = np.array([x.vertices for x in o.data.edges])
            e = e[flesh[e].all(1)]
            feet = np.concatenate([q[e[:, 0]] * (1 - t) + q[e[:, 1]] * t for t in np.linspace(0, 1, 6)])    # its points alone are too few to measure
        flags[:, 1] = slot == "trousers"
        names, pulls = share(w, bones, q, skeleton)
        o.modifiers.clear()
        o.parent = None
        o.matrix_world = Matrix()
        o.vertex_groups.clear()
        o.data.vertices.foreach_set("co", q.astype(np.float32).ravel())
        for old in list(o.data.color_attributes):
            o.data.color_attributes.remove(old)
        o.data.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", flags.ravel())
        groups = [o.vertex_groups.new(name=n) for n in names]
        if slot in ("shoes", "trousers"):  # boot shafts and cuffs both go with the shin, so neither pokes through the other
            stiff = paint.step(.055, .10, q[:, 2]) * (q[:, 2] < .30) if slot == "shoes" else paint.step(.20, .13, q[:, 2])
            pulls *= (1 - stiff)[:, None]
            for s, sign in (("_l", 1), ("_r", -1)):
                pulls[:, names.index("calf_twist_01" + s)] += stiff * (q[:, 0] * sign > 0)
        if opened and o is not body:
            by_collarbone(pulls, names, q, skeleton)
        pulls = limit(pulls)
        for i in range(len(names)):
            for v in np.nonzero(pulls[:, i] > .004)[0]:
                groups[i].add([int(v)], float(pulls[v, i]), "REPLACE")
        uv = o.data.uv_layers.active.name
        for other in [l.name for l in o.data.uv_layers if l.name != uv]:
            o.data.uv_layers.remove(o.data.uv_layers[other])
        o.data.uv_layers[0].name = "UVMap"
        if o is body:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~flesh | shod)[0]], context="VERTS")
            bm.to_mesh(o.data)
            bm.free()
            old = corners(o, "UVMap")
            o.data.uv_layers.new(name="Old")
            o.data.uv_layers["Old"].data.foreach_set("uv", old.ravel())
            new = spread_skin(old, [tuple(f.vertices) for f in o.data.polygons], [tuple(f.loop_indices) for f in o.data.polygons])
            o.data.uv_layers["UVMap"].data.foreach_set("uv", new.astype(np.float32).ravel())
            o.data.uv_layers.active = o.data.uv_layers["UVMap"]
            first = len(o.data.vertices)
            subdivide(o, 1)
            if meta:
                meta.shift(o)
            else:    # its shape is finished before anything is hung on it
                even_pulls(o)
                plain(o, b["gender"] >= .5)
                was, (edge, half) = places(o), spec["shoulders"]
                settle_shoulders(name, o, (edge, half - .010), skeleton, narrow)    # that is measured over a shirt
                bare = o.copy()
                bare.data = o.data.copy()
                bpy.context.scene.collection.objects.link(bare)
                coarsen(bare, first)
                meta = wear.Own(bare, skeleton, narrow)
                meta.moved_by(o, was)
        elif slot in ("shirt", "trousers"):
            one_layer(o, done[0])
            if slot == "shirt":    # before the open seams are closed, or they are sewn on
                drop_cuff_buttons(o)
                if spec.get("lined"):
                    unline(o, done[0])
            o["facing"] = inside_out(o, done[0])  # pockets and hoods have layers that look inwards by right
            weld(o, .0006 if folder else .0001)
            sew(o)
            if slot == "shirt":  # trousers have slits that belong there: their pockets
                mend(o)
            if slot == "trousers":
                drop_buttons(o)  # under a shirt that hangs over them they only came through it
            park_buttons(o)
            if slot == "shirt" and spec.get("longer") and not tucked:
                p = places(o)
                body_ = abs(p[:, 0]) < .24
                low = p[body_, 2].min()
                p[:, 2] -= body_ * spec["longer"] * paint.step(1.20, low, p[:, 2])
                o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
                o.data.update()
            if slot == "shirt" and spec.get("level") and opened and not tucked:
                level(o)
            if slot == "trousers":
                wear.zip_up(o)
            meta.follow(o)    # only now: its open seams were sewn where they lay side by side
            if slot == "shirt" and not tucked:
                meta.fall(o, spec["slack"]["shirt"])
            count = sum(len(f.vertices) - 2 for f in o.data.polygons)
            if count < (4700 if slot == "trousers" else 5600):
                subdivide(o, 1)
                count *= 4
            while count < 5000:    # some garments are so coarse that one face spans a thigh
                subdivide(o, 1)
                count *= 4
            meta.finer(o)
            hi = o.copy()
            hi.data = o.data.copy()
            bpy.context.scene.collection.objects.link(hi)
            while sum(len(f.vertices) - 2 for f in hi.data.polygons) < 24000:
                subdivide(hi, 1)
            meta.outside(hi)    # rounding it off took it in again
            own = len(o.data.vertices)
            bpy.ops.object.select_all(action="DESELECT")
            under = [meta.flesh, *(x for x, k in zip(done, kinds) if k == "trousers" and not skirt)]
            pad = padded(*under, hi) if len(under) > 1 and not tucked else None
            hang(hi, [pad] if pad else under, slot == "trousers", spec["slack"][slot], bool(spec.get("buttons")))
            meta.outside(hi)
            if pad:
                bpy.data.objects.remove(pad)
            if slot == "shirt" and not tucked:    # it has sagged into the small of the back
                meta.fall(hi, spec["slack"]["shirt"])
            if slot == "shirt":  # the crumples under a chest, which cloth of this weight doesn't make
                q = places(hi)
                smooth_part(hi, (q[:, 1] < -.02) * paint.step(1.10, 1.17, q[:, 2]) * paint.step(1.40, 1.34, q[:, 2]) * (abs(q[:, 0]) < .20) * (abs(q[:, 0]) > (.012 if spec.get("buttons") else 0)), 40)
            if slot == "shirt" and opened and not tucked:    # and a ridge like a belt over the small of the back
                q = places(hi)
                smooth_part(hi, (q[:, 1] > .0) * paint.step(.90, .96, q[:, 2]) * paint.step(1.20, 1.12, q[:, 2]) * (abs(q[:, 0]) < .20), 60)
            hi.data.shade_smooth()
            o.data.vertices.foreach_set("co", places(hi)[:own].ravel())
            o.data.update()
            edge = rims(o, 9)
            free = np.array([float(i not in edge) for i in range(len(o.data.vertices))])
            most = 10000 if slot == "trousers" else 9200
            fine = meta.pits(places(o))
            free[fine] = 0
            most += int(sum(len(f.vertices) - 2 for f in o.data.polygons if fine[list(f.vertices)].all()) * .5)
            thin(o, free, most)
            worn[slot] = (o, hi, folder)
        elif slot == "shoes":
            weld(o, .0002)
            sew(o, .004)
            p = places(o)
            low = p[:, 2].min()
            p[:, 2] = np.where(p[:, 2] < .045, (p[:, 2] - low) * .045 / (.045 - low), p[:, 2])  # its sole on the floor: the ankle's height is the mannequin's, a thick sole went through
            o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
            p = meta.shoe(p, feet)
            o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
            low = 0.
            if "boots_male" in folder or "boots_female" in folder:  # a sole that sticks out, with a line above it
                n = np.empty(len(p) * 3, np.float32)
                o.data.vertices.foreach_get("normal", n)
                n = n.reshape(-1, 3) * (1, 1, 0)
                n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
                p += n * (.0045 * paint.step(low + .026, low + .020, p[:, 2]))[:, None]
                o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
            flags = np.zeros((len(p), 4), np.float32)
            flags[:, 0], flags[:, 3] = np.clip((p[:, 2] - low) / .16, 0, 1), 1  # how high above the sole
            o.data.color_attributes["Parts"].data.foreach_set("color", flags.ravel())
            keep = .35 + .65 * paint.step(.02, .05, p[:, 2] - low)
            keep[[i for i in rims(o, 9) if p[i, 2] > .30]] = 0  # the top edge stays as it is
            thin(o, keep, 9000)
        kinds.append(slot)
        o.data.shade_smooth()
        done.append(o)
        if slot == "shoes":
            files = maps(folder)
            if "diffuse" in files:
                paint.save(OUT, f"{name}_{slot}_colour", paint.load(files["diffuse"], size=1024))
            if "normalmap" in files:
                paint.save(OUT, f"{name}_{slot}_normal", paint.load(files["normalmap"], size=1024))
    by = dict(zip(kinds, done))
    booted = "shoes" in by and "trousers" in by
    boots = tree_of(by["shoes"]) if booted else None
    for o in worn["trousers"][:2] if booted else ():  # cuffs go round the shoes
        p = places(o)
        for i in np.nonzero(p[:, 2] < .21)[0]:
            q, n, _, d = boots.find_nearest(Vector(p[i]))
            out = (Vector(p[i]) - q).dot(n)
            if d < .05 and out < .008:
                n = Vector((n.x, n.y, 0))
                if n.length > .2:
                    p[i] += np.array(n.normalized()) * min(.012, .008 - out)
        e = np.array([x.vertices for x in o.data.edges])
        low = paint.step(.24, .17, p[:, 2])[:, None]
        for _ in range(3):  # no spikes where the shoe pushed
            total, count = np.zeros_like(p), np.bincount(e.ravel(), minlength=len(p))[:, None]
            np.add.at(total, e[:, 0], p[e[:, 1]])
            np.add.at(total, e[:, 1], p[e[:, 0]])
            p = p + .5 * low * (total / np.maximum(count, 1) - p)
        p = straighten(p, rims(o, .3), .03)
        o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        o.data.update()
    if worn:
        paint_clothes(name, spec, worn, meta)
    for part, (low, hi, _) in worn.items():
        bpy.data.objects.remove(hi)
        low.data.uv_layers[0].data.foreach_set("uv", sheet_uv(corners(low, 0), part).astype(np.float32).ravel())
    if skirt and "shirt" in by:
        skirt.tuck(by["shirt"], wear.in_arm(*wear.pulls(by["shirt"])))
    # Skin.
    if opened and "shirt" in worn and "trousers" in worn and not tucked:
        over_the_waist(by["shirt"], by["trousers"])
    tidy(done, kinds, tucked)
    if not BARE:    # a MetaHuman has its own
        paint_skin(name, spec, body)
    body.data.uv_layers.remove(body.data.uv_layers["Old"])
    for part in worn:
        wrong = inside_out(by[part], body)
        print("FACING", name, part, "inside out:", round(wrong, 3), "was", round(by[part]["facing"], 3))
        if wrong > by[part]["facing"] + .06:
            raise SystemExit("a garment is inside out: not publishing this one")
        hems(by[part], neck=.002 if opened and not spec.get("buttons") else None)    # under a folded collar it covers the slit where that is sewn on
    if tucked and not skirt:
        tuck(by["shirt"])
    for o in finish_shirt(name, spec, by["shirt"], .035) if "shirt" in by else ():
        done.append(o)
        kinds.append("shirt")
    if trim(spec) and worn:
        left = (int(paint.SIZE * STRIP) + 8) / paint.SIZE
        more = [skirts.lace(skirt, skirt.style, left)] if skirt and spec.get("lace") and skirt.style.get("ruffle") else []
        for o in more + trims.sew(spec, meta, skirt, left):
            done.append(o)
            kinds.append("trousers")
    bpy.data.objects.remove(rig)
    return done, kinds, skeleton, meta




def arms_down(names, skeleton, narrow):
    """What each bone in names does to the mesh when the arms go down, as 4x4 matrices in metres. The game puts the shoulders where the
    mannequin has them, whatever the mesh says, so the arms move out by `narrow` as well."""
    at = {b.name: b.head_local / 100 for b in skeleton.data.bones}
    out = {}
    for s, sign in (("_l", 1), ("_r", -1)):
        turn = {n: Quaternion((q[0], q[1], sign * q[2], sign * q[3])).to_matrix().to_4x4() for n, q in ARMS_DOWN.items()}
        go = {}
        for n, up in (("clavicle", None), ("upperarm", "clavicle"), ("lowerarm", "upperarm"), ("hand", "lowerarm")):
            here = at[n + s]
            there = go[up] @ (here + Vector((sign * narrow if n == "upperarm" else 0, 0, 0))) if up else here
            go[n] = Matrix.Translation(there) @ turn[n] @ Matrix.Translation(-here)
        for n in names:
            if n.endswith(s):
                part = next((k for k in ("clavicle", "upperarm", "lowerarm") if n.startswith(k)), "hand" if n.startswith(("hand", "thumb", "index", "middle", "ring", "pinky")) else None)
                if part:
                    out[n] = go[part]
    return np.array([np.array(out.get(n, Matrix())) for n in names])


def by_collarbone(w, names, p, skeleton):
    """What lies between neck and shoulder joint goes with the collarbone, not with the arm: skin, and the cloth on it, which looks for its skin by what it goes with."""
    for s in ("_l", "_r"):
        a, b = (np.array(skeleton.data.bones[n + s].head_local) / 100 for n in ("upperarm", "lowerarm"))
        along = (p - a) @ ((b - a) / np.linalg.norm(b - a))
        less = 1 - (1 - paint.step(-.075, .015, along)) * paint.step(1.39, 1.44, p[:, 2])
        for n in ("upperarm", "upperarm_twist_01", "upperarm_twist_02"):
            if n + s in names:
                i, c = names.index(n + s), names.index("clavicle" + s)
                w[:, c] += w[:, i] * (1 - less)
                w[:, i] *= less


def settle_shoulders(name, o, shoulders, skeleton, narrow):
    """People stand with their arms down, but are modelled with them out. Lowered, the arm took the flesh beside the neck up with it,
    and the shoulders stood out like pads. So the shape is set with the arms down, where the line falls from the neck to the shoulder and
    the arm hangs straight below that, and carried back from there to how the mesh rests."""
    step, (edge, half) = paint.step, shoulders
    names, p = [g.name for g in o.vertex_groups], places(o)
    w = wear.pulls(o)[0].astype(float)
    by_collarbone(w, names, p, skeleton)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    m = np.einsum("vb,bij->vij", w, arms_down(names, skeleton, narrow))
    q = np.einsum("vij,vj->vi", m, np.c_[p, np.ones(len(p))])[:, :3]
    arm = w[:, [i for i, n in enumerate(names) if n.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1)
    wide = np.mean([np.percentile((sign * q[:, 0])[(arm > .5) & (abs(q[:, 2] - 1.36) < .03) & (sign * q[:, 0] > 0)], 98) for sign in (1, -1)])
    inward = float(np.clip(wide - half, 0, .045))

    k = np.clip(arm * 1.1, 0, 1) * step(.95, 1.25, q[:, 2]) + (1 - np.clip(arm * 1.1, 0, 1)) * step(.10, .19, abs(q[:, 0])) * step(1.30, 1.40, q[:, 2])
    q[:, 0] -= np.sign(q[:, 0]) * inward * k
    xs = np.arange(.10, .30, .01)
    top = np.array([q[(abs(abs(q[:, 0]) - x) < .008) & (q[:, 2] > 1.2), 2].max(initial=1.2) for x in xs])
    top = np.convolve(np.pad(top, 1, mode="edge"), (.25, .5, .25), "valid")
    # The line it should have: down about 23 degrees from beside the neck, then round over the end of the shoulder.
    line = top[0] - .42 * np.clip(xs - .10, 0, edge - .10) - .10 * np.clip(xs - edge, 0, 1) - .055 * (1 - np.sqrt(1 - np.clip((xs - edge) / .058, 0, .96) ** 2))
    low = 1.345
    squash = np.clip((line - low) / np.maximum(top - low, .01), .35, 1)
    squash[top < low + .02] = squash[top >= low + .02][-1]
    print("SHOULDERS", name, "in by", round(inward, 3), "top was", (top[::2] * 100).round(1).tolist(), "is", (np.minimum(line, top)[::2] * 100).round(1).tolist())
    k = np.interp(abs(q[:, 0]), xs, squash) * step(.095, .125, abs(q[:, 0])) + 1 - step(.095, .125, abs(q[:, 0]))
    high = q[:, 2] > low
    q[high, 2] = low + (q[high, 2] - low) * k[high]
    back = np.linalg.solve(m, np.c_[q, np.ones(len(q))][..., None])[:, :3, 0]
    p = np.where((abs(back - p).max(1) > 1e-5)[:, None], back, p)
    o.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
    o.data.update()
    hold(o, w, ("clavicle", "upperarm"))


def join(name, done, kinds, skeleton):
    """Everything into one mesh in centimetres on the mannequin's skeleton."""
    for o, slot in zip(done, kinds):
        o.data.materials.clear()
        for n in SLOTS:
            o.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
        o.data.polygons.foreach_set("material_index", [SLOTS.index("clothes" if slot in ("shirt", "trousers") else slot)] * len(o.data.polygons))
        o.data.shade_smooth()
        o.data.transform(Matrix.Scale(100, 4))
    whole = merged(name, done, skeleton)
    count = {}
    for p in whole.data.polygons:
        k = whole.data.materials[p.material_index].name
        count[k] = count.get(k, 0) + len(p.vertices) - 2
    print("PERSON", name, sum(count.values()), count, [round(v, 1) for v in whole.dimensions])
    return whole


def merged(name, done, skeleton):
    """Several meshes as one, each shaded as it was, without the materials that none of them uses."""
    for o in done:
        n = np.empty(len(o.data.loops) * 3, np.float32)
        o.data.corner_normals.foreach_get("vector", n)
        attribute(o, "Shade", n.reshape(-1, 3), "CORNER")
        if "Mean" in o.data.attributes:
            o.data.attributes.remove(o.data.attributes["Mean"])
    bpy.ops.object.select_all(action="DESELECT")
    for o in done:
        o.select_set(True)
    bpy.context.view_layer.objects.active = done[0]
    bpy.ops.object.join()
    whole = done[0]
    whole.name = whole.data.name = name
    n = read(whole, "Shade")
    whole.data.attributes.remove(whole.data.attributes["Shade"])
    whole.data.normals_split_custom_set(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9))
    used = {p.material_index for p in whole.data.polygons}
    for i in reversed(range(len(whole.data.materials))):
        if i not in used:
            whole.data.materials.pop(index=i)
    whole.parent = skeleton
    whole.modifiers.clear()
    whole.modifiers.new("Armature", "ARMATURE").object = skeleton
    return whole


def put_on(name, meta, worn):
    """An open person's own body and what they wear in one mesh again, as face.py reads it. Red: skin that nobody sees while this is worn."""
    body = meta.body
    if not worn:
        for o in (body, meta.rig):
            o.data.transform(Matrix.Scale(100, 4))
        bpy.data.objects.remove(meta.flesh)
        bpy.data.objects.remove(meta.skeleton)
        meta.rig.name = meta.rig.data.name = "root"
    body.hide_set(False)
    tri, seen = triangles(body)[0], ~meta.marked if worn else np.ones(len(body.data.vertices), bool)
    flags = np.zeros((len(seen), 4), np.float32)
    flags[:, 0], flags[:, 3] = ~seen, 1
    body.data.color_attributes["Parts"].data.foreach_set("color", flags.ravel())
    body.data.uv_layers.remove(body.data.uv_layers["Old"])
    body.data.materials.clear()
    body.data.materials.append(bpy.data.materials["skin"])
    body.data.polygons.foreach_set("material_index", [0] * len(body.data.polygons))
    body.data.shade_smooth()
    print("WEAR the body", len(tri), "triangles;", round(float((~seen).mean()), 2), "of its points are hidden while this is worn")
    whole = merged(name, [body, worn] if worn else [body], meta.rig)
    lit_between(whole)
    return whole


def lit_between(o, down=.30):
    """No skin or cloth about the place between the legs is shaded as if it faced the floor. No light comes from there, and what is a narrow edge on a body, seen from
    the front, was a black blot."""
    n, at = np.empty(len(o.data.loops) * 3, np.float32), np.empty(len(o.data.loops), np.int32)
    o.data.corner_normals.foreach_get("vector", n)
    o.data.loops.foreach_get("vertex_index", at)
    n, p = n.reshape(-1, 3).copy(), places(o)[at]
    much = paint.step(1, .6, np.hypot(p[:, 0] / 11, (p[:, 2] - 100 * FORK[1]) / 12)) * (n[:, 2] < -down)
    ahead = np.where(p[:, 1:2] < 0, -1., 1.) * (0, 1, 0)    # what faces straight down has no side of its own
    side = n * (1, 1, 0) + ahead * .3
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    lifted = side * math.sqrt(1 - down ** 2) - np.array((0, 0, down))
    n += (lifted - n) * much[:, None]
    o.data.normals_split_custom_set(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9))


def inside_out(o, body):
    """The share of a garment that faces the skin instead of the world."""
    skin = tree_of(body)
    bad = total = 0
    for f in o.data.polygons:
        q, n, _, d = skin.find_nearest(f.center)
        if f.center.z < 1.36:
            total += f.area
            bad += f.area * (f.normal.dot(n) < -.3)
    return bad / max(total, 1e-9)


def main():
    name, spec = person.load(FILE)
    humans, targets = services()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    if "body" in spec.get("pictures", {}):
        spec = pictured(name, spec, humans, targets)
    paint.weaves(OUT, sorted({v for v in spec["cloth"].values() if v}))
    done, kinds, skeleton, meta = make(name, spec, humans, targets)
    whole = join(name, done, kinds, skeleton)
    dressed = len(done) > 1
    if dressed or not BARE:
        worn = meta.back(whole) if dressed else None
        if BARE:
            export(OUT, name + "_outfit", worn, meta.rig)
            paint.save(OUT, name + "_hidden", meta.hide)
        else:
            put_on(name, meta, worn)
    if BARE and dressed:    # an open person is measured with their head on: measure.py
        with open(os.path.join(OUT, name + "_fit.json"), "w") as f:
            json.dump(meta.fit, f, indent=1)
        print("META eye, standing:", {k: v["cm2"] for k, v in meta.fit["eye"]["idle"].items()})
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, name + "_body.blend"), copy=True)


main()
