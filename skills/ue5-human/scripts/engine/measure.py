"""Finds the faults a machine can find in a finished person. No opinion on looks: that is the reviewer's.

blender -b -P measure.py -- <out folder> <person file> <most triangles>
Writes measured.json: [{what, ok, says}], and if they wear anything <who>_fit.json: what wear.py finds in every pose. human.py judges that.
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person
import wear
from paint import load

SLOTS = ["skin", "clothes", "shoes", "head"]    # the materials go on by place, so this order is a promise
WORN_MAPS = {"clothes": "colour normal masks", "shoes": "colour"}


def corners(me):
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    v, s, a = np.empty(n * 3, np.int32), np.empty(n, np.int32), np.empty(n, np.float32)
    me.loop_triangles.foreach_get("vertices", v)
    me.loop_triangles.foreach_get("material_index", s)
    me.loop_triangles.foreach_get("area", a)
    return v.reshape(-1, 3), s, a


def points(me):
    p = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", p)
    return p.reshape(-1, 3)


def open_edges(v):
    """Edges with one triangle, as pairs of points."""
    e = np.sort(np.concatenate([v[:, [0, 1]], v[:, [1, 2]], v[:, [2, 0]]]), 1)
    e, n = np.unique(e, axis=0, return_counts=True)
    return e[n == 1]


SKIN_MAPS = {"skin": "colour normal masks", "face": "colour normal masks", "back": "colour normal masks", "mouth": "colour", "teeth": "colour", "eye": "colour", "lash": "colour"}


def worn_by(who):
    """What wear.py finds wrong with the clothes of a finished person, in every pose."""
    outfit = bpy.data.objects.get(who + "_outfit")
    if not outfit:
        return None
    skin = bpy.data.objects[who].copy()
    skin.data = skin.data.copy()
    bpy.context.scene.collection.objects.link(skin)
    skin.shape_key_clear()
    slots = [m.name.split(".")[0] for m in skin.data.materials]
    bm = bmesh.new()
    bm.from_mesh(skin.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if slots[f.material_index] not in ("skin", "face", "back")], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(skin.data)
    bm.free()
    for m in outfit.data.materials:
        m.name = m.name.split(".")[0]
    red = np.empty(len(skin.data.vertices) * 4, np.float32)
    skin.data.color_attributes["Parts"].data.foreach_get("color", red)
    rig = bpy.data.objects["root"]
    found = wear.fit(rig, skin, outfit, unseen=wear.hidden_skin(rig, skin, outfit), cut=(red.reshape(-1, 4)[:, 0] > .97)[corners(skin.data)[0]].all(1))    # as M_OpenSkin does
    bpy.data.objects.remove(skin)
    return found


def as_one(who):
    """An open person's body, head and clothes in one mesh, with everything of the head as one part: what the checks below read.
    Gives how many edges of the skin lie open between collar and chin, where head and body are sewn together, how many below that, and between how many triangles it turns over."""
    her, outfit = bpy.data.objects[who], bpy.data.objects.get(who + "_outfit")
    her.shape_key_clear()
    if outfit:
        bpy.ops.object.select_all(action="DESELECT")
        for x in (outfit, her):
            x.hide_set(False)
            x.select_set(True)
        bpy.context.view_layer.objects.active = her
        bpy.ops.object.join()
    was = [m.name.split(".")[0] for m in her.data.materials]
    v, s, _ = corners(her.data)
    p = points(her.data) / 100
    skin = v[np.isin(s, [was.index(n) for n in ("skin", "face", "back")])]
    edge = open_edges(skin)
    turned = np.unique(np.concatenate([skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]]]), axis=0, return_counts=True)[1]    # two that face the same way go along their edge in opposite directions
    z = p[edge].mean(1)[:, 2]
    gaps = int(((z > person.EYES[2] - .26) & (z < person.EYES[2] - .12)).sum()), int((z <= person.EYES[2] - .26).sum()), int((turned > 1).sum())
    now = np.array([SLOTS.index(n) if n in SLOTS else 3 for n in was])
    at = np.empty(len(her.data.polygons), np.int32)
    her.data.polygons.foreach_get("material_index", at)
    her.data.materials.clear()
    for n in SLOTS:
        her.data.materials.append(bpy.data.materials.new(n + ".one"))
    her.data.polygons.foreach_set("material_index", now[at].astype(np.int32))
    her.data.update()
    return gaps


def main():
    out, path, most = sys.argv[sys.argv.index("--") + 1:]
    who, spec = person.load(path)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(out, who + ".blend"))
    fit, path = worn_by(who), os.path.join(out, who + "_fit.json")
    if os.path.exists(path):
        os.remove(path)
    if fit:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(fit, f, indent=1)
    gaps, holes, turned = as_one(who)
    o, rig, found = bpy.data.objects[who], bpy.data.objects["root"], []

    def tell(what, ok, says):
        found.append(dict(what=what, ok=bool(ok), says=says))
        print("MEASURED", what, "ok" if ok else "BAD", says)
    v, s, area = corners(o.data)
    p = points(o.data) / 100
    slots = [m.name.split(".")[0] for m in o.data.materials]
    count = {n: int((s == i).sum()) for i, n in enumerate(slots)}
    tell("triangles", len(v) <= int(most), f"{len(v):,} of at most {int(most):,}: " + ", ".join(f"{n} {k:,}" for n, k in count.items()))
    tell("material order", slots == SLOTS, " ".join(slots) + ("" if slots == SLOTS else ", but it has to be " + " ".join(SLOTS)))
    if slots != SLOTS:    # the rest reads them by number
        return found

    # The skeleton: each point pulled by one to eight of the mannequin's own bones, which is what Unreal holds, all of it.
    names = {b.name for b in rig.data.bones}
    w = [[g.weight for g in x.groups if g.weight > 0] for x in o.data.vertices]
    total, many = np.array([sum(x) for x in w]), np.array([len(x) for x in w])
    odd = [g.name for g in o.vertex_groups if g.name not in names]
    loose = int((abs(total - 1) > .02).sum())
    tell("weights", not odd and not loose and many.max() <= 8, f"{loose} points not fully held, at most {many.max()} bones a point" + (f", bones the mannequin lacks: {odd[:4]}" if odd else ""))
    low, high = float(p[:, 2].min()), float(p[:, 2].max())
    tell("stands on the floor", abs(low) < .012 and 1.55 < high < 2.05, f"{high:.2f} m tall, soles {low * 100:+.1f} cm from the floor")

    tell("sewn to the body", not gaps and not turned, f"{gaps} open edges between collar and chin, {turned} where the skin is turned over")
    tell("the body is whole", not holes, f"{holes} open edges of the skin below the collar")
    thin = float(area[s == 3].min())
    tell("no broken triangles", np.isfinite(p).all() and np.isfinite(area).all(), f"smallest on the head {thin * 1e2:.4f} mm2")    # areas are in square centimetres

    # Maps: there, square, and not one flat colour.
    lacking, flat = [], []
    worn = [k for k, on in (("clothes", spec["shirt"] or spec["trousers"]), ("shoes", spec["shoes"])) if on]
    for slot, kinds in {**SKIN_MAPS, **{k: WORN_MAPS[k] for k in worn}}.items():
        for kind in kinds.split():
            f = os.path.join(out, f"{who}_{slot}_{kind}.png")
            if not os.path.exists(f):
                lacking.append(os.path.basename(f))
            elif kind == "colour" and load(f)[::8, ::8, :3].std() < .01:
                flat.append(os.path.basename(f))
    tell("maps", not lacking and not flat, "all there" if not lacking and not flat else " ".join(["missing:"] * bool(lacking) + lacking + ["one flat colour:"] * bool(flat) + flat))

    # How far the face is from its source is for eyes to judge; that nothing was done to it is not.
    own = spec["face"]["own"]
    drawn = "front" in spec["pictures"]
    tell("a face of their own", drawn or own <= .7, "its shape comes from their pictures, not from the skin's source" if drawn else f"{own:.0%} of the source's shape is left (at most 70%)")
    return found


result = main()
with open(os.path.join(sys.argv[sys.argv.index("--") + 1], "measured.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
