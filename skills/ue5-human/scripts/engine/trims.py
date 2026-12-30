"""Lace, bows, a headdress and the frill of a sock: small things, made here, that go with the clothes in a colour of their own.

All of them share one corner of the clothes' picture, beside the trousers (paint_clothes leaves it free): below, satin; above it one tile of lace, whose holes are cut out in Unreal.
Metres, on the mannequin. Points marked "Trim" get red in their vertex colour, by which the material knows them; those marked "Skirt" keep the bones they are given here.
"""
import math

import bpy
import numpy as np
from mathutils import Vector

import person
from mesh import note, places, tree_of
from paint import step

SATIN, LACE = (.004, .055), (.066, .212)    # where on the picture, up it
TILE = .050    # metres of lace across one tile, with two scallops
WAVES = 6    # columns of the mesh for each


def pattern(h, w):
    """One tile of lace, sewn edge on top, two scallops below: how much thread each spot has, 0 to 1. Row 0 is the bottom."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x + .5) / w * 50, (h - y - .5) / h * 50    # millimetres, down from the seam
    near = lambda d, thick: step(thick + .25, thick - .15, d)
    wrap = lambda d: (d + 25) % 50 - 25
    edge = 41 + 8 * np.abs(np.sin(np.pi * x / 25)) ** .75    # the scallops
    out = near(abs(y - edge + .9), .9)
    out = np.maximum(out, near(abs(y - edge + 3.6), .35))
    cell = 50 / 18    # a net of threads that cross
    for way in (1, -1):
        out = np.maximum(out, .9 * near(abs((x + way * y * 1.0 + cell / 2) % cell - cell / 2) / 1.41, .20))
    for cx, cy, r, petals in ((12.5, 33, 7.2, 6), (37.5, 33, 7.2, 6), (0, 19, 6., 5), (25, 19, 6., 5), (12.5, 8, 4.4, 5), (37.5, 8, 4.4, 5)):
        dx, dy = wrap(x - cx), y - cy
        d, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        rim = r * (.52 + .48 * np.abs(np.cos(a * petals / 2)) ** .6)
        inside = step(rim + .2, rim - .2, d)
        solid = np.maximum(near(abs(d - rim), .55), .82 * inside * step(.10, .22, np.abs(np.sin(a * petals / 2))))
        out = np.where(d < rim + .8, np.maximum(solid, near(d, r * .20)), out)    # no net behind a flower
    out = np.maximum(out, near(abs(y - 1.2), 1.2))    # and the tape it is sewn on by
    return np.clip(out, 0, 1) * (y < edge)


def paint_corner(colour, normal, masks, left):
    """The corner of the clothes' three pictures (arrays, row 0 at the bottom) from column `left` on."""
    size = len(colour)
    white = 1.55 / 6
    srgb = lambda v: v * 12.92 if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055
    rows = slice(0, int(size * LACE[1]) + 8)
    colour[rows, left:] = (*[srgb(white)] * 3, 1)
    normal[rows, left:] = (.5, .5, 1)
    masks[rows, left:] = (.42, 1, 0)
    a, b = int(size * LACE[0]), int(size * LACE[1])
    lace = pattern(b - a, size - left)
    colour[a:b, left:, 3] = lace
    colour[a:b, left:, :3] = np.array([srgb(white * k) for k in np.linspace(.62, 1, 64)])[np.clip((lace * 63).astype(int), 0, 63)][..., None]
    gy, gx = np.gradient(lace)
    n = np.stack([-gx * .8, -gy * .8, np.ones_like(lace)], 2)
    normal[a:b, left:] = n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5
    masks[a:b, left:] = (.85, 1, 0)


def made(name, sheets, bones, left, still=True):
    """One object of several sheets: (points rows x columns x 3, closed, u and v at every corner as functions of the column and row, 0 to 1). bones: (points) -> {bone: how much}."""
    p, faces, uvs, at = [], [], [], 0
    for grid, closed, place in sheets:
        rows, many = grid.shape[:2]
        i, j = np.mgrid[0:rows - 1, 0:many - (not closed)]
        n = (j + 1) % many
        faces.append(np.stack([i * many + j, (i + 1) * many + j, (i + 1) * many + n, i * many + n], -1).reshape(-1, 4) + at)
        u, v = place(np.stack([j, j, j + 1, j + 1], -1).reshape(-1, 4), np.stack([i, i + 1, i + 1, i], -1).reshape(-1, 4) / (rows - 1), many)
        uvs.append(np.stack([left + (1 - left) * (.03 + .94 * u), v], -1))
        p.append(grid.reshape(-1, 3))
        at += rows * many
    p, faces, uvs = np.concatenate(p), np.concatenate(faces), np.concatenate(uvs)
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], faces.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype(np.float32).ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.tile(np.array((0, 1, 0, 0), np.float32), len(p)))
    note(o, "Skirt", np.ones((len(p), 3)))
    note(o, "Trim", np.ones((len(p), 3)))
    note(o, "Still", np.full((len(p), 3), float(still)))    # nothing lets it out or pushes it
    for bone, w in bones(p).items():
        g = o.vertex_groups.new(name=bone)
        for k in np.nonzero(w > .004)[0]:
            g.add([int(k)], float(w[k]), "REPLACE")
    me.shade_smooth()
    return o


def of_lace(column, row, many):
    """Tiles side by side, WAVES columns each: the seam on top."""
    first = column.min(1, keepdims=True) // WAVES * WAVES
    return (column - first) / WAVES, LACE[1] - .001 - (LACE[1] - LACE[0] - .002) * row


def of_satin(column, row, many):
    return column / max(many - 1, 1), SATIN[0] + (SATIN[1] - SATIN[0]) * row


def lace_round(ring, out, down, deep, full=.004, rows=6):
    """A gathered frill on a loop of places (n x 3, n a multiple of WAVES): out and down, the ways it stands off and hangs."""
    n = len(ring)
    wave = np.cos(np.arange(n) / WAVES * math.tau)
    v = np.linspace(0, 1, rows)[:, None, None]
    return ring[None] + down * deep * v + out * ((.35 * deep * v ** 1.3) + full * v * wave[None, :, None])


def sock_frills(flesh, high, left):
    """Lace round the top of each sock, turned down over it."""
    from skirts import WAYS, outline
    p, sheets = places(flesh), []
    for sign in (1, -1):
        leg = p[(p[:, 0] * sign > 0) & (abs(p[:, 2] - high) < .06)]
        middle = np.append((leg[:, :2].min(0) + leg[:, :2].max(0)) / 2, 0)
        r = outline(leg - middle, [high], .03)[0] + .0025
        n = max(5, round(float(r.mean()) * math.tau / TILE * 1.5)) * WAVES
        a = np.arange(n) / n * math.tau
        way = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        ring = middle + way * np.interp(a / math.tau * WAYS, np.arange(WAYS + 1), np.r_[r, r[0]])[:, None] + (0, 0, high)
        sheets.append((lace_round(ring, way, np.array((0, 0, -1.)), .032), True, of_lace))
    return made("sock_lace", sheets, lambda p: {"calf_l": 1. * (p[:, 0] > 0), "calf_r": 1. * (p[:, 0] <= 0)}, left)


def bow(at, out, up, wide, tails):
    """Two loops, a knot and two ends, as sheets of satin. out and up: the way it faces and the way it stands."""
    out = np.array(out) / np.linalg.norm(out)
    side = np.cross(up, out)
    side /= np.linalg.norm(side)
    up = np.cross(out, side)
    world = lambda x, y, z: np.asarray(at) + x[..., None] * side + y[..., None] * up + z[..., None] * out
    sheets = []
    t, w = np.meshgrid(np.linspace(0, 1, 15), np.linspace(-1, 1, 6))
    for sign in (1, -1):
        reach = (1 - np.cos(math.tau * t)) / 2
        tall = wide * (.13 + .27 * np.sin(np.pi * t) ** .8)
        crease = .10 * wide * np.cos(w * 5) * np.sin(np.pi * t) ** 2 * .35
        sheets.append((world(sign * wide * reach, w * tall - .10 * wide * reach ** 2, .16 * wide * np.sin(math.tau * t) + crease + .06 * wide), False, of_satin))
        s = (t[:, ::2] if tails else None)
        if tails:
            q = w[:, ::2]
            notch = .16 * wide * (1 - abs(q)) * (s > .95)
            sheets.append((world(sign * (.10 + .34 * s) * wide + q * .15 * wide * (.5 + .5 * s), -tails * s + notch, .02 * wide + .05 * wide * np.sin(s * 6 + sign)), False, of_satin))
    a, b = np.meshgrid(np.linspace(0, math.tau, 11), np.linspace(-1, 1, 5))
    sheets.append((world(.13 * wide * np.cos(a) * np.sqrt(1 - .6 * b ** 2), .16 * wide * b, .07 * wide + .10 * wide * np.sin(a)), False, of_satin))
    return sheets


def on_the_head(flesh, spec):
    """Where a ray to the middle of the head meets hair: hair.py grows it later, so it is as thick here as its style stands off."""
    import hair
    skin = tree_of(flesh)
    style = spec["hair"].get("hair") or {}
    lift = hair.STYLES[style["style"]]["lift"] * .01 * .55 if style.get("style") in getattr(hair, "STYLES", {}) else 0
    middle = np.array((0, person.EYES[1] + .098, person.EYES[2] + .025))

    def meet(way):
        way = np.array(way, float) / np.linalg.norm(way)
        hit = skin.ray_cast(Vector(middle + way * .3), Vector(-way), .3)[0]
        return (np.array(hit) if hit else middle + way * .1) + way * (lift + .004), way
    return meet


def headdress(meet, left):
    """A band over the crown from ear to ear, and lace that stands up behind its front edge."""
    n = 14 * WAVES + 1
    turn = np.radians(np.linspace(-78, 78, n))
    spots, ways = zip(*(meet((math.sin(a), -.10, math.cos(a))) for a in turn))
    spots, ways = np.array(spots), np.array(ways)
    k = np.hanning(9) / np.hanning(9).sum()
    spots = np.stack([np.convolve(np.pad(c, 4, mode="edge"), k, "valid") for c in spots.T], 1)
    back = np.array((0, 1., 0))
    v = np.linspace(-.5, .5, 4)[:, None, None]
    band = spots[None] + back * .020 * v + ways[None] * (.0025 - .002 * (2 * v) ** 2)
    fade = np.clip((78 - abs(np.degrees(turn))) / 25, .25, 1)[None, :, None]    # lower towards the ears
    r = np.linspace(0, 1, 6)[:, None, None]
    wave = np.cos(np.arange(n) / WAVES * math.tau)[None, :, None]
    frill = spots[None] + back * (.004 + .012 * r + .004 * r * wave) + ways[None] * (.001 + .042 * r * fade)
    return [(band, False, of_satin), (frill, False, of_lace)]


def sew(spec, meta, skirt, left):
    """Everything of the sort that the person file asks for."""
    out, flesh = [], meta.flesh
    whole = lambda bone: lambda p: {bone: np.ones(len(p))}
    if spec.get("socks") and spec.get("lace"):
        out.append(sock_frills(flesh, spec["socks"], left))
    for where in spec.get("bows", ()):
        if where == "hair":
            at, way = on_the_head(flesh, spec)((0, 1, .30))
            out.append(made("hair_bow", bow(at, way, (0, -way[2], way[1]), .060, .095), whole("head"), left))
        else:
            at, way = skirt.edge(1 if where == "back" else -1)
            out.append(made(where + "_bow", bow(at, way, (0, 0, 1), .078 if where == "back" else .045, .20 if where == "back" else .08), whole("pelvis"), left))
    if spec.get("headdress"):
        out.append(made("headdress", headdress(on_the_head(flesh, spec), left), whole("head"), left))
    if out:
        print("TRIMS", ", ".join(f"{o.name} {sum(len(f.vertices) - 2 for f in o.data.polygons)} triangles" for o in out))
    return out
