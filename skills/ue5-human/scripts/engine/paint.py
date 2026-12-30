"""Paints skin and cloth. Everything is numpy; images have row 0 at the bottom, as UVs do."""
import os

import bpy
import numpy as np

import bake
from raster import blur, draw, sample, spread

SIZE = 2048
# Weaves: how many metres one patch of each covers, and how strongly it shows. Unreal's materials read the same two tables.
WIDE = dict(denim=.064, twill=.05, flannel=.045, pique=.055, fleece=.06, knit=.085)
DEEP = dict(denim=.8, twill=.7, flannel=.7, pique=.8, fleece=.7, knit=.25)


def load(path, linear=False, size=None):
    """An image as floats, (h, w, 4), in the values stored in the file. linear turns sRGB colours into light."""
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    if size and tuple(im.size) != (size, size):
        im.scale(size, size)
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(im.size[1], im.size[0], 4)
    bpy.data.images.remove(im)
    if linear:
        a[..., :3] = to_light(a[..., :3])
    return a


def to_light(a):
    return np.where(a > .04045, ((np.maximum(a, 0) + .055) / 1.055) ** 2.4, a / 12.92).astype(np.float32)


def to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a > .0031308, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055, a * 12.92).astype(np.float32)


def save(folder, name, a):
    h, w = a.shape[:2]
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones((h, w, 1), np.float32)], 2)
    im = bpy.data.images.new(name, w, h, alpha=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.clip(a, 0, 1).astype(np.float32).ravel())
    im.filepath_raw = os.path.join(folder, name + ".png")
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def save_jpg(path, a):
    """A picture to look at: (h, w, 3), row 0 at the bottom."""
    h, w = a.shape[:2]
    im = bpy.data.images.new("jpg", w, h)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.concatenate([np.clip(a, 0, 1), np.ones((h, w, 1))], 2).astype(np.float32).ravel())
    im.filepath_raw, im.file_format = path, "JPEG"
    im.save()
    bpy.data.images.remove(im)


def noise(h, w, cell, seed=0, octaves=3):
    """Soft noise from 0 to 1, its largest lumps `cell` pixels wide."""
    rng = np.random.default_rng(seed)
    out, total = np.zeros((h, w), np.float32), 0
    for o in range(octaves):
        c = max(1, cell / 2 ** o)
        g = rng.random((int(h / c) + 3, int(w / c) + 3), np.float32)
        total += .5 ** o
        if bake.LIB:
            bake.call("bake_grain", g, g.shape[1], float(c), .5 ** o, w, out)
            continue
        y, x = np.arange(h) / c, np.arange(w) / c
        i, j = y.astype(int), x.astype(int)
        fy, fx = (y - i)[:, None], (x - j)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = (g[i][:, j] * (1 - fx) + g[i][:, j + 1] * fx) * (1 - fy) + (g[i + 1][:, j] * (1 - fx) + g[i + 1][:, j + 1] * fx) * fy
        out += a * .5 ** o
    return out / total


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def slopes(height, place, seen):
    """A height in metres as tangent-space slopes, given where in space each texel is."""
    gap = []
    for ax in (1, 0):
        d = np.linalg.norm(np.roll(place, -1, ax) - np.roll(place, 1, ax), axis=2) / 2
        ok = seen & np.roll(seen, 1, ax) & np.roll(seen, -1, ax) & (d < .01)
        gap.append((ok, np.maximum(d, 5e-5)))
    out = []
    for (ok, d), ax in zip(gap, (1, 0)):
        out.append(np.where(ok, (np.roll(height, -1, ax) - np.roll(height, 1, ax)) / 2 / d, 0))
    return -np.stack(out, 2)


def packed(slope):
    n = np.concatenate([np.clip(slope, -3, 3), np.ones((*slope.shape[:2], 1), np.float32)], 2)
    return n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5


# --- Skin ----------------------------------------------------------------------------------------------------------------


def along(place, seen, mask, flow, steps=24):
    """Strands painted along `flow`, a direction in space per texel: noise smeared along it. Returns fine strands and wider locks,
    both 0 to 1, and an even number from 0 to 1 for each strand."""
    grad = []
    for ax in (1, 0):
        d = (np.roll(place, -1, ax) - np.roll(place, 1, ax)) / 2
        ok = seen & np.roll(seen, 1, ax) & np.roll(seen, -1, ax) & (np.linalg.norm(d, axis=2) < .005)
        grad.append(d * ok[..., None])
    du, dv = grad
    E, F, G = (du * du).sum(2), (du * dv).sum(2), (dv * dv).sum(2)
    a, b = (flow * du).sum(2), (flow * dv).sum(2)
    way = np.stack([G * a - F * b, E * b - F * a], 2)
    way /= np.linalg.norm(way, axis=2, keepdims=True) + 1e-20
    rng = np.random.default_rng(61)
    h, w = seen.shape
    grain = np.stack([blur(rng.random((h, w), np.float32), .5), blur(rng.random((h, w), np.float32), 2.2), rng.random((h, w), np.float32)], 2)
    y0, x0 = np.nonzero(mask & seen)
    total, count = np.zeros((len(y0), 3), np.float32), np.zeros((len(y0), 1), np.float32)
    for sign in (1, -1):
        x, y = x0 + .5, y0 + .5
        on = np.ones(len(x0), bool)
        for k in range(steps):
            i, j = np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)
            on &= seen[i, j]
            total += grain[i, j] * on[:, None]
            count += on[:, None]
            x, y = x + way[i, j, 0] * sign, y + way[i, j, 1] * sign
    total /= np.maximum(count, 1)
    out = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        rank = np.empty(len(y0), np.float32)
        rank[np.argsort(total[:, c])] = np.linspace(0, 1, len(y0), dtype=np.float32)
        out[y0, x0, c] = rank
    return out[..., 0], out[..., 1], out[..., 2]


NIPPLES = (.3225, .7015), (.4380, .7015)    # on MakeHuman's own sheet, where every body has them


def plain(own, old, seen):
    """MakeHuman's skin without nipples and without hair on the belly: what lies round them grows over them, with the grain of the skin."""
    u, v = old[..., 0], old[..., 1]
    spots = [np.hypot(u - a, v - b) / .040 for a, b in NIPPLES] + [np.hypot((u - .3805) / .085, (v - .455) / .100)]
    gone = step(1, .7, np.min(spots, 0)) * seen
    clean = (step(1.02, 1.12, np.min(spots, 0)) * seen)[..., None]
    wide = np.concatenate([own * clean, clean], 2).astype(np.float32)
    round_ = sum(blur(wide, r) * k for r, k in ((30, 1.), (70, 1e-2), (150, 1e-4)))    # from as near as there is any
    fine = 1 + (noise(SIZE, SIZE, 4, 51) - .5) * .10 + (noise(SIZE, SIZE, 22, 52) - .5) * .14
    return own * (1 - gone[..., None]) + round_[..., :3] / np.maximum(round_[..., 3:], 1e-9) * (fine * gone)[..., None]


def underwear(place, arm, man, straps=True):
    """How far inside plain underwear each spot of the skin is, in metres, and how broad its hem is there: boxers, or briefs and a top with straps. By height: everybody has the
    mannequin's joints. arm: how far it is of an arm."""
    x, z = abs(place[..., 0]), place[..., 2]
    wide, off = np.where(z < 1.22, .021, .007), (.4 - arm) * .1
    if man:
        return np.minimum(np.minimum(BOXERS[1] - z, z - BOXERS[0]), off), wide
    briefs = np.minimum(np.minimum(BRIEFS[1] - z, (z - BRIEFS[0] - .75 * x) / 1.25), off)
    if not straps:    # under a wide neck, where they would show
        return np.maximum(briefs, np.minimum(np.minimum(z - TOP, NECK[0] - z), off)), wide
    tall = NECK[1] - NECK[0]    # a scoop, and up from it the straps
    neck = np.where(z < NECK[1], (np.hypot(x / STRAP[0], (z - NECK[1]) / tall) - 1) * (STRAP[0] + tall) / 2, x - STRAP[0])
    under = ARMHOLE - z    # down to there the armhole widens; below it only the arm itself is left out
    sleeve = STRAP[1] + .058 * np.clip(1 - (z - ARMHOLE) / .10, 0, 1) ** 2 - x + .8 * np.maximum(under, 0)
    return np.maximum(briefs, np.min([z - TOP, neck, sleeve, off + step(-.004, -.012, under)], 0)), wide


def jersey(d, wide, knit, broad):
    """What it is made of, from underwear()'s two answers: how much of each spot it covers, its colour and its height in metres. knit and broad: noise, 0 to 1, fine and wide."""
    on, band = step(-.0008, .0008, d), step(wide + .0015, wide + .0005, d)    # its hem, stitched down
    stitch = step(.0009, .0002, abs(d - wide)) * on
    grey = .135 * (1 + (knit - .5) * .25 + (broad - .5) * .16) * (1 - .12 * band - .35 * stitch) * (1 - .45 * step(.0025, 0, abs(d)))
    return on, grey[..., None] * np.array((1., 1.02, 1.06)), step(-.0012, .0012, d) * .0014 + band * on * .0004 - stitch * .0004 + (knit - .5) * on * .00008


def socks(c, n, place, arm, seen, spec):
    """Ribbed cotton up to a height, with a cuff: the skin's colour and slopes with them on, and where they are."""
    x, y, z = place[..., 0], place[..., 1], place[..., 2]
    d = spec["socks"] - z
    on = step(-.0008, .0008, d) * (arm < .2)
    turn = np.arctan2(y - np.interp(z, (0, .10, .50), (.02, .02, 0)), abs(x) - np.interp(z, (0, .10, .50, .90), (.150, .143, .125, .095)))
    rib = .5 + .5 * np.cos(turn * 52)
    cuff = step(.0245, .0235, d)
    colour = np.array(spec.get("socks_colour", (.6, .6, .58)), np.float32) / max(spec.get("dark", .5) * 2, .5)
    knit = noise(SIZE, SIZE, 2, 71, 1)
    shade = (.80 + .20 * rib) * (1 + (knit - .5) * .14) * (1 - .18 * step(.0012, 0, abs(d - .024)))
    height = step(-.0012, .0015, d) * .0016 + rib * on * .00045 + cuff * on * .0008
    return c + (np.clip(colour * shade[..., None], 0, .9) - c) * on[..., None], n * (1 - on[..., None]) + slopes(blur(height.astype(np.float32), .6), place, seen), on


BOXERS, BRIEFS, TOP = (.73, 1.01), (.815, .995), 1.165    # from where to where, in metres above the floor
NECK, STRAP, ARMHOLE = (1.345, 1.455), (.076, .104), 1.325    # how low the neck is cut and where the straps begin; their inner and outer edge


def skin(out, name, at, spec, original):
    """at: per texel (olduv 2, mean 3, place 3, how far it is of an arm 1) and which texels are used. The face is face.py's: this is the body's skin."""
    at, seen = at
    old, mean, place, arm = at[..., :2], at[..., 2:5], at[..., 5:8], at[..., 8]
    own = sample(load(original, True)[..., :3], old)
    own = plain(own, old, seen)
    near = seen & (mean[..., 2] > 1.36) & (mean[..., 2] < 1.46) & (abs(mean[..., 0]) < .15)
    neck = np.exp(np.log(np.maximum(own[near], 1e-4)).mean(0))
    tan = np.array(spec["tone"]) * spec["shade"]
    tone = neck * tan * (.95, .90, .89)
    grain = (noise(SIZE, SIZE, 5, 3) - .5) * .10 + (noise(SIZE, SIZE, 60, 4) - .5) * .16
    veins = (noise(SIZE, SIZE, 26, 41, 3) - .5) * .30 + (noise(SIZE, SIZE, 110, 42) - .5) * .20  # blotches, so hands aren't wax
    c = own ** 1.25 / np.maximum(neck, .02) ** .25 * tan * (1 + (grain + veins)[..., None] * np.array([.5, 1.0, .9]))
    # The throat and chest one sees above a collar were painted by another hand than the face, in blotches: bring them to one tone,
    # with a third of the blotches left. Fades out below the breastbone.
    chest = (step(1.18, 1.32, mean[..., 2]) * (abs(mean[..., 0]) < .22))[..., None] * .85 * (1 - spec["body"]["race"][0])
    wide = np.maximum(blur(own, 26), 1e-3)
    c = c * (1 - chest) + tone * (.95, .90, .90) * np.clip(own / wide, .6, 1.5) ** .8 * (wide / neck) ** .3 * (1 + (grain + veins * .3)[..., None] * np.array([.5, 1.0, .9])) * chest
    spots = step(.76, .86, noise(SIZE, SIZE, 9, 8, 2)) * noise(SIZE, SIZE, 120, 9) * spec["spots"]
    c = np.clip(c * (1 - spots[..., None] * np.array([.35, .55, .65])), .002, .95)
    # Height: wrinkles from the painting, and leather-like lines.
    age = spec["wrinkles"]
    luma = own @ np.array([.3, .6, .1], np.float32)
    dark = np.clip((blur(luma, 1.2) - blur(luma, 9)) / np.maximum(blur(luma, 9), .02), -.4, .25)
    lines = noise(SIZE, SIZE, 7, 21, 2) + .5 * noise(SIZE, SIZE, 3, 22, 1)
    n = slopes(blur(dark * .0011 * age + (lines - .75) * .00026, .5), place, seen)
    rough = .56 + (noise(SIZE, SIZE, 40, 31) - .5) * .20 + (lines - .75) * .10
    cavity = np.clip(1 + np.minimum(dark, 0) * 1.4 * age, .45, 1)
    c *= (.75 + .25 * cavity)[..., None]
    deep = np.full_like(rough, .75)
    d, wide = underwear(place, arm, spec["body"]["gender"] >= .5, not spec.get("wide_neck"))
    d = np.where((old[..., 0] < .77) & (old[..., 1] > .13), d, -1)    # not the hands and feet, nor the old head
    on, cloth_, height = jersey(d, wide, noise(SIZE, SIZE, 2, 61, 1), noise(SIZE, SIZE, 60, 62))
    c += (cloth_ - c) * on[..., None]
    n = n * (1 - on[..., None]) + slopes(blur(height.astype(np.float32), .7), place, seen)
    if spec.get("socks"):    # knitted on: no shoe can come through them
        c, n, more = socks(c, n, place, arm, seen, spec)
        on = np.maximum(on, more)
    rough, deep, cavity = rough + (.88 - rough) * on, deep * (1 - on), cavity + (1 - .3 * step(.004, 0, abs(d)) - cavity) * on    # no light goes into cloth: by that face.py knows it from skin
    save(out, f"{name}_skin_colour", spread(to_srgb(c), seen, 16))
    save(out, f"{name}_skin_normal", spread(packed(n), seen, 16))
    save(out, f"{name}_skin_masks", spread(np.stack([rough, deep, cavity], 2).astype(np.float32), seen, 16))


# --- Cloth ---------------------------------------------------------------------------------------------------------------

def weave(kind, n=512):
    """A tiling patch of cloth as a height, 0 to 1. Returns it, how wide it is in metres and how deep its threads are."""
    y, x = np.mgrid[0:n, 0:n] / n
    tau = 2 * np.pi
    wob = sum(np.sin(tau * (a * x + b * y) + c) for a, b, c in ((1, 2, .3), (2, -1, 1.7), (-3, 2, 4.1), (3, 4, 2.2))) / 4
    rng = np.random.default_rng(5)
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n
    band = lambda lo, hi: (lambda a: a / a.std())(np.real(np.fft.ifft2(f * ((k > lo) & (k < hi)))))
    if kind in ("denim", "twill"):  # diagonal ridges of slubby thread
        r = 64
        ridge = .5 + .5 * np.sin(tau * r * (x + y) + wob * .8)
        thread = .5 + .5 * np.sin(tau * r * (x - y) * .5)
        h = ridge * .7 + thread * .3 + band(4, 60) * (.10 if kind == "denim" else .04)
        return h, .064 if kind == "denim" else .05, .00016 if kind == "denim" else .0001
    if kind == "flannel":  # plain weave, brushed
        r = 48
        a, b = np.sin(tau * r * x + wob * .6), np.sin(tau * r * y + wob * .6)
        h = .5 + .25 * a * b + band(20, 200) * .10
        return h, .045, .00018
    if kind == "pique":  # polo shirts: small dimples in a honeycomb
        r = 40
        a = np.cos(tau * r * x) + np.cos(tau * r * (x / 2 + y)) + np.cos(tau * r * (x / 2 - y))
        h = .5 - .18 * np.clip(a, -1.2, 3) + band(30, 200) * .05
        return h, .055, .00018
    if kind == "fleece":  # sweatshirt: fine knit columns, pilled
        r = 64
        col = np.abs(np.sin(tau * r / 2 * x))
        v = np.abs(np.sin(tau * r / 2 * (y + .35 / r * np.abs(((x * r) % 1) * 2 - 1))))
        h = .55 * col ** .6 + .25 * v + band(6, 40) * .07 + np.maximum(band(8, 24) - 2.0, 0) * .35
        return h, .06, .00018
    if kind == "knit":  # stocking stitch: columns of little Vs
        r = 20
        u, w = (x * r) % 1, y * r * 1.3
        w = y * 26
        lean = np.abs(u * 2 - 1)
        loop = np.abs(np.sin(np.pi * (w - lean * .75)))
        side = np.clip(1 - (np.abs(lean - .5) * 2.1) ** 2, 0, 1)
        h = side ** .5 * (.45 + .55 * loop) + band(60, 250) * .05
        return h, .085, .0011
    raise SystemExit("no such cloth " + kind)


def weaves(out, kinds):
    for kind in kinds:
        h, wide, deep = weave(kind)
        d = wide / len(h)
        h = h * deep
        s = -np.stack([(np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / d, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 / d], 2)
        save(out, f"weave_{kind}_normal", packed(s.astype(np.float32)))


def plaid(x, y, spec):
    """Bands of colour at a place on the cloth, in metres."""
    size = spec["plaid"]
    t = [0, .16, .165, .36, .365, .42, .425, .60, .605, .635, .64, .80, .805, .835, .84, 1]
    q = [1., 1., .16, .16, .8, .8, .16, .16, 1., 1., 1.5, 1.5, 1., 1., 1., 1.]
    q[10:12] = [2.6, 2.6] if spec.get("plaid_line") else [1.3, 1.3]
    bx, by = np.interp(x / size % 1, t, q), np.interp(y / size % 1, t, q)
    twill = ((x + y) / .0016 % 1) < .5
    return np.where(twill, bx * .62 + by * .38, bx * .38 + by * .62)


def cloth(at, seen, original, bumps, spec, part):
    """One garment. at: per texel (olduv 2, place 3, fold normal's slopes 2, hollow 1, from an opening 1, from a seam 1, along the seam 1, metres 2).
    Returns colour (linear, times six is the share of the garment's own colour), slopes, masks (roughness, shade, wear)."""
    h, w = seen.shape
    old, place, folds, hollow, rim, seam, along, metres = at[..., :2], at[..., 2:5], at[..., 5:7], at[..., 7], at[..., 8], at[..., 9], at[..., 10], at[..., 11:13]
    kind = spec["cloth"][part]
    c, whole = np.ones((h, w), np.float32), np.ones((h, w), np.float32)
    if original:  # what the garment's own picture shows
        a = load(original, True, 2048)
        luma = a[..., :3] @ np.array([.3, .55, .15], np.float32)
        ok = a[..., 3] > .5
        middle = np.median(luma[ok])
        spread_ = np.percentile(luma[ok] / middle, 92) - np.percentile(luma[ok] / middle, 8)
        inner = blur(ok.astype(np.float32), 4) > .97  # not the frayed edge of the picture, nor the paper round it
        luma = spread(np.where(inner, luma, 0)[..., None], inner, 60)[..., 0]
        luma[luma <= 0] = middle
        c = sample(np.clip(1 + (luma / middle - 1) * min(1, .8 / max(.05, spread_)) * spec.get("picture", {}).get(part, 1), .1, 2.2), old)[..., 0]
        whole = sample(blur(inner.astype(np.float32), 3), old)[..., 0:1]
    alpha = np.ones((h, w), np.float32)
    height = np.zeros((h, w), np.float32)
    if part == "shirt" and spec.get("plaid"):  # woven in: bands of colour in both directions, crossing in twill
        c = plaid(metres[..., 0], metres[..., 1], spec)
    elif part == "shirt" and spec.get("stripes"):  # fine stripes of a darker shade, woven down the shirt
        c = np.where(metres[..., 0] / spec["stripes"] % 1 < .3, .62, 1.06).astype(np.float32)
    rib = spec.get("rib", {}).get(part, 0)
    if rib:  # knitted cuffs, waist and collar
        high = (place[..., 2] > 1.33) | (kind == "fleece") & (place[..., 2] > 1.02) & (abs(place[..., 0]) < .25)  # a collar's is narrower, and a hood has none
        rib = np.where(high, 0 if kind == "fleece" else rib * .45, rib)
        inside = step(1, .92, rim / np.maximum(rib, 1e-4))
        turn = np.arctan2(place[..., 1] - .01, place[..., 0])
        arm = abs(place[..., 0]) > .30
        ang = np.where(arm, np.arctan2(place[..., 1], place[..., 2] - 1.0) * .05, turn * .17)
        r = .5 + .5 * np.cos(ang / .0052 * 2 * np.pi)
        height += inside * (r * .0011 - .0009)
        c *= 1 - inside * (1 - r) * .30
        height -= step(.0025, .0, abs(rim - rib)) * .0008 * (rib > 0)
    hem = spec.get("hem", {}).get(part, .02)
    if hem:  # turned over and stitched down
        height += step(hem + .0012, hem - .0004, rim) * .0006
        for d in (hem - .0025, *([hem - .0085] if kind == "denim" else [])):
            stitch = step(.0009, .0003, abs(rim - d)) * (np.sin(along / .0032 * 2 * np.pi) > -.45)
            height += stitch * .00035
            c = c * (1 - stitch * .5) + stitch * .5 * (2.2 if kind == "denim" else 1.1)
        pucker = np.sin(along / .014 * 2 * np.pi + 3 * noise(h, w, 50, 6)) * step(hem * 1.8, hem * .7, rim) * step(0, hem * .5, rim)
        height += pucker * .00035
        c *= 1 - .22 * step(.003, .0, abs(rim - hem - .001))
    deep = spec.get("seams", {}).get(part, 1)
    if deep:
        height -= step(.0028, .0, seam) * .0011 * deep
        c *= 1 - .35 * step(.002, .0, seam)
        for d in (.0045, *([.0095] if kind == "denim" else [])):
            stitch = step(.0009, .0003, abs(seam - d)) * (np.sin(along / .0032 * 2 * np.pi) > -.45)
            height += stitch * .0003
            c = c * (1 - stitch * .45) + stitch * .45 * (2.0 if kind == "denim" else 1.0)
        height += np.sin(along / .012 * 2 * np.pi + 4 * noise(h, w, 40, 7)) * step(.016, .003, seam) * (.0003)
    # Unevenness that the folds are too coarse to hold. No drawn creases: along the level lines of a noise they looked like worms.
    crumple = noise(h, w, 46, 14, 3)
    soft = {"denim": 1.2, "twill": .8, "flannel": .7, "pique": .55, "fleece": .6, "knit": .3}[kind]
    height += (crumple - .5) * .0016 * soft
    # Wear: colour gone from the ridges and knees, dust at the hems, damp and dirt.
    ridge = np.clip(-hollow, 0, 1)
    fade = noise(h, w, 160, 16, 4)
    c *= 1 + ridge * {"denim": .85, "twill": .25}.get(kind, .14) - np.clip(hollow, 0, 1) * .15
    c *= .86 + .28 * fade
    c *= 1 + (noise(h, w, 2.4, 17, 2) - .5) * {"denim": .55, "flannel": .34, "fleece": .22, "knit": .2}.get(kind, .16)
    if part == "trousers" and "skirts/" not in spec["trousers"]:
        knee = step(.13, .02, abs(place[..., 2] - .50)) * step(.02, -.05, place[..., 1])
        thigh = step(.95, .60, place[..., 2]) * step(.35, .55, place[..., 2]) * step(.02, -.05, place[..., 1])
        c *= 1 + (knee * .35 + thigh * .28) * (1 if kind == "denim" else .30) * (.6 + .8 * fade)
        mud = spec.get("mud", 0) * step(.32, .06, place[..., 2]) * step(.40, .62, noise(h, w, 70, 18, 4) + step(.25, .05, place[..., 2]) * .2)
    else:
        mud = np.zeros_like(c)
    slope = slopes(blur(height, .6), place, seen) + folds * spec.get("folds", {}).get(part, 1)
    if bumps:  # pockets, flies and cables that came with the garment
        n = sample(load(bumps, False, 2048)[..., :3] * 2 - 1, old)
        slope = slope + n[..., :2] / np.maximum(n[..., 2:3], .3) * whole * spec.get("bumps", {}).get(part, .8)
    tint = np.array(spec.get(part + "_tint", (1, 1, 1)), np.float32)
    rgb = np.clip(c, .03, 4)[..., None] * tint
    rgb = rgb * (1 - mud[..., None] * .55) + np.array([1.5, 1.15, .75]) * (mud * .55)[..., None]
    rough = {"denim": .82, "twill": .80, "flannel": .93, "pique": .84, "fleece": .92, "knit": .92}[kind] - ridge * .06 + mud * .08
    shade = np.clip(1 - np.clip(hollow, 0, 1) * .35, .3, 1)
    return np.concatenate([np.clip(rgb / 6, 0, 1), alpha[..., None]], 2), slope, np.stack([np.broadcast_to(rough, c.shape), shade, np.clip(ridge, 0, 1)], 2)
