"""wardrobe.py <work> <who> <nn..>: the clothes of an illustrated outfit, made from its sheet.
The cloth of the front and back drawings (ward_seg.py) is laid over her standing body, row by row and limb by limb; where it covers her is where the garment is cut, how far its outline stands off her is how loose it hangs, and its colours become the garment's texture. The surface is a taut skin round the distance field of her body, so it never enters her and spans hollows.
Needs ward/{raw,mould,posed}_<who>_{body,face}_*.bin (one step in Unreal: as Creator made her, reshaped, standing), cloth/<who>_body.npz (skin weights), ward/<who>_<nn>_<view>{,_c}.png. Writes ward/<who>_<nn>_<garment>.npz, _c.png, _n.png; ward_fbx.py makes the meshes."""

import sys, os, json, numpy as np, cv2
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d as g1,
    distance_transform_edt as edt,
    map_coordinates,
    label,
)
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

H = sys.argv[1]
WHO = sys.argv[2]
os.chdir(H)
sys.path[:0] = [".", ".", os.path.dirname(os.path.abspath(__file__))]
import raster, lm, limbs, fitnative
from outfits import OUTFITS
from roster import table, part

_GF_FALLBACK = gaussian_filter
_G1_FALLBACK = g1
_EDT_FALLBACK = edt
_MC_FALLBACK = map_coordinates
_CKD_FALLBACK = cKDTree


def _gf(arr, sigma, mode="reflect", **kw):
    if fitnative.LIB is not None and not kw and mode in ("reflect", "nearest"):
        a = np.asarray(arr)
        if a.ndim == 2 and np.isscalar(sigma):
            return fitnative.gauss2d_aniso(a.astype(np.float32), float(sigma), mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
        if a.ndim == 2 and isinstance(sigma, (tuple, list)) and len(sigma) == 2:
            return fitnative.gauss2d_aniso(a.astype(np.float32), sigma, mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
        if a.ndim == 3 and (np.isscalar(sigma) or (isinstance(sigma, (tuple, list)) and len(sigma) == 3)):
            return fitnative.gauss3d(a.astype(np.float32), sigma, mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
    return _GF_FALLBACK(arr, sigma, mode=mode, **kw)


def _g1(arr, sigma, axis=-1, mode="reflect", **kw):
    if fitnative.LIB is not None and not kw and mode in ("reflect", "nearest"):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim in (1, 2, 3):
            return fitnative.gauss1d_axis(a, float(sigma), axis=axis, mode=mode)
    return _G1_FALLBACK(arr, sigma, axis=axis, mode=mode, **kw)


def _edt(mask, return_indices=False, **kw):
    if fitnative.LIB is not None and not kw and not return_indices:
        return fitnative.edt_2d(np.asarray(mask, dtype=np.uint8))
    return _EDT_FALLBACK(mask, return_indices=return_indices, **kw)


def _mc(img, coords, order=1, mode="nearest", cval=0.0, **kw):
    if fitnative.LIB is not None and not kw and order in (0, 1) and mode in ("nearest", "constant"):
        a = np.asarray(img)
        if a.ndim in (2, 3) and len(coords) == 2:
            cyx = np.stack([np.asarray(coords[0], dtype=np.float64).ravel(), np.asarray(coords[1], dtype=np.float64).ravel()], -1)
            out = fitnative.map_coords_2d(a, cyx, order=order, mode=mode, cval=float(cval))
            shp = np.asarray(coords[0]).shape
            return out.reshape(shp if a.ndim == 2 else (*shp, a.shape[2]))
        if a.ndim == 3 and len(coords) == 3 and order == 1:
            cxyz = np.stack([np.asarray(coords[i], dtype=np.float64).ravel() for i in range(3)], -1)
            return fitnative.map_coords_3d_mode(a, cxyz, mode=mode, cval=float(cval)).reshape(np.asarray(coords[0]).shape)
    return _MC_FALLBACK(img, coords, order=order, mode=mode, cval=cval, **kw)


def _wblend(w, idx, src):
    if fitnative.LIB is not None:
        return fitnative.weighted_gather(w, idx, src)
    return np.einsum("nk,nkc->nc", w, src[idx])


def _cc2d(mask, conn=8):
    if fitnative.LIB is not None:
        return fitnative.cc2d_labels(np.asarray(mask, dtype=np.uint8), conn=conn)
    return cv2.connectedComponents(np.asarray(mask, dtype=np.uint8), connectivity=conn)


def _cc2d_stats(mask, conn=8):
    if fitnative.LIB is not None:
        n, l, s = fitnative.cc2d_with_stats(np.asarray(mask, dtype=np.uint8), conn=conn)
        return n, l, s, None
    return cv2.connectedComponentsWithStats(np.asarray(mask, dtype=np.uint8), connectivity=conn)


gaussian_filter = _gf
g1 = _g1
edt = _edt
map_coordinates = _mc

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
LAB = lambda im: fitnative.bgr_to_lab(im) if fitnative.LIB is not None else cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("f4")


def mesh(tag):
    r = lambda n, k, t: np.fromfile(f"ward/{tag}_{WHO}_{n}_{k}.bin", t)
    bv, bt = r("body", "v", "<f4").reshape(-1, 3).astype(float), r("body", "t", "<i4").reshape(-1, 3)
    fv, ft, m = (
        r("face", "v", "<f4").reshape(-1, 3).astype(float),
        r("face", "t", "<i4").reshape(-1, 3),
        r("face", "m", "<i4"),
    )
    return bv, bt, fv, ft[m == 8]


A, B_, C_ = (mesh(t) for t in ("raw", "mould", "posed"))
print([[len(x) for x in q] for q in (A, B_, C_)])


def same(a, ta, b, tb):  # b's points in a's order, by triangle corners
    if len(a) == len(b):
        return b
    o = np.zeros_like(a)
    o[ta.ravel()] = b[tb.ravel()]
    return o


ref = B_
al = lambda q, i: (
    same(ref[i], ref[i + 1], q[i], q[i + 1])
    if 0
    else (lambda o: (o.__setitem__(ref[i + 1].ravel(), q[i][q[i + 1].ravel()]), o)[1])(np.zeros_like(ref[i]))
)
A, C_ = ((al(q, 0), ref[1], al(q, 2), ref[3]) for q in (A, C_))
use = np.unique(A[3])
head = np.zeros(len(A[2]), int)
head[use] = np.arange(len(use)) + len(A[0])
T = np.concatenate([A[1], head[A[3]]])
R, B, P = (np.concatenate([q[0], q[2][use]]) for q in (A, B_, C_))
u, first, inv = np.unique(np.round(R, 2), axis=0, return_index=True, return_inverse=True)
inv = inv.ravel()
R, B, P = R[first], B[first], P[first]
T = inv[T]
T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
Z = np.load(f"cloth/{WHO}_body.npz")
bones = [str(b) for b in Z["bones"]]
d, j = cKDTree(Z["v"]).query(R)
W = Z["w"][j]
print("weights from", d.max().round(2) if d.size else 0, np.percentile(d, 99).round(3))


def normals(V, T):
    if fitnative.LIB is not None:
        return fitnative.mesh_normals_raw(V, T)
    n = np.zeros_like(V)
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    [np.add.at(n, T[:, i], f) for i in range(3)]
    return unit(n)


_q = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/posture.json"))[WHO].get("quad")
if _q:
    _a = (
        _q
        * st(50, 68, B[:, 2])
        * (1 - st(76, 86, B[:, 2]))
        * st(1, 11, B[:, 1])
        * (np.abs(B[:, 0]) < 24)
        * st(0.3, 0.8, W[:, [i for i, b in enumerate(bones) if b.startswith("thigh")]].sum(1))
    )
    W = W * (1 - _a[:, None])
    W[:, bones.index("pelvis")] += _a  # as ease() in final.py does with her body
NB, NP = normals(B, T), normals(P, T)
if ((B - B.mean(0)) * NB).sum() < 0:
    NB *= -1
    NP *= -1
grp = lambda *n: W[:, [i for i, b in enumerate(bones) if b.startswith(n)]].sum(1)
lr = lambda *n: W[
    :, [i for i, b in enumerate(bones) if b.startswith(n) and (b.endswith("_r") or "_r_" in b)]
].sum(1)
TOE = [i for i, b in enumerate(bones) if "toe" in b]
FING = tuple(
    b for b in bones if b.startswith(("thumb", "index", "middle", "ring", "pinky")) and "toe" not in b
)
ARM = grp("upperarm", "lowerarm", "hand", *FING)
HAND = grp("hand", *FING)
LEG = grp("thigh", "calf", "foot", "ball", "bigtoe", "littletoe", "indextoe", "middletoe", "ringtoe")
sx = np.sign(B[:, 0])
OWN = np.where(
    LEG > 0.02,
    np.where(
        lr("thigh", "calf", "foot", "ball", "bigtoe", "littletoe", "indextoe", "middletoe", "ringtoe")
        > LEG / 2,
        1,
        -1,
    )
    * (1 if B[lr("thigh") > 0.9][:, 0].mean() > 0 else -1),
    sx,
)
CH = json.load(open(f"{WHO}_tall.json")) / 1.0 if False else json.load(open(f"{WHO}_tall.json"))
FWD = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/posture.json"))[WHO]["fwd"]
LIFT = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/posture.json"))[WHO].get("lift", 0)
KB = cKDTree(B)
zc = B[(np.abs(B[:, 0]) < 1.2) & (LEG > 0.3) & (B[:, 2] > 55)][:, 2]
over = T[(OWN[T[:, 0]] * OWN[T[:, 1]] < 0) | (OWN[T[:, 1]] * OWN[T[:, 2]] < 0)]
CR = np.percentile(B[over].mean(1)[:, 2][B[over].mean(1)[:, 2] > 55], 1)
print("crotch", CR.round(1))
# ---- the drawing laid over her
WAY = -1 if table("faces_left")[WHO] else 1
EYE = [
    np.array([0, 1.0, 0]),
    np.array([0, -1.0, 0]),
    np.array([-1.0 * WAY, 0, 0]),
    np.array([-np.sin(np.radians(38)) * WAY, np.cos(np.radians(38)), 0]),
]
SHEET = lambda nn: 0 if nn == 1 else nn  # outfit 01 is also drawn without hair: nothing hidden
# where the near arm lies on the side drawing: height, its two edges in picture cm from the middle of the shins

FAR = 3000.0


def camera(
    p, back, k, size
):  # as photographed: 30 m away, looking level at 84; back: 0 front, 1 back, 2 side, 3 three-quarter
    if back == 3:
        e_ = EYE[3]
        f = FAR / (FAR - p @ e_)
        return np.stack(
            [
                size[0] / 2 + (p[:, 0] * e_[1] - p[:, 1] * e_[0]) * f * k,
                size[1] - 40 - (84 + (p[:, 2] - 84) * f) * k,
            ],
            1,
        )
    if back == 2:
        f = FAR / (FAR + p[:, 0] * WAY)
        return np.stack(
            [size[0] / 2 + WAY * p[:, 1] * f * k, size[1] - 40 - (84 + (p[:, 2] - 84) * f) * k], 1
        )
    y = p[:, 1] * (-1 if back else 1)
    f = FAR / (FAR - y)
    return np.stack(
        [
            size[0] / 2 + (-1 if not back else 1) * p[:, 0] * f * k * -1,
            size[1] - 40 - (84 + (p[:, 2] - 84) * f) * k,
        ],
        1,
    )


def runs(r, least=5):
    d = np.diff(np.r_[0, r.astype(int), 0])
    a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(x, y) for x, y in zip(a, b) if y - x > least]


class View:
    """one drawing, brought into the model's own picture: IM colours, LB classes (outside her outline: the nearest inside), off: how far the drawn outline stands off hers, cm"""

    def __init__(s, nn, name, k, loose=0):
        SIDE_ARM = table("side_arm")[WHO]
        s.back = name == "back"
        s.vw = dict(front=0, back=1, side=2)[name]
        s.name = name
        s.nn = nn
        nf = SHEET(nn)
        im, c = (
            cv2.bilateralFilter(cv2.imread(f"ward/{WHO}_{nf:02d}_{name}.png"), 11, 13, 4.5),
            cv2.imread(f"ward/{WHO}_{nf:02d}_{name}_c.png", 0),
        )
        s.k = k
        nl, l = _cc2d(np.pad(np.isin(c, (0, 9)), 1, constant_values=True).astype("u1"))
        c[(l[1:-1, 1:-1] != l[0, 0]) & np.isin(c, (0, 9))] = 4
        ink = ((c != 0) & (c != 9)).astype("u1")
        nl, l, sv, _ = _cc2d_stats(ink)
        ink = np.isin(l, [i for i in range(1, nl) if sv[i, 4] > 0.02 * ink.sum()]).astype("u1")
        s.size = (900, int(180 * k))
        s.w = s.size[0]
        body = np.isin(c, (2, 4)) & (ink > 0)
        ya = np.nonzero(body.sum(1) > 4)[0][-1]
        s.mod = np.zeros(s.size[::-1], bool)
        q = camera(P, s.vw, k, s.size)
        t = T
        _, s.mod = raster.draw(np.c_[q[:, 0], s.size[1] - q[:, 1]], t, s.size, np.ones((len(P), 1), "f4"))
        s.mod = s.mod[::-1]
        yb = np.nonzero(s.mod.sum(1) > 4)[0][-1]
        # one size (sole and chin), then every row's limbs onto hers
        sc = s.size[1] / len(c) * 0 + 1.0
        cx = np.nonzero(body[int(ya - 150 * k) : int(ya - 120 * k)].any(0))[0]
        r0 = [
            np.mean(np.nonzero(body[y])[0])
            for y in range(int(ya - 138 * k), int(ya - 115 * k), 6)
            if body[y].any()
        ]
        dx = np.median(r0) - s.w / 2
        dy = ya - yb
        h, w_ = s.size[1], s.w
        near = ARM[:, None] * (1 if s.vw != 2 else 0) + (ARM * (P @ EYE[2] > 0))[:, None] * (s.vw == 2)
        r1, _ = raster.draw(
            np.c_[q[:, 0], s.size[1] - q[:, 1]],
            t[(near[t][..., 0] > 0.6).any(1)] if s.vw == 2 else t,
            s.size,
            near.astype("f4"),
        )
        s.arm = (r1[::-1][..., 0] > 0.6) & s.mod
        if s.vw == 2:  # shins over shins
            r0 = []
            for zz in np.arange(*((48, 72) if loose else (20, 60)), 1.0):
                a = np.nonzero(body[int(ya - zz * k)])[0]
                b = np.nonzero(s.mod[int(s.size[1] - 40 - zz * k)])[0]
                r0.append((a[0] + a[-1] - b[0] - b[-1]) / 2) if len(a) and len(b) else None
            dx = np.median(r0)
        gx, gy = np.meshgrid(np.arange(w_, dtype="f4"), np.arange(h, dtype="f4"))
        mx = np.full((h, w_), np.nan, "f4")
        ok = np.zeros(h, bool)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        far = cv2.BORDER_CONSTANT
        dr = cv2.warpAffine(((ink > 0) & (c != 1)).astype("u1"), M, (w_, h), borderMode=far)
        hairm = cv2.warpAffine((c == 1).astype("u1"), M, (w_, h))
        s.edge = [None] * h
        for y in range(h):
            a, b = runs(s.mod[y]), runs(dr[y])
            if s.vw == 2:
                if not a or not b:
                    continue
                e_ = [a[0][0], a[-1][1]]
                f_ = [b[0][0], b[-1][1]]
                f_ = [q_ if abs(q_ - p_) < 4 * k else p_ for p_, q_ in zip(e_, f_)]
                zz = (h - 40 - y) / k
                A_ = runs(s.arm[y])
                Q = [(e_[0], f_[0]), (e_[1], f_[1])]
                if A_ and 69 < zz < 133:
                    al, ar = (
                        s.w / 2
                        + np.interp(zz, [t_[0] for t_ in SIDE_ARM][::-1], [t_[i_] for t_ in SIDE_ARM][::-1])
                        * k
                        for i_ in (1, 2)
                    )
                    Q = [
                        q_
                        for q_ in Q
                        if (q_[0] < A_[0][0] - 4 and q_[1] < al - 3)
                        or (q_[0] > A_[-1][1] + 4 and q_[1] > ar + 3)
                    ] + [(A_[0][0], al), (A_[-1][1], ar)]
                Q = sorted(Q)
                e = np.array([q_[0] for q_ in Q], float)
                f = np.array([q_[1] for q_ in Q], float)
                mx[y] = np.interp(gx[y], np.r_[e[0] - 60, e, e[-1] + 60], np.r_[f[0] - 60, f, f[-1] + 60])
                s.edge[y] = (e, f)
                continue
            if not a or not b or y < h - 40 - 143 * k:
                continue
            if len(a) != len(b):
                continue
            e = np.array([x for q_ in a for x in q_], float)
            f = np.array([x for q_ in b for x in q_], float)
            f = np.where(np.abs(f - e) > 9 * k, e, f)
            mx[y] = np.interp(gx[y], np.r_[e[0] - 60, e, e[-1] + 60], np.r_[f[0] - 60, f, f[-1] + 60])
            s.edge[y] = (e, f)
        D_ = mx - gx
        ok = np.isfinite(D_[:, 0])
        yy = np.nonzero(ok)[0]
        D_ = (
            D_[yy][np.clip(np.searchsorted(yy, np.arange(h)), 0, len(yy) - 1)]
            if 0
            else np.stack([np.interp(np.arange(h), yy, D_[yy, x]) for x in range(0, w_, 4)], 1)
        )
        if fitnative.LIB is not None:
            D_ = fitnative.gauss1d_axis(fitnative.median_axis(D_, int(3 * k) | 1, axis=0, mode="reflect"), 1.5 * k, axis=0, mode="reflect")
        else:
            from scipy.ndimage import median_filter

            D_ = g1(median_filter(D_, (int(3 * k) | 1, 1)), 1.5 * k, axis=0)
        D_ = D_ * (st(loose - 10, loose + 10, (h - 40 - np.arange(h)) / k)[:, None] if loose else 1.0)
        mx = gx + cv2.resize(D_.astype("f4"), (w_, h))
        s.IM = cv2.remap(
            im, mx + np.float32(dx), gy + np.float32(dy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        s.LB = cv2.remap(
            c, mx + np.float32(dx), gy + np.float32(dy), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
        )
        ai = edt(~s.mod, return_indices=True)[1]
        s.arm = s.arm[ai[0], ai[1]]
        s.wide = (
            cv2.dilate(
                s.arm.astype("u1"),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int((5 if s.vw == 2 else 0.6) * k) | 1,) * 2),
            )
            > 0
        )
        dp = (P @ EYE[s.vw]).astype("f4")[:, None]
        r2, sn_ = raster.draw(np.c_[q[:, 0], s.size[1] - q[:, 1]], T, s.size, dp, depth=dp[:, 0])
        s.dep = (
            fitnative.morph_f32(np.where(sn_, r2[..., 0], -99)[::-1].astype("f4"), 5, 5, False)
            if fitnative.LIB is not None
            else cv2.erode(np.where(sn_, r2[..., 0], -99)[::-1].astype("f4"), np.ones((5, 5)))
        )
        if loose:
            r = (h - 40 - np.arange(h)) / k < loose
            s.mod[r] = dr[r] > 0
        if not any(g_.get("arms") for g_ in OUTFITS[WHO].get(nn, ())):
            s.LB[cv2.erode(s.arm.astype("u1"), np.ones((5, 5))) * (s.LB == 4) > 0] = 2
        s.hair = s.LB == 1
        s.sk = (s.LB == 2) & ~(cv2.dilate(np.isin(s.LB, (1, 4)).astype("u1"), np.ones((9, 9))) > 0)
        s.cl = (s.LB == 4) & ~(cv2.dilate(s.hair.astype("u1"), np.ones((13, 13))) > 0)
        s.raw_dr = dr
        s.raw = cv2.warpAffine(im, M, (w_, h))
        s.raw_cl = cv2.warpAffine((c == 4).astype("u1"), M, (w_, h))
        ins = cv2.erode(s.mod.astype("u1"), np.ones((int(0.5 * k) | 1,) * 2)) > 0
        s.bad = ~ins | ~np.isin(s.LB, (2, 4))
        s.bad = cv2.dilate(s.bad.astype("u1"), np.ones((3, 3))) > 0
        i = edt(s.bad, sampling=(2.5, 1), return_indices=True)[1]
        s.LB = s.LB[i[0], i[1]]
        i2 = edt(s.bad, sampling=(1.6, 1), return_indices=True)[1]
        s.fill = s.IM[i2[0], i2[1]]

    def z(s, y):
        return (s.size[1] - 40 - y) / s.k

    def at(s, p):
        return camera(p, s.vw, s.k, s.size)


class Three:
    """the three-quarter drawing, for its colours only: it shows the hip and the side that arm and hand hide in the others. Laid on her row by row by the edges of the cloth; where an arm hides one, by the rows around"""

    def __init__(s, nn, k, loose=0):
        nf = SHEET(nn)
        s.back = False
        s.vw = 3
        s.name = "three"
        s.nn = nn
        s.k = k
        im, c = (
            cv2.bilateralFilter(cv2.imread(f"ward/{WHO}_{nf:02d}_three.png"), 11, 13, 4.5),
            cv2.imread(f"ward/{WHO}_{nf:02d}_three_c.png", 0),
        )
        s.size = (900, int(180 * k))
        w, h = s.w, _ = s.size
        q = camera(P, 3, k, s.size)
        tr = T[(ARM[T] < 0.5).all(1)]
        dp = (P @ EYE[3]).astype("f4")[:, None]
        r, m = raster.draw(np.c_[q[:, 0], h - q[:, 1]], tr, s.size, dp, depth=dp[:, 0])
        s.mod = m[::-1]
        s.dep = (
            fitnative.morph_f32(np.where(m, r[..., 0], -99)[::-1].astype("f4"), 5, 5, False)
            if fitnative.LIB is not None
            else cv2.erode(np.where(m, r[..., 0], -99)[::-1].astype("f4"), np.ones((5, 5)))
        )
        body = np.isin(c, (2, 4))
        ya = np.nonzero(body.sum(1) > 4)[0][-1]
        dy = ya - np.nonzero(s.mod.sum(1) > 4)[0][-1]
        ext = lambda m: (lambda x: (x[0], x[-1]) if len(x) else None)(np.nonzero(m)[0])
        D = []
        for z in np.arange(*((48, 70) if loose else (22, 58)), 1.0):
            a, b = ext(s.mod[int(h - 40 - z * k)]), ext(body[int(h - 40 - z * k) + dy])
            D.append((b[0] + b[1] - a[0] - a[1]) / 2) if a and b else None
        dx = float(np.median(D))
        M_ = np.float32([[1, 0, -dx], [0, 1, -dy]])
        c = cv2.warpAffine(c, M_, s.size, flags=cv2.INTER_NEAREST)
        im = cv2.warpAffine(im, M_, s.size, borderMode=cv2.BORDER_REPLICATE)
        E = np.full((h, 2), np.nan)
        cl = cv2.morphologyEx((c == 4).astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3)))
        for y in range(h):
            a = ext(s.mod[y])
            b = ext(cl[y])
            if not a or not b or b[1] - b[0] < 4 * k:
                continue
            for i, sg in ((0, -1), (1, 1)):
                o = c[y, np.clip(b[i] + sg * np.arange(4, 14), 0, w - 1)]
                if np.isin(o, (0, 9)).mean() > 0.8 and abs(b[i] - a[i]) < 7 * k:
                    E[y, i] = b[i] - a[i]
        z = s.z(np.arange(h))
        s.good = [int(np.isfinite(E[z > loose, i]).sum()) for i in (0, 1)]
        dlt = []
        for i in (0, 1):
            e = np.where(z > loose, E[:, i], np.nan)
            ok = np.isfinite(e)
            e = np.interp(np.arange(h), np.nonzero(ok)[0], e[ok]) if ok.sum() > 40 else np.zeros(h)
            from scipy.ndimage import median_filter

            dlt.append(g1(median_filter(e, int(3 * k) | 1), 1.2 * k))
        X0 = np.zeros((h, 2))
        for y in range(h):
            X0[y] = ext(s.mod[y]) or (w / 2 - 1, w / 2 + 1)
        gx, gy = np.meshgrid(np.arange(w, dtype="f4"), np.arange(h, dtype="f4"))
        t = np.clip((gx - X0[:, :1]) / np.maximum(X0[:, 1:] - X0[:, :1], 1), 0, 1)
        mx = (gx + dlt[0][:, None] * (1 - t) + dlt[1][:, None] * t).astype("f4")
        s.IM = cv2.remap(im, mx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        s.LB = cv2.remap(c, mx, gy, cv2.INTER_NEAREST)
        s.LB[(z < loose)] = 0
        s.arm = np.zeros((h, w), bool)
        s.wide = s.arm
        s.hair = s.LB == 1
        s.sk = s.LB == 2
        s.cl = (s.LB == 4) & ~(cv2.dilate(np.isin(s.LB, (1, 2)).astype("u1"), np.ones((9, 9))) > 0)
        s.raw = im
        s.raw_cl = cl
        s.bad = ~(cv2.erode(s.mod.astype("u1"), np.ones((int(0.3 * k) | 1,) * 2)) > 0) | (s.LB != 4)
        i = edt(s.bad, return_indices=True)[1]
        s.fill = s.IM[i[0], i[1]]
        print("three-quarter drawing: edges seen in rows", s.good)

    def z(s, y):
        return (s.size[1] - 40 - y) / s.k

    def at(s, p):
        return camera(p, 3, s.k, s.size)


def sample(im, xy, o=1):
    return map_coordinates(im.astype("f4"), [xy[:, 1], xy[:, 0]], order=o, mode="nearest")


def scale(nn_):  # pixels per cm of this sheet: chin to sole
    nn = SHEET(nn_)
    im, c = cv2.imread(f"ward/{WHO}_{nn:02d}_front.png"), cv2.imread(f"ward/{WHO}_{nn:02d}_front_c.png", 0)
    y0 = np.nonzero(np.isin(c, (1, 2, 4)).sum(1) > 10)[0][0]
    g = lm.find(im[y0 : y0 + 420, :])
    ya = np.nonzero(np.isin(c, (2, 4)).sum(1) > 4)[0][-1]
    ch = g[0][152, 1] + y0
    k = (ya - ch) / (CH + 1.0 + LIFT)
    print("chin", round(ch), "sole", ya, "px/cm", round(k, 2))
    return k


# ---- cutting
def labels(V, G):
    """which garment each cloth pixel belongs to"""
    h, w = V.LB.shape
    z = V.z(np.arange(h))[:, None] * np.ones((1, w))
    cloth = V.LB == 4
    L = np.zeros((h, w), "u1")
    ax = np.abs(np.arange(w) - w / 2)[None] / V.k * np.ones((h, 1))
    lab = cv2.GaussianBlur(LAB(V.fill), (0, 0), 2)
    if any(g.get("crew") for g in G):
        cloth = cloth | (V.hair & (ax > 6.3) & (z < 143) & (z > 100) & ~V.arm)
    if V.back:
        cloth = cloth & (z < next((g["nape"] for g in G if "nape" in g), 139.5))
    for i, g in enumerate(G):
        lo, hi = g["z"]
        L[cloth & (z >= lo) & (z < hi) & (L == 0) & ~V.arm] = i + 1
    sl = next((i for i, g in enumerate(G) if g.get("arms")), None)
    if sl is not None:
        L[cloth & V.arm & (z < 150)] = sl + 1
    if sl is None and not any("arms" in g for g in G):
        ii = edt(V.wide, sampling=(6, 1), return_indices=True)[1]
        far_ = np.abs(ii[1] - np.arange(w)[None]) < 9 * V.k
        pit = next((g["pit"] for g in G if "pit" in g), 127)
        L = np.where((z < pit) & V.wide, np.where(far_, L[ii[0], ii[1]], 0), L).astype(
            "u1"
        )  # above the armpit nothing is filled in
    for i, g in enumerate(G):  # edge between this one and the one below it
        if "over" not in g:
            continue
        n = next(j for j, q in enumerate(G) if q["name"] == g["over"])
        lo, hi = g["edge"]
        y1, y0 = (int(h - 40 - q * V.k) for q in (lo, hi))
        if g.get("cut"):
            f, sd, b = g["cut"]
            m = b if V.back else f
            hz = m + (sd - m) * np.clip(np.abs(np.arange(w) - w / 2) / V.k / 17, 0, 1) ** 2
            row = h - 40 - hz * V.k
        else:
            c1 = np.median(
                lab[max(y0 - int(6 * V.k), 0) : y0][(cloth & ~V.arm)[max(y0 - int(6 * V.k), 0) : y0]], 0
            )
            c2 = np.median(lab[y1 : y1 + int(6 * V.k)][(cloth & ~V.arm)[y1 : y1 + int(6 * V.k)]], 0)
            d1, d2 = (np.linalg.norm(lab[y0:y1] - c, axis=2) for c in (c1, c2))
            cs = np.cumsum(d2 - d1, 0)
            row = y0 + cs.argmax(0).astype(float)
            vm = V.mod[(y0 + y1) // 2]
            k_ = vm & (np.abs(np.arange(w) - w / 2) < 20 * V.k) & ~V.arm[(y0 + y1) // 2]
            k_ = k_ if k_.any() else vm
            from scipy.signal import medfilt

            row = np.interp(np.arange(w), np.nonzero(k_)[0], row[k_])
            row = g1(medfilt(row, 2 * int(2.0 * V.k) + 1), 1.0 * V.k, mode="nearest")
            row = (row + row[::-1]) / 2 if g.get("sym", True) and V.vw < 2 else row
            print(
                g["name"],
                "/",
                g["over"],
                V.name,
                "edge at",
                V.z(row[[w // 2, w // 2 + int(8 * V.k)]]).round(1),
                "colours",
                c1.round(),
                c2.round(),
            )
        Y = np.arange(h)[:, None]
        band = (L == i + 1) | (L == n + 1)
        arm = V.arm
        L[band & (Y < row) & ~arm] = i + 1
        L[band & (Y >= row) & ~arm] = n + 1
    for i, g in enumerate(G):
        for kind, pts, *wd in g.get(V.name, ()):
            for sg in (1, -1):
                q = np.array(pts, float)
                q = np.stack([w / 2 + sg * q[:, 0] * V.k, h - 40 - q[:, 1] * V.k], 1)
                q = np.round(q * 16).astype(np.int32)
                if kind == "area":
                    m = np.zeros_like(L)
                    cv2.fillPoly(m, [q], 1, shift=4)
                else:
                    m = np.zeros_like(L)
                    cv2.polylines(m, [q], False, 1, max(int(wd[0] * V.k), 1), shift=4)
                L[m > 0] = 0 if kind == "cut" else i + 1
    return L


def field(L, i, V, sym):
    m = L == i
    n, l, s_, _ = _cc2d_stats(m.astype("u1"))
    m = np.isin(l, [k for k in range(1, n) if s_[k, 4] > 2.5 * V.k**2])
    n, l, s_, _ = _cc2d_stats((~m).astype("u1"))
    m = m | np.isin(l, [k for k in range(1, n) if s_[k, 4] < 1.2 * V.k**2])
    F = (edt(m) - edt(~m)) / V.k
    F = np.clip(gaussian_filter(F, 0.22 * V.k), -6, 6)
    return F


def _pit():  # the height where arm and trunk part: the lowest slice without a gap between them
    for z in np.arange(106, 126, 0.5):
        x = np.sort(np.abs(P[np.abs(P[:, 2] - z) < 0.9][:, 0]))
        x = x[(x > 7) & (x < 20)]
        if len(x) > 5 and np.diff(x).max() < 0.8:
            return z
    return 112.0


PIT = _pit()
TZ = np.arange(96, 134, 1.0)
TX = np.array([np.percentile(np.abs(P[(ARM < 0.3) & (np.abs(P[:, 2] - z) < 1.2)][:, 0]), 99) for z in TZ])
SK = np.array(
    [
        (
            z,
            (lambda y: (y.max() + y.min()) / 2)(
                P[(ARM < 0.3) & (np.abs(P[:, 2] - z) < 1.5) & (np.abs(P[:, 0]) < 9)][:, 1]
            ),
        )
        for z in range(90, 148, 2)
    ]
)
STEP = 0.4


def tube(v, kind):
    """place along and round a limb: arm (cm from the shoulder outwards) or leg (height)"""
    if kind == "waist":
        return v[:, 2], np.arctan2(v[:, 0], v[:, 1] - 1), np.sign(v[:, 0])
    if kind == "leg":
        sd = np.sign(v[:, 0])
        return v[:, 2], np.arctan2((v[:, 0] - sd * 9) * sd, v[:, 1] - 1), sd
    sd = np.sign(v[:, 0])
    q = v * [1, 1, 1]
    q[:, 0] = np.abs(q[:, 0])
    a = B[ARM > 0.6] * [1, 1, 1]
    a[:, 0] = np.abs(a[:, 0])
    o = a.mean(0)
    x = np.linalg.svd(a - o, full_matrices=False)[2][0]
    x *= np.sign(x[0])
    e1 = unit(np.cross(x, [0, 1.0, 0]))
    e2 = np.cross(x, e1)
    d = q - o
    return d @ x, np.arctan2(d @ e2, d @ e1), sd


CUTS = {}
_wr = []


def WRIST():  # how far out along the arm the hand begins
    if not _wr:
        q = (HAND > 0.35) & (HAND < 0.65)
        _wr.append(np.median(tube(B[q], "arm")[0]) - 1.2)
    return _wr[0]


_in = []


def INNER():  # how far out along the arm the armpit lies
    if not _in:
        s_, a_, _ = tube(B, "arm")
        q = (ARM > 0.45) & (ARM < 0.6) & (np.cos(a_) < -0.6)
        _in.append(np.median(s_[q]))
        print("  armpit at", _in[0].round(1), "wrist at", WRIST().round(1))
    return _in[0]


def even(f, v, wt, g):
    am = wt[:, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]].sum(
        1
    )
    for kind, m, down in (("arm", am > 0.75, 1), ("leg", (v[:, 2] < CR + 1) & (am < 0.1), -1)):
        if kind == "arm" and (g.get("long") or "cuff" in g or not g.get("arms")):
            continue
        if kind == "leg" and ("skirt" in g or "full" in g or g["z"][0] > 84):
            continue
        s, a, sd = tube(v, kind)
        key = (id(g), kind)
        if key not in CUTS:  # where the drawing ends it, by angle; a slow curve through that
            if m.sum() < 500:
                CUTS[key] = None
                continue
            bins = np.arange(s[m].min(), s[m].max(), 0.5)
            P_ = []
            A_ = []
            top = []
            for k in range(24):
                q = m & (np.abs(np.angle(np.exp(1j * (a - (k + 0.5) * np.pi / 12)))) < 0.2)
                if q.sum() < 100:
                    continue
                ii = np.digitize(s[q], bins)
                mean = np.array(
                    [f[q][ii == b].mean() if (ii == b).any() else np.nan for b in range(1, len(bins) + 1)]
                )
                ok = np.isfinite(mean)
                mean = np.interp(np.arange(len(bins)), np.nonzero(ok)[0], mean[ok])
                pos = mean > 0
                e = [
                    (bins[b] + 0.25 + 0.5 * mean[b] / (mean[b] - mean[b + 1]), pos[b])
                    for b in range(len(bins) - 1)
                    if pos[b] != pos[b + 1]
                ]
                P_.append([x for x, _ in e if _])
                top.append([x for x, _ in e if not _])
                A_.append((k + 0.5) * np.pi / 12)
            print(
                "  ",
                g["name"],
                kind,
                [np.round([e[-1] if e else 0 for e in q], 0).tolist() for q in (P_, top)],
            )
            fit = []
            for E_ in (P_, top):  # upper end of the limb first: leaving the cloth outwards / entering it
                x = np.array([(e[-1] if E_ is P_ else e[0]) if e else np.nan for e in E_])
                ok = np.isfinite(x)
                if ok.sum() < len(x) * 0.6:
                    fit.append(None)
                    continue
                an = np.array(A_)
                ok &= np.abs(x - np.nanmedian(x)) < 4
                M = lambda t, kind=kind: np.stack(
                    [t * 0 + 1, np.cos(t), np.sin(t)]
                    + ([np.cos(2 * t), np.sin(2 * t)] if kind != "arm" else [])
                    + ([np.cos(3 * t)] if kind == "waist" else []),
                    1,
                )
                c = np.linalg.lstsq(M(an[ok]), x[ok], rcond=None)[0]
                fit.append((c, M))
                print(
                    "  ",
                    g["name"],
                    kind,
                    "cloth",
                    ("ends" if E_ is P_ else "starts"),
                    "at",
                    x[ok].mean().round(1),
                    "spread",
                    x[ok].std().round(2),
                )
            CUTS[key] = fit
        c = CUTS[key]
        if not c:
            continue
        for h_, sg in zip(c, (1, -1)):
            if h_ is None:
                continue
            x = (h_[1](a) @ h_[0] - s) * sg
            near = m & (np.abs(x) < 5)
            f = np.where(near, np.clip(x, -6, 6), f)
            f = np.where(m & (x <= -5), np.minimum(f, -3), f)
            f = np.where(m & (x >= 5) & (x < 14), np.maximum(f, 1.5), f) if g.get("solid", True) else f
    return f


def topline(g, v):
    """the opening of a court shoe on the flat foot: g['topline'] = (share of the foot's length from the heel, height, cm); closed over the toes beyond the last"""
    T_ = np.array(g["topline"], float)
    r = np.zeros(len(v))
    for sd in (-1, 1):
        f = B[(np.sign(B[:, 0]) == sd) & (B[:, 2] < 4.5)][:, 1]
        k = np.sign(v[:, 0]) == sd
        L_ = np.ptp(f)
        s_ = (v[k, 1] - f.min()) / L_
        fx = B[(np.sign(B[:, 0]) == sd) & (B[:, 2] < 4.5)]
        fx = fx[np.abs((fx[:, 1] - f.min()) / L_ - T_[-1, 0]) < 0.06][:, 0]
        r[k] = np.maximum(
            np.interp(s_, *T_.T) - v[k, 2],
            (s_ - T_[-1, 0] + 0.015 * np.minimum(((v[k, 0] - (fx.min() + fx.max()) / 2) / 2.8) ** 2, 1.5)) * L_,
        )  # the front of the opening round, not cut straight across
    return np.clip(r, -4, 4)


_grid = {}


def solid(h):  # no hollow inside her, slice by slice
    if fitnative.LIB is not None:
        for k in range(h.shape[2]):
            q = h[:, :, k] <= 0
            m = fitnative.binary_fill_holes(q.astype(np.uint8)) & ~q
            h[:, :, k][m] = -3
        return h
    from scipy.ndimage import binary_fill_holes

    for k in range(h.shape[2]):
        q = h[:, :, k] <= 0
        m = binary_fill_holes(q) & ~q
        h[:, :, k][m] = -3
    return h


def grid(sig, lo, hi):
    """distance to her on a lattice (each leg for itself below the crotch), and the same evened out: cloth pulled over hollows"""
    key = (sig, lo, hi)
    if key in _grid:
        return _grid[key]
    keep = (B[:, 2] > lo - 8) & (B[:, 2] < hi + 8)
    org = np.array([B[keep][:, 0].min() - 9, B[keep][:, 1].min() - 9, lo - 3.0])
    top = np.array([B[keep][:, 0].max() + 9, B[keep][:, 1].max() + 9, hi + 3.0])
    n = np.ceil((top - org) / STEP).astype(int)
    ax = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
    q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    S = []
    for side in (0, 1, -1):
        s = keep & ((OWN == side) | (side == 0))
        s = np.nonzero(s)[0]
        tr = cKDTree(B[s])
        H = []
        R = []
        for u in range(0, len(q), 700000):  # in pieces: the whole lattice would take gigabytes
            q_ = q[u : u + 700000]
            d, j = tr.query(q_, k=4, distance_upper_bound=9, workers=-1)
            bad = ~np.isfinite(d)
            j = np.where(bad, 0, j)
            w = np.where(bad, 0, 1 / (d + 0.05) ** 2)
            v = B[s][j]
            m = NB[s][j]
            h = (((q_[:, None] - v) * m).sum(2) * w).sum(1) / np.maximum(w.sum(1), 1e-9)
            near = np.where(bad[:, 0], 9, d[:, 0])
            sg = np.where(h >= 0, 1, -1)
            H.append(np.where(near > 1.2, sg * near, h).astype("f4"))
            R.append(bad[:, 0])
        h = np.concatenate(H)
        far = np.concatenate(R)
        h = h.reshape(n)
        far = far.reshape(n)
        if far.any():  # deep inside or far outside: decided by what surrounds it
            lb, _ = label(far)
            out_ = np.unique(np.r_[lb[0].ravel(), lb[-1].ravel(), lb[:, 0].ravel(), lb[:, -1].ravel()])
            h[far] = np.where(np.isin(lb[far], out_), 9, -9)
        S.append(solid(h.astype("f4")))
    wz = st(CR - 1, CR + 4, ax[2])[None, None].astype("f4")
    mix = lambda q: q[0] * wz + np.minimum(q[1], q[2]) * (1 - wz)
    r = [gaussian_filter(s, sig / STEP) for s in S]
    _grid[key] = (org, n, solid(mix(S)), solid(mix(r)))
    return _grid[key]


def _feet(wt, g):
    if "flare" not in g:
        return
    for sd in "lr":
        i = [
            q
            for q, b in enumerate(bones)
            if b.startswith(("foot_" + sd, "ball_" + sd)) or ("toe" in b and b.endswith("_" + sd))
        ]
        wt[:, bones.index("calf_" + sd)] += wt[:, i].sum(1)
        wt[:, i] = 0


_am = np.zeros(0)


def around(x):
    return np.degrees(
        np.arctan2(np.abs(x[:, 0]), x[:, 1] - np.interp(x[:, 2], SK[:, 0], SK[:, 1]))
    )  # the angle round her trunk: 0 in front, 180 behind


def bend(q_, a):
    q_ = np.array(q_, float)
    return np.interp(
        a,
        np.arange(-60, 241),
        g1(
            np.interp(
                np.arange(-60, 241),
                *np.concatenate([(q_ * [-1, 1])[:0:-1], q_, (q_ * [-1, 1] + [360, 0])[-2::-1]]).T,
            ),
            3,
        ),
    )


def panels(q, f, x):
    """a tank top's shoulder straps and racer back, too steep for heights by angle: at each height the inner and outer edge in front, the outer edge behind, and the neckline there"""
    if "front" not in q:
        return f
    z, ax = x[:, 2], np.abs(x[:, 0])
    fr = st(-2.0, 2.0, x[:, 1] - np.interp(z, SK[:, 0], SK[:, 1]))
    t = np.array(q["front"], float)
    b = np.array(q["back"], float)
    n = np.array(q["neck"], float)
    c = lambda T, j: np.interp(
        z, np.arange(100, 150.1, 0.5), g1(np.interp(np.arange(100, 150.1, 0.5), T[:, 0], T[:, j]), 1.2)
    )
    f = f + 30 * st(125, 128, z) * (1 - st(11.5, 13, ax))  # over the shoulder the widths alone decide
    return np.minimum(
        f,
        np.minimum(c(t, 2) - ax, np.where(z > t[0, 0] - 0.8, np.maximum(ax - c(t, 1), t[0, 0] - z), 4)) * fr
        + np.minimum(c(b, 1) - ax, np.interp(ax, n[:, 0], n[:, 1]) - z) * (1 - fr),
    )


def slanted(g, p):
    """a neckline that runs in one line across the trunk and on round a bare shoulder's sleeve (g['slant']: front, back as (x, z)): how far below it each point lies. Read from the drawings view by view, the sleeve's edge came out as a lump"""
    a, b = (np.array(q, float) for q in g["slant"])
    h = lambda T: np.interp(
        p[:, 0],
        np.arange(-30, 30.1, 0.5),
        g1(np.interp(np.arange(-30, 30.1, 0.5), *T[np.argsort(T[:, 0])].T), 1.6),
    )
    w = st(-4.0, 4.0, p[:, 1] - np.interp(p[:, 2], SK[:, 0], SK[:, 1]))
    return h(a) * w + h(b) * (1 - w) - p[:, 2]


def striped(g, uv, t, X, o):
    """stripes laid anew on the cloth as it hangs: joined from the views they break up. On the trunk they turn from the line of the neck to that of the hem, on the sleeves they run round the arm"""
    q = g["stripes"]
    p = X["p"]
    N_ = o.shape[0]
    low = np.mean(g["hem"])
    h = slanted(g, p) + p[:, 2]
    far_ = [[u for u in T if u[1] < 145] + [(-20 * g["bare"], 141.0)] for T in g["slant"]]
    hs = slanted(dict(slant=far_), p) + p[:, 2]
    y = (p[:, 2] - low) / (hs - low) * q["n"]
    s_, an, _ = tube(X["v"], "arm")
    z = s_ / q["pitch"] + 0.4 * np.cos(an) * (1 - st(-6, 4, s_))
    hw_ = np.sin(p[:, 0] * 0.35 + p[:, 1] * 0.22) * 0.10 + np.sin(p[:, 0] * 0.13 + p[:, 2] * 0.4) * 0.08
    E = np.unique(rim_of(t))
    E = E[X["f"][E].ravel() < 9]
    E = p[E[(np.abs(h - p[:, 2])[E] < 1.5) | (p[E][:, 2] < low + 4) | (ARMX(X)[E] > 0.6)]]
    R_ = lambda a: raster.draw(
        uv.reshape(-1, 2) * N_,
        np.arange(len(t) * 3).reshape(-1, 3),
        (N_, N_),
        a[t].reshape(-1, a.shape[1]).astype("f4"),
    )
    a, k = R_(np.c_[y + hw_, z + hw_ * 0.6, ARMX(X), cKDTree(E).query(p)[0], h - p[:, 2], p, s_])
    i = edt(~k, return_indices=True)[1]
    a = a[i[0], i[1]]
    arm = a[..., 2] > 0.55
    ph = np.where(arm, a[..., 1], a[..., 0])
    d = np.abs(ph % 1 - 0.5)
    dark = 1 - st(0.19, 0.235, d)
    dark = np.maximum(dark, (a[..., 3] < q.get("edge", 0.9)) | (a[..., 4] < -0.25))
    r_ = np.random.default_rng(5)
    n_ = lambda sx, sy: (lambda v: v / v.std())(
        cv2.GaussianBlur(r_.normal(0, 1, (N_, N_)).astype("f4"), (0, 0), sigmaX=sx, sigmaY=sy)
    )
    fold = lambda u, w: (
        np.sin(u * 2.6 + 1.3 * np.sin(w * 0.33) + 0.8 * np.sin(u * 0.9))
        * (0.6 + 0.4 * np.sin(w * 0.21 + u * 0.5))
    )
    f = (
        1
        + 0.13
        * fold(a[..., 7], a[..., 5] + a[..., 6] * 0.5)
        * np.exp(-(((a[..., 7] - low - 9) / 6.5) ** 2))
        * ~arm
        + 0.13 * fold(a[..., 8], a[..., 5]) * st(4, 16, a[..., 8]) * arm
        - 0.35 * np.exp(-(((a[..., 2] - 0.55) / 0.03) ** 2))
        - 0.3 * np.exp(-(((a[..., 3] - q.get("edge", 0.9) - 0.05) / 0.07) ** 2))
    )
    L, D = (np.array(c[::-1], "f4") for c in q["cols"])
    im = (L * (1 + 0.05 * n_(1.2, 1.2) + 0.05 * n_(4, 4))[..., None]) * (1 - dark[..., None]) + D * (
        1 + 0.05 * n_(1.2, 1.2)
    )[..., None] * dark[..., None]
    return np.clip(im * f[..., None], 0, 255).astype("f4")


def straps(g, f, x):
    """the drawing's edges are too coarse for thin straps: what they gave above `above` (front, back) is dropped, ribbons() makes them anew"""
    if (
        "round" in g
    ):  # edges given as heights by the angle round her trunk (0 in front, 180 behind), not taken from the drawing
        a = np.degrees(np.arctan2(np.abs(x[:, 0]), x[:, 1] - np.interp(x[:, 2], SK[:, 0], SK[:, 1])))
        even = lambda q_: g1(
            np.interp(
                np.arange(-60, 241),
                *np.concatenate([(q_ * [-1, 1])[:0:-1], q_, (q_ * [-1, 1] + [360, 0])[-2::-1]]).T,
            ),
            g["round"].get("even", 5),
        )  # no corners in front or behind
        if "low" not in g["round"]:
            z_ = np.minimum(
                np.interp(a, np.arange(-60, 241), even(np.array(g["round"]["top"], float))) - x[:, 2],
                (g["round"].get("arm", 0.85) - _am) * 12,
            )
            z_ = panels(g["round"], z_, x)
            return np.where(
                x[:, 2] > g["round"].get("from", 112), z_, np.minimum(f, z_)
            )  # only its upper edge; below, the drawing
        top, low = (
            np.interp(a, np.arange(-60, 241), even(np.array(g["round"][k_], float))) for k_ in ("top", "low")
        )
        return np.minimum(np.minimum(top - x[:, 2], x[:, 2] - low), (g["round"].get("arm", 0.85) - _am) * 12)
    if "strap" not in g or "slant" in g:
        return f
    fr = x[:, 1] > np.interp(x[:, 2], SK[:, 0], SK[:, 1])
    return np.minimum(f, np.where(fr, g["above"][0], g["above"][1]) - x[:, 2])


def cover(g, f):
    """how far inside the cut cloth each point of her lies"""
    global _am
    k_ = _am
    _am = ARM
    f = straps(g, f, P)
    _am = k_
    return f


def ribbons(g, t, X):
    """thin straps: even bands along the middle line of the drawn ones (face, x, z, half width), just off her skin"""
    if "strap" not in g:
        return t, X
    keep = (ARM < 0.35) & (P[:, 2] > 105) & (P[:, 2] < 149)
    S_ = P[keep]
    NS = NP[keep]
    BS = B[keep]
    WS = np.asarray(W)[keep]
    tr = cKDTree(S_)
    a = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    sec = np.stack(
        [
            np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.5,
            0.075 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7,
        ],
        1,
    )
    new = {k: [X[k]] for k in X}
    T_ = [t]
    base = len(X["v"])
    for q in g["strap"]:
        c = []
        for face, x_, z, hw in q:
            m = (np.abs(S_[:, 2] - z) < 2.2) & (np.abs(np.abs(S_[:, 0]) - abs(x_)) < 2.2)
            yy = S_[m][:, 1]
            y = (
                (yy.max() if face == "f" else yy.min() if face == "b" else (yy.max() + yy.min()) / 2)
                if m.any()
                else np.interp(z, SK[:, 0], SK[:, 1])
            )
            c.append((x_, y, z, hw))
        c = np.array(c)
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c[:, :3], axis=0), axis=1))]
        n = int(u[-1] / 0.25)
        e = np.linspace(0, u[-1], n)
        L = np.stack([np.interp(e, u, c[:, i]) for i in range(4)], 1)
        L[:, :3] = g1(L[:, :3], 4, axis=0, mode="nearest")
        for sg in g.get("strapside", (1, -1)):
            l = L[:, :3] * [sg, 1, 1]
            ends = l[[0, -1]].copy()
            for _ in range(5):
                d, j = tr.query(l, k=8)
                w = 1 / (d + 0.3) ** 2
                w /= w.sum(1, keepdims=True)
                l = g1(_wblend(w, j, S_), 5, axis=0, mode="nearest")
                l[[0, -1]] = 0.5 * l[[0, -1]] + 0.5 * ends
            d, j = tr.query(l, k=8)
            w = 1 / (d + 0.3) ** 2
            w /= w.sum(1, keepdims=True)
            nn = unit(g1(_wblend(w, j, NS), 4, axis=0, mode="nearest"))
            need = ((S_[j] - l[:, None]) * nn[:, None]).sum(2).max(1)
            l = l + nn * (
                g1(np.clip(need, -0.2, 1.0), 3, mode="nearest")[:, None]
                + (
                    -0.12
                    + g.get("striplift", 0.28)
                    * st(
                        -2.6,
                        -0.6,
                        l[:, 2]
                        - np.where(
                            l[:, 1] > np.interp(l[:, 2], SK[:, 0], SK[:, 1]), g["above"][0], g["above"][1]
                        ),
                    )
                )[:, None]
            )
            tg = unit(np.gradient(l, axis=0))
            ac = unit(np.cross(tg, nn))
            nn = np.cross(ac, tg)
            p = (
                l[:, None] + ac[:, None] * sec[None, :, :1] * L[:, None, 3:] + nn[:, None] * sec[None, :, 1:]
            ).reshape(-1, 3)
            k = len(sec)
            i0, j0 = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij")
            at = lambda a_, b_: (a_ * k + b_ % k).ravel()
            tt = np.concatenate(
                [
                    np.stack([at(i0, j0), at(i0 + 1, j0), at(i0 + 1, j0 + 1)], 1),
                    np.stack([at(i0, j0), at(i0 + 1, j0 + 1), at(i0, j0 + 1)], 1),
                ]
            )
            nr = (nn[:, None] * sec[None, :, 1:] / 0.075 + ac[:, None] * sec[None, :, :1] * 0.4).reshape(
                -1, 3
            )
            if (np.cross(p[tt[:, 1]] - p[tt[:, 0]], p[tt[:, 2]] - p[tt[:, 0]]) * nr[tt[:, 0]]).sum() < 0:
                tt = tt[:, ::-1]
            rep = lambda q_: np.repeat(q_, k, 0)
            sk = rep(_wblend(w, j, S_))
            add = dict(
                p=p,
                v=rep(_wblend(w, j, BS)) + p - sk,
                w=rep(_wblend(w, j, WS)),
                n=unit(nr),
                s=sk,
                f=np.full((len(p), 1), 9.0),
            )
            for key in X:
                new[key].append(add[key].reshape((len(p),) + X[key].shape[1:]))
            T_.append(tt + base)
            base += len(p)
    return np.concatenate(T_), {k_: np.concatenate(v_) for k_, v_ in new.items()}


def build(g, F, V, off):
    """marching the cloth's surface, cut along the drawn edges"""
    lo, hi = g["zb"]
    org, n, S, E = grid(g.get("taut", 1.3), lo, hi)
    t0 = g.get("off", 0.35)
    zz = (org[2] + np.arange(n[2]) * STEP)[None, None]
    out = None
    if "over" in g and "hem" in g:
        t0 = (t0 + g.get("loose", 0.6) * (1 - st(max(g["hem"]) + 1, max(g["hem"]) + 10, zz))).astype(
            "f4"
        )  # hangs over the waistband
    out = np.minimum(S - t0, E - t0 - 0.1) if "shoe" not in g else E - t0
    if "topline" in g:  # a shoe lies against the foot along its opening, and is roomier towards the sole
        q_ = np.stack(
            np.meshgrid(*[org[i] + np.arange(n[i]) * STEP for i in range(3)], indexing="ij"),
            -1,
        ).reshape(-1, 3)
        k_ = st(0.3, 2.6, topline(g, q_)).reshape(out.shape)
        out = (out * k_ + (S - 0.2) * (1 - k_)).astype("f4")
    if hi > 136 and "shoe" not in g:  # cloth bridges the chest: an even curve, no points
        ax = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
        X_, Y_, Z_ = np.meshgrid(*ax, indexing="ij", sparse=True)
        w_ = (
            (1 if g.get("bridge") else st(2, 5, np.abs(X_)))
            * (1 - st(12, 15, np.abs(X_)))
            * st(110, 115, Z_)
            * (1 - st(128, 133, Z_))
            * st(4, 7, Y_)
        ).astype("f4")
        out = out * (1 - w_) + (gaussian_filter(S, 2.3 / STEP) - t0 - 0.5) * w_
        if g.get("span"):
            out = across(g, org, n, np.where(w_ > 0, np.minimum(out, S - 0.15), out))
    out = off(org, n, out) if off is not None else out
    if g["name"] == "legs" and lo < CR:
        x_ = np.abs(org[0] + np.arange(n[0]) * STEP)[:, None, None]
        out = np.where(
            zz < CR - 0.6, np.maximum(out, (0.75 * STEP - x_)), out
        ).astype(
            "f4"
        )  # where her thighs touch each leg keeps its own cloth: fused, it hangs between them as a web when she moves
    v, t, _, _ = marching_cubes(out, 0.0)
    v = v * STEP + org
    nt = normals(v, t)
    d, j = KB.query(v[::50])
    t = t[:, ::-1] if (nt[::50] * NB[j]).sum() < 0 else t
    # each point rides on the skin nearest to it
    side = np.where(v[:, 2] < CR + 1, np.sign(v[:, 0]), 0)
    d, j = KB.query(v, k=24, workers=-1)
    lw = (v[:, 2] < 16) if "flare" in g else np.zeros(len(v), bool)
    if lw.any():
        hi_ = np.nonzero(B[:, 2] > 11)[0]
        d[lw], j_ = cKDTree(B[hi_]).query(v[lw], k=24, workers=-1)
        j[lw] = hi_[j_]  # a free hem follows the shin, not the turn of the foot
    w = 1 / (d + 0.25) ** 3
    w = np.where((side[:, None] != 0) & (OWN[j] * side[:, None] < 0) & (B[j][:, :, 2] < CR + 3), 0, w)
    a0 = (ARM[j] * w).sum(1) / w.sum(1).clip(1e-9)
    w = np.where(ARM[j] > 0.35, 0, w) if "round" in g else w
    w = np.where((w.sum(1) == 0)[:, None], 1 / (d + 0.25) ** 3, w)
    w /= w.sum(1, keepdims=True)
    wt = (
        __import__("scipy.sparse", fromlist=["x"]).csr_matrix(
            (w.ravel(), j.ravel(), np.arange(0, j.size + 1, 24)), (len(v), len(B))
        )
        @ W
    )
    _feet(wt, g)
    nb = unit(_wblend(w, j, NB))
    np_ = unit(_wblend(w, j, NP))
    dl = v - _wblend(w, j, B)
    hgt = (dl * nb).sum(1, keepdims=True)
    pos = _wblend(w, j, P) + hgt * np_ + (dl - hgt * nb)
    skin_ = _wblend(w, j, P)
    # the body's points lie a finger's breadth apart: evened over the cloth, or every edge would wobble in step with them
    E_ = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    from scipy.sparse import coo_matrix, diags

    A_ = coo_matrix(
        (np.ones(2 * len(E_)), (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), (len(v),) * 2
    ).tocsr()
    A_ = diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
    arm_ = wt[
        :, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]
    ].sum(1)
    q_ = np.c_[pos - v, skin_ - v, np_, arm_]
    if "shoe" not in g:
        full_ = np.asarray(wt)
        has_ = np.nonzero(full_.any(0))[0]
        wt = full_[:, has_].astype("f4")  # only the bones it hangs on
    for _ in range(260 if "round" in g else 45):
        q_ = 0.5 * q_ + 0.5 * (A_ @ q_)
        if "shoe" not in g:
            wt = 0.5 * wt + 0.5 * (A_ @ wt)  # and what each point follows in Unreal
    if "shoe" not in g:
        full_[:, has_] = wt
        wt = full_
    pos = v + q_[:, :3]
    skin_ = v + q_[:, 3:6]
    np_ = unit(q_[:, 6:9])
    global _am
    _am = q_[:, 9]
    if "round" in g:
        for _ in range(g.get("armeven", 40)):
            a0 = 0.5 * a0 + 0.5 * (A_ @ a0)
        _am = a0 + 0.25  # cut where the cloth would pass over to her arm
    fl_ = g.get("flare", g.get("skirt"))
    if fl_:
        z_ = st(fl_ - 10, fl_ + 10, v[:, 2:]) if "flare" in g else st(fl_ - 4, fl_ + 4, v[:, 2:])
        skin_ = skin_ * z_ + pos * (1 - z_)
    f = straps(g, F(skin_, np_, wt, v), skin_)
    nt = normals(v, t)
    low = (
        np.clip(0.45 - (dl * nb).sum(1), 0, 1.5) * (1 - st(1.0, 1.8, f)) * (f > -1)
        if "shoe" not in g and not fl_
        else 0 * f
    )
    v = v + nb * low[:, None]
    pos = pos + np_ * low[:, None]  # edges lie on the skin, not under it
    return clip(v, t, f, dict(w=wt, p=pos, n=np_, s=skin_))


def across(g, org, n, out):
    """a taut top stretched straight across the hollow of the chest between these heights, as drawn, instead of following it in"""
    z0, z1 = g["span"]
    x, y, z = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
    a = np.where(np.abs(x) < 12)[0]
    Y0 = np.full((len(a), n[2]), np.nan)
    T_ = Y0.copy()
    F = out[a]
    j = np.where(y > 1)[0]
    for k in np.where((z > z0 - 3) & (z < z1 + 6))[0]:
        for i in range(len(a)):
            c = np.nonzero(F[i, j, k] < 0)[0]
            if len(c) and c[-1] + 1 < len(j):
                q = j[c[-1]]
                u, w = F[i, q, k], F[i, q + 1, k]
                Y0[i, k] = y[q] + STEP * u / (u - w)
        ok = np.isfinite(Y0[:, k])
        if ok.sum() < 10:
            continue
        pts = np.c_[x[a][ok], Y0[ok, k]]
        h = []
        for q in pts:
            while (
                len(h) > 1
                and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) >= 0
            ):
                h.pop()
            h.append(q)
        h = np.array(h)
        T_[ok, k] = np.interp(pts[:, 0], h[:, 0], h[:, 1])
    e = np.nan_to_num(T_ - Y0) * (st(z0 - 2, z0 + 3, z) * (1 - st(z1, z1 + 4, z)))[None]
    e = gaussian_filter(e, (0.5 / STEP, 0.5 / STEP))
    print("  spans the chest, most", e.max().round(2))
    f = y[None, :, None] - (np.nan_to_num(Y0, nan=-99) + e)[:, None, :]
    f = np.where((e[:, None, :] > 0.02) & (y[None, :, None] > 2), f, 9)
    out = out.copy()
    out[a] = np.minimum(out[a], f)
    return out.astype("f4")


def clip(v, t, f, X):
    f = np.where(np.abs(f) < 1e-4, 1e-4, f)
    s = f[t] > 0
    k = s.sum(1)
    keep = [t[k == 3]]
    cols = [v] + list(X.values()) + [f[:, None]]
    new = [c for c in cols]
    e = {}
    N0 = len(v)
    cut = t[(k == 1) | (k == 2)]
    sc = f[cut] > 0
    one = sc.sum(1) == 1
    odd = np.where(one, sc.argmax(1), (~sc).argmax(1))
    a, b, c = (cut[np.arange(len(cut)), (odd + i) % 3] for i in range(3))
    ed = np.concatenate([np.stack([a, b], 1), np.stack([a, c], 1)])
    es = np.sort(ed, 1)
    u, iv = np.unique(es, axis=0, return_inverse=True)
    iv = iv.ravel()
    q = f[u[:, 0]] / (f[u[:, 0]] - f[u[:, 1]])
    new = [np.concatenate([c_, c_[u[:, 0]] * (1 - q[:, None]) + c_[u[:, 1]] * q[:, None]]) for c_ in cols]
    ab, ac = iv[: len(a)] + N0, iv[len(a) :] + N0
    keep += [np.stack([a, ab, ac], 1)[one], np.stack([ab, b, c], 1)[~one], np.stack([ab, c, ac], 1)[~one]]
    t = np.concatenate(keep)
    us = np.unique(t)
    r = np.zeros(len(new[0]), int)
    r[us] = np.arange(len(us))
    new = [c_[us] for c_ in new]
    t = r[t]
    # crumbs away
    m = len(us)
    if fitnative.LIB is not None:
        nc, l = fitnative.connected_components(m, t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel())
    else:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        nc, l = connected_components(
            coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (m, m)), False
        )
    cn = np.bincount(l)
    ok = cn[l] > 0.02 * m
    t = t[ok[t].all(1)]
    us = np.unique(t)
    r = np.zeros(m, int)
    r[us] = np.arange(len(us))
    return r[t], dict(zip(["v"] + list(X) + ["f"], [c_[us] for c_ in new]))


def rim_of(t):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    k = np.sort(e, 1)
    u, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
    return e[i[c == 1]]


def relax(t, X, turns=12):
    """edges evened along themselves, the sheet a little everywhere"""
    e = rim_of(t)
    n = len(X["v"])
    rim = np.zeros(n, bool)
    rim[e] = True
    dg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)[:, None]
    E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    dE = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]

    def mean(x, e, d):
        m = np.zeros_like(x)
        np.add.at(m, e[:, 0], x[e[:, 1]])
        np.add.at(m, e[:, 1], x[e[:, 0]])
        return m / d

    if fitnative.LIB is not None:
        for key in ("v", "p"):
            X[key] = fitnative.mesh_relax(X[key], rim.astype(np.uint8), e, E, turns=turns, rim_turns=60)
        return X, rim, e
    for i in range(turns):
        for key in ("v", "p"):
            x = X[key]
            k = 0.5 if i % 2 == 0 else -0.52
            x = np.where(rim[:, None], x + k * (mean(x, e, dg) - x), x)
            X[key] = np.where(rim[:, None], x, x + (0.35 if i % 2 == 0 else -0.36) * (mean(x, E, dE) - x))
    for i in range(60):  # the edge alone, along itself: no notches
        for key in ("v", "p"):
            x = X[key]
            X[key] = np.where(rim[:, None], x + (0.5 if i % 2 == 0 else -0.51) * (mean(x, e, dg) - x), x)
    return X, rim, e


def hem(t, X, e, thick=0.14, deep=0.9):
    """the cloth turned in along its edges, so that it has a thickness"""
    n = len(X["v"])
    nv, nq = normals(X["v"], t), normals(X["p"], t)
    s_ = np.sign((nq * X["n"]).sum()) or 1
    nv, nq = nv * s_, nq * s_
    print("  outward", s_)
    r = np.unique(e)
    ix = np.zeros(n, int)
    inw = np.zeros((n, 3))
    ct = np.zeros(n)
    c = X["v"][t].mean(1)
    for i in range(3):
        np.add.at(inw, t[:, i], c - X["v"][t[:, i]])
    inw = inw - (inw * nv).sum(1, keepdims=True) * nv
    inw = unit(inw)
    for _ in range(6 if deep > 0.5 else 24):
        m = np.zeros_like(inw)
        np.add.at(m, e[:, 0], inw[e[:, 1]])
        np.add.at(m, e[:, 1], inw[e[:, 0]])
        inw[r] = unit(inw[r] + m[r])
    if deep < 0.5:  # slivers on a strap's edge turn its normals about, and the fold sticks out as a thorn
        for q_ in (nv, nq):
            for _ in range(10):
                m = np.zeros_like(q_)
                np.add.at(m, e[:, 0], q_[e[:, 1]])
                np.add.at(m, e[:, 1], q_[e[:, 0]])
                q_[r] = unit(q_[r] * 0.5 + m[r])
    L = []
    prev = r
    T_ = [t]
    base = n
    for d in (0, deep):
        X["v"] = np.concatenate([X["v"], X["v"][r] - nv[r] * thick + inw[r] * d])
        X["p"] = np.concatenate([X["p"], X["p"][r] - nq[r] * thick + inw[r] * d])
        for k in ("w", "n", "f", "s"):
            X[k] = np.concatenate([X[k], X[k][r]])
        a = np.zeros(n, int)
        a[r] = np.arange(len(r)) + base
        b = np.zeros(n, int)
        b[r] = prev
        T_ += [
            np.stack([b[e[:, 0]], a[e[:, 0]], b[e[:, 1]]], 1),
            np.stack([b[e[:, 1]], a[e[:, 0]], a[e[:, 1]]], 1),
        ]
        prev = np.arange(len(r)) + base
        base += len(r)
    return np.concatenate(T_), X


def chart(t, X, shelf=0.0):
    """arms, legs and trunk each unrolled round their own middle; corners x 2 in 0..1"""
    v = X["v"]
    w = X["w"]
    ar = (
        w[:, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]].sum(1)
        > 0.5
    )
    c = v[t].mean(1)
    part = np.where(
        ar[t].sum(1) >= 2,
        np.where(c[:, 0] > 0, 1, 2),
        np.where(c[:, 2] < CR - 0.5, np.where(c[:, 0] > 0, 3, 4), 0),
    )
    uv = np.zeros((len(t), 3, 2))
    box = [
        (0, 0.5, 1, 0.5),
        (0, 0.0, 0.22, 0.5),
        (0.22, 0.0, 0.22, 0.5),
        (0.44, 0.0, 0.28, 0.5),
        (0.72, 0.0, 0.28, 0.5),
    ]
    only = [p for p in range(5) if (part == p).any()]
    if not (part == 0).any():
        box = [None, (0, 0, 0.5, 1), (0.5, 0, 0.5, 1), (0, 0, 0.5, 1), (0.5, 0, 0.5, 1)]
    elif only == [0]:
        box[0] = (0, 0, 1, 1)
    elif not {1, 2} & set(only):
        box[3] = (0, 0, 0.5, 0.5)
        box[4] = (0.5, 0, 0.5, 0.5)
    elif not {3, 4} & set(only):
        box[1] = (0, 0, 0.5, 0.5)
        box[2] = (0.5, 0, 0.5, 0.5)
    for p in only:
        s = np.nonzero(part == p)[0]
        q = v[t[s]]
        if p in (1, 2):  # along the arm
            a = B[ARM > 0.6]
            a = a[np.sign(a[:, 0]) == (1 if p == 1 else -1)]
            o = a.mean(0)
            ax_ = np.linalg.svd(a - o, full_matrices=False)[2][0]
            ax_ *= np.sign(ax_[2]) * 1.0
            e1 = unit(np.cross(ax_, [0, 1.0, 0]))
            e2 = np.cross(ax_, e1)
            d = q - o
            h = d @ ax_
            x, y = d @ e1, d @ e2
            back = np.pi if p == 1 else 0.0
            an = np.arctan2(y, x)
            an = np.arctan2(np.sin(an - np.pi / 2), np.cos(an - np.pi / 2)) if 0 else an
        else:
            o = np.array([0 if p == 0 else (1 if p == 3 else -1) * 9.0, 2.0, 0])
            d = q - o
            h = q[..., 2] - (
                shelf * np.maximum(np.hypot(d[..., 0], d[..., 1]) - 9, 0) * st(127, 134, q[..., 2])
                if p == 0
                else 0
            )
            an = np.arctan2(
                d[..., 0], d[..., 1]
            )  # shelf: the flat top of a covered shoulder laid out by its distance too, or it folds over itself in the picture
        fl = h.ravel()
        bi = np.clip(((fl - fl.min()) / 1.0).astype(int), 0, None)
        if p in (1, 2):
            cx_, cy_ = x, y
        else:
            cx_, cy_ = q[..., 0], q[..., 1]
        mids = []
        for c_ in (cx_, cy_):
            lo_ = np.full(bi.max() + 1, 1e9)
            hi_ = -lo_.copy()
            np.minimum.at(lo_, bi, c_.ravel())
            np.maximum.at(hi_, bi, c_.ravel())
            md = (lo_ + hi_) / 2
            kk = np.abs(md) < 1e8
            md = np.interp(np.arange(len(md)), np.nonzero(kk)[0], md[kk])
            mids.append(
                g1(md, 2.5, mode="nearest")[bi].reshape(h.shape)
                if p
                else (np.zeros_like(h) if c_ is cx_ else g1(md, 2.5, mode="nearest")[bi].reshape(h.shape))
            )
        an = np.arctan2(cx_ - mids[0], cy_ - mids[1])
        m = an[:, :1]
        an = m + np.arctan2(np.sin(an - m), np.cos(an - m))
        lo, hi = -np.pi - 0.1, np.pi + 0.1
        an = an + np.where(an.max(1) > np.pi + 0.1, -2 * np.pi, 0)[:, None]
        an = an + np.where(an.min(1) < -np.pi - 0.1, 2 * np.pi, 0)[:, None]
        an = np.clip(an, lo, hi)
        h0, h1 = h.min(), h.max()
        x0, y0, wx, wy = box[p]
        pad = 0.004
        uv[s] = np.stack(
            [
                x0 + pad + (an - lo) / (hi - lo) * (wx - 2 * pad),
                y0 + pad + (h - h0) / (h1 - h0) * (wy - 2 * pad),
            ],
            -1,
        )
    return uv, part


def mixed(p, n, V, pick, mirror, power=4, parts=False, lead=False):
    """colour from whichever drawing looks at the place squarely and shows it"""
    C = np.zeros((len(p), 3))
    S = np.zeros(len(p))
    SW = np.zeros(len(p))
    sharp = 12 if power == 4 else power
    for v in V:
        im, cf = pick(v)
        q = p
        f = n @ EYE[v.vw]
        if v.vw == 3:
            if mirror:
                q = np.where((p @ EYE[2] < 0)[:, None], p * [-1, 1, 1], p)
                f = np.where(p @ EYE[2] < 0, (n * [-1, 1, 1]) @ EYE[3], f)
            f = f * 0.80
        if v.vw == 2 and mirror:
            q = np.where((p @ EYE[2] < 0)[:, None], p * [-1, 1, 1], p)
            f = np.where(p @ EYE[2] < 0, -f, f)
            f = np.where(np.abs(p[:, 0]) < 1.5, f * 0.3, f)
        xy = v.at(q)
        vis = q @ EYE[v.vw] > sample(v.dep, xy) - 1.6
        f = np.clip(f, 0, 1)
        c_ = np.clip(sample(cf, xy), 0, 1) ** 2 + (1e-4 if v.vw < 2 else 1e-6)
        S += f ** (power * 2 if v.vw == 2 else power) * vis * c_ + 1e-9
        w = (f + 1e-3) ** (sharp * (1.7 if v.vw == 2 else 1)) * vis * c_ * (
            1e-6 + st(-5, -1, q[:, 0]) if lead and v.vw == 0 else 1
        ) + 1e-30
        C += np.stack([sample(im[..., j], xy) for j in range(3)], 1) * w[:, None]
        SW += w
    return (C / SW[:, None], S) if parts else C / SW[:, None]


def spread(p, t, c, w):
    """colours by point, where w is 0 taken over from around along the surface"""
    from scipy.sparse import coo_matrix, diags

    E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    m = len(p)
    ln = 1 / np.maximum(np.linalg.norm(p[E[:, 0]] - p[E[:, 1]], axis=1), 0.05)
    A_ = coo_matrix((np.r_[ln, ln], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr()
    K = (diags(np.asarray(A_.sum(1)).ravel() + w * 2 + 1e-6) - A_).tocsr()
    if fitnative.LIB is not None:
        return np.stack(
            [
                fitnative.csr_cg(
                    K.indptr,
                    K.indices,
                    K.data,
                    (w * 2 + 1e-6) * np.where(w > 0, c[:, j], np.median(c[w > 0.5][:, j])),
                    x0=c[:, j],
                    tol=1e-4,
                    maxiter=1500,
                )[0]
                for j in range(3)
            ],
            1,
        )
    from scipy.sparse.linalg import cg

    return np.stack(
        [
            cg(
                K,
                (w * 2 + 1e-6) * np.where(w > 0, c[:, j], np.median(c[w > 0.5][:, j])),
                x0=c[:, j],
                rtol=1e-4,
                maxiter=1500,
            )[0]
            for j in range(3)
        ],
        1,
    )


def texture(t, X, uv, V, g, size=2048):
    """the drawing's own cloth, front and back, on the unrolled garment"""
    n = len(t)
    Xc = np.concatenate(
        [X["s"][t].reshape(-1, 3), normals(X["p"], t)[t].reshape(-1, 3), X["f"][t].reshape(-1, 1)], 1
    ).astype("f4")
    o, seen = raster.draw(uv.reshape(-1, 2) * size, np.arange(n * 3).reshape(-1, 3), (size, size), Xc)
    if fitnative.LIB is not None:
        o, dist_ = fitnative.distance_transfer_2d(o, seen.astype(np.uint8))
        near = dist_ < 14
        q = o[near]
    else:
        i = _EDT_FALLBACK(~seen, return_indices=True)[1]
        near = edt(~seen) < 14
        o = o[i[0], i[1]]
        q = o[near]
    pick = lambda v: (v.paint[g["name"]], v.conf[g["name"]])
    mir = g.get("mirror", True)
    c, s_ = mixed(X["s"], normals(X["p"], t), V, pick, mir, parts=True, lead=g.get("lead", False))
    base = spread(X["p"], t, c, st(0.003, 0.015, s_))
    o2, seen2 = raster.draw(
        uv.reshape(-1, 2) * size,
        np.arange(n * 3).reshape(-1, 3),
        (size, size),
        base[t].reshape(-1, 3).astype("f4"),
    )
    if fitnative.LIB is not None:
        b_ = fitnative.distance_transfer_2d(o2, seen2.astype(np.uint8))[0][near]
    else:
        b_ = o2[i[0], i[1]][near]
    C = np.zeros((len(q), 3))
    s_ = np.zeros(len(q))
    C[:], s_[:] = mixed(q[:, :3], unit(q[:, 3:6]), V, pick, mir, parts=True, lead=g.get("lead", False))
    w = st(0.003, 0.015, s_)[:, None]
    grain = gaussian_filter(np.random.default_rng(1).normal(0, 1, (size, size)), 1.6)[near]
    grain /= grain.std()
    C = C * w + b_ * (1 + (0.012 if g.get("calmside") else 0.03) * grain[:, None]) * (1 - w)
    if (
        "stripe" in g
    ):  # pinstripes and side piping go on where no drawing shows them: every so many cm, at this depth
        ev, wd, pipe, pw = g["stripe"]
        y_ = q[:, 1]
        if (
            "hemline" in g
        ):  # the sides made whole: cloth, pinstripes, a pale edging down the seam and along the hem
            a_ = around(q)
            zn = (st(56, 64, a_) * (1 - st(122, 130, a_)))[:, None]
            md = np.median(C[(zn[:, 0] == 0) & (C.mean(1) < np.median(C.mean(1)))], 0)
            zn = np.maximum(
                zn, ((q[:, 2] - bend(g["hemline"], a_) < 4) * st(25, 40, C.mean(1) - md.mean()))[:, None]
            )
            C = C * (1 - zn) + md * (1 + 0.05 * grain[:, None]) * zn
            w = w * (1 - zn)
            y_ = np.radians(a_) * 14.5
            C += (np.array([158, 146, 160.0]) - C) * (
                (1 - st(wd * 0.5, wd * 1.2, np.abs((y_ / ev + 0.5) % 1 - 0.5) * ev)) * 0.75 * (1 - w[:, 0])
            )[:, None]
            e_ = np.minimum(np.abs(a_ - 82) * 0.25, (q[:, 2] - bend(g["hemline"], a_)) * 0.8)
            C += (np.array([205, 212, 222.0]) * (1 + 0.03 * grain[:, None]) - C) * (1 - st(0.55, 0.7, e_))[
                :, None
            ]
            w = w * 0 + 1
            y_ = q[:, 1]
        l = np.abs((y_ / ev + 0.5) % 1 - 0.5) * ev
        a = (1 - st(wd * 0.5, wd * 1.2, l)) * 0.6 * (1 - w[:, 0])
        C += (np.array([158, 146, 160.0]) - C) * a[:, None]
        a = (1 - st(pw * 0.5, pw * 0.5 + 0.12, np.abs(y_ - pipe))) * (1 - w[:, 0])
        C += (np.array([205, 212, 222.0]) - C) * a[:, None]
    print("  shown by a drawing:", (w > 0.5).mean().round(2))
    img = np.zeros((size, size, 3), "f4")
    img[near] = C
    img[~near] = C.mean(0)
    return np.clip(img, 0, 255), near, o


def trimmed(g, img, near, uv, t, X, e):
    """sleeves cleared of what the drawings show beside them, and a second colour along an edge laid anew, so wide at each height: joined from the views it breaks up"""
    N_ = len(img)
    am = np.asarray(X["w"])[
        :, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]
    ].sum(1)
    r_, k_ = raster.draw(
        uv.reshape(-1, 2) * N_,
        np.arange(len(t) * 3).reshape(-1, 3),
        (N_, N_),
        np.c_[X["p"][t].reshape(-1, 3), unit(X["n"])[t].reshape(-1, 3), am[t].reshape(-1)].astype("f4"),
    )
    i_ = edt(~k_, return_indices=True)[1]
    r_ = r_[i_[0], i_[1]]
    q = r_[..., :3]
    sg = np.sign(q[..., 0])
    on = k_ if getattr(near, "shape", None) != img.shape[:2] else near
    grain = 1 + 0.02 * np.random.default_rng(7).normal(0, 1, img.shape[:2] + (1,))
    if g.get("plainarm"):
        a_ = r_[..., 6]
        md = np.median(img[on & (a_ > 0.6)], 0)
        w = cv2.GaussianBlur((st(0.15, 0.4, a_) * st(-0.1, 0.4, -r_[..., 3] * sg)).astype("f4"), (0, 0), 5)[
            ..., None
        ]
        img = img * (1 - w) + md * grain * w
    for T_ in g.get("trim", ()):
        E = X["p"][np.unique(e)]
        x1, z0, z1, y0 = T_["edge"]
        E = E[(np.abs(E[:, 0]) < x1) & (E[:, 2] > z0) & (E[:, 2] < z1) & (E[:, 1] > y0)]
        zone = (
            on
            & (q[..., 2] > z0 - T_["reach"])
            & (q[..., 2] < z1 + T_["reach"])
            & (q[..., 1] > y0 - 2)
            & (np.abs(q[..., 0]) < x1 + T_["reach"])
        )
        d = np.full(img.shape[:2], 99.0)
        j = np.full(img.shape[:2], 0)
        d[zone], j[zone] = cKDTree(E).query(q[zone], workers=-1)
        col = np.array(T_["col"], float)
        near_ = zone & (d < T_["reach"])
        c = img[near_].astype(float)
        m = np.median(c, 0)
        for _ in range(4):
            u = ((c - m) @ (col - m)) / ((col - m) @ (col - m))
            m = np.median(c[u < 0.2], 0)
        k = np.zeros(img.shape[:2], "f4")
        k[near_] = st(0.12, 0.3, u)
        k = cv2.dilate(k, np.ones((9, 9)))[..., None] * near_[..., None]
        g_ = ((1 - k[..., 0]) * on).astype("f4")
        bl = (
            cv2.GaussianBlur(img.astype("f4") * g_[..., None], (0, 0), 30)
            / np.maximum(cv2.GaussianBlur(g_, (0, 0), 30), 1e-3)[..., None]
        )
        bl = np.where(cv2.GaussianBlur(g_, (0, 0), 30)[..., None] > 0.02, bl, m)
        img = img * (1 - k) + bl * grain * k
        w = np.interp(E[j][..., 2], *np.array(T_["wide"], float).T)
        w = T_.get("back", 0) + (w - T_.get("back", 0)) * st(-2, 5, E[j][..., 1])
        w = w * st(*T_["inner"], np.abs(E[j][..., 0])) if "inner" in T_ else w
        a_ = (st(-0.05, 0.05, w - d) * near_)[..., None]
        img = img * (1 - a_) + col * grain * a_
        img = (
            img
            * (
                1
                - (
                    0.4 * np.exp(-(((d - w - 0.04) / 0.07) ** 2)) * st(0.15, 0.5, w)
                    + 0.16 * np.exp(-(((d - 0.35) / 0.05) ** 2)) * st(0.5, 0.9, w)
                )
                * near_
            )[..., None]
        )
    return img.astype("f4")


def flare(nn, V, k, top):
    """legs that hang free below `top`: at each height an oval as wide as the front drawing has it and as deep as the side one"""
    h = V[0].size[1]
    z = np.arange(3.0, top + 14, 0.5)
    R = np.full((len(z), 4), np.nan)
    w = V[0].w
    for i, q in enumerate(z):
        y = int(h - 40 - q * k)
        r = sorted(runs(V[0].raw_dr[y]), key=lambda x: x[0] - x[1])[:2]
        t_ = runs(V[2].raw_dr[y])
        if len(r) == 2:
            e = (np.sort(np.array(r, float).ravel()) - w / 2) / k
            R[i, :2] = (e[2] - e[1]) / 2, (e[3] - e[0]) / 2
        if t_:
            a, b = min(x[0] for x in t_), max(x[1] for x in t_)
            c = np.sort((np.array([a, b]) - w / 2) / k * WAY)
            R[i, 2:] = c
    for j in range(4):  # lowest down the shoes cut the drawn cloth in two: the line above them runs on
        ok = np.isfinite(R[:, j]) & (z > 9)
        lo_ = ok & (z < 20)
        a_ = np.polyfit(z[lo_], R[lo_, j], 1)
        R[z <= 9, j] = np.polyval(a_, z[z <= 9])
        ok |= z <= 9
        R[:, j] = g1(np.interp(z, z[ok], R[ok, j]), 2.5, mode="nearest")
    print(
        "  leg oval in/out/aft/fore at 5,20,40:",
        [np.round(R[int((q - 3) * 2)], 1).tolist() for q in (5, 20, 40)],
    )

    def shape(org, n, d):
        ax = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
        X_, Y_, Z_ = np.meshgrid(*ax, indexing="ij")
        f = lambda j: np.interp(Z_, z, R[:, j])
        a, b, c, e = (f(j) for j in range(4))
        rx, ry = (b - a) / 2, (e - c) / 2
        u = np.hypot((np.abs(X_) - (a + b) / 2) / rx, (Y_ - (c + e) / 2) / ry)
        o = ((u - 1) * np.minimum(rx, ry)).astype("f4")
        m = st(top - 8, top + 8, Z_)
        return d * m + o * (1 - m)

    return shape


def beside(v, g, ok, hidden):
    """row by row: the strip the arm covers takes the cloth to its left and right, turned over at the arm's edges, the two meeting in the middle"""
    im = v.IM.astype("f4").copy()
    ok2 = ok.copy()
    h, w = ok.shape
    src = ok
    if g.get("pipe"):  # a broad pale edging is not turned over
        l = LAB(v.IM)[..., 0]
        l = cv2.morphologyEx(l, cv2.MORPH_OPEN, np.ones((1, int(0.45 * v.k) | 1), "u1"))
        src = ok & ~(cv2.dilate((l > g["pipe"]).astype("u1"), np.ones((3, int(0.5 * v.k) | 1), "u1")) > 0)
    even_ = np.median(v.IM[ok], 0) if g.get("plain") else None
    cf = v.conf[g["name"]]
    gap = np.zeros((h, w), "f4")
    for y in range(h):
        r = [
            q
            for q in runs(~ok[y], 3)
            if q[0] > 0 and q[1] < w and hidden[y, q[0] : q[1]].any() and q[1] - q[0] < 22 * v.k
        ]
        for a, b in r:
            x = np.arange(a, b)
            if even_ is not None:
                im[y, x] = even_
                ok2[y, x] = True
                gap[y, x] = g.get("hid", 0.6)
                continue
            c = np.nonzero(src[y, :a])[0]
            e = np.nonzero(src[y, b:])[0]
            a_ = c[-1] + 1 if len(c) else a
            b_ = b + e[0] if len(e) else b
            L_, R_ = a_ - 1 - (x - a), b_ + (b - 1 - x)
            l_ = (L_ >= 0) & ok[y][np.clip(L_, 0, w - 1)]
            r_ = (R_ < w) & ok[y][np.clip(R_, 0, w - 1)]
            t = (x - a + 0.5) / (b - a)
            wl = l_ * (1 - st(0.35, 0.65, t) + 1e-3)
            wr = r_ * (st(0.35, 0.65, t) + 1e-3)
            q = wl + wr
            m = q > 0
            im[y, x[m]] = (
                im[y, np.clip(L_, 0, w - 1)] * wl[:, None] + im[y, np.clip(R_, 0, w - 1)] * wr[:, None]
            )[m] / q[m][:, None]
            ok2[y, x[m]] = True
            gap[y, x[m]] = g.get("hid", 0.6)
    v.full = getattr(v, "full", {})
    v.full[g["name"]] = im
    v.ok[g["name"]] = ok2
    v.conf[g["name"]] = np.maximum(cf, cv2.GaussianBlur(gap, (0, 0), 0.2 * v.k))


def skirt(nn, V, k, g):
    """hangs free of the legs below `skirt`: an oval at each height, as wide as the front drawing's cloth and as deep as the side's; pleat: how many folds, how deep at the hem"""
    top = g["skirt"]
    z = np.arange(min(g["hem"]) - 4.0, top + 14, 0.5)
    R = np.full((len(z), 3), np.nan)
    w = V[0].w
    h = V[0].size[1]
    for i, q in enumerate(z):
        y = int(h - 40 - q * k)
        r = [t for t in runs(V[0].raw_cl[y]) if t[0] < w / 2 + 3 * k and t[1] > w / 2 - 3 * k]
        t_ = np.nonzero(V[2].raw_cl[y])[0]
        if r and q > max(g["hem"]):
            R[i, 0] = (max(t[1] for t in r) - min(t[0] for t in r)) / 2 / k
        if len(t_) and q > max(g["hem"]):
            R[i, 1:] = np.sort((np.percentile(t_, [0.5, 99.5]) - w / 2) / k * WAY)
    for j in range(3):
        ok = np.isfinite(R[:, j])
        R[:, j] = g1(np.interp(z, z[ok], R[ok, j]), 2.0, mode="nearest")
    if "fore" in g:
        R[:, 2] = np.minimum(R[:, 2], np.interp(z, *zip(*g["fore"])))  # the front without the bow that hangs before it
    lo = z < max(g["hem"]) + g.get("hemclear", 1)
    e = np.nonzero(~lo)[0][0]
    R[lo] = R[e] + (R[e] - R[e + 16]) / 16 * (np.arange(len(z))[lo] - e)[:, None] * 0.6
    print(
        "  skirt half width, aft, fore:",
        [np.round(R[np.abs(z - q).argmin()], 1).tolist() for q in np.linspace(z[4], top, 4)],
    )
    n_, am = g.get("pleat", (0, 0))

    def shape(org, n, d):
        ax = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
        X_, Y_, Z_ = np.meshgrid(*ax, indexing="ij")
        a, c, e = (np.interp(Z_, z, R[:, j]) for j in range(3))
        ry = (e - c) / 2
        Y_ = Y_ - (c + e) / 2
        th = np.arctan2(X_ / a, Y_ / ry)
        u = np.hypot(X_ / a, Y_ / ry)
        u = u / (1 + am * np.sin(n_ * th) * st(top, min(g["hem"]), Z_) / np.maximum(a, 1)) if n_ else u
        o = ((u - 1) * np.minimum(a, ry)).astype("f4")
        m = st(top - 5, top + 5, Z_)
        return np.minimum(d, o) * (1 - m) + d * m

    return shape


def shoe(g):
    """a closed shell round the foot, toes together, on a sole that follows her footprint"""
    from scipy.ndimage import binary_dilation

    q = g["shoe"]

    def shape(org, n, d):
        ax = [org[i] + np.arange(n[i]) * STEP for i in range(3)]
        X_, Y_ = np.meshgrid(ax[0], ax[1], indexing="ij")
        Z_ = ax[2][None, None]
        o = d
        for sd in (-1, 1):
            f = B[(np.sign(B[:, 0]) == sd) & (B[:, 2] < 4.5)][:, :2]
            if fitnative.LIB is not None:
                hi_ = fitnative.convex_hull_2d(f)
                hp = f[hi_]
                hp_n = np.roll(hp, -1, axis=0)
                ed_ = hp_n - hp
                ln_ = np.maximum(np.linalg.norm(ed_, axis=1, keepdims=True), 1e-12)
                nrm_ = np.c_[ed_[:, 1], -ed_[:, 0]] / ln_
                c_off = -(nrm_ * hp).sum(1)
                c = (np.stack([X_, Y_], -1) @ nrm_.T + c_off).max(-1)
            else:
                from scipy.spatial import ConvexHull

                hl = ConvexHull(f)
                e = hl.equations
                c = (np.stack([X_, Y_], -1) @ e[:, :2].T + e[:, 2]).max(-1)
            c = gaussian_filter(c, 1.2 / STEP)
            y0, y1 = f[:, 1].min(), f[:, 1].max()
            t = (Y_ - y0) / (y1 - y0)
            hz = np.interp(
                t,
                [0, 0.4, 0.55, 1],
                [q["sole"][0], q["sole"][0], q["sole"][1], q["sole"][1]],
            )
            hb = q.get("under", 0) * np.interp(t, [0, 0.3, 0.48], [1, 1, 0])
            o = np.minimum(
                o,
                np.maximum(
                    c[..., None] - q.get("rim", 0.5),
                    np.abs(Z_ - (hz - hb)[..., None] / 2 + 0.2) - (hz + hb)[..., None] / 2 - 0.2,
                ),
            ).astype("f4")
        return gaussian_filter(o, 0.5)

    return shape


def folds(g, p):
    """cloth bunched at the waist: how high it stands (cm, for the mesh) and how light it is there. g['fold']: from angle, height to angle, height (0 in front, + her left, 180 behind), how far it sags in the middle, half width, how strong"""
    a = np.degrees(np.arctan2(p[:, 0], p[:, 1] - np.interp(p[:, 2], SK[:, 0], SK[:, 1])))
    H_ = np.zeros(len(p))
    L_ = np.zeros(len(p))
    for a0, z0, a1, z1, sag, w, amp in g["fold"]:
        u = ((a - a0 + 180) % 360 - 180) / (((a1 - a0 + 180) % 360 - 180) or 1)
        on = np.where((u > 0) & (u < 1), np.sin(np.pi * np.clip(u, 0, 1)) ** 0.55, 0)
        zc = z0 + (z1 - z0) * u - sag * np.sin(np.pi * np.clip(u, 0, 1)) + 0.22 * np.sin(a / 11 + z0 * 3)
        q = (p[:, 2] - zc) / w
        up = np.exp(-(q**2))
        dn = np.exp(-(((q + 1.45) / 0.75) ** 2))
        H_ += amp * on * (up - 0.7 * dn)
        L_ += amp * on * (0.30 * up - 0.75 * dn)
    return H_, np.exp(np.clip(L_ * g.get("foldshade", 1), -0.8, 0.3))


def stitch(g, t, X, q, real=None):
    """light and dark of the sewn lines that run beside the edges: g['stitch'] = (cm from the edge, half width, how dark), all edges but the neck's"""
    r = np.unique(rim_of(t))
    e = X["p"][r]
    f = np.ones(len(q))
    if g.get("piping"):
        pass
    elif g["name"] == "top":
        e = e[(e[:, 2] < PIT - 6) | (np.abs(e[:, 0]) > 15.5)]
    else:
        e = e[e[:, 2] < g.get("hemz", 20)]
    d = cKDTree(e).query(q, workers=-1)[0]
    if g.get("piping"):
        d = d + 9 * st(g["piping"] - 0.6, g["piping"] + 0.3, q[:, 2]) * (
            q[:, 1] > 3
        )  # not across the foot of the straps
    fl = (
        st(*g["flanks"], np.abs(q[:, 0])) if "flanks" in g else 1
    )  # flanks: only out there, where the drawings' own lines were evened away
    for c, w, k in g["stitch"]:
        f *= 1 - fl * k * np.exp(-(((d - c) / w) ** 2))
    if "beltseam" in g:
        a_ = np.arctan2(q[:, 0], q[:, 1] - 1)
        zf, zs, zb, k = g["beltseam"]
        z_ = q[:, 2] - (np.where(np.cos(a_) > 0, zf, zb) * np.cos(a_) ** 2 + zs * np.sin(a_) ** 2)
        f *= (1 - fl * k * np.exp(-((z_ / 0.10) ** 2))) * (
            1 + 0.35 * fl * k * np.exp(-(((z_ - 0.25) / 0.14) ** 2))
        )
    if "bandseam" in g:
        z0, k = g["bandseam"]
        z_ = q[:, 2] - z0
        f *= (1 - k * np.exp(-((z_ / 0.10) ** 2))) * (
            1 + 0.3 * k * np.exp(-(((z_ + 0.28) / 0.14) ** 2))
        )  # the seam of the band under the chest
    if "shade" in g:
        z0, w, k = g["shade"]
        f *= 1 - k * np.exp(-(((q[:, 2] - z0) / w) ** 2)) * st(2, 9, q[:, 1]) * (
            1 - st(12, 14.5, np.abs(q[:, 0]))
        )  # soft shade beneath the chest
    if (
        "seat" in g
    ):  # the fold under each half: one curve from the middle seam outward and up, the round above it in soft shade
        s_ = g["seat"]
        c_ = np.array(s_["line"], float)
        x_ = np.abs(q[:, 0])
        u_ = np.arange(0, 30, 0.2)
        d_ = q[:, 2] - np.interp(x_, u_, g1(np.interp(u_, c_[:, 0], c_[:, 1]), 3))
        b_ = st(1.0, 4.0, -q[:, 1]) * (1 - st(*s_["ends"], x_))
        w_ = s_.get("width", 0.22) * (1 + 0.8 * st(5, 14, x_))
        f *= 1 - b_ * (
            s_["k"] * np.exp(-((d_ / w_) ** 2))
            + s_["soft"] * np.where(d_ > 0, np.exp(-((d_ / 2.6) ** 2)), np.exp(-((d_ / 1.0) ** 2)))
        )
        f *= 1 - st(1.0, 4.0, -q[:, 1]) * st(s_["z"][0], s_["z"][0] + 1, q[:, 2]) * (
            1 - st(s_["z"][1] - 3, s_["z"][1] + 3, q[:, 2])
        ) * (0.34 * np.exp(-((x_ / 0.14) ** 2)) + 0.14 * np.exp(-((x_ / 0.9) ** 2)))
    for x0, z0, rx, rz, k in g.get("formback", ()):
        f *= 1 + k * np.exp(-(((np.abs(q[:, 0]) - x0) / rx) ** 2) - ((q[:, 2] - z0) / rz) ** 2) * st(
            3, 8, -q[:, 1]
        )
    for x0, z0, rx, rz, k in g.get("form", ()):
        f *= (
            1
            + k
            * np.exp(-(((np.abs(q[:, 0]) - x0) / rx) ** 2) - ((q[:, 2] - z0) / rz) ** 2)
            * st(3, 8, q[:, 1])
        )  # broad light and shade of her shape on plain cloth: from the middle, height, reach across and up, how strong
    if "seam" in g:
        x0, z0, x1, z1 = g["seam"]
        u = np.clip((q[:, 2] - z0) / (z1 - z0), 0, 1)
        s_ = np.abs(np.abs(q[:, 0]) - (x0 + (x1 - x0) * u) - 0.8 * np.sin(np.pi * u) * -1)
        on = q[:, 2] > z0 - 0.5 + np.clip(q[:, 1] - 6.5, 0, 9) * g.get("seamdeep", 2.6)
        f *= 1 - 0.17 * np.exp(-((s_ / 0.10) ** 2)) * on
        f *= 1 + 0.05 * np.exp(-(((s_ - 0.3) / 0.15) ** 2)) * on
    if "flank" in g:  # the seam down the outside of a trouser leg
        P_ = X["p"]
        zz = np.arange(2, 96, 2.0)
        yc = []
        for z in zz:
            m = np.abs(P_[:, 2] - z) < 1.2
            x = np.abs(P_[m, 0])
            yc.append(P_[m][x > np.percentile(x, 97), 1].mean())
        q = (
            q if real is None else real
        )  # where the cloth really is, not where it was drawn: else the seam zigzags
        s_ = np.abs(q[:, 1] - np.interp(q[:, 2], zz, gaussian_filter(np.array(yc), 2.5)))
        xm = np.interp(
            q[:, 2], zz, [np.percentile(np.abs(P_[np.abs(P_[:, 2] - z) < 1.2, 0]), 70) for z in zz]
        )
        on = np.abs(q[:, 0]) > xm
        f *= 1 - g["flank"] * np.exp(-((s_ / 0.17) ** 2)) * on
        f *= 1 + 0.35 * g["flank"] * np.exp(-(((s_ - 0.28) / 0.14) ** 2)) * on
    return f


ARMX = lambda X: X["w"][
    :, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]
].sum(1)


def plainline(t, X, z, turns, out_, spare=None):
    """trouser legs without the steps that the drawing's rows leave in their outline"""
    A_ = around_mean(t, len(X["p"]))
    q = X["p"]
    w = st(z[0], z[0] + 8, q[:, 2]) * (1 - st(z[1] - 8, z[1], q[:, 2]))
    q0 = q.copy()
    if spare:
        w = w * (
            1
            - 0.9
            * np.exp(-(((q[:, 2] - spare[0]) / spare[1]) ** 2))
            * st(0.1, 0.6, -X["n"][:, 1])
            * (1 - st(9, 17, np.abs(q[:, 0])))
        )  # the fold beneath the seat stays
    for _ in range(turns):
        q = q + (A_ @ q - q) * (0.6 * w)[:, None]
    X["p"] = q + normals(q, t) * np.sign((normals(q, t) * X["n"]).sum(1, keepdims=True)) * (out_ * w)[:, None]
    print("  legs evened, most", np.linalg.norm(X["p"] - q0, axis=1).max().round(2))
    return X


HID_ = np.zeros(len(P), bool)
ONLY = [q for q in os.environ.get("ONLY", "").split(",") if q]


def outfit(nn):
    HID_[:] = False
    G = OUTFITS[WHO][nn]
    k = scale(nn)
    loose = next((g.get("flare", g.get("skirt")) for g in G if "flare" in g or "skirt" in g), 0)
    V = [View(nn, v, k, loose) for v in ("front", "back", "side")]
    L = [labels(v, G) for v in V]
    dbg = []
    V3 = Three(nn, k, loose)
    VT = V + [V3]
    LT = L + [labels(V3, G)]
    for v, l in zip(V, L):
        q = v.IM.copy()
        cl = np.random.default_rng(5).integers(0, 255, (len(G) + 1, 3))
        m = l > 0
        q[m] = q[m] * 0.6 + cl[l[m]] * 0.4
        q[cv2.Canny(v.mod.astype("u1") * 255, 50, 99) > 0] = 0
        dbg.append(q)
    cv2.imwrite(f"ward/{WHO}_{nn:02d}_fit.jpg", np.hstack(dbg))
    done = []
    for i, g in enumerate(G):
        if ONLY and g["name"] not in ONLY:
            continue
        FF = [field(l, i + 1, v, g.get("sym", True)) for v, l in zip(V, L)]
        for v, l in zip(VT, LT):  # her colours of this cloth, hair and other things filled in from beside
            ok = (
                (l == i + 1)
                & ~v.bad
                & v.cl
                & (
                    ~cv2.dilate(
                        v.arm.astype("u1"), np.ones((int((1.2 if v.vw < 2 else 3.2) * v.k) | 1,) * 2)
                    ).astype(bool)
                    | bool(g.get("arms"))
                )
            )
            ok = (
                ok
                & ~(
                    cv2.dilate(
                        (
                            (v.LB == 2)
                            & (v.z(np.arange(ok.shape[0]))[:, None] > max(g["z"][0] + 12, 73))
                            & (v.z(np.arange(ok.shape[0]))[:, None] < 100)
                        ).astype("u1"),
                        np.ones((int(2.4 * v.k) | 1,) * 2),
                    )
                    > 0
                )
                if v.vw == 2
                else ok
            )
            ok = cv2.erode(ok.astype("u1"), np.ones((9, 9))) > 0
            v.paint = getattr(v, "paint", {})
            v.conf = getattr(v, "conf", {})
            v.conf[g["name"]] = cv2.GaussianBlur(ok.astype("f4"), (0, 0), 0.35 * v.k)
            v.ok = getattr(v, "ok", {})
            v.ok[g["name"]] = ok
            if (v.vw == 2 and (g.get("noside") or g["name"] in ("legs", "skirt"))) or (
                v.vw == 3 and (g.get("arms") or "shoe" in g)
            ):
                ok[:] = False
                v.conf[g["name"]][:] = 0
            if g["name"] == "legs" and v.vw != 2:
                zz = v.z(np.arange(ok.shape[0]))[:, None]
                ok = ok & ~(
                    (
                        cv2.dilate(
                            (((l > 0) & (l != i + 1)) | (v.LB == 2)).astype("u1"),
                            np.ones((int((2.2 if v.vw < 2 else 6.0) * v.k) | 1,) * 2),
                        )
                        > 0
                    )
                    & (zz > CR - 20)
                )
                v.ok[g["name"]] = ok
                v.conf[g["name"]] = cv2.GaussianBlur(
                    ok.astype("f4"), (0, 0), 0.35 * v.k
                )  # the hem of the top, and fingers, leave their edge on the trousers
            if g.get("clean") and ok.any():  # jewellery drawn over the cloth is a thing of its own
                l_ = LAB(v.IM)[..., 0]
                zz = v.z(np.arange(ok.shape[0]))[:, None]
                xx = (np.arange(ok.shape[1]) - v.w / 2)[None] / v.k
                x_, z_0, z_1 = g["clean"]
                ok = ok & ~(
                    (
                        cv2.dilate(
                            (np.abs(l_ - np.median(l_[ok])) > 11).astype("u1"),
                            np.ones((int(0.35 * v.k) | 1,) * 2),
                        )
                        > 0
                    )
                    & (np.abs(xx) < x_)
                    & (zz > z_0)
                    & (zz < z_1)
                )
                v.ok[g["name"]] = ok
            for pts_ in g.get("blank", {}).get(
                v.name, ()
            ):  # what is drawn over the cloth and made as a thing of its own (a bow): places x, z
                b_ = np.zeros(ok.shape, "u1")
                q_ = np.array(pts_, float)
                cv2.fillPoly(
                    b_,
                    [
                        np.stack(
                            [
                                v.w / 2 + q_[:, 0] * v.k,
                                ok.shape[0] - 40 - q_[:, 1] * v.k,
                            ],
                            1,
                        )
                        .round()
                        .astype("i4")
                    ],
                    1,
                )
                ok = ok & (b_ == 0)
                v.ok[g["name"]] = ok
                v.conf[g["name"]] = np.minimum(
                    v.conf[g["name"]],
                    cv2.GaussianBlur(ok.astype("f4"), (0, 0), 0.2 * v.k),
                )
            if ok.sum() < 200:
                v.paint[g["name"]] = None
                continue
            if v.vw == 2 and g.get("beside"):
                beside(v, g, ok, v.wide | v.arm)
            IM_ = getattr(v, "full", {}).get(g["name"], v.IM)
            ok = v.ok[g["name"]]
            m = ok.astype("f4")
            f = IM_.astype("f4") * m[..., None]
            w_ = m.copy()
            for sg in (2, 5, 12, 30, 80, 200):
                c_ = cv2.GaussianBlur(IM_.astype("f4") * m[..., None], (0, 0), sg)
                d_ = cv2.GaussianBlur(m, (0, 0), sg)
                a_ = np.clip((d_ * 4), 0, 1) * (1 - w_)
                f += c_ / np.maximum(d_, 1e-5)[..., None] * a_[..., None]
                w_ = w_ + a_
            f += (1 - w_)[..., None] * np.median(v.IM[ok], 0)
            v.paint[g["name"]] = f
        for a, b in ((0, 1), (1, 0), (2, 0), (3, 0)):
            if VT[a].paint[g["name"]] is None:
                VT[a].paint[g["name"]] = np.ones_like(V[b].paint[g["name"]]) * np.median(
                    V[b].paint[g["name"]].reshape(-1, 3), 0
                )
        HID = cv2.GaussianBlur(
            cv2.dilate(V[2].arm.astype("u1"), np.ones((int(0.8 * k) | 1,) * 2)).astype("f4"), (0, 0), 0.4 * k
        )

        def F(p, n, wt, v0, FF=FF, g=g, HID=HID):
            w = st(-0.45, 0.45, n[:, 1])
            r = []
            for s in (1, -1) if g.get("sym", True) else (1,):
                q = p * [s, 1, 1]
                r.append(sample(FF[0], V[0].at(q)) * w + sample(FF[1], V[1].at(q)) * (1 - w))
            r = np.mean(r, 0)
            if (
                not g.get("arms") and g["z"][1] > 140 and g.get("hole", True)
            ):  # the armhole as the side drawing has it
                q = np.where((p @ EYE[2] < 0)[:, None], p * [-1, 1, 1], p)
                xy = V[2].at(q)
                k_ = (
                    st(0.35, 0.75, n[:, 0] * np.sign(p[:, 0]))
                    * st(8, 11, np.abs(p[:, 0]))
                    * (1 - st(g.get("pit", 127) - 3, g.get("pit", 127) + 0.5, p[:, 2]))
                    * (1 - np.clip(sample(HID, xy) * 1.5, 0, 1))
                )
                r = r * (1 - k_) + sample(FF[2], xy) * k_
            hd = wt[:, [i for i, b in enumerate(bones) if b.startswith(("hand",) + FING)]].sum(1)
            r = np.minimum(r, (0.55 - hd) * 6)
            r = np.maximum(r, g["below"] - v0[:, 2]) if "below" in g else r
            am = wt[
                :, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]
            ].sum(1)
            r = (
                r
                if g.get("arms")
                else np.minimum(
                    r,
                    np.clip(
                        ((g.get("armpit", 0.5) - (_am if len(_am) == len(p) else am)) * 14)
                        * (1 - st(g.get("pit", 127) - 2, g.get("pit", 127) + 3, p[:, 2]))
                        + 6 * st(g.get("pit", 127) - 2, g.get("pit", 127) + 3, p[:, 2]),
                        -3,
                        6,
                    ),
                )
            )
            if g.get("long"):
                s_, _, _ = tube(v0, "arm")
                r = np.where(am > 0.75, np.clip(WRIST() + g.get("longer", 0) - s_, -4, 4), r)
            if "cuff" in g:  # a short sleeve ends on this line, seen from the front
                (x1, z1_), (x2, z2_) = g["cuff"]
                d_ = np.array([x1 - x2, z1_ - z2_])
                d_ /= np.linalg.norm(d_)
                q = (np.abs(p[:, 0]) - x2) * -d_[1] + (p[:, 2] - z2_) * d_[0]
                r = np.where(
                    am > 0.2,
                    np.clip(q - g.get("inner", 0) * st(0.0, 0.8, -np.cos(tube(v0, "arm")[1])), -6, 6),
                    r,
                )  # one flat cut as she stands, underneath too: it must pass the armpit there, or the tube is open when she lifts the arm
                c_ = (
                    (1 - st(0.45, 0.8, am))
                    * (np.abs(p[:, 0]) > 8)
                    * (p[:, 2] > PIT - 10)
                    * (p[:, 2] < PIT + 13)
                )
                r = (
                    r * (1 - c_) + np.maximum(r, 2.0) * c_
                )  # her side is covered, though the drawing shows arm there
            r = even(r, v0, wt, g) if "topline" not in g else topline(g, v0)
            if "skirt" in g:
                r = np.where((am < 0.3) & (v0[:, 2] < g["skirt"] - 1), np.maximum(r, 3.0), r)
            if g.get("only"):
                r = np.where(am < 0.5, -3, r)
            if "slant" in g:
                d_ = slanted(g, p)
                r = np.where(
                    (p[:, 0] * g["bare"] > 9) & (p[:, 2] > 112),
                    np.clip(d_, -4, 4),
                    np.minimum(r, np.maximum(d_, -4)),
                )
            for key, sg in (
                ("hem", 1),
                ("waist", -1),
            ):  # level all round: height in the middle of the front, at the side, at the back
                if key not in g:
                    continue
                f_, s_, b_ = g[key]
                a = np.arctan2(p[:, 0], p[:, 1] - 1)
                sn = np.sin(a) ** 2
                x = (p[:, 2] - np.where(np.cos(a) > 0, f_, b_) * (1 - sn) - s_ * sn) * sg
                near = (am < 0.3) & (np.abs(x) < 4)
                r = np.where(near, x, r)
                r = np.where((am < 0.3) & (x <= -4), -4, r)
            if "hemline" in g:
                r = np.where(
                    p[:, 2] < 90,
                    np.clip(
                        p[:, 2]
                        - bend(g["hemline"], around(p))
                        + g.get("inseam", 1.1)
                        * st(0, 0.9, -n[:, 0] * np.sign(p[:, 0]))
                        * (np.abs(p[:, 0]) < 9),
                        -4,
                        4,
                    ),
                    r,
                )
                r = np.where(am > 0.3, -4, r)
            if "pale" in g and "top" in g["pale"]:
                q_ = g["pale"]["top"]
                r = np.where(
                    (am < 0.3) & (p[:, 2] > min(q_) - 6) & (np.abs(p[:, 0]) < 9),
                    np.clip(neckline(p, *q_) - p[:, 2], -4, 4),
                    r,
                )
            if "full" in g:
                r = np.where(
                    (v0[:, 2] < g["full"][1]) & (am < 0.3),
                    np.clip(
                        (
                            p[:, 2] - g["full"][0] - g.get("arch", 0) * st(*g.get("archy", (3, 9)), p[:, 1])
                            if "flare" in g
                            else v0[:, 2] - g["full"][0]
                        ),
                        -3,
                        3,
                    ),
                    r,
                )
            if not g.get("sleeves", True):
                am = wt[:, [i for i, b in enumerate(bones) if b.startswith(("lowerarm", "hand"))]].sum(1)
                r = np.where(am > 0.3, -2, r)
            return r

        z0, z1 = g["z"]
        g.setdefault("zb", (max(z0 - 6, 0), min(z1 + 6, 155)))
        t, X = build(
            g,
            F,
            V,
            flare(nn, V, k, g["flare"])
            if "flare" in g
            else skirt(nn, V, k, g)
            if "skirt" in g
            else shoe(g)
            if "shoe" in g
            else None,
        )
        X, rim, e = relax(t, X)
        X = clear(t, X, g) if "shoe" not in g else X
        X = drape(t, X, rim, *g["drape"]) if "drape" in g else X
        X = clear(t, plainline(t, X, *g["plain"], g.get("spare")), g) if "plain" in g else X
        if g["name"] == "legs" and "hemline" in g:
            X = span(X, g["hemline"])
        if "plainhem" in g:
            X = plainline(t, X, g["plainhem"], 40, 0.0)
            nb_ = np.zeros((len(X["p"]), 3))
            lo_ = np.unique(e[(X["p"][e][:, :, 2] < g["plainhem"][1]).all(1)])
            el_ = e[np.isin(e, lo_).all(1)]
        for _ in range(60 if "plainhem" in g else 0):
            nb_[:] = 0
            np.add.at(nb_, el_[:, 0], X["p"][el_[:, 1]])
            np.add.at(nb_, el_[:, 1], X["p"][el_[:, 0]])
            X["p"][lo_] = X["p"][lo_] * 0.4 + nb_[lo_] / 2 * 0.6  # its edge one even line
        if "plainhem" in g:
            Am_ = around_mean(t, len(X["p"]))
            in_ = np.nonzero(X["p"][:, 2] < g["plainhem"][1] - 3)[0]
            in_ = np.setdiff1d(in_, np.unique(e))
            [X["p"].__setitem__(in_, (X["p"] * 0.4 + (Am_ @ X["p"]) * 0.6)[in_]) for _ in range(40)]
        if "wide" in g:
            X["p"][:, 0] *= np.interp(X["p"][:, 2], *g["wide"]) * (ARMX(X) < 0.3) + (ARMX(X) >= 0.3)
        if "cap" in g:
            q_ = X["p"]
            o_ = st(14.5, 18.5, np.abs(q_[:, 0])) * (q_[:, 2] > PIT)
            q_[:, 0] += (
                np.sign(q_[:, 0]) * o_ * np.interp(q_[:, 2], *g["cap"])
            )  # a sleeve round over the shoulder, close at its hem
        if "slant" in g:
            q_ = X["p"]
            c_ = np.unique(e)
            c_ = c_[np.abs(slanted(g, q_[c_])) < 1.5]
            d_ = cKDTree(q_[c_]).query(q_)[0]
            q_ -= X["n"] * (g.get("close", 0.7) * (1 - st(0, 4, d_)))[:, None]  # its edge lies close to her
        if "tuck" in g:
            q_ = X["p"]
            k_ = 1 - st(PIT - 14, PIT - 12, q_[:, 2])
            d_ = cKDTree(q_[e.ravel()][q_[e.ravel()][:, 2] < PIT - 10]).query(q_)[0]
            q_ -= X["n"] * (g["tuck"] * (1 - st(0, 5, d_)) * k_)[:, None]
        if "fold" in g:
            X["p"] = (
                X["p"]
                + unit(X["n"])
                * (folds(g, X["p"])[0] * g.get("foldup", 0.5) * (1 - st(0.3, 0.5, ARMX(X))))[:, None]
            )
        if g.get("long"):
            t, X = cuffs(t, X, g)
            e = rim_of(t)
        if "pale" in g:
            pf_ = pale(g, t, X)
            X["p"] = (
                X["p"] + unit(X["n"]) * (g["pale"]["up"] * st(-0.12, 0.12, pf_(X["p"], ARMX(X))))[:, None]
            )
        if "round" in g:  # loose tips on the edge of a strap
            for _ in range(14):
                q_ = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
                _, iv_, c_ = np.unique(q_, axis=0, return_inverse=True, return_counts=True)
                free = (c_[iv_.ravel()] == 1).reshape(3, -1).sum(0)
                t = t[free < 2]
            t, X = clip(X["v"], t, np.ones(len(X["v"])), {x: X[x] for x in X if x not in ("v", "f")})
            e = rim_of(t)
        if "shoe" not in g and g.get("evenrim", True):
            rimline(t, X, e, *((60, 6, 3.0, True) if "round" in g else ()))
        if "pitround" in g:
            rimline(
                t,
                X,
                e,
                g["pitround"],
                14,
                3.0,
                True,
                lambda q_: (np.abs(q_[:, 0]) > 10) & (q_[:, 2] < PIT + 9),
            )  # the armhole in one round line under her arm: a corner there stands up as a tooth when she lifts it
        if g["name"] == "legs" and z0 < CR:
            q_ = X["p"]
            q_[:, 0] -= (
                np.sign(q_[:, 0]) * 0.45 * (q_[:, 2] < CR - 0.4) * (1 - st(0.3, 1.4, np.abs(q_[:, 0])))
            )  # the halves cut apart for her steps lie together again: no light between thighs that touch
        ta, Xa = t, dict(X)
        t, X = hem(t, X, e, deep=0.35 if "round" in g else 0.9)
        t, X = ribbons(g, t, X)
        uv, part = chart(t, X, g.get("shelf", 0.0))
        d_ = X["s"] - X["p"]
        w0 = cKDTree(X["p"]).query(X["p"], 9)[1]
        for _ in range(12):
            d_ = d_[w0].mean(
                1
            )  # the shift from cloth to drawing varies smoothly: uneven rows made every drawn fold a sawtooth
        X["s"] = X["p"] + d_
        os.environ.get("DBG") and np.savez(
            f"tmp/dbg_{g['name']}.npz",
            s=X["s"],
            p=X["p"],
            n=normals(X["p"], t),
            **{f"c{v.vw}": v.conf[g["name"]] for v in VT},
            **{f"d{v.vw}": v.dep for v in VT},
            **{f"xy{v.vw}": v.at(X["s"]) for v in VT},
            **{f"i{v.vw}": v.paint[g["name"]] for v in VT},
        )
        img, near, o = texture(t, X, uv, VT, g)
        name = f"{WHO}_{nn:02d}_{g['name']}"
        img0_ = img.copy() if g.get("vivid") else None
        if g.get(
            "bland"
        ):  # at her sides the drawings leave braid, arm and armhole on the cloth: only its broad light stays there
            z0_, z1_, x0_ = g["bland"]
            k_ = (
                st(z0_ - 3, z0_, o[..., 2])
                * (1 - st(z1_, z1_ + 3, o[..., 2]))
                * st(x0_ - 4, x0_ + 1.5, np.abs(o[..., 0]))
            )[..., None]
            w_ = (
                near.astype("f4")
                if getattr(near, "shape", None) == img.shape[:2]
                else np.ones(img.shape[:2], "f4")
            )
            img = (
                img * (1 - k_)
                + k_
                * (lambda bl, md: md * np.clip((bl / md).mean(-1, keepdims=True), 0.8, 1.1))(
                    cv2.GaussianBlur(img.astype("f4") * w_[..., None], (0, 0), 45)
                    / np.maximum(cv2.GaussianBlur(w_, (0, 0), 45), 1e-3)[..., None],
                    np.median(img[w_ > 0].reshape(-1, 3), 0).clip(1),
                )
                * (1 + 0.03 * np.random.default_rng(4).normal(0, 1, img.shape[:2] + (1,)))
            ).astype("f4")
        if "inhem" in g:
            q_ = X["p"]
            l_ = g["inhem"][1] + (g["inhem"][0] - g["inhem"][1]) * st(-3, 3, q_[:, 1])
            k_ = (np.abs(q_[:, 0]) < 2.6) & (q_[:, 2] < l_)
            q_[k_, 2] = (l_ - 0.08 * (l_ - q_[:, 2]))[
                k_
            ]  # short legs end level between the thighs, no tab of cloth below the hem: height in front, behind
        if (
            g["name"] == "legs"
        ):  # between the thighs the drawings only have shadow, which would show as a stain when she parts them
            z_ = o[..., 2]
            ax_ = np.abs(o[..., 0])
            k_ = np.maximum(
                st(0.72, 0.92, -o[..., 3] * np.sign(o[..., 0]))
                * st(CR - 28, CR - 20, z_)
                * (1 - st(8, 10, ax_)),
                st(0.7, 0.9, -o[..., 5]) * st(CR - 6, CR - 2, z_) * (1 - st(3, 5, ax_)),
            ) * (1 - st(CR + 1, CR + 3, z_))
            k_ = cv2.GaussianBlur(k_.astype("f4"), (0, 0), 9)[..., None]
            m_ = np.median(img[(z_ > CR - 25) & (z_ < CR + 10) & (ax_ > 9)].reshape(-1, 3), 0)
            img = (
                img * (1 - k_)
                + m_ * 0.95 * (1 + 0.02 * np.random.default_rng(6).normal(0, 1, img.shape[:2] + (1,))) * k_
            ).astype("f4")
            img = cleft(img, uv, t, X["p"])
        if g.get(
            "melt"
        ):  # drawn folds that do not meet from view to view leave jagged lines: softened between these heights
            z_ = o[..., 2]
            k_ = (
                st(g["melt"][0] - 1.5, g["melt"][0] + 1.5, z_)
                * (1 - st(g["melt"][1] - 3, g["melt"][1] + 3, z_))
            )[..., None]
            w_ = (
                near.astype("f4")
                if getattr(near, "shape", None) == img.shape[:2]
                else np.ones(img.shape[:2], "f4")
            )
            s_ = g["melt"][2]
            img = (
                img * (1 - k_)
                + k_
                * cv2.GaussianBlur(img.astype("f4") * w_[..., None], (0, 0), s_)
                / np.maximum(cv2.GaussianBlur(w_, (0, 0), s_), 1e-3)[..., None]
            ).astype("f4")
        if g.get(
            "calm"
        ):  # plain cloth: the blotches between the size of a thread and of a whole panel taken down
            c_, w_ = (
                g["calm"],
                near.astype("f4")
                if getattr(near, "shape", None) == img.shape[:2]
                else np.ones(img.shape[:2], "f4"),
            )
            bl = lambda s_: (
                cv2.GaussianBlur(img.astype("f4") * w_[..., None], (0, 0), s_)
                / np.maximum(cv2.GaussianBlur(w_, (0, 0), s_), 1e-3)[..., None]
            )
            sd_ = st(0.62, 0.88, np.abs(unit(o[..., 3:6].astype("f4"))[..., :1])) if g.get("calmside") else 0
            c_ = c_ * (1 - sd_) + g.get("calmside", 0) * sd_
            img = np.clip(img - (1 - c_) * (bl(7) - np.median(img[w_ > 0].reshape(-1, 3), 0)), 0, 255)
        if g.get(
            "vivid"
        ):  # a second colour in the cloth keeps its strength: evening out would wash it into the first
            w_ = near if getattr(near, "shape", None) == img.shape[:2] else np.ones(img.shape[:2], bool)
            ab = cv2.cvtColor(np.clip(img0_, 0, 255).astype("u1"), cv2.COLOR_BGR2LAB).astype("f4")[..., 1:]
            k_ = cv2.GaussianBlur(
                st(12, 24, np.linalg.norm(ab - np.median(ab[w_], 0), axis=-1)).astype("f4"), (0, 0), 1.5
            )[..., None]
            img = (img * (1 - k_) + img0_ * k_).astype("f4")
        if g.get("plainarm") or g.get("trim"):
            img = trimmed(g, img, near, uv, t, X, e)
        if g.get("col"):
            w_ = near if getattr(near, "shape", None) == img.shape[:2] else np.ones(img.shape[:2], bool)
            img = np.clip(
                img * (np.array(g["col"][::-1], float) / np.median(img[w_ > 0].reshape(-1, 3), 0)), 0, 255
            )  # the colour measured on the drawing
        if (
            "foldbase" in g or "seat" in g
        ):  # what the drawings leave there is taken out first, new folds are laid on even cloth
            N_ = len(img)
            r_, k_ = raster.draw(
                uv.reshape(-1, 2) * N_,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N_, N_),
                np.c_[X["p"], ARMX(X), X["n"]][t].reshape(-1, 7).astype("f4"),
            )
            i_ = edt(~k_, return_indices=True)[1]
            r_ = r_[i_[0], i_[1]]
            z_ = r_[..., 2]
            m_ = np.zeros((N_, N_), "f4")
            if "foldbase" in g:
                lo_, hi_ = g["foldbase"]
                m_ = np.maximum(
                    m_,
                    st(lo_ - 0.5, lo_ + 0.5, z_)
                    * (1 - st(hi_ - 3, hi_ + 3, z_))
                    * (1 - st(0.3, 0.5, r_[..., 3])),
                )
            if "seat" in g:
                m_ = np.maximum(
                    m_,
                    st(g["seat"]["z"][0] - 0.4, g["seat"]["z"][0] + 0.4, z_)
                    * (1 - st(g["seat"]["z"][1] - 3, g["seat"]["z"][1] + 3, z_))
                    * st(1.0, 4.0, -r_[..., 1]),
                )
            w_ = (k_ & (r_[..., 3] < 0.4) & (m_ > 0.5)).astype("f4")
            w_ = w_ * (img.mean(-1) > np.percentile(img[w_ > 0].mean(-1), 25))
            b_ = (
                cv2.GaussianBlur(img.astype("f4") * w_[..., None], (0, 0), 60)
                / np.maximum(cv2.GaussianBlur(w_, (0, 0), 60), 1e-3)[..., None]
            )
            b_ = np.where(cv2.GaussianBlur(w_, (0, 0), 60)[..., None] > 0.02, b_, np.median(img[w_ > 0], 0))
            img = (
                img * (1 - m_[..., None])
                + b_ * m_[..., None] * (1 + 0.03 * np.random.default_rng(8).normal(0, 1, (N_, N_, 1)))
            ).astype("f4")
        if g.get("fold") or g.get("stitch"):
            real = None  # where the cloth really is, not where it was drawn: else its lines zigzag
            N_ = len(img)
            r_, k_ = raster.draw(
                uv.reshape(-1, 2) * N_,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N_, N_),
                np.c_[X["p"], ARMX(X)][t].reshape(-1, 4).astype("f4"),
            )
            i_ = edt(~k_, return_indices=True)[1]
            real = r_[i_[0], i_[1]][near]
            arm_, real = real[:, 3], real[:, :3]
            q_ = real
            f_ = np.ones(len(q_))
            f_ = np.where(arm_ < 0.4, folds(g, q_)[1], 1) if g.get("fold") else f_
            f_ = f_ * stitch(g, ta, Xa, q_, real) if g.get("stitch") else f_
            img[near] = np.clip(img[near] * f_[:, None], 0, 255)
        if g.get(
            "bars"
        ):  # a band of upright strokes round the waist, drawn anew: joined from front and back it breaks at the hips
            q = g["bars"]
            w_ = near if getattr(near, "shape", None) == img.shape[:2] else np.ones(img.shape[:2], bool)
            N_ = len(img)
            r_, k_ = raster.draw(
                uv.reshape(-1, 2) * N_,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N_, N_),
                X["p"][t].reshape(-1, 3).astype("f4"),
            )
            i_ = edt(~k_, return_indices=True)[1]
            o_ = r_[i_[0], i_[1]]
            a = np.arctan2(o_[..., 0], o_[..., 1] - 1)
            lev = lambda h, a: np.where(np.cos(a) > 0, h[0], h[2]) * np.cos(a) ** 2 + h[1] * np.sin(a) ** 2
            lo_, hi_ = lev(q["low"], a), lev(q["top"], a)
            pt = X["p"][np.abs(X["p"][:, 2] - np.mean(q["low"]) - 2) < 0.8]
            A_ = np.radians(np.arange(-180, 181, 3))
            pa = np.arctan2(pt[:, 0], pt[:, 1] - 1)
            ra = np.array(
                [
                    np.percentile(
                        np.hypot(pt[:, 0], pt[:, 1] - 1)[np.abs(np.angle(np.exp(1j * (pa - b)))) < 0.06], 80
                    )
                    for b in A_
                ]
            )
            ra = g1(ra, 1.5, mode="wrap")
            xy = np.stack([ra * np.sin(A_), ra * np.cos(A_)], 1)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            n4 = max(int(round(arc[-1] / q["step"] / 4)), 1) * 4
            u = (np.interp(a, A_, arc) - np.interp(0, A_, arc)) / arc[-1] * n4
            i = np.round(u)
            d = np.abs(u - i) * arc[-1] / n4
            h = np.array([1, 0.38, 0.68, 0.38])[i.astype(int) % 4]
            v = (o_[..., 2] - lo_) / np.maximum(hi_ - lo_, 0.1)
            z_ = o_[..., 2]
            zone = (st(-1.9, -1.6, z_ - lo_) * st(CR, CR + 2, z_))[..., None] * w_[..., None]
            md = np.median(img[(z_ > CR - 20) & (z_ < CR + 4) & w_].reshape(-1, 3), 0)
            base = md * (1 + 0.03 * np.random.default_rng(8).normal(0, 1, img.shape[:2] + (1,)))
            base = (
                base
                + (np.array(q["col"], float) - base)
                * (0.30 * np.clip(1 - v / 0.45, 0, 1) * (v > 0))[..., None]
            )
            bar = (
                (1 - st(q["wide"] / 2 - 0.04, q["wide"] / 2 + 0.03, d))
                * (1 - st(h - 0.02, h + 0.005, v))
                * st(0, 0.015, v)
            )
            shade = (1 - 0.28 * (d / (q["wide"] / 2)).clip(0, 1) ** 2)[..., None]
            new = base * (1 - bar[..., None]) + np.array(q["col"], float) * shade * bar[..., None]
            new = (
                new
                * (
                    1
                    - 0.45 * np.exp(-(((z_ - lo_ + 0.12) / 0.09) ** 2))
                    - 0.25 * np.exp(-(((z_ - hi_ - 0.75) / 0.07) ** 2))
                )[..., None]
            )
            img = (img * (1 - zone) + new * zone).astype("f4")
            print("  bars round the waist", n4)
        if g.get("band"):  # a knitted collar: its seam and ribs, so many cm deep
            pass
            E_ = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
            q_, c_ = np.unique(E_, axis=0, return_counts=True)
            on_ = np.unique(q_[c_ == 1])
            e_ = X["s"][on_]
            e_ = e_[(e_[:, 2] > PIT + 14) & (np.abs(e_[:, 0]) < 11)]
            m_ = (o[..., 2] > PIT + 10) & (np.abs(o[..., 0]) < 14)
            q_ = o[m_][:, :3]
            d_ = cKDTree(e_).query(q_, workers=-1)[0]
            b_ = g["band"]
            a_ = np.arctan2(q_[:, 0], q_[:, 1] - q_[:, 1].mean())
            f_ = (
                1
                - 0.38 * np.exp(-(((d_ - b_) / 0.10) ** 2))
                - 0.16 * np.exp(-(((d_ - b_ - 0.28) / 0.06) ** 2))
                + np.where(d_ < b_, g.get("ribs", 0.09) * np.sin(a_ * 7.2 / 0.17) + 0.05, 0)
            )
            img[m_] = np.clip(img[m_] * f_[:, None], 0, 255)
        if g.get(
            "ribcuff"
        ):  # the knitted end of a sleeve or sock: how deep, cm from rib to rib, how strong; a seam where it ends
            b_, pw_, k_ = g["ribcuff"]
            E_ = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
            q_, c_ = np.unique(E_, axis=0, return_counts=True)
            e_ = X["s"][np.unique(q_[c_ == 1])]
            e_ = e_[np.abs(e_[:, 0]) > 20] if g["name"] == "top" else e_[e_[:, 2] > e_[:, 2].max() - 5]
            for sd in (-1, 1):
                r_ = e_[e_[:, 0] * sd > 0]
                m_ = (
                    (near if getattr(near, "shape", None) == img.shape[:2] else np.ones(img.shape[:2], bool))
                    & (o[..., 0] * sd > 0)
                    & (np.abs(o[..., 2] - r_[:, 2].mean()) < b_ * 2.5 + 3)
                )
                q_ = o[m_][:, :3]
                d_ = cKDTree(r_).query(q_, workers=-1)[0]
                c0 = r_.mean(0)
                R_ = np.hypot(r_[:, 0] - c0[0], r_[:, 1] - c0[1]).mean()
                a_ = np.arctan2(q_[:, 0] - c0[0], q_[:, 1] - c0[1]) * np.round(2 * np.pi * R_ / pw_)
                img[m_] = np.clip(
                    img[m_]
                    * (
                        (
                            1
                            - 0.3 * np.exp(-(((d_ - b_) / 0.10) ** 2))
                            + 0.12 * np.exp(-(((d_ - b_ - 0.25) / 0.12) ** 2))
                        )
                        * (1 + k_ * np.sin(a_) * (1 - st(b_ - 0.2, b_, d_)))
                    )[:, None],
                    0,
                    255,
                )
        if g.get("stripes"):
            img = striped(g, uv, t, X, o)
        if g.get("heather"):
            r_ = np.random.default_rng(12)
            n_ = lambda s_: (lambda q: q / q.std())(
                cv2.GaussianBlur(r_.normal(0, 1, img.shape[:2]).astype("f4"), (0, 0), s_)
            )
            img = np.clip(
                img * (1 + g["heather"] * (0.7 * n_(1.1) + 0.5 * n_(2.6)))[..., None], 0, 255
            ).astype("f4")  # mottled yarn
        if g.get("onehue"):
            img = onehue(img, g["onehue"])
        if "pale" in g:
            q = g["pale"]
            N_ = len(img)
            r_, k_ = raster.draw(
                uv.reshape(-1, 2) * N_,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N_, N_),
                np.c_[X["p"], pf_(X["p"], ARMX(X))][t].reshape(-1, 4).astype("f4"),
            )
            i_ = edt(~k_, return_indices=True)[1]
            r_ = r_[i_[0], i_[1]]
            f_ = r_[..., 3]
            w_ = st(-0.04, 0.04, f_)[..., None]
            z_ = np.random.default_rng(15)
            gr = (
                1
                + 0.012 * z_.normal(0, 1, (N_, N_, 1))
                + 0.02
                * cv2.GaussianBlur(z_.normal(0, 1, (N_, N_)).astype("f4"), (0, 0), 1.5)[..., None]
                * 2.5
            )
            md = np.median(img[k_ & (f_ < -0.5) & (f_ > -3)].reshape(-1, 3), 0)
            b_ = np.where(((f_ <= 0.1) & (f_ > -0.9))[..., None], md * gr, img)
            img = np.array(q["col"][::-1], "f4") * gr * w_ + b_ * (
                1 - w_
            )  # the drawing's own edge beside it gives way to plain cloth
            img = (
                img * (1 - 0.34 * np.exp(-((f_ / 0.07) ** 2)) - 0.14 * st(-0.45, 0, f_) * (f_ < 0))[..., None]
            )
            if "slit" in q:
                img = (
                    img
                    * (
                        1
                        - 0.34
                        * np.exp(-(((r_[..., 0] - q["slit"]) / 0.05) ** 2))
                        * (f_ > 0)
                        * (r_[..., 1] > FWD)
                        * (np.abs(r_[..., 0]) < 5)
                    )[..., None]
                )  # where the collar closes
            img = np.clip(img, 0, 255).astype("f4")
        g_ = cv2.cvtColor(np.clip(img, 0, 255).astype("u1"), cv2.COLOR_BGR2GRAY).astype("f4")
        hh = cv2.GaussianBlur(g_, (0, 0), 3.2) - cv2.GaussianBlur(g_, (0, 0), 14)
        gx, gy = cv2.Sobel(hh, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(hh, cv2.CV_32F, 0, 1) / 8
        nm = np.dstack([-gx * 0.045 * g.get("relief", 1), gy * -0.045 * g.get("relief", 1), np.ones_like(gx)])
        nm /= np.linalg.norm(nm, axis=2, keepdims=True)
        [cv2.imwrite(f"ward/{name}_{x_}.png", img[::-1].astype("u1")) for x_ in ("c", "pure")]
        cv2.imwrite(f"ward/{name}_n.png", ((nm * 0.5 + 0.5) * 255).astype("u1")[::-1, :, ::-1])
        if "round" in g:
            reweigh(t, X)
        fb = cover(g, F(P, NP, W, B))
        hide = (
            (fb > 0.8)
            & (B[:, 2] > max(z0 - 2, g.get("skirt", 0) - (g.get("skirthide", 7) if "skirt" in g else 0)))
            & (B[:, 2] < z1 + 2)
        )
        top = np.argsort(-X["w"], 1)[:, :8]
        hide |= B[:, 2] < g.get("feet", -9)
        if "pitround" in g:
            r_ = X["p"][np.unique(rim_of(t))]
            r_ = r_[(np.abs(r_[:, 0]) > 10) & (r_[:, 2] < PIT + 9)]
            hide &= ~(cKDTree(r_).query(P)[0] < 2.5)  # and her skin stays down to its new place
        if "skirt" in g:
            hide |= (
                (fb > 0.8)
                & (B[:, 2] > g["skirt"] - 14)
                & (NP[:, 1] > 0.2)
                & (np.abs(P[:, 0]) < 11)
                & (P[:, 1] > 0)
            )  # the front of her thighs comes through a short skirt in a wide squat
        if g["name"] == "top":
            hide &= ~(
                (np.abs(P[:, 0]) < 5.5) & (P[:, 1] > 6) & (P[:, 2] > PIT - 12) & (fb < 2.8)
            )  # when she bends one looks down her neckline: skin there, not the back of the cloth
        if g["name"] == "legs":
            hide |= (
                (fb > -0.15)
                & (B[:, 2] < CR + 1)
                & ((np.abs(B[:, 0]) < 4) | ((np.abs(P[:, 0]) < 9) & (NP[:, 0] * np.sign(P[:, 0]) < -0.3)))
                & (B[:, 2] > max(z0 - 2, 20))
            )  # her thighs press through where they touch
        if g.get("long"):
            hide &= ~(
                (ARM > 0.5) & (tube(B, "arm")[0] > WRIST() - 3.5)
            )  # her wrist stays: the flat cut may end above the drawn edge
        if "cuff" in g:
            hide &= ~((ARM > 0.25) & (fb < 1.2))  # her skin stays where one can look into the sleeve
        ww_ = np.take_along_axis(np.asarray(X["w"]), top, 1)
        v_ = unposed(X["p"], top, ww_)
        d_ = np.linalg.norm(v_ - X["v"], axis=1)
        print("  rest pose moved by", np.percentile(d_, [50, 95, 100]).round(2))
        np.savez(f"ward/{name}.npz", v=v_, p=X["p"], t=t, uv=uv, wi=top, ww=ww_, bones=bones, hide=R[hide])
        done.append((g["name"], X["p"], t, uv, img))
        HID_[hide] = True
        print(
            "MADE",
            name,
            len(X["v"]),
            "points",
            len(t),
            "triangles, hides",
            hide.sum(),
            "of her",
            flush=True,
        )
    if not ONLY:
        look(nn, done, V)


def tuckin(nn, over, under):
    """what a shoe covers of the tights goes; near its opening they are pressed .2 cm beneath it, running out softly above"""
    a, b = (f"ward/{WHO}_{nn:02d}_{q}.npz" for q in (over, under))
    S = np.load(a)
    L = dict(np.load(b))
    if "done" in L:
        return
    v, t = S["v"], S["t"]
    nv = normals(v, t)
    nv *= np.sign(((v - v.mean(0)) * nv).sum())
    l, tl = L["v"], L["t"]
    nl = normals(l, tl)
    nl *= np.sign(((l - l.mean(0)) * nl).sum())
    rim = cKDTree(v[np.unique(rim_of(t))])
    d, j = cKDTree(v).query(l, workers=-1)
    s = ((l - v[j]) * nv[j]).sum(1)
    r = rim.query(v)[0][j]
    near = d < 1.6
    far = near & (r > 1.4)
    need = np.where(near, np.clip(s + 0.2, 0, 1.2), 0) * (1 - st(0.9, 1.6, np.where(r < 0.2, rim.query(l)[0], 0)))
    e = np.unique(np.sort(np.r_[tl[:, :2], tl[:, 1:], tl[:, [2, 0]]], 1), axis=0)
    n = len(l)
    A = (
        __import__("scipy.sparse", fromlist=["x"])
        .coo_matrix(
            (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
            (n, n),
        )
        .tocsr()
    )
    dg = np.asarray(A.sum(1)).ravel().clip(1)
    m = need.copy()
    for _ in range(60):
        m = np.maximum(need * 0.9, (A @ m) / dg)
    dirn = nl.copy()
    for _ in range(15):
        dirn = unit(A @ dirn)
    mv = -m[:, None] * dirn
    L["v"] = l + mv
    L["p"] = L["p"] + mv
    k = ~far[tl].all(1)
    u, i = np.unique(tl[k], return_inverse=True)
    L["t"] = i.reshape(-1, 3)
    L["uv"] = L["uv"][k]
    [L.__setitem__(q, L[q][u]) for q in ("v", "p", "wi", "ww")]
    L["done"] = 1
    np.savez(b, **L)
    print(
        "  tucked in",
        under,
        "beneath",
        over,
        ":",
        (~k).sum(),
        "triangles gone, pressed in at most",
        m.max().round(2),
    )


def hugrim(nn, over, under, gap=0.07, reach=1.8):
    """the edge of a shoe laid against the tights: each edge point moved to `gap` from them, its surroundings with it"""
    a, b = (f"ward/{WHO}_{nn:02d}_{q}.npz" for q in (over, under))
    S = dict(np.load(a))
    L = np.load(b)
    if "done" in S:
        return
    v, t = S["v"], S["t"]
    e = rim_of(t)
    r = np.unique(e)
    d, j = cKDTree(v).query(v[r])
    T_ = cKDTree(L["v"])
    d, j = T_.query(v[r], k=6)
    c = L["v"][j].mean(1) - v[r]
    l_ = np.linalg.norm(c, axis=1)
    mv = c * (np.clip(l_ - gap, 0, 0.7) / np.maximum(l_, 1e-6))[:, None]
    print("  shoe edge off the tights", np.percentile(l_, [10, 50, 90]).round(2))
    q, i = cKDTree(v[r]).query(v, k=24)
    w = np.exp(-((q / 0.5) ** 2)) + 1e-9
    m = (mv[i] * w[..., None]).sum(1) / w.sum(1)[:, None] * (1 - st(0.4, reach, q[:, 0]))[:, None]
    S["v"] = v + m
    S["p"] = S["p"] + m
    S["done"] = 1
    np.savez(a, **S)


def inset(nn, name, z0, z1, by):
    """what is worn beneath a skirt lies a little closer to her above z1 than it was made (below z0 as made), so that it cannot come through at the seat; her own skin is hidden there"""
    f = f"ward/{WHO}_{nn:02d}_{name}.npz"
    Z = dict(np.load(f))
    if "inset" in Z:
        return
    v, t = Z["v"], Z["t"]
    n = normals(v, t)
    n *= np.sign(((v - v.mean(0)) * n).sum())
    zt = Z["p"][:, 2].max()
    u_ = Z["p"][:, :2] - [0, np.median(Z["p"][Z["p"][:, 2] > zt - 4][:, 1])]
    u_ = np.c_[unit(u_ * [0.7, 1.0]), np.zeros(len(u_))]
    m = (
        -n * (by * st(z0, z1, Z["p"][:, 2]) * (1 - st(zt - 7, zt - 4, Z["p"][:, 2])))[:, None]
        - u_ * (by * st(zt - 7, zt - 4, Z["p"][:, 2]) + 2.0 * st(zt - 9, zt - 2.5, Z["p"][:, 2]))[:, None]
    )
    m = m.astype("f4")  # its turned-in edge has two sides: that one goes straight in
    Z["v"] = v + m
    Z["p"] = Z["p"] + m
    Z["inset"] = 1
    np.savez(f, **Z)


def nip(nn, name, z, w, by):
    """a waist drawn in by a sash: the cloth's sides moved in by so much (cm) round one height; she is not there beneath cloth"""
    f = f"ward/{WHO}_{nn:02d}_{name}.npz"
    Z = dict(np.load(f))
    if "done" in Z:
        return
    p = Z["p"]
    m = (
        -np.sign(p[:, 0])
        * by
        * np.exp(-(((p[:, 2] - z) / w) ** 2))
        * st(0, 9, np.abs(p[:, 0]))
        * (np.abs(p[:, 0]) < 13.2 + np.clip(z - p[:, 2], 0, 9) * 0.5)
    )
    [Z.__setitem__(q, Z[q] + m[:, None] * [1, 0, 0]) for q in ("p", "v")]
    Z["done"] = 1
    np.savez(f, **Z)


def again(nn):
    """the quick picture from finished garments: for garments made side by side with ONLY=top, ONLY=legs ... (each its own process)"""
    G = OUTFITS[WHO][nn]
    k = scale(nn)
    loose = next((g.get("flare", g.get("skirt")) for g in G if "flare" in g or "skirt" in g), 0)
    done = []
    HID_[:] = False
    [(tuckin(nn, g["name"], g["beneath"]), hugrim(nn, g["name"], g["beneath"])) for g in G if "beneath" in g]
    [inset(nn, g["name"], *g["inset"]) for g in G if "inset" in g]
    [nip(nn, g["name"], *g["nip"]) for g in G if "nip" in g]
    for g in G:
        f = f"ward/{WHO}_{nn:02d}_{g['name']}"
        Z = np.load(f + ".npz")
        HID_[cKDTree(Z["hide"]).query(R)[0] < 1e-4] = True
        done.append(
            (
                g["name"],
                Z["p"],
                Z["t"],
                Z["uv"],
                cv2.imread(f + "_c.png")[::-1].astype("f4"),
            )
        )
    look(nn, done, [View(nn, v, k, loose) for v in ("front", "back", "side")])


# the crew-neck tops of the portraits: neckline below her chin in front, at the side and behind (cm), colour (sRGB)
def tee():
    """outfit 90: only seen from the chest up. Behind it stands a little off her: the foot of the head's own mesh shows in Unreal even where cloth covers it"""
    tb_, tr_, tp_ = table("teeband")[WHO]
    (a_, b_, c_), col = table("collar")[WHO], table("tee")[WHO]
    ch = json.load(open(f"fit_{WHO}.json"))["handles"]["8"][2]
    bare = table("tee_strapless")[WHO]
    g = dict(name="tee", arms=not bare, z=(96, 150), zb=(92, 153), off=0.55, taut=2.0)
    q = P[(np.abs(P[:, 2] - (ch - 4)) < 1) & (np.abs(P[:, 0]) < 9)]
    yc = (q[:, 1].min() + q[:, 1].max()) / 2
    print("middle of the neck", yc.round(1))
    line = lambda p: (
        ch
        + a_
        + (c_ - a_) * np.clip((yc + 7.5 - p[:, 1]) / 14, -0.3, 1.1)
        + b_ * np.exp(-(((np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - yc)) - 100) / 55) ** 2))
    )  # a ring lying on a tilted plane

    def F(p, n, wt, v0):
        am = wt[
            :, [i for i, b in enumerate(bones) if b.startswith(("upperarm", "lowerarm", "hand") + FING)]
        ].sum(1)
        r = np.clip(line(p) - p[:, 2], -4, 4)
        far = np.abs(p[:, 0]) > 13
        r = np.where(far & ~bare, 4, r)
        r = (
            np.where(
                am > 0.75,
                np.clip(tube(v0, "arm")[0].min() * 0 + (-6 - tube(v0, "arm")[0]), -4, 4) if not bare else -3,
                r,
            )
            if True
            else r
        )
        r = np.where((am > 0.45) & bare, -3, r)
        return np.minimum(r, np.clip(v0[:, 2] - 98, -4, 4))

    t, X = build(g, F, None, None)
    X, rim, e = relax(t, X)
    X = clear(t, X, g)
    for i in range(2):
        X = drape(t, X, rim, (96, 160), 30, 15.5)
    hug(t, X, line(X["p"]) - X["p"][:, 2])
    evenrim(t, X, line)
    clear(t, X, {})
    cr = np.unique(rim_of(t))
    cr = X["p"][cr]
    cr = cKDTree(cr[(np.abs(cr[:, 0]) < 13) & (np.abs(line(cr) - cr[:, 2]) < 1.5)])
    under = lambda p: cr.query(p, workers=-1)[0]
    t, X = hem(t, X, e)
    d = under(X["p"])
    k = (1 - st(tb_ - 0.2, tb_ + 0.15, d)) * (np.abs(X["p"][:, 0]) < 13) * 0.28
    r_ = X["p"] * [1, 1, 0] - [0, yc, 0]
    X["p"] = X["p"] + k[:, None] * unit(r_)
    k = (
        0.55
        * st(0.3, 1.5, d)
        * (1 - st(5, 8, d))
        * st(0, 3, yc - X["p"][:, 1])
        * (1 - st(10, 13, np.abs(X["p"][:, 0])))
    )
    X["p"] = X["p"] + k[:, None] * unit(unit(r_) + [0, 0, 0.7])
    uv, part = chart(t, X)
    size = 2048
    n = len(t)
    Xc = X["p"][t].reshape(-1, 3).astype("f4")
    o, sn = raster.draw(uv.reshape(-1, 2) * size, np.arange(n * 3).reshape(-1, 3), (size, size), Xc)
    i = edt(~sn, return_indices=True)[1]
    o = o[i[0], i[1]]
    p = o.reshape(-1, 3).astype(float)
    d = under(p)
    an = np.arctan2(p[:, 0], p[:, 1] - yc)
    near = np.abs(p[:, 0]) < 13
    rib = near & (d < tb_)
    r = np.random.default_rng(3)
    N_ = lambda sg: (lambda q: q / q.std())(gaussian_filter(r.normal(0, 1, (size, size)), sg)).ravel()
    v = (
        1
        + 0.03 * N_(1.2)
        + 0.012 * N_(9)
        - 0.24 * np.exp(-(((d - tb_) / 0.10) ** 2)) * near
        - 0.12 * np.exp(-(((d - tb_ + 0.22) / 0.07) ** 2)) * near
        + np.where(rib, tr_ * np.sin(an * 7.2 * 2 * np.pi / tp_), 0)
    )
    im = np.clip(np.array(col[::-1], float)[None] * v[:, None], 0, 255).reshape(size, size, 3)
    g_ = v.reshape(size, size).astype("f4") * 60
    gx, gy = cv2.Sobel(g_, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g_, cv2.CV_32F, 0, 1) / 8
    nm = np.dstack([-gx * 0.07, gy * 0.07, np.ones_like(gx)])
    nm /= np.linalg.norm(nm, axis=2, keepdims=True)
    name = f"{WHO}_90_tee"
    [cv2.imwrite(f"ward/{name}_{x_}.png", im[::-1].astype("u1")) for x_ in ("c", "pure")]
    cv2.imwrite(f"ward/{name}_n.png", ((nm * 0.5 + 0.5) * 255).astype("u1")[::-1, :, ::-1])
    fb = F(P, NP, W, B)
    hide = ((fb > 1.0) | ((fb > 0.1) & (under(P) > 1.4))) & (B[:, 2] > 98)
    top = np.argsort(-X["w"], 1)[:, :8]
    ww_ = np.take_along_axis(np.asarray(X["w"]), top, 1)
    np.savez(
        f"ward/{name}.npz",
        v=unposed(X["p"], top, ww_),
        p=X["p"],
        t=t,
        uv=uv,
        wi=top,
        ww=ww_,
        bones=bones,
        hide=R[hide],
    )
    print("MADE", name, len(X["v"]))


def onehue(im, k):
    """cloth of one plain colour: pencil specks of another hue, or lighter than the cloth, go; folds stay. On saturated red they do not show in the texture, but do in Unreal"""
    im = im.astype("f4")
    s = im.shape[0] / 70.0
    b = cv2.medianBlur(
        cv2.resize(im, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA).astype("u1"), 21
    )
    b = cv2.resize(
        cv2.GaussianBlur(b.astype("f4"), (0, 0), s / 16), im.shape[1::-1], interpolation=cv2.INTER_LINEAR
    )
    l = im.mean(2) / np.maximum(b.mean(2), 1)
    return np.clip(b * np.clip(l, 0.6, 1 + k)[..., None], 0, 255)


_nk = None


def neckline(p, f, b):
    """a height that runs from f in front of her neck to b behind it"""
    global _nk
    if _nk is None:
        q = P[(np.abs(P[:, 0]) < 6) & (P[:, 2] > PIT + 13) & (P[:, 2] < PIT + 17)][:, 1]
        _nk = (np.percentile(q, 1), np.percentile(q, 99))
    return b + (f - b) * st(0, 1, (p[:, 1] - _nk[0]) / (_nk[1] - _nk[0]))


def pale(g, t, X):
    """collar and cuffs of another colour (g['pale']: top and low = heights in front and behind, cuff = how deep, up = how far they stand out, col): how far inside them each place lies, cm"""
    q = g["pale"]
    e = np.unique(rim_of(t))
    a = ARMX(X)
    C = []
    for sd in (1, -1):
        r = X["p"][e][(a[e] > 0.6) & (X["p"][e][:, 0] * sd > 0)]
        if len(r) > 20:
            o = r.mean(0)
            u = X["p"][(a > 0.6) & (X["p"][:, 0] * sd > 0)]
            d = np.linalg.norm(u - o, axis=1)
            C.append((sd, o, unit(o - u[(d > 7) & (d < 11)].mean(0))))

    def f(p, am):
        r = np.where((np.abs(p[:, 0]) < 10) & (am < 0.3), p[:, 2] - neckline(p, *q["low"]), -9.0)
        for sd, o, ax in C:
            k = (p[:, 0] * sd > 0) & (am > 0.5)
            r = np.where(k, np.maximum(r, q["cuff"] + (p - o) @ ax), r)
        return np.clip(r, -9, 9)

    return f


def cuffs(t, X, g_={}):
    """long sleeves end on one flat cut across the forearm, as she stands: the hand's own form left notches and holes there"""
    for sd in (1, -1):
        a_ = ARMX(X) > 0.6
        r = np.unique(rim_of(t))
        p = X["p"]
        low = (ARM > 0.9) & (HAND < 0.1) & (P[:, 0] * sd > 0)
        z_ = P[low][:, 2]
        q = P[low][z_ < np.percentile(z_, 45)]
        o = q.mean(0)
        ax = np.linalg.svd(q - o, full_matrices=False)[2][0]
        ax *= -np.sign(ax[2])
        ax = unit(ax + [0, 0, -g_.get("level", 0)])
        h = (p - o) @ ax
        k = r[a_[r] & (p[r][:, 0] * sd > 0) & (h[r] > 0)]
        if len(k) < 20:
            continue
        at = np.percentile(h[k], 2) - 0.05
        f = np.where(a_ & (p[:, 0] * sd > 0), at - h, 5.0)
        print("  cuff cut flat, was uneven by", np.ptp(h[k]).round(1))
        t, X = clip(X["v"], t, f, {x: X[x] for x in X if x not in ("v", "f")})
        if g_.get("snug"):
            p = X["p"]
            q = at - (p - o) @ ax
            k = (1 - st(1.5, 5, q)) * (ARMX(X) > 0.6) * (p[:, 0] * sd > 0)
            p -= unit(X["n"]) * (g_["snug"] * k)[:, None]  # the cuff close to her wrist
    return t, X


def rimline(t, X, e, turns=40, near=6, most=1.2, plain=False, where=None):
    """every free edge of the cloth evened along itself (without drawing it in), and the cloth beside it carried along: the cut follows the drawing's coarse steps"""
    from scipy.sparse import coo_matrix, diags

    p = X["p"]
    n = len(p)
    q = np.unique(np.sort(e, 1), axis=0)
    A = coo_matrix((np.ones(2 * len(q)), (np.r_[q[:, 0], q[:, 1]], np.r_[q[:, 1], q[:, 0]])), (n, n)).tocsr()
    dg = np.asarray(A.sum(1)).ravel()
    on = dg >= 2 if plain else dg == 2
    on = on & where(p) if where else on
    A = diags(1 / np.maximum(dg, 1)) @ A
    u = p.copy()
    for i in range(turns):
        for s in (0.5,) if plain else (0.55, -0.56):
            u[on] = u[on] + s * (A @ u - u)[on]
    mv = u - p
    mv[~on] = 0
    l = np.linalg.norm(mv, axis=1, keepdims=True)
    mv *= np.minimum(1, most / np.maximum(l, 1e-6))
    B_ = around_mean(t, n)
    f = mv.copy()
    for _ in range(near):
        f = np.where(on[:, None], mv, B_ @ f)
    X["p"] = p + f
    print("  edges evened by", l.max().round(2), "on", on.sum(), "points")


def around_mean(t, n):
    from scipy.sparse import coo_matrix, diags

    E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    A_ = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    return diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_


def evenrim(t, X, line, near=1.6, turns=30):
    """the edge of a collar without nicks: points along it evened out and set on its line, those just below carried with them"""
    from scipy.sparse import coo_matrix, diags

    E = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    q, c = np.unique(E, axis=0, return_counts=True)
    q = q[c == 1]
    p = X["p"]
    on = np.zeros(len(p), bool)
    on[q] = True
    on &= (np.abs(p[:, 0]) < 13) & (np.abs(line(p) - p[:, 2]) < 2.5)
    q = q[on[q].all(1)]
    n = len(p)
    A = coo_matrix((np.ones(2 * len(q)), (np.r_[q[:, 0], q[:, 1]], np.r_[q[:, 1], q[:, 0]])), (n, n)).tocsr()
    dg = np.asarray(A.sum(1)).ravel()
    on &= dg >= 2
    A = diags(1 / np.maximum(dg, 1)) @ A
    u = p.copy()
    for _ in range(turns):
        u[on] = 0.5 * u[on] + 0.5 * (A @ u)[on]
        u[on, 2] = 0.3 * u[on, 2] + 0.7 * line(u[on])
    mv = u - p
    mv[~on] = 0
    B_ = around_mean(t, n)
    w = np.clip(1 - np.maximum(line(p) - p[:, 2], 0) / near, 0, 1)
    f = mv.copy()
    for _ in range(25):
        f = np.where(on[:, None], mv, B_ @ f)
    X["p"] = p + f * np.where(on, 1, w)[:, None]
    print("  collar edge evened by", np.linalg.norm(mv[on], axis=1).max().round(2), on.sum(), "points")


def hug(t, X, d, wide=13.0, gap=0.62):
    """the collar lies against the neck all the way round, also where cloth would span the hollow above the shoulder; d: cm below its edge"""
    clear(t, X, {})
    sp, sn = _skin[2], _skin[1]
    l, j = _skin[0].query(X["p"], k=12, workers=-1)
    w_ = 1 / (l + 0.05) ** 2
    w_ /= w_.sum(1, keepdims=True)
    c = (sp[j] * w_[..., None]).sum(1)
    v = X["p"] - c
    l = np.linalg.norm(v, axis=1)
    w = (1 - st(1.4, 4.6, d)) * (np.abs(X["p"][:, 0]) < wide)
    u = -v * (np.maximum(l - gap, 0) * w / np.maximum(l, 1e-6))[:, None]
    A_ = around_mean(t, len(l))
    for _ in range(40):
        u = 0.5 * u + 0.5 * (A_ @ u)
    X["p"] = X["p"] + u
    clear(t, X, {})
    print("  collar drawn in by", np.linalg.norm(u, axis=1).max().round(2))


def drape(t, X, rim, z, turns, wide=11.5):
    """woven cloth spans the furrows of the body instead of following them"""
    A_ = around_mean(t, len(X["p"]))
    q = X["p"]
    w = (
        0.6
        * st(z[0], z[0] + 6, q[:, 2])
        * (1 - st(z[1] - 6, z[1], q[:, 2]))
        * (1 - st(wide - 1, wide + 1, np.abs(q[:, 0])))
        * ~rim
    )
    q0 = q.copy()
    for _ in range(turns):
        q = q + (A_ @ q - q) * w[:, None]
    X["p"] = q
    print("  draped, most moved", np.linalg.norm(q - q0, axis=1).max().round(2))
    return clear(t, X, {})


_skin = None


def cleft(img, uv, t, p):
    """behind, the line between the two halves runs on from the fold into the gap between the legs; the drawing's light there is no paint"""
    N = len(img)
    u = uv.reshape(-1, 2) * N
    n = normals(p, t)
    n = n if n[p[:, 1] > p[:, 1].max() - 4][:, 1].mean() > 0 else -n
    o, s = raster.draw(
        u, np.arange(len(u)).reshape(-1, 3), (N, N), np.c_[p, n][t].reshape(-1, 6).astype("f4")
    )
    i = edt(~s, return_indices=True)[1]
    o = o[i[0], i[1]]
    x, z = np.abs(o[..., 0]), o[..., 2]
    k = (
        st(CR - 9, CR - 5, z)
        * (1 - st(CR + 4, CR + 6, z))
        * np.maximum(st(-0.15, 0.25, -o[..., 4]), st(2, 4, -o[..., 1]) * st(0.1, 0.4, -o[..., 5]))
    )
    near_ = k * (1 - st(1.2, 2.4, x))
    ring = (k > 0.5) & (x > 2.2) & (x < 4.5) & s
    col = np.zeros(3, "f4")
    zz = np.arange(CR - 9, CR + 6.1, 0.5)
    tab = np.array(
        [
            np.median(img[ring & (np.abs(z - q) < 0.6)], 0)
            if (ring & (np.abs(z - q) < 0.6)).sum() > 50
            else [np.nan] * 3
            for q in zz
        ]
    )
    ok = ~np.isnan(tab[:, 0])
    tab = np.stack([np.interp(zz, zz[ok], tab[ok, c]) for c in range(3)], 1)
    base = np.stack([np.interp(z, zz, g1(tab[:, c], 2)) for c in range(3)], -1)
    line = 1 - 0.34 * np.exp(-((x / 0.16) ** 2)) - 0.15 * np.exp(-((x / 0.9) ** 2))
    w = near_[..., None] * 0.85
    return (img * (1 - w) + np.minimum(img * 1.02, base) * line[..., None] * w).astype("f4")


def span(X, line, up=9.0):
    """the leg of tight shorts runs straight from the hip to its hem: a crease of her skin just above the hem would kick the hem out. Fully at her side, half as much behind, where the fold under the seat stays"""
    p = X["p"]
    ax = np.interp(p[:, 2], SK[:, 0], SK[:, 1])
    a = np.arctan2(np.abs(p[:, 0]), p[:, 1] - ax)
    r = np.hypot(p[:, 0], p[:, 1] - ax)
    A = np.radians(np.arange(40, 176, 3))
    hz = bend(line, np.degrees(a))
    u = p[:, 2] - hz
    U = np.arange(0.4, up + 4, 0.5)
    G = np.full((len(A), len(U)), np.nan)
    out = unit(X["n"])[:, 0] * np.sign(p[:, 0]) * np.sin(a) + unit(X["n"])[:, 1] * np.cos(a) > 0.3
    for i, a_ in enumerate(A):
        m = (np.abs(a - a_) < 0.045) & out & (u > -0.2) & (u < up + 5)
        if m.sum() < 30:
            continue
        o = np.argsort(u[m])
        g_ = g1(np.interp(U, u[m][o], r[m][o]), 1.0)
        h = g_.copy()
        for k in range(1, len(U) - 1):
            h[k] = max(
                g_[k],
                *(
                    g_[:k][:, None]
                    + (g_[k + 1 :] - g_[:k][:, None])
                    * ((U[k] - U[:k])[:, None] / (U[k + 1 :] - U[:k][:, None]))
                ).max(1),
            )
        G[i] = np.clip(h - g_, 0, 0.9)
    G = np.nan_to_num(G) * np.interp(np.degrees(A), [40, 55, 130, 150, 175], [0, 1, 1, 0.55, 0.4])[:, None]
    G = g1(G, 1.2, axis=0)
    from scipy.ndimage import map_coordinates

    d = (
        map_coordinates(
            G,
            [
                np.interp(a, A, np.arange(len(A)), left=-9, right=len(A) - 1),
                np.interp(u, U, np.arange(len(U))),
            ],
            order=1,
            cval=0,
        )
        * out
        * (a > A[0])
    )
    X["p"] = p + np.c_[np.sign(p[:, 0]) * np.sin(a), np.cos(a), a * 0] * d[:, None]
    print("  spans the crease above the hem by", d.max().round(2))
    return X


def clear(t, X, g, least=0.24):
    """lifted off her skin wherever her own coarse triangles would come through"""
    global _skin
    if _skin is None:
        bc = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)], float) / 6
        q = P[T]
        n = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
        n *= np.sign((n * NP[T[:, 0]]).sum(1))[:, None]
        _skin = (
            cKDTree((np.einsum("kc,ncd->nkd", bc, q)).reshape(-1, 3)),
            np.repeat(n, len(bc), 0),
            np.einsum("kc,ncd->nkd", bc, q).reshape(-1, 3),
        )
    from scipy.sparse import coo_matrix, diags

    E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    m = len(X["p"])
    A_ = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr()
    A_ = diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
    tr, sn, sp = _skin
    EE = np.r_[E, E[:, ::-1]]
    for it in range(3):
        d, j = tr.query(X["p"], k=6, workers=-1)
        nn_ = X["n"]
        ok = ((sn[j] * nn_[:, None]).sum(2) > 0.2) & (d < 2.5)
        h = np.where(ok, ((X["p"][:, None] - sp[j]) * sn[j]).sum(2), 9).min(1)
        push = (
            np.clip(least - h, 0, 2.5)
            * (1 - st(1.0, 1.7, X["f"].ravel()))
            * (
                st(g["flare"] + 4, g["flare"] + 12, X["p"][:, 2])
                if "flare" in g
                else st(g["skirt"] - 2, g["skirt"] + 4, X["p"][:, 2])
                if "skirt" in g
                else 1
            )
        )  # further in, her skin is taken away
        if it == 0:
            print("  under her skin:", (h < 0).mean().round(3), "deepest", (-h.min()).round(2))
        q_ = X["p"]
        push = push * (
            1
            - st(9.0, 10.5, np.abs(q_[:, 0]))
            * st(PIT - 9, PIT - 6, q_[:, 2])
            * (1 - st(PIT + 2, PIT + 5, q_[:, 2]))
        )  # not by the arm that lies against her side
        a = push.copy()
        for _ in range(5):
            b = a.copy()
            np.maximum.at(b, EE[:, 0], a[EE[:, 1]])
            a = b
        for _ in range(14):
            a = 0.5 * a + 0.5 * (A_ @ a)
        X["p"] = X["p"] + unit(nn_) * a[:, None]
        if push.max() < 0.05:
            break
    return X


_pose = None


def reweigh(t, X, turns=2, near=16):
    """a sleeveless top follows the trunk under it: which skin that is, is read with her arms held out (the rest pose). As she stands the arm lies against her side, and an armhole that follows it tears when she lifts it"""
    K = cKDTree(R)
    A_ = around_mean(t, len(X["p"]))
    for _ in range(turns):
        w = np.asarray(X["w"])
        top = np.argsort(-w, 1)[:, :8]
        v = unposed(X["p"], top, np.take_along_axis(w, top, 1))
        d, j = K.query(v, k=12, workers=-1)
        k = 1 / (d + 0.25) ** 3
        k /= k.sum(1, keepdims=True)
        n = np.zeros_like(w)
        for i in range(12):
            n += k[:, i : i + 1] * W[j[:, i]]
        for _ in range(near):
            n = 0.5 * n + 0.5 * (A_ @ n)
        e_ = rim_of(t)
        u_ = np.unique(e_)
        dg_ = np.maximum(np.bincount(e_.ravel(), minlength=len(n)), 1)[
            :, None
        ]  # and evenly along its edge, or a raised arm draws the armhole into teeth
        for i in range(80):
            q_ = np.zeros_like(n)
            np.add.at(q_, e_[:, 0], n[e_[:, 1]])
            np.add.at(q_, e_[:, 1], n[e_[:, 0]])
            n[u_] = 0.5 * n[u_] + 0.5 * (q_ / dg_)[u_]
            if i % 4 == 3:
                k_ = n[u_].copy()
                n = 0.5 * n + 0.5 * (A_ @ n)
                n[u_] = k_
        X["w"] = n / n.sum(1, keepdims=True)
    X["v"] = v
    print("  follows the skin under it in the rest pose")


def unposed(p, wi, ww):
    """where a point must stand in the rest pose for the engine's bones to bring it to p: the bones' moves are read off her own skin, which also has the engine's muscle corrections"""
    global _pose
    if _pose is None:
        W_ = np.asarray(W)
        X_ = np.c_[B, np.ones(len(B))]
        use_ = np.nonzero(W_.sum(0) > 1e-3)[0]
        A = np.zeros((len(bones), 4, 3))
        A[:, :3] = np.eye(3)

        # each bone first from the skin that is mostly its own, held stiff; then twice against what the others leave
        def rigid(a, b, w):
            w = w / w.sum()
            ca, cb = w @ a, w @ b
            U, _, Vt = np.linalg.svd((a - ca).T @ ((b - cb) * w[:, None]))
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            Q = U @ D @ Vt
            return np.vstack([Q, cb - ca @ Q])

        for b in use_:
            w = W_[:, b] ** 4
            A[b] = rigid(B, P, w + 1e-12)
        if fitnative.LIB is not None:
            A[use_], r = fitnative.bone_moves(B, P, W_[:, use_], A[use_], 60)
            r = np.linalg.norm(r, axis=1)
        else:
            for it in range(60):
                Y = np.einsum("nb,nk,bkc->nc", W_[:, use_], X_, A[use_])
                r = P - Y
                rob = 1 / (1 + (np.linalg.norm(r, axis=1) / 0.4) ** 2)
                for b in use_:
                    w = W_[:, b] ** 1.5 * rob
                    m = w > 1e-4
                    if m.sum() > 12:
                        A[b] = rigid(B[m], X_[m] @ A[b] + r[m], w[m])
            r = np.linalg.norm(P - np.einsum("nb,nk,bkc->nc", W_[:, use_], X_, A[use_]), axis=1)
        print(
            "  bones read off her skin, left over (cm): half",
            np.median(r).round(3),
            "95%",
            np.percentile(r, 95).round(2),
            "worst",
            r.max().round(2),
        )
        _pose = A
    ww = np.where(ww > 0.004, ww, 0)
    ww = ww / ww.sum(1, keepdims=True)
    M_ = np.einsum("nk,nkij->nij", ww, _pose[wi])
    return np.linalg.solve(M_[:, :3].transpose(0, 2, 1), (p - M_[:, 3])[..., None])[..., 0]


def look(nn, done, V):
    """a quick picture: front and back, plain light"""
    OUT = []
    for v in V:
        w, h = v.size
        col = np.zeros((h, w, 3), "f4") + 245
        zb = np.full((h, w), -1e9, "f4")
        lit = lambda n: 0.55 + 0.45 * np.clip(n @ unit(EYE[v.vw] * 0.8 + np.array([0.2, 0.2, 0.5])), 0, 1)
        for nm, p, t, uv, img in [("skin", P, T[~HID_[T].all(1)], None, None)] + done:
            q = v.at(p)
            dep = p @ EYE[v.vw]
            N_ = normals(p, t)
            val = np.c_[p, N_][t].reshape(-1, 6)
            val = np.c_[
                val, dep[t].reshape(-1, 1), uv.reshape(-1, 2) if uv is not None else np.zeros((len(t) * 3, 2))
            ].astype("f4")
            xy = np.c_[q[:, 0], h - q[:, 1]][t].reshape(-1, 2)
            o, s = raster.draw(xy, np.arange(len(t) * 3).reshape(-1, 3), (w, h), val, depth=val[:, 6])
            m = s & (o[..., 6] > zb)
            zb[m] = o[..., 6][m]
            n = unit(o[..., 3:6][m])
            n *= np.sign(n @ EYE[v.vw])[:, None]
            c = (
                np.array([150, 178, 212.0])[None] * np.ones((m.sum(), 1))
                if uv is None
                else img[
                    np.clip((o[..., 8][m] * 2048).astype(int), 0, 2047),
                    np.clip((o[..., 7][m] * 2048).astype(int), 0, 2047),
                ]
            )
            col[m] = c * lit(n)[:, None]
        OUT += [v.raw, col[::-1].astype("u1")]
    cv2.imwrite(
        f"ward/{WHO}_{nn:02d}_made.jpg",
        cv2.resize(np.hstack(OUT)[:, :], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    )


# ---- her skin
EXTRA = table("skin_sheets")  # sheets that show what outfit 01 covers
LEAVE = table("skin_side_skip")  # heights at which the side drawing is not used for skin


def evened(img, sn, q, sure):
    """arms and legs without the streaks where front, side and back drawings join (each drawing is shaded towards its own edge, so a join carries both), or patches filled in where a hand hid them: brightness and hue follow what is usual within a few cm along the skin; only there and in hue, though: where a drawing looks at her squarely its muscles, knees and calves stay as drawn"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    N = len(img)
    Vb, Tb = C_[0], C_[1]
    uv = np.fromfile(f"ward/posed_{WHO}_body_uv.bin", "<f4").reshape(-1, 2) % 1.0
    ix = inv[: len(Vb)][Tb].reshape(-1)
    m = len(P)
    sc = np.median(
        np.linalg.norm(P[ix[0::3]] - P[ix[1::3]], axis=1)
        / np.maximum(np.linalg.norm((uv[0::3] - uv[1::3]) * N, axis=1), 1e-3)
    )
    wn = sn.astype("f4")  # cm per texel
    b = lambda x, s: (
        cv2.GaussianBlur(x * wn[..., None], (0, 0), s / sc)
        / np.maximum(cv2.GaussianBlur(wn, (0, 0), s / sc), 1e-3)[..., None]
    )
    lg = np.log(np.maximum(img, 4)).astype("f4")
    fine = b(lg, 0.09)
    c = np.zeros((m, 3))
    u = uv.reshape(-1, 3, 2)
    u = (u * 0.8 + u.mean(1, keepdims=True) * 0.2).reshape(-1, 2)
    x_, y_ = np.clip((u[:, 0] * N).astype(int), 0, N - 1), np.clip(((1 - u[:, 1]) * N).astype(int), 0, N - 1)
    ok = sn[y_, x_] & (img[y_, x_].min(-1) > 12)
    np.add.at(c, ix[ok], fine[y_, x_][ok])
    cnt = np.bincount(ix[ok], minlength=m)
    c = c / np.maximum(cnt, 1)[:, None]
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    d_ = np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 0.05)
    A_ = coo_matrix(
        (np.r_[1 / d_, 1 / d_], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)
    ).tocsr()
    K = diags(np.asarray(A_.sum(1)).ravel()) - A_
    skin_ = (cnt > 0) * (1 - st(0.2, 0.4, HAND))
    eps = skin_ * 1.5 * np.median(d_) / 4.5**2 + 1e-7
    lu = splu((K + diags(eps)).tocsc())
    wide = np.stack([lu.solve(eps * c[:, j]) for j in range(3)], 1)
    z = P[:, 2]
    along = np.abs(P[:, 0])
    el = np.percentile(z[(ARM > 0.6) & (HAND < 0.1)], 42)
    kn, an = CR * 0.60, CR * 0.12
    arm = 0.95 * st(0.3, 0.7, ARM) * (1 - st(0.3, 0.6, HAND)) * (1 - 0.5 * np.exp(-(((z - el) / 4.0) ** 2)))
    leg = (
        0.97
        * st(an - 1.5, an + 5, z)
        * (1 - 0.6 * np.exp(-(((z - kn) / 5.5) ** 2)))
        * (1 - st(CR * 1.4, CR * 1.5, z))
        * (ARM < 0.3)
    )
    cap = 0.9 * st(CR * 1.72, CR * 1.8, z) * st(12, 15, along)
    w = np.maximum(np.maximum(arm, leg), cap)
    nh = unit(NP * [1, 1, 0.0] + 1e-9)
    square = np.where(ARM > 0.3, st(0.82, 0.96, np.abs(nh).max(1)), st(0.72, 0.99, np.abs(nh).max(1)))
    join = np.maximum(w * (1 - square), np.where(ARM > 0.3, 0.45, 0.05) * w)
    av = diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1e-9)) @ A_
    join = join[:, None]
    for _ in range(12):
        join = 0.5 * join + 0.5 * (av @ join)
    f = np.c_[wide, w, join][ix].astype("f4")
    o, _ = raster.draw(np.c_[uv[:, 0] * N, (1 - uv[:, 1]) * N], np.arange(len(uv)).reshape(-1, 3), (N, N), f)
    o = o[::-1]
    rim = cv2.dilate(((sure < 0.9) & sn).astype("u1"), np.ones((int(4.5 / sc) | 1,) * 2)).astype("f4")
    rim = cv2.GaussianBlur(rim, (0, 0), 0.7 / sc)
    jo = np.maximum(o[..., 4], o[..., 3] * rim)[..., None]  # filled in from beside, and its border
    g = np.clip(o[..., :3] - fine, -0.9, 1.2)
    l = g.mean(-1, keepdims=True)
    g = l * jo + (g - l) * np.maximum(jo, 0.35 * o[..., 3:4]) * 0.7
    print("evened: strongest tenth changed by", np.percentile(np.abs(g[sn]).max(-1), 90).round(2))
    return img * np.where(sn[..., None], np.exp(g), 1)


def skin():
    """body and neck painted from the sheets; other outfits where 01 covers her, the rest evened out over the mesh"""
    Vb, Tb, Vh, Th = C_
    n0 = len(Vb)
    hd_ = np.zeros(len(Vh), int)
    hd_[use] = np.arange(len(use)) + n0
    NV = [NP[inv[:n0]], np.zeros((len(Vh), 3))]
    NV[1][use] = NP[inv[n0:]]
    IX = [inv[:n0], np.zeros(len(Vh), int)]
    IX[1][use] = inv[n0:]
    r = lambda n, k, t: np.fromfile(f"ward/posed_{WHO}_{n}_{k}.bin", t)
    UVb, UVh = (
        r("body", "uv", "<f4").reshape(-1, 3, 2),
        r("face", "uv", "<f4").reshape(-1, 3, 2)[r("face", "m", "<i4") == 8],
    )
    # triangles of the dumps themselves: their corners' unique points
    Q = []
    for vv, tt, ix, nv in ((Vb, Tb, IX[0], NV[0]), (Vh, Th, IX[1], NV[1])):
        Q.append((vv, tt, ix, nv))
    order = [(1, None)] + [(e, None) if isinstance(e, int) else (e[0], e[1:]) for e in EXTRA[WHO]]
    order = (
        order[1:] if any(e == 1 for e, _ in order[1:]) else order
    )  # a sheet may be given with the heights it is used for; with 1 in the list, the list is the order
    sets = [[View(e, v, scale(e)) for v in ("front", "back", "side")] for e, _ in order]

    def ready(v, arm):
        zs_ = v.z(np.arange(v.sk.shape[0]))
        m = (
            v.sk
            & ~v.bad
            & ~(
                cv2.dilate(
                    ((v.IM[..., 0] > 0.93 * v.IM[..., 2].astype(float)) | (v.IM[..., 2] < 125)).astype("u1"),
                    np.ones((9, 9)),
                )
                > 0
            )
            & ((v.arm if arm else ~v.wide) | (zs_ > 130)[:, None])
        )
        m = (
            m & ~np.any([(a_ < zs_) & (zs_ < b_) for a_, b_ in LEAVE[WHO]], 0)[:, None]
            if v.vw == 2 and not arm
            else m
        )
        m = cv2.erode(m.astype("u1"), np.ones((9, 9))) > 0
        f = v.IM.astype("f4") * m[..., None]
        w_ = m.astype("f4")
        for sg in (2, 5, 12, 30):
            d_ = cv2.GaussianBlur(m.astype("f4"), (0, 0), sg)
            a_ = np.clip(d_ * 4, 0, 1) * (1 - w_)
            f += (
                cv2.GaussianBlur(v.IM.astype("f4") * m[..., None], (0, 0), sg)
                / np.maximum(d_, 1e-5)[..., None]
                * a_[..., None]
            )
            w_ = w_ + a_
        return (
            f + (1 - w_)[..., None] * np.median(v.IM[m], 0),
            cv2.GaussianBlur(
                (
                    cv2.morphologyEx(
                        m.astype("u1"),
                        cv2.MORPH_CLOSE,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3.2 * v.k) | 1,) * 2),
                    )
                    * v.mod
                    if not arm
                    else m
                ).astype("f4"),
                (0, 0),
                0.3 * v.k,
            ),
            m,
        )  # skin beneath a strap is filled in from both sides of it

    for st_ in sets:
        for v in st_:
            v.S = [ready(v, False), ready(v, True)]
    mir = table("mirror")[WHO]

    def colour(p, n, arm):  # -> colours, how sure, first from outfit 01, then the others toned to it
        out = np.zeros((len(p), 3))
        sure = np.zeros(len(p))
        for a in (0, 1):
            m = (arm > 0.5) == bool(a)
            if not m.any():
                continue
            C0 = S0 = None
            for st_, (_, rg) in zip(sets, order):
                c, s_ = mixed(p[m], n[m], st_, lambda v: v.S[a][:2], mir, parts=True)
                s_ = (
                    s_
                    if rg is None
                    else s_
                    * st(rg[0] - 1.5, rg[0] + 1.5, p[m][:, 2])
                    * (1 - st(rg[1] - 1.5, rg[1] + 1.5, p[m][:, 2]))
                )
                if C0 is None:
                    C0, S0 = c, s_
                    continue
                both = (S0 > 0.2) & (s_ > 0.2)
                g = np.median(C0[both], 0) / np.median(c[both], 0) if both.sum() > 300 else np.ones(3)
                k_ = (st(0.02, 0.12, s_) * (1 - st(0.02, 0.15, S0)))[:, None]
                C0 = C0 * (1 - k_) + c * g * k_
                S0 = np.maximum(S0, s_ * (k_[:, 0] > 0.5))
            out[m] = C0
            sure[m] = S0
        return out, sure

    # by point first: what no sheet shows is spread over from around
    c, s_ = colour(P, NP, ARM)
    s_ = np.where(HAND > 0.3, 0, s_)
    w = st(np.where(ARM > 0.5, 0.0004, 0.004), np.where(ARM > 0.5, 0.003, 0.03), s_)
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg

    m = len(P)
    ln = 1 / np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 0.05)
    A_ = coo_matrix((np.r_[ln, ln], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr()
    d = np.asarray(A_.sum(1)).ravel()
    from scipy.sparse import diags

    K = diags(d + w * 400 + 1e-6) - A_
    base = np.stack(
        [
            cg(
                K,
                (w * 400 + 1e-6) * np.where(w > 0, c[:, j], np.median(c[w > 0.5][:, j])),
                x0=c[:, j],
                rtol=1e-4,
                maxiter=800,
            )[0]
            for j in range(3)
        ],
        1,
    )
    print("skin: shown by a sheet", (w > 0.5).mean().round(3))
    for part, (vv, tt, ix, nv), uv, N in (("body", Q[0], UVb, 4096), ("face", Q[1], UVh, 4096)):
        a = np.concatenate(
            [
                vv[tt].reshape(-1, 3),
                nv[tt].reshape(-1, 3),
                ARM[ix][tt].reshape(-1, 1),
                base[ix][tt].reshape(-1, 3),
                HAND[ix][tt].reshape(-1, 1),
            ],
            1,
        ).astype("f4")
        u_ = uv.reshape(-1, 2) % 1.0
        o, sn = raster.draw(
            np.c_[u_[:, 0] * N, (1 - u_[:, 1]) * N], np.arange(len(u_)).reshape(-1, 3), (N, N), a
        )
        o, sn = o[::-1], sn[::-1]
        i = edt(~sn, return_indices=True)[1]
        img = np.zeros((N, N, 3), "f4")
        q = o[sn]
        c = np.zeros((len(q), 3))
        s_ = np.zeros(len(q))
        for z0 in range(0, len(q), 2000000):
            c[z0 : z0 + 2000000], s_[z0 : z0 + 2000000] = colour(
                q[z0 : z0 + 2000000, :3].astype(float),
                unit(q[z0 : z0 + 2000000, 3:6].astype(float)),
                q[z0 : z0 + 2000000, 6],
            )
        w = (
            st(np.where(q[:, 6] > 0.5, 0.0004, 0.004), np.where(q[:, 6] > 0.5, 0.003, 0.03), s_)
            * (1 - st(0.15, 0.45, q[:, 10]))
        )[:, None]
        img[sn] = c * w + q[:, 7:10] * (1 - w)
        if part == "body":  # between the thighs the drawings have only shadow
            z_, ax_ = q[:, 2], np.abs(q[:, 0])
            k_ = (
                np.maximum(
                    st(0.45, 0.8, -unit(q[:, 3:6].astype(float))[:, 0] * np.sign(q[:, 0]))
                    * (1 - st(9, 12, ax_)),
                    st(0.7, 0.9, -q[:, 5]) * (1 - st(3, 5, ax_)),
                )
                * st(CR - 30, CR - 24, z_)
                * (1 - st(CR + 1, CR + 4, z_))
                * (q[:, 6] < 0.3)
            )
            F_ = np.zeros((N, N), "f4")
            F_[sn] = k_
            F_ = cv2.GaussianBlur(F_, (0, 0), 12)[..., None]
            ref = np.median(img[sn][(z_ > CR - 26) & (z_ < CR - 4) & (q[:, 4] > 0.5) & (ax_ > 7)], 0)
            L_ = (
                cv2.GaussianBlur(img * sn[..., None], (0, 0), 3)
                / np.maximum(cv2.GaussianBlur(sn.astype("f4"), (0, 0), 3), 1e-3)[..., None]
            )
            img = img * (1 - F_) + ref * np.clip(img / np.maximum(L_, 1), 0.9, 1.1) * F_
        if part == "body":
            su = np.zeros((N, N), "f4")
            su[sn] = w[:, 0]
            cv2.imwrite(f"tex/{WHO}_body_drawn.png", np.clip(img[i[0], i[1]], 0, 255).astype("u1"))
            img = evened(img, sn, q, su)
        if part == "body":  # nails, knuckles and palms from Creator's own skin
            bc = cv2.resize(
                cv2.imread(f"tex/{WHO}_T_Body_BC.png")[..., :3], (N, N), interpolation=cv2.INTER_CUBIC
            ).astype("f4")
            hw = np.zeros((N, N), "f4")
            hw[sn] = st(0.15, 0.45, o[sn][:, 10])
            med = np.median(bc[hw > 0.9], 0)
            img = img * (1 + hw[..., None] * (np.clip(bc / med, 0.5, 1.5) - 1) * 0.9)
        if part == "face":
            fb = f"tex/{WHO}_face_r9.png"  # her face keeps the paint it has; only the neck is laid anew
            old = cv2.resize(cv2.imread(fb), (N, N), interpolation=cv2.INTER_CUBIC).astype("f4")
            k_ = np.zeros((N, N), "f4")
            k_[sn] = 1 - st(CH - 9, CH - 5, o[sn][:, 2])
            np.save(f"ward/{WHO}_neck.npy", k_[::2, ::2])
            img[...] = img * k_[..., None] + old * (1 - k_[..., None])
        img = img[i[0], i[1]]
        [
            cv2.imwrite(f"tex/{WHO}_{part}_{x_}.png", np.clip(img, 0, 255).astype("u1"))
            for x_ in ("r9", "pure")
        ]
        print("painted", part)


LIN = lambda c: np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92)
SRGB = lambda c: np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255
ARMS, HANDC, LEGC = part("limbs", "arms"), part("limbs", "hands"), part("limbs", "legs")
ARMS_NN = {
    (w, n): c for w, d in part("limbs", "arms_by_outfit").items() for n, c in d.items()
}  # her hands come out darker and browner than drawn: red, green, blue, linear


def tone(nn, sg=0.9):
    """each texture = the drawn colours (kept in *_pure.png) divided by what Unreal's light makes of a texture there: its photograph against the same picture laid out flat from the present textures. Photographs: shots/o<nn>_<who>_{front,side,back}.png, taken with exactly these textures."""
    G = OUTFITS[WHO][nn]
    r = lambda n, k_, t: np.fromfile(f"ward/posed_{WHO}_{n}_{k_}.bin", t)
    MS = []
    for g in G:
        f = f"ward/{WHO}_{nn:02d}_{g['name']}"
        Z = np.load(f + ".npz")
        MS.append(
            dict(
                n=g["name"],
                p=Z["p"].astype(float),
                t=Z["t"],
                uv=Z["uv"].reshape(-1, 2),
                fn=f + "_c.png",
                up=False,
            )
        )
    fm = r("face", "m", "<i4") == 8
    for part, v_, t_, uv in (
        ("body", C_[0], C_[1], r("body", "uv", "<f4").reshape(-1, 3, 2)),
        ("face", C_[2], C_[3], r("face", "uv", "<f4").reshape(-1, 3, 2)[fm]),
    ):
        MS.append(
            dict(n=part, p=v_, t=t_, uv=uv.reshape(-1, 2) % 1.0, fn=f"tex/{WHO}_{part}_r9.png", up=True)
        )
    for m in MS:
        m["im"] = LIN(cv2.imread(m["fn"]).astype("f4"))
        m["N"] = len(m["im"])
        n_ = normals(m["p"], m["t"])
        m["nr"] = n_ * (np.sign(((m["p"] - m["p"].mean(0)) * n_).sum()))
        m["num"] = np.zeros((len(m["p"]), 3))
        m["den"] = np.zeros(len(m["p"]))
        if m["n"] in ("body", "face"):
            u_, iv = np.unique(np.round(m["p"], 2), axis=0, return_inverse=True)
            iv = iv.ravel()
            a_ = np.zeros((len(u_), 3))
            np.add.at(a_, iv, m["nr"])
            m["nr"] = unit(a_)[iv]
            m["iv"] = iv
            m["u"] = u_
    for name, e in (("front", (0, 1)), ("back", (0, -1)), ("side", None)):
        r_ = cv2.imread(f"shots/o{nn:02d}_{WHO}_{name}.png")
        S = 1300
        c_ = (r_.shape[0] - r_.shape[1] * 65 // 36) // 2
        r_ = r_[max(c_, 0) : r_.shape[0] - max(c_, 0)]
        r_ = cv2.resize(r_, (int(r_.shape[1] * S / r_.shape[0]), S), interpolation=cv2.INTER_AREA)
        w = r_.shape[1]
        ph = LIN(r_.astype("f4"))
        e = np.array([*(e or EYE[2][:2]), 0.0], float)
        rt = np.array([e[1], -e[0], 0])
        q_ = lambda p: (lambda k: np.c_[w / 2 + (p @ rt) * k, S / 2 - (p[:, 2] - 84) * k])(
            7.51 * 3000 / (3000 - p @ e)
        )
        zb = np.full((S, w), -1e9)
        idm = np.full((S, w), -1)
        flat = np.zeros((S, w, 3), "f4")
        for i, m in enumerate(MS):
            xy = q_(m["p"])
            m["xy"] = xy
            val = np.c_[(m["p"] @ e)[m["t"]].reshape(-1, 1), m["uv"]].astype("f4")
            o, s_ = raster.draw(
                np.c_[xy[:, 0], S - xy[:, 1]][m["t"]].reshape(-1, 2),
                np.arange(len(m["t"]) * 3).reshape(-1, 3),
                (w, S),
                val,
                depth=val[:, 0],
            )
            o, s_ = o[::-1], s_[::-1]
            k = s_ & (o[..., 0] > zb)
            zb[k] = o[..., 0][k]
            idm[k] = i
            u = o[k][:, 1:]
            row = (u[:, 1] if m["up"] else 1 - u[:, 1]) * m["N"]
            im = cv2.GaussianBlur(m["im"], (0, 0), 1.5)
            flat[k] = im[
                np.clip(row.astype(int), 0, m["N"] - 1),
                np.clip((u[:, 0] * m["N"]).astype(int), 0, m["N"] - 1),
            ]
        off = np.abs(r_.astype(int) - r_[4, 4]).sum(2) > 25
        print(
            "  ",
            name,
            "photograph and mesh cover each other",
            round(float((off & (idm >= 0)).sum() / (off | (idm >= 0)).sum()), 3),
        )
        for i, m in enumerate(MS):
            k = cv2.erode(((idm == i) & off).astype("u1"), np.ones((5, 5))).astype("f4")
            b = lambda x: cv2.GaussianBlur(x * k[..., None], (0, 0), sg * 7.5)
            li = (b(ph) + 2e-5) / (b(flat) + 2e-5)
            cf = cv2.GaussianBlur(k, (0, 0), sg * 4)
            for sgn in (1, -1):  # the far side is lit like the near one
                if sgn < 0 and name != "side":
                    continue
                p_, n_ = m["p"] * [sgn, 1, 1], m["nr"] * [sgn, 1, 1]
                xy = q_(p_).astype("f4")
                see = lambda im, how=cv2.INTER_LINEAR: np.concatenate(
                    [
                        cv2.remap(im.astype("f4"), q[:, :1], q[:, 1:], how).reshape(len(q), -1)
                        for q in np.array_split(xy, len(xy) // 30000 + 1)
                    ]
                )
                c = see(li)
                vis = (p_ @ e) > see(zb, cv2.INTER_NEAREST)[:, 0] - 1.0
                ww = np.clip(n_ @ e, 0, 1) ** 2 * vis * np.clip(see(cf)[:, 0] * 1.6 - 0.4, 0, 1)
                m["num"] += c * ww[:, None]
                m["den"] += ww
    from scipy.spatial import cKDTree

    skin_ = None
    for m in sorted(MS, key=lambda m: {"body": 0, "face": 1}.get(m["n"], 2)):
        l = m["num"] / np.maximum(m["den"], 1e-9)[:, None]
        w_ = st(0.05, 0.35, m["den"])
        md = np.median(l[w_ > 0.5], 0)
        l = np.clip(np.where(w_[:, None] > 0, l, md), md * 0.45, md * 2.0)
        t = m["t"]
        pp = m["p"]
        if "iv" in m:
            n_ = len(m["u"])
            a_ = np.zeros((n_, 3))
            b_ = np.zeros(n_)
            np.add.at(a_, m["iv"], l * w_[:, None])
            np.add.at(b_, m["iv"], w_)
            cnt = np.bincount(m["iv"], minlength=n_)
            l = spread(
                m["u"],
                m["iv"][t],
                np.where(b_[:, None] > 0, a_ / np.maximum(b_, 1e-9)[:, None], md),
                b_ / cnt,
            )[m["iv"]]
        else:
            l = spread(pp, t, l, w_)
        if m["n"] == "face":
            d_, j_ = cKDTree(skin_["p"]).query(pp)
            k_ = (1 - st(1.5, 6, d_))[:, None]
            l = l * (1 - k_) + skin_["l"][j_] * k_  # her neck goes with her shoulders where they meet
        if m["n"] == "body":
            skin_ = dict(p=pp, l=l, md=md)
        N = m["N"]
        uv = m["uv"] * N
        uv = np.c_[uv[:, 0], N - uv[:, 1] if m["up"] else uv[:, 1]]
        o, s_ = raster.draw(
            uv, np.arange(len(t) * 3).reshape(-1, 3), (N, N), l[t].reshape(-1, 3).astype("f4")
        )
        o, s_ = o[::-1], s_[::-1]
        ii = edt(~s_, return_indices=True)[1]
        o = o[ii[0], ii[1]]
        pf = m["fn"].replace("_r9.png", "_pure.png").replace("_c.png", "_pure.png")
        pure = LIN(cv2.imread(pf).astype("f4"))
        hd_ = (
            (
                lambda q: raster.draw(
                    uv, np.arange(len(t) * 3).reshape(-1, 3), (N, N), q[t].reshape(-1, 1).astype("f4")
                )[0][::-1].reshape(N, N)[ii[0], ii[1]][..., None]
            )((1 - st(83, 90, pp[:, 2])) * st(17, 20, np.abs(pp[:, 0])))
            if m["n"] == "body" and WHO in HANDC
            else None
        )
        pure = pure * (1 + (np.array(HANDC[WHO][::-1], "f4") - 1) * hd_) if hd_ is not None else pure
        if m["n"] == "body" and WHO in LEGC:
            lg_ = raster.draw(
                uv,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N, N),
                ((1 - st(64, 92, pp[:, 2])) * (1 - st(17, 19, np.abs(pp[:, 0])) * st(60, 66, pp[:, 2])))[t]
                .reshape(-1, 1)
                .astype("f4"),
            )[0][::-1].reshape(N, N)[ii[0], ii[1]][..., None]
            pure = pure * (1 + (np.array(LEGC[WHO][::-1], "f4") - 1) * lg_)
        if (
            m["n"] == "body" and WHO in ARMS
        ):  # her arms: a little less yellow, and the dark pits beneath the sleeves held to a soft shade
            hi_ = raster.draw(
                uv,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N, N),
                st(105, 114, pp[:, 2])[t].reshape(-1, 1).astype("f4"),
            )[0][::-1].reshape(N, N)[ii[0], ii[1]][..., None]
            ar = raster.draw(
                uv,
                np.arange(len(t) * 3).reshape(-1, 3),
                (N, N),
                (st(84, 90, pp[:, 2]) * (1 - st(131, 136, pp[:, 2])) * st(13, 15, np.abs(pp[:, 0])))[t]
                .reshape(-1, 1)
                .astype("f4"),
            )[0][::-1].reshape(N, N)[ii[0], ii[1]][..., None]
            mds = np.median(pure[(ar[..., 0] > 0.9) & s_], 0)
            q = pure.mean(-1, keepdims=True) / mds.mean()
            up = np.where(q < 0.75, 0.75 * (np.maximum(q, 1e-3) / 0.75) ** 0.35, q)
            hue = pure / np.maximum(pure.mean(-1, keepdims=True), 1e-4)
            hm = mds / mds.mean()
            kd = 1 - st(0.4, 0.8, q)
            pure = pure * (1 - ar) + ar * mds.mean() * up * (hue * (1 - kd) + hm * kd) * np.array(
                ARMS_NN.get((WHO, nn), ARMS[WHO])[::-1], "f4"
            ) * (1 - (1 - np.array([0.82, 0.88, 0.94], "f4")) * hi_ * (0.5 if (WHO, nn) in ARMS_NN else 1))
            print("   arms, dark lifted on", round(float(((q[..., 0] < 0.6) & (ar[..., 0] > 0.5)).mean()), 4))
        wn = s_.astype("f4")
        bb = lambda q: cv2.GaussianBlur(q * wn[..., None], (0, 0), N / 90)
        lo = bb(pure)
        g0 = (bb(m["im"]) + 1e-4) / (lo + 1e-4)
        al = (
            0.55
            + 0.7
            * st(
                0.02, 0.15, (lo / np.maximum(cv2.GaussianBlur(wn, (0, 0), N / 90), 1e-3)[..., None]).mean(-1)
            )[..., None]
        )  # Unreal answers a change in light colours by about half, in dark ones by more than all of it
        g_ = np.clip(g0 ** (1 - al) * np.maximum(o, 0.02) ** -al, 0.35 / skin_["md"], 2.2 / skin_["md"])
        if m["n"] == "face":
            kn_ = (cv2.resize(np.load(f"ward/{WHO}_neck.npy"), (N, N)) > 0.5) & s_
            lg = g_.mean(-1, keepdims=True)
            ch = g_ / lg
            cm = np.median(ch[kn_], 0)
            g_ = (
                np.clip(lg, *np.percentile(lg[kn_], [5, 95])) * cm * (ch / cm) ** 0.2
            )  # the neck too: unseen under the hair it ran to yellow, pass by pass
        if m["n"] != "face":
            lg = g_.mean(-1, keepdims=True)
            ch = g_ / lg
            cm = np.median(ch[s_], 0)
            g_ = (
                lg * cm * (ch / cm) ** (0.12 if m["n"] != "body" else 0.15 if WHO in ARMS else 0.35)
            )  # one cloth has one hue: light may differ from place to place, not colour (stains where hardly any was seen)
        if (
            m["n"] == "body" and WHO in ARMS
        ):  # skin in deep shade glows red in Unreal: its texture cooler there
            dk = (1 - st(0.50, 0.95, o.mean(-1) / max(np.median(o.mean(-1)[(ar[..., 0] > 0.9) & s_]), 1e-4)))[
                ..., None
            ] * ar
            g_ = g_ * np.array([1.45, 1.25, 0.9], "f4") ** dk
            print("   cooled on", round(float((dk > 0.5).mean()), 4))
        out = pure * g_
        if m["n"] == "face":
            kn = cv2.resize(np.load(f"ward/{WHO}_neck.npy"), (N, N))[ii[0], ii[1]][..., None]
            out = out * kn + m["im"] * (1 - kn)
        off_ = np.median((out / np.maximum(m["im"], 1e-4))[s_], 0)
        cv2.imwrite(m["fn"], np.clip(SRGB(out), 0, 255).astype("u1"))
        print(
            "toned",
            m["n"],
            "light",
            md.round(2),
            "gain",
            np.median(g_[s_], 0).round(2),
            "change",
            off_.round(2),
        )


if __name__ == "__main__":
    skin() if "skin" in sys.argv else tee() if "tee" in sys.argv else [
        tone(int(nn)) for nn in sys.argv[4:]
    ] if sys.argv[3] == "tone" else [again(int(nn)) for nn in sys.argv[4:]] if sys.argv[3] == "look" else [
        outfit(int(nn)) for nn in sys.argv[3:]
    ]
