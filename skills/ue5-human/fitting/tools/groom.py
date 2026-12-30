"""groom.py <work> <who> [style]: hair that grows from her scalp along the guide locks of hairstyles.py, coloured from her drawings. Writes hair/<who>_<style>.bin for hair_abc.cpp, _map.json, .npz for scalp.py and a quick look in hd/<who>_<style>_try.jpg."""

import sys

STYLE = sys.argv[3] if len(sys.argv) > 3 else "face"
sys.argv[3:] = ["face" if STYLE == "face" else "s" + STYLE[:2]]
from hairviews import *
import fitnative
from hairstyles import STYLES, LINE, slant

S = STYLES[W if STYLE == "face" else f"{W}_{STYLE}"]
K = S.get("k", 64)
N = int(os.environ.get("HAIRS") or S.get("n", 64000))
tt = np.linspace(0, 1, K)
FV = BV[o[1] : o[2]]
q = FV[np.abs(FV[:, 2] - eye) < 2]
eary = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()
ORI = np.array([0, eary, eye])
fn = np.cross(BV[BT[:, 1]] - BV[BT[:, 0]], BV[BT[:, 2]] - BV[BT[:, 0]])
BN = np.zeros_like(BV)
[np.add.at(BN, BT[:, i], fn) for i in range(3)]
BN = unit(BN)
for a, b in zip(o[:-1], o[1:]):
    if ((BV[a:b] - BV[a:b].mean(0)) * BN[a:b])[:, :2].sum() < 0:
        BN[a:b] *= -1
TR = cKDTree(BV) if fitnative.LIB is None else None


def out(p):
    d, i = fitnative.knn_pt(BV, p, 3) if fitnative.LIB is not None else TR.query(p, k=3, workers=-1)
    n = unit(BN[i].mean(1))
    return ((p[:, None] - BV[i]) * unit(BN[i].mean(1))[:, None]).sum(2).mean(1), n, d[:, 0]


# roots on the skull: the face mesh above her hairline
FT = BT[(BT >= o[1]).all(1) & (BT < o[2]).all(1)]
cen = BV[FT].mean(1) - ORI
ar = np.linalg.norm(np.cross(BV[FT[:, 1]] - BV[FT[:, 0]], BV[FT[:, 2]] - BV[FT[:, 0]]), axis=1)
nrm = unit(BN[FT].mean(1))
skull = ((nrm * unit(cen - [0, 1.5, 3]))[:].sum(1) > 0.35) & (
    np.hypot(cen[:, 0], cen[:, 1] - 1.5) < S.get("skull", 10.5)
)  # no ears, no inner surfaces
# the face mesh has sockets and a mouth inside: hair that starts there shoots out at the ears
_c = np.array([0, 1.5, 3.0])
_q = FV - ORI - _c
_r = np.linalg.norm(_q, axis=1)


def outer(p):
    q = p - _c
    near = cKDTree(unit(_q)).query(unit(q), k=600, workers=-1)[1]
    return np.linalg.norm(q, axis=1) > 0.72 * _r[near].max(1)


skull &= outer(cen)
line = np.array(S.get("line", LINE), float)
hl = lambda p: np.interp(np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - 1.0)), line[:, 0], line[:, 1])


def roots(n):
    pr = (
        ar
        * skull
        * (cen[:, 2] > hl(cen) - 0.6)
        * (1 + S.get("lowd", 0) * (cen[:, 2] < 3.2) * (cen[:, 1] < -0.5))
        * (1 + S.get("front", 0) * (np.abs(cen[:, 0]) < 4.5) * (cen[:, 1] > 6.5))
        * (1 + S.get("partd", 0) * np.exp(-(((cen[:, 0] - part(cen)) / 0.55) ** 2)) * (cen[:, 2] > hl(cen)))
    )
    f = rng.choice(len(FT), n * 2, p=pr / pr.sum())
    bc = rng.dirichlet([1, 1, 1], n * 2)
    p = (BV[FT[f]] * bc[..., None]).sum(1)
    h = p - ORI
    az = np.degrees(np.arctan2(np.abs(h[:, 0]), h[:, 1] - 1.0))
    wid = np.interp(az, [0, 50, 70, 80, 120], S.get("soft", [1.3, 1.4, 1.5, 0.9, 1.3]))
    up = (
        (
            h[:, 2]
            - hl(h)
            + gaussian_filter(rng.normal(0, 1, 720), 3)[
                np.degrees(np.arctan2(h[:, 0], h[:, 1])).astype(int) % 360 * 2
            ]
            * 0.4
            * S.get("jag", 1.0)
            + rng.normal(0, 0.22, len(p))
        )
        / wid
        / (slant(line, az) if S.get("slant") else 1)
    )
    keep = (rng.random(len(p)) < np.clip(up, 0, 1) ** S.get("dens", 1.6)) & (
        (np.abs(h[:, 0] - part(h)) > S.get("partw", 0) * (0.7 + 0.6 * rng.random(len(p))))
        | (h[:, 2] < S.get("partlow", 7))
        | (h[:, 1] < S.get("partback", -99))
    )
    return p[keep][:n], up[keep][:n]


part = lambda h: np.interp(h[:, 1], [-2, 10], S["part"][::-1])
R0, edge = roots(N)
N = len(R0)
h = R0 - ORI
side = np.where(
    h[:, 0]
    - part(h)
    + rng.normal(0, 1, N) * np.interp(h[:, 1], [4, 8], [0.7, S.get("mix", table("parting_blur")[W])])
    >= 0,
    1.0,
    -1.0,
)


def spline(P):
    if fitnative.LIB is not None:
        return fitnative.cubic_spline_resample(P, tt, dense=400)
    from scipy.interpolate import PchipInterpolator, CubicSpline

    P = np.array(P, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.5)]
    q = CubicSpline(d, P)(np.linspace(0, d[-1], 400))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(tt * s[-1], s, q[:, c]) for c in range(3)], 1)


G_ = [
    (g, n, spline(p))
    for g, (n, d) in enumerate((n, d) for n, d in S["groups"].items() if "n" not in d)
    for p in d["pts"]
]
gg = np.array([g for g, _, _ in G_])
GP = np.stack([p for *_, p in G_])
names = [n for n, d in S["groups"].items() if "n" not in d]
rh = np.stack([np.abs(h[:, 0] - part(h) * np.clip((h[:, 2] - 3) / 5, 0, 1)), h[:, 1], h[:, 2]], 1)
D = np.linalg.norm(rh[:, None] - GP[None, :, 0], axis=2)
D = D + 99.0 * np.stack(
    [
        np.zeros(N, bool)
        if not S["groups"][names[g_]].get("only")
        else side != S["groups"][names[g_]]["only"]
        for g_ in gg
    ],
    1,
)
grp = gg[np.argmin(D + (rng.normal(0, 0.55, (N, len(names)))[:, gg] if "up" not in names else 0), 1)]
if "fringe" in names:  # a fringe hair that starts far from every guide would loop on its way to one
    ok_ = ~(
        (grp == names.index("fringe"))
        & (np.where(gg[None] == names.index("fringe"), D, 99).min(1) > S.get("near", 2.6))
    )
    R0, edge, h, side, rh, D, grp = (q[ok_] for q in (R0, edge, h, side, rh, D, grp))
    N = len(R0)
    print("fringe hairs left out", (~ok_).sum())
if S.get(
    "locknear"
):  # nor a front lock's hair that starts over the forehead, far from every guide of it: it would stand out before the fringe
    g_ = names.index("lock")
    ok_ = ~((grp == g_) & (np.where(gg[None] == g_, D, 99).min(1) > S["locknear"]) & (h[:, 1] > 6))
    R0, edge, h, side, rh, D, grp = (q[ok_] for q in (R0, edge, h, side, rh, D, grp))
    N = len(R0)
    print("lock hairs left out", (~ok_).sum())
if S.get("earfree"):  # nothing of the hanging hair starts before the ear or runs over it
    ok_ = ~(np.array([n in ("chest", "over", "low") for n in names])[grp] & (rh[:, 1] > S["earfree"]))
    R0, edge, h, side, rh, D, grp = (q[ok_] for q in (R0, edge, h, side, rh, D, grp))
    N = len(R0)
D = np.where(gg[None] == grp[:, None], D, 1e3)
w = 1 / (D + 0.25) ** 3.2
k3 = np.sort(w, 1)[:, -4][:, None]
w = np.where(w >= k3, w - k3 * 0.98, 0)
w /= w.sum(1, keepdims=True)
Y = fitnative.strand_blend(w, GP) if fitnative.LIB is not None else np.einsum("ng,gkc->nkc", w, GP)
sp = np.array([S["groups"][names[g]]["sp"] for g in grp])
dec = 1 + (sp[:, 1:] - 1) * st(0.05, 0.45, tt)[None]
if "up" in names:  # gathered at the tie, loose again after it
    m = grp == names.index("up")
    tie = np.argmin(
        np.abs(
            fitnative.strand_blend(w[m], np.abs(GP[..., :1]))
            if fitnative.LIB is not None
            else np.einsum("ng,gkc->nkc", w[m], np.abs(GP[..., :1]))
        )[..., 0]
        + np.where((tt < 0.15) | (tt > 0.75), 99, 0)[None],
        1,
    ) / (K - 1)
    dec[m] = (
        np.clip(1 - (tt[None] / tie[:, None]) ** 1.5, 0, 1) * 0.88
        + 0.12
        + S.get("loose", 0.45) * st(0, 0.45, tt[None] - tie[:, None])
    )
zf = np.array([S["groups"][names[g]].get("zf", 1.0) for g in grp])
dec = np.stack([dec, dec, dec * (1 - (1 - zf[:, None]) * st(0.1, 0.6, tt)[None])], -1)
Y = Y + (rh - Y[:, 0])[:, None] * dec
Y[..., 0] *= side[:, None]
Y[..., 0] += (part(h) * np.clip((h[:, 2] - 3) / 5, 0, 1))[:, None] * (1 - st(0, 0.35, tt))[None]
Y += ORI
Y[:, 0] = R0
if "sweep" in S:
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep.py"), encoding="utf8").read())
if not S.get("braid") and "sweep" not in S:
    # over the parting the two sides fill the dip between them
    b_ = (
        np.exp(-(((h[:, 0] - part(h)) / 1.3) ** 2))
        * st(8.5, 10.0, h[:, 2])
        * (1 - st(7.5, 9.5, h[:, 1]))
        * (0.35 + 0.65 * rng.random(N))
    )
    Y[..., 2] += b_[:, None] * S.get("crown", 1.0) * (st(0, 0.035, tt) * (1 - st(0.12, 0.35, tt)))[None]
    # the back closed: those that hang behind her spread evenly from the middle outwards
    m = (Y[..., 2] - eye < -7) & (Y[..., 2] - eye > -15)
    has = m.any(1) & np.array([names[g] != "fringe" and not S["groups"][names[g]].get("front") for g in grp])
    lx = np.where(has, (np.abs(Y[..., 0]) * m).sum(1) / np.maximum(m.sum(1), 1), 0)
    ly = np.where(has, ((Y[..., 1] - eary) * m).sum(1) / np.maximum(m.sum(1), 1), 9)
    q = np.nonzero(has & (ly < S.get("behind", -4.0)))[0]
    if len(q) > 500:
        r_ = np.empty(len(q))
        r_[np.argsort(lx[q] + rng.normal(0, 0.5, len(q)))] = (np.arange(len(q)) + 0.5) / len(q)
        xm = np.percentile(lx[q], 97)
        dx = np.minimum(xm * r_**0.9 - lx[q], 0)
        Y[q, :, 0] += side[q][:, None] * dx[:, None] * (1 - st(-6, 5, Y[q][..., 2] - eye))
        print("behind her", len(q), "out to", xm.round(1))


# locks: strands lean towards the middle of their own lock, more towards the end
def locks(Y, n, s, first=0.0):
    seed = rng.choice(len(Y), n, replace=False)
    key = np.concatenate(
        [
            Y[:, 0] * 0.7,
            Y[:, K // 2] * 0.8,
            (
                side
                * np.interp(h[:, 1], [4, 8], [3.0 if S.get("partlow", 7) < 0 else 0.4, 3])
                * np.array([names[g] != "fringe" for g in grp])
            )[:, None]
            + grp[:, None] * 20,
        ],
        1,
    )
    j = cKDTree(key[seed]).query(key + rng.normal(0, 0.10, key.shape))[1]
    c = Y[seed][j]
    a = (first * st(0.0, 0.10, tt) + (1 - first) * st(0.04, 0.5, tt)) * s * np.ones((len(Y), 1))
    a = a * lean[:, None]
    return Y + (c - Y) * a[..., None], j


def braids():
    """two plaits: each hair runs over the skull to where it joins, then lies in one of the three ropes; path: x, y, z of the plait's middle, then which way it faces, then its half width"""
    B_ = S["braid"]
    from scipy.interpolate import CubicSpline

    q = np.array(B_["path"], float)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]
    us = np.arange(0, u[-1], 0.1)
    c = CubicSpline(u, q[:, :3])(us)
    f = unit(np.stack([np.interp(us, u, q[:, i]) for i in (3, 4, 5)], 1))
    r = np.interp(us, u, q[:, 6])
    f = gaussian_filter(f, (8, 0))
    for _ in range(12):  # clear of skin and cloth
        d, _n, _d = out(c + ORI)
        m = gaussian_filter(np.clip(r * 0.75 - d, 0, 2) * (np.abs(d) < 6), 6, mode="nearest")
        c = c + f * m[:, None]
    c = gaussian_filter(c, (6, 0), mode="nearest")
    us = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    tg = unit(np.gradient(c, axis=0))
    f = unit(f - (f * tg).sum(1, keepdims=True) * tg)
    lat = np.cross(tg, f)
    L_ = us[-1]
    tie = B_["tie"] * L_
    a = np.stack([rh[:, 0], h[:, 1], h[:, 2]], 1)
    join = np.clip(np.interp(a[:, 2] * 0.6 - a[:, 1] * 0.25 + rng.normal(0, 0.8, N), *B_["join"]), 0, 99)
    rope = rng.integers(0, 3, N)
    th = rng.uniform(0, 6.28, N)
    ra = np.sqrt(rng.random(N))
    end = L_ * (1 - B_.get("ragged", 0.10) * rng.beta(1.6, 1.6, N) * (0.12 + 0.88 * ra**2))
    at_ = lambda x, s: np.stack([np.interp(s, us, x[:, i]) for i in range(3)], -1)
    ck_ = rng.integers(0, B_.get("tailocks", 14), N)
    TAIL = (rng.uniform(0, 6.28, 99)[ck_], np.sqrt(rng.random(99))[ck_])
    end = (
        L_ - (L_ - end) * 0.5 - (L_ * 0.16 * rng.random(99)[ck_]) * (end > tie)
    )  # below the band the hair falls apart into locks of their own length

    def plait(s):
        w_ = np.interp(s, us, r)
        ph = 6.283 * (s / B_["pitch"] + rope[:, None] / 3)
        k = 1 - st(tie - 1.6, tie, s) * (1 - st(tie, tie + 1.2, s) * 0)
        lo = st(tie + 0.2, tie + 4, s)
        rad = w_ * 0.50 * (1 - 0.5 * st(tie - 1.5, tie, s)) * (1 - lo) + lo * w_ * (
            B_.get("tuft", (0.9, 0.3))[0] - B_.get("tuft", (0.9, 0.3))[1] * st(tie + 3, L_, s)
        )
        x_ = w_ * 0.56 * np.sin(ph) * k + rad * (ra * np.cos(th))[:, None] * (1.12 - 0.0 * k)
        y_ = w_ * 0.36 * np.sin(2 * ph) * k + rad * (ra * np.sin(th))[:, None] * 0.85
        e_ = np.clip(np.hypot(ra * np.cos(th), ra * np.sin(th)), 0, 1)[:, None]
        x_, y_ = (
            lambda c_, s_, q_: (
                x_ * (1 - lo) + lo * (w_ * (0.62 * np.cos(c_) * s_ * (1 + 0.35 * q_)) + 0.34 * x_),
                y_ * (1 - lo) + lo * (w_ * (0.55 * np.sin(c_) * s_ * (1 + 0.35 * q_)) + 0.34 * y_),
            )
        )(TAIL[0][:, None], TAIL[1][:, None], st(tie + 2, L_, s))
        plait.shade = (
            np.clip(0.45 + 1.5 * np.abs(y_) / np.maximum(w_, 0.3), 0.3, 1.5)
            * (1.3 - 0.95 * (e_ * np.abs(np.cos(th))[:, None]) ** 1.6)
        ) * (1 - lo) + 1.15 * lo
        return at_(c, s) + at_(lat, s) * x_[..., None] + at_(f, s) * y_[..., None]

    o0 = np.array([0, -0.5, 1.0])
    s0 = join[:, None]
    p1 = plait(s0)[:, 0]
    d0, d1 = a - o0, p1 - o0
    l0, l1_ = np.linalg.norm(d0, axis=1), np.linalg.norm(d1, axis=1)
    e0, e1 = unit(d0), unit(d1)
    an = np.arccos(np.clip((e0 * e1).sum(1), -1, 1))
    hd_ = an * (l0 + l1_) / 2 + 0.5
    tot = hd_ + end - join
    s = tt[None] * tot[:, None]
    t = np.clip(s / hd_[:, None], 0, 1)
    sn = np.maximum(np.sin(an), 1e-3)[:, None]
    g_ = (np.sin((1 - t) * an[:, None]) / sn)[..., None] * e0[:, None] + (np.sin(t * an[:, None]) / sn)[
        ..., None
    ] * e1[:, None]
    lr = (
        l0[:, None] * (1 - t)
        + l1_[:, None] * t
        + B_["rise"]
        * (0.4 * np.sin(np.pi * t) ** 1.4 * st(1, 9, hd_)[:, None] + 0.6 * st(0, 1.4, s) * (1 - t))
    )
    A_ = o0 + g_ * lr[..., None]
    if "lie" in B_:  # on the way to the plait the hair lies on the skull, not on a ball round it
        hi = B_["lie"][0] + B_["lie"][1] * rng.random(N)[:, None]
        q_ = np.concatenate([A_[..., :1] * side[:, None, None], A_[..., 1:]], -1)
        for _ in range(4):
            hh, nn_, dd_ = out((q_ + ORI).reshape(-1, 3))
            dn = np.clip(hh.reshape(N, K) - hi, 0, 3) * (1 - st(0.72, 1.0, t)) * (dd_.reshape(N, K) < 4)
            dn = gaussian_filter(dn, (0, 3))
            q_ = q_ - gaussian_filter(nn_.reshape(N, K, 3), (0, 3, 0)) * dn[..., None] * 0.8
        print(
            "laid down by",
            (
                np.linalg.norm(
                    q_ - np.concatenate([A_[..., :1] * side[:, None, None], A_[..., 1:]], -1), axis=2
                )
                * (t < 1)
            )
            .max(1)
            .mean()
            .round(2),
        )
        A_ = np.concatenate([q_[..., :1] * side[:, None, None], q_[..., 1:]], -1)
    Bp = plait(np.clip(join[:, None] + s - hd_[:, None], 0, L_))
    m = st(-0.8, 0.8, s - hd_[:, None])[..., None]
    Q = A_ * (1 - m) + Bp * m
    Q[..., 0] *= side[:, None]
    Bp[..., 0] *= side[:, None]
    json.dump(
        [
            [float(v) for v in at_(c, np.array([tie]))[0] + ORI],
            [float(v) for v in at_(tg, np.array([tie]))[0]],
            float(np.interp(tie, us, r)),
        ],
        open(f"hair/{W}_{STYLE}_band.json", "w"),
    )
    plait(np.clip(join[:, None] + s - hd_[:, None], 0, L_))
    global ROPE
    ROPE = 1 + (plait.shade - 1) * m[..., 0]
    return Q + ORI, Bp + ORI, m


def noise(n, sm, amp):
    return (
        np.stack(
            [gaussian_filter(rng.normal(0, 1, (n, K)), (0, sm)) * np.sqrt(sm * 3.5) for _ in range(3)], -1
        )
        * amp
    )


BR = S.get("braid")
Y, YB_, mb = braids() if BR else (Y, None, None)
Y[:, 0] = R0
dep = rng.random(N) ** 1.6
axis = np.stack([Y[..., 0] * 0, np.full(Y.shape[:2], eary - 1.0), np.clip(Y[..., 2], 0, eye + 3)], -1)
outw = unit(Y - axis)
Y -= outw * (dep[:, None] * S["thick"] * st(0, 0.25, tt)[None])[..., None]
lean = np.array([S["groups"][names[g]].get("lean", 1.0) for g in grp])
n1 = S.get("nlocks", 700)
loose = (
    np.where((grp == names.index("up"))[:, None], st(0.58, 0.74, tt)[None], 1.0)
    if "comb" in S and "sweep" in S
    else np.ones((1, K))
)  # comb: what is drawn back lies smooth and unwaved as far as the tie
if "comb" in S:
    Yc_ = Y.copy()
    Yc_ = Yc_ + (locks(Y, 900, S["comb"])[0] - Yc_)
Yi_ = Y.copy()
Y, l1 = locks(Y, n1, S["clump"])
inner = (rng.random(len(Y)) < S.get("inner", 0)) & (grp != names.index("up") if "up" in names else True)
Y[inner] = Yi_[inner] + (Y[inner] - Yi_[inner]) * 0.25
Y = Yc_ + (Y - Yc_) * loose[..., None] if "comb" in S else Y
am, wl = S["wave"]
LEN = np.linalg.norm(np.diff(Y, axis=1), axis=2).sum(1)
sl = np.linspace(0, 1, K)[None] * LEN[:, None]


def wavy(
    Y, l1
):  # loose hair in waves that neighbouring locks share: S['waves'] = how far, how long, how much each lock goes its own way (0 to 1), light on the ridges, dark between the locks. A wave of its own for every lock makes them cross and mat
    am_, wl_, own_ = S["waves"][:3]
    r_ = np.random.default_rng(31)
    L_ = n1 + 99
    f_ = np.where(np.arange(L_) < n1, 1 + own_ * 0.25 * r_.uniform(-1, 1, L_), 1)
    c = np.stack(
        [
            np.bincount(l1, Y[:, int(K * 0.75), i] - ORI[i], minlength=L_)
            / np.maximum(np.bincount(l1, minlength=L_), 1)
            for i in (0, 1)
        ],
        1,
    )
    a = np.arctan2(c[:, 0], -c[:, 1])
    p_ = 1.3 * np.sin(2 * a + 0.8) + 0.8 * np.sin(5 * a + 2.0) + own_ * r_.uniform(-3.14, 3.14, L_)
    return (eye - Y[..., 2]) * 6.283 / wl_ * f_[l1][:, None] + p_[l1][:, None]


if "waves" in S:
    th_ = wavy(Y, l1)
    a_ = (
        S["waves"][0]
        * st(3, 11, sl)
        * loose
        * rng.uniform(0.75, 1.2, n1)[l1][:, None]
        * np.where(inner, 0.3, 1)[:, None]
    )[..., None]
    Y = (
        Y
        + (
            np.cross(unit(np.gradient(Y, axis=1)), outw) * np.sin(th_)[..., None]
            + outw * 0.45 * np.cos(th_)[..., None]
        )
        * a_
    )
    Y[inner] -= (
        outw[inner] * (1.0 * st(3, 9, sl[inner]))[..., None]
    )  # inner: hairs beneath, closed and darker, so that the gaps between the locks show hair and not her neck
else:
    ph = rng.uniform(0, 6.28, (n1, 3))
    fr = rng.uniform(0.75, 1.3, (n1, 3))
    lam = rng.uniform(0.5, 1.4, (n1, 3))
    Y += (
        (np.sin(sl[..., None] * 6.28 / wl * fr[l1][:, None] + ph[l1][:, None]) * lam[l1][:, None])
        * am
        * (st(3, 11, sl) * (1 + 0.6 * st(10, 24, sl)) * loose)[..., None]
        * [1, 1, 0.15]
    )
Y += noise(n1, 9, 0.30 * S["clump"] * 2 * am**0.35)[l1] * (st(0.1, 0.6, tt)[None] * loose)[..., None]
if S.get("lift"):  # broad locks over the crown, each lifted and waved a little differently
    m_ = np.array([n == "up" for n in names])[grp]
    q_ = np.c_[Y[:, 0] * [1, 0.75, 0.9], Y[:, K // 4] * 0.6]
    sd = rng.choice(np.nonzero(m_)[0], 46, replace=False)
    j_ = cKDTree(q_[sd]).query(q_ + rng.normal(0, 0.12, q_.shape))[1]
    a_ = rng.uniform(-0.35, 1, 46)[j_] * m_ * S["lift"]
    tn = np.cross(unit(np.gradient(Y, axis=1)), outw)
    Y += (
        outw * a_[:, None, None]
        + tn
        * (
            np.sin(sl / S.get("liftwave", 6.0) * 6.28 + rng.uniform(0, 6.28, 46)[j_][:, None])
            * rng.uniform(0.15, 0.6, 46)[j_][:, None]
            * m_[:, None]
            * S["lift"]
        )[..., None]
    ) * (st(1.2, 5.0, sl) * (1 - st(0.30, 0.46, tt))[None])[..., None]
Yb_ = Y.copy()
Y, l2 = locks(Y, 9000, 0.62, 0.15)
l2 = l2 + 9000 * inner
w_ = (S.get("free", 0) * (1 - st(0.8, 2.4, edge)))[:, None, None] * (1 - 0.6 * st(0.1, 0.5, tt))[
    None, :, None
]
Y = Y * (1 - w_) + Yb_ * w_
Y += noise(N, 5, S["rough"] * 0.55) * st(0, 0.3, tt)[None, :, None]
fly = rng.random(N) < S["fly"]
Y[fly] += (
    noise(fly.sum(), 12, 0.45) * st(0, 0.6, tt)[None, :, None]
    + outw[fly] * (rng.random(fly.sum()) ** 2 * 0.9)[:, None, None] * st(0.05, 0.4, tt)[None, :, None]
)
baby = (
    (edge < 0.9) & (rng.random(N) < 0.45) & (np.array([n != "fringe" for n in names])[grp])
)  # fine short hairs along the hairline
if S.get("cross"):
    a_ = (baby | ((edge < 1.4) & (rng.random(N) < 0.25))) & (LEN > 4)
    tn = np.cross(unit(np.gradient(Y, axis=1)), outw)
    Y[a_] += (
        tn[a_]
        * (rng.normal(0, S["cross"], a_.sum())[:, None] * np.minimum(sl[a_], 3.5) * (1 - st(3.5, 9, sl[a_])))[
            ..., None
        ]
    )  # and they do not all lie in the locks' direction
# lengths: no straight cut
cut = (
    np.array([S["groups"][names[g]].get("even", 1.0) for g in grp])
    * np.where(
        np.array([S["groups"][names[g]].get("ragged", 0) for g in grp]) > 0.5,
        rng.beta(1.2, 1.6, N),
        rng.beta(1.1, 3.2, N),
    )
    * np.array([S["groups"][names[g]].get("ragged", 0.34) for g in grp])
    * (0.6 + 0.8 * rng.random(n1)[l1])
)
cut = np.where(baby, 1 - rng.uniform(2.0, 7.0, N) / np.maximum(LEN, 8), cut)


def trim(Y, cut):
    t = tt[None] * (1 - cut[:, None]) * (K - 1)
    a = np.clip(t.astype(int), 0, K - 2)
    f_ = (t - a)[..., None]
    ii = np.arange(len(Y))[:, None]
    return Y[ii, a] * (1 - f_) + Y[ii, a + 1] * f_


Y = trim(Y, cut)
LEN = LEN * (1 - cut)
for g, n in enumerate(names):  # locks that end in points
    p_ = S["groups"][n].get("point")
    if not p_:
        continue
    ids = np.nonzero(grp == g)[0]
    bun = (l1[ids] % p_[0]) * 2 + (Y[ids, K // 2, 0] > ORI[0])
    for b in np.unique(bun):
        i = ids[bun == b]
        z = Y[i][..., 2] - ORI[2]
        zb = np.arange(-26, 14, 1.0)
        w_ = [np.abs(z - q) < 1 for q in zb]
        k_ = [w.sum() > 20 for w in w_]
        if sum(k_) < 3:
            continue
        for a_ in (0, 1):
            c_ = np.interp(
                z, zb[k_], gaussian_filter([np.median(Y[i][..., a_][w]) for w, o in zip(w_, k_) if o], 2.0)
            )
            Y[i, :, a_] = c_ + (Y[i][..., a_] - c_) * (
                1 - p_[1] * (0.55 * st(0, 7, 3 - z) + 0.45 * st(6, 20, -z))
            )
if "fringe" in names:
    m = (grp == names.index("fringe")) & (np.abs(Y[:, K // 2, 0]) < 2.2)
    Y[m, :, 0] += (
        rng.normal(0, 0.55, m.sum())[:, None] * st(0.05, 0.5, tt)[None]
    )  # no gap down the middle of a fringe
if "wisps" in S["groups"]:
    P3 = []
    j3 = []
    for i, (x0, x1, lo, n_, wd) in enumerate(S["groups"]["wisps"]["pts"]):
        r = np.c_[
            x0 + rng.normal(0, 0.35 + wd, n_), 9.3 + rng.normal(0, 0.5, n_), 9.4 + rng.normal(0, 0.35, n_)
        ]
        e = np.c_[
            x1 + rng.normal(0, wd, n_),
            np.full(n_, 13.0 - abs(x1) * 0.28 - 0.02 * x1 * x1 + 0.9 * max(abs(x1) - 2.5, 0) * 0.4),
            lo
            + (
                rng.beta(1.1, 2.2, n_) * 3.2
                if S["groups"]["wisps"].get("out")
                else np.abs(rng.normal(0, 0.9, n_))
            ),
        ]
        m = np.c_[
            (x0 + (x1 - x0) * (0.72 if S["groups"]["wisps"].get("out") else 0.45))
            + rng.normal(0, wd * 1.1, n_),
            13.4 - 0.05 * x1**2 + rng.normal(0, 0.25, n_),
            6.6 + rng.normal(0, 0.3, n_),
        ]
        u = tt[None, :, None]
        ob = S["groups"]["wisps"].get("out", 0)
        t2 = np.stack(
            [
                r,
                r + [0, 1.6 + 0.5 * ob, 0.9],
                m + [0, ob, 0],
                (m + e) / 2 + [0, 0.5 + ob, 0],
                e + [0, 0.45 * ob, 0],
            ],
            1,
        )
        from scipy.interpolate import CubicSpline

        c = CubicSpline(np.array([0, 0.2, 0.5, 0.75, 1]), t2, axis=1)(tt)
        c += np.sin(tt * 5 + rng.uniform(0, 6))[None, :, None] * [0.10, 0, 0]
        q = c.mean(0)[None]
        c = c + (q - c) * ((S["groups"]["wisps"].get("tip", 0.45) if ob else 0.30) * st(0.3, 1, tt))[
            None, :, None
        ] * [1, 1, 0]
        P3.append(c + noise(n_, 6, 0.05) * tt[None, :, None])
        j3 += [n1 + i] * n_
    P3 = np.concatenate(P3) + ORI
    Y = np.concatenate([Y, P3])
    l1 = np.r_[l1, j3]
    l2 = np.r_[l2, rng.integers(0, 9000, len(P3))]
    LEN = np.r_[LEN, np.full(len(P3), 9.0)]
    baby = np.r_[baby, np.zeros(len(P3), bool)]
    fly = np.r_[fly, np.zeros(len(P3), bool)]
    edge = np.r_[edge, np.ones(len(P3))]
    dep = np.r_[dep, np.zeros(len(P3))]
    grp = np.r_[grp, np.full(len(P3), 99)]
if "knot" in S:  # the hair gathered at the back twisted into a small knot
    k_ = S["knot"]
    n_ = k_["n"]
    ph0 = rng.uniform(0, 6.28, n_)
    th0 = rng.uniform(0, 6.28, n_)
    rr = (k_["r"] * np.sqrt(rng.random(n_)))[:, None] * (1 - 0.75 * np.abs(2 * tt - 1)[None] ** 5)
    sp_ = (tt[None] - 0.5) * rng.uniform(2.6, 5.5, n_)[:, None]
    f_ = ph0[:, None] + sp_
    q_ = th0[:, None] + sp_ * 1.6
    wb = 1 + 0.16 * np.sin(3 * f_ + 1.0) + 0.10 * np.sin(5 * f_)
    e1, e2 = np.array(k_["up"], float), np.array([1.0, 0, 0])
    nb = unit(np.cross(e1, e2))
    R_ = k_["R"] * wb + rr * np.cos(q_)
    P4 = (
        ORI
        + np.array(k_["c"], float)
        + (R_ * np.cos(f_) * 1.12)[..., None] * unit(e1)
        + (R_ * np.sin(f_))[..., None] * e2
        + (rr * np.sin(q_) * np.sign(nb[1]) * -1)[..., None] * nb
        + noise(n_, 7, 0.06)
    )
    Y = np.concatenate([Y, P4])
    l1 = np.r_[l1, n1 + rng.integers(0, 40, n_)]
    l2 = np.r_[l2, rng.integers(0, 9000, n_)]
    LEN = np.r_[LEN, np.linalg.norm(np.diff(P4, axis=1), axis=2).sum(1)]
    z_ = np.zeros(n_, bool)
    baby = np.r_[baby, z_]
    fly = np.r_[fly, z_]
    edge = np.r_[edge, np.ones(n_)]
    dep = np.r_[dep, np.zeros(n_)]
    grp = np.r_[grp, np.full(n_, 99)]
if (
    "temple" in S
):  # fine short hairs that leave the edge at the temples and curve down over the skin: how many, from and to which angle, shortest and longest
    n_, a0, a1, s0, s1 = S["temple"]
    az_ = np.degrees(np.arctan2(np.abs(h[:, 0]), h[:, 1] - 1.0))
    c_ = np.nonzero((edge[: len(h)] < 1.0) & (az_ > a0) & (az_ < a1))[0]
    i_ = rng.choice(c_, n_)
    own = unit(Y[i_, 8] - Y[i_, 0])
    wv = st(a0, a1, az_[i_])[:, None]
    d0 = unit(
        own * (0.55 - 0.25 * wv) + np.array([0, 0.12, -1.0]) * (0.6 + 0.5 * wv) + rng.normal(0, 0.14, (n_, 3))
    )
    d1 = unit(own * 0.35 + [0, -0.12, -0.9] + rng.normal(0, 0.14, (n_, 3)))
    ln = s0 + (s1 - s0) * rng.random(n_) ** 1.6 * (0.55 + 0.45 * wv[:, 0])
    q_ = [R0[i_]]
    for k in range(1, K):
        q_.append(q_[-1] + unit(d0 * (1 - tt[k]) + d1 * tt[k]) * (ln / (K - 1))[:, None])
    Q = np.stack(q_, 1)
    for _ in range(6):
        h_, nq, _d = out(Q.reshape(-1, 3))
        Q += (nq * np.clip(0.06 + 0.10 * np.tile(tt, n_) - h_, -0.5, 0.5)[:, None]).reshape(Q.shape)
        Q[:, 1:-1] = gaussian_filter(Q, (0, 1.5, 0))[:, 1:-1]
    Y = np.concatenate([Y, Q])
    l1 = np.r_[l1, n1 + rng.integers(0, 40, n_)]
    l2 = np.r_[l2, rng.integers(0, 9000, n_)]
    LEN = np.r_[LEN, ln]
    o_ = np.ones(n_, bool)
    baby = np.r_[baby, ~o_]
    fly = np.r_[fly, o_]
    edge = np.r_[edge, np.ones(n_) * 3]
    dep = np.r_[dep, np.zeros(n_)]
    grp = np.r_[grp, np.full(n_, 99)]
    if BR:
        mb = np.concatenate([mb, np.zeros((n_, K, 1))])
        YB_ = np.concatenate([YB_, Q])
        ROPE = np.concatenate([ROPE, np.ones((n_, K))])
if (
    "side_" in S
):  # a few short hairs down in front of the ear: root and tip as y (forward of the ear's middle) and height from the eyes
    n_, rt, tp = S["side_"]
    Q = []
    for sg in (-1, 1):
        u = tt[None]
        a_ = rng.random(n_)
        y = (rt[0][0] + (rt[1][0] - rt[0][0]) * a_)[:, None]
        z = (rt[0][1] + (rt[1][1] - rt[0][1]) * a_ + rng.normal(0, 0.25, n_))[:, None]
        L_ = rng.uniform(0.45, 1.1, n_)[:, None]
        bow = rng.normal(0.25, 0.3, n_)[:, None]
        yy = (
            y
            + (tp[0] - y + rng.normal(0, 0.35, (n_, 1))) * u * L_
            - bow * np.sin(np.pi * u) * 0.7
            + bow * 0.6 * u**3
        )
        zz = z + (tp[1] - z) * u * L_
        Q.append(np.stack([np.full(yy.shape, sg * 7.3), yy, zz], -1) + ORI)
    Q = np.concatenate(Q)
    for _ in range(10):
        h_, n1_, _d = out(Q.reshape(-1, 3))
        Q[..., 0] += (
            np.sign(Q[..., 0] - ORI[0])
            * np.clip((0.03 + 0.10 * tt[None] * np.ones((len(Q), 1))) - h_.reshape(Q.shape[:2]), -0.6, 0.6)
            / np.maximum(np.abs(n1_[:, 0]).reshape(Q.shape[:2]), 0.5)
        )
    Q[..., 1:] = gaussian_filter(Q[..., 1:], (0, 2, 0))
    Q[..., 0] = gaussian_filter(Q[..., 0], (0, 2))
    n_ = len(Q)
    Y = np.concatenate([Y, Q])
    l1 = np.r_[l1, n1 + rng.integers(0, 40, n_)]
    l2 = np.r_[l2, rng.integers(0, 9000, n_)]
    LEN = np.r_[LEN, np.linalg.norm(np.diff(Q, axis=1), axis=2).sum(1)]
    o_ = np.ones(n_, bool)
    baby = np.r_[baby, ~o_]
    fly = np.r_[fly, o_]
    edge = np.r_[edge, np.ones(n_) * 3]
    dep = np.r_[dep, np.zeros(n_)]
    grp = np.r_[grp, np.full(n_, 99)]
    if BR:
        mb = np.concatenate([mb, np.zeros((n_, K, 1))])
        YB_ = np.concatenate([YB_, Q])
        ROPE = np.concatenate([ROPE, np.ones((n_, K))])
if "wrap" in S:  # a lock wound round the tie: how many hairs, half its width, half its height
    n_, wx, wz = S["wrap"]
    T_ = np.array(S["sweep"]["tie"])
    u = (2 * tt[None] - 1) * 1.75
    e_ = rng.uniform(-1, 1, n_)[:, None]
    r_ = 1 + 0.10 * rng.random(n_)[:, None] - 0.18 * np.abs(e_) ** 3
    Q = (
        np.stack(
            [
                wx * np.sin(u) * r_,
                T_[1] + 0.35 - wx * 0.55 * np.cos(u) * r_,
                T_[2] - 0.35 + wz * e_ + 0.12 * np.sin(u + 0.6),
            ],
            -1,
        )
        + ORI
        + noise(n_, 9, 0.03)
    )
    Y = np.concatenate([Y, Q])
    l1 = np.r_[l1, n1 + rng.integers(0, 40, n_)]
    l2 = np.r_[l2, rng.integers(0, 9000, n_)]
    LEN = np.r_[LEN, np.full(n_, wx * 3.5)]
    o_ = np.zeros(n_, bool)
    baby = np.r_[baby, o_]
    fly = np.r_[fly, o_]
    edge = np.r_[edge, np.ones(n_) * 3]
    dep = np.r_[dep, np.zeros(n_)]
    grp = np.r_[grp, np.full(n_, 99)]
N = len(Y)


# the outline as drawn: per row the widest place in the front view, the hindmost in the side view, the highest over the crown
def edge_(a):  # the outermost place that is still closed hair, not single strands
    h_, e_ = np.histogram(a, np.arange(0, max(a.max(), 7) + 6, 6.0))
    k_ = np.nonzero(h_ >= max(10, 0.12 * np.median(h_[h_ > 0])))[0]
    return e_[k_[-1] + 1] if len(k_) else 0


def ring(Y, v, c0, main, right, up, only=None, sx=None):
    """her outline seen by one camera, laid on the drawn one: around the head by angle, below the middle of it by row. right, up: which of x, y, z they are; returns how far each point moves out (1 = stays)"""
    hv = (v["dh"] < 0) & ~v["bottom"]
    cx, cy = v["cam"][0](c0[None])[0][0]
    sx = sx or np.sign(v["cam"][0](c0[None] + np.eye(3)[right])[0][0, 0] - cx)
    q = v["cam"][0](Y.reshape(-1, 3))[0]
    a, b = (q[:, 0] - cx) * sx, cy - q[:, 1]
    M = np.repeat(main, K)
    yy, xx = np.nonzero(hv)
    da, db = (xx - cx) * sx, cy - yy
    F = np.ones(len(q))
    an = np.linspace(0, np.pi, 61)
    th, td = np.arctan2(b, a), np.arctan2(db, da)
    r, rd = np.hypot(a, b), np.hypot(da, db)
    f = np.full(61, np.nan)
    if fitnative.LIB is not None:
        f = fitnative.window_percentile(td, rd, np.ones(len(td), bool), an, 0.02, 20, 99.7) / np.maximum(
            fitnative.window_edge(th, r, M & (b >= -5), an, 0.035, 80), 1
        )
    else:
        for i, t in enumerate(an):
            m = M & (np.abs(th - t) < 0.035) & (b >= -5)
            d = np.abs(td - t) < 0.02
            if m.sum() > 80 and d.sum() > 20:
                f[i] = np.percentile(rd[d], 99.7) / max(edge_(r[m]), 1)
    ok = np.isfinite(f)
    ok &= np.ones(61, bool) if only is None else only(an)
    if ok.sum() < 8:
        return F.reshape(N, K), th
    fu = gaussian_filter(np.interp(an, an[ok], np.clip(f[ok], 0.75, 1.3)), 1.6, mode="nearest")
    top = b >= 0
    F[top] = np.interp(th[top], an, fu)
    rows = np.arange(0, 1000, 12)
    rep = []
    for sg in (1, -1):
        if only is not None and sg == 1:
            continue
        g = np.full(len(rows), np.nan)
        if fitnative.LIB is not None:
            g = fitnative.window_percentile(-db, da * sg, da * sg > 0, rows, 4, 20, 99.7) / np.maximum(
                fitnative.window_edge(-b, a * sg, M & (a * sg > 0), rows, 7, 60), 1
            )
        else:
            for i, w in enumerate(rows):
                m = M & (np.abs(-b - w) < 7) & (a * sg > 0)
                d = (np.abs(-db - w) < 4) & (da * sg > 0)
                if m.sum() > 60 and d.sum() > 20:
                    g[i] = np.percentile(da[d] * sg, 99.7) / max(edge_(a[m] * sg), 1)
        k = np.isfinite(g)
        if k.sum() < 4:
            continue
        g[0] = fu[0 if sg > 0 else -1]
        k[0] = True
        g = np.where(k, np.clip(g, 0.7, 1.3), np.nan)
        g = gaussian_filter(np.interp(rows, rows[k], g[k]), 2.5, mode="nearest")
        m = (b < 0) & (a * sg > 0)
        F[m] = np.interp(-b[m], rows, g)
        rep.append((g.min().round(2), g.max().round(2)))
    print("outline", v["name"], "above", fu.min().round(2), fu.max().round(2), "below", rep)
    return F.reshape(N, K), th


def fit(Y):
    lim = S.get("side", 0.95)
    frg = np.array([n.startswith("fringe") for n in names] + [False] * (100 - len(names)))[np.minimum(grp, 99)][:, None]
    if not (S.get("fit", True) and not BR):
        return Y
    main = ~fly & ~baby & (grp != 99)
    c0 = ORI + [0, 3, 1.5]
    F, _ = ring(Y, VIEWS[0], c0, main, 0, 2)
    keep = st(0, 0.12, tt)[None]
    if "up" in names:
        F = np.where(
            (np.abs(Y[..., 2] - eye + 1) < 3.5) & ("lock" not in names),
            np.minimum(F, 1.0),
            F,
        )
    if S.get("evenfit"):
        F = gaussian_filter(
            F, (0, S["evenfit"]), mode="nearest"
        )  # the outline above and below her eyes is laid on in two ways: no step between them
    w = st(0.5, 3.5, np.hypot(Y[..., 0], np.maximum(Y[..., 2] - c0[2], 0))) * keep
    Y[..., 0] *= 1 + (F - 1) * w
    hi = np.maximum(Y[..., 2] - c0[2], 0)
    Y[..., 2] += hi * (F - 1) * w * np.where(frg, st(4, 8, hi), 1)  # a fringe keeps its straight edge
    c0 = ORI + [0, 0, 1.5]
    F, th = ring(Y, VIEWS[2], c0, main, 1, 2, lambda a: a > lim)
    F = 1 + (F - 1) * st(lim - 0.2, lim + 0.2, np.abs(th).reshape(N, K)) * (~frg)
    d = Y - c0
    w = st(1.5, 6, np.hypot(np.minimum(d[..., 1], 0), np.maximum(d[..., 2], 0))) * keep
    Y[..., 1] += d[..., 1] * (F - 1) * w
    Y[..., 2] += np.maximum(d[..., 2], 0) * (F - 1) * w
    # three-quarter view, on both sides of her alike: only what makes the outline there
    if not S.get("three"):
        return Y
    v = VIEWS[1]
    c0 = ORI + [0, 1.5, 1.5]
    rt = np.array(v["cam"][2]) * [1, 1, 0]
    fw = unit(np.array(v["cam"][1]) - c0)
    D_ = np.zeros_like(Y)
    Wt = np.zeros((N, K))
    for sg in (1, -1):
        f = np.array([sg, 1, 1.0])
        Z = Y * f
        F, th = ring(Z, v, c0, main, 0, 2, sx=1)
        d = Z - c0
        n_ = unit(d * [1, 1, 0.0001])
        a = d @ rt
        hz = np.hypot(d[..., 0], d[..., 1])
        sil = st(0.75, 0.97, np.abs(a) / np.maximum(hz, 1e-3))
        sil = sil * st(-5, 2, d[..., 2]) * (~frg) * (1 - st(2, 6, d[..., 1]))
        w = st(1.5, 6, np.hypot(a, np.maximum(d[..., 2], 0))) * keep * sil
        D_ += (
            (a * (F - 1) * w)[..., None] * rt
            + (np.maximum(d[..., 2], 0) * (F - 1) * w * 0.3)[..., None] * [0, 0, 1]
        ) * f
        Wt += w
    Y += D_ * S.get("three", 0.8) / np.maximum(Wt, 1)[..., None]
    return Y


def fit_(
    Y,
):  # laid on the drawn outline; beside a bare parting, where there is little to lay, no more than a trace
    Z = fit(Y.copy())
    if S.get("partw") and not BR and "sweep" not in S:
        k_ = np.clip(np.abs(Y[..., 0] - ORI[0]) / 3.5, 0.05, 1)[..., None]
        k_ = np.where((Y[..., 2] > eye + 5)[..., None], k_, 1)
        lim = 0.12 + 1.1 * k_
        Z = Y + np.clip((Z - Y) * k_, -lim, lim)
    if "sweep" in S:
        Z[..., 0] = Y[..., 0] + (Z[..., 0] - Y[..., 0]) * st(
            -4, 2, Y[..., 2] - eye
        )  # what hangs already has its drawn width
    return Z


if "sweep" in S:
    WX("before fit")
Y = fit_(fit_(fit_(Y)))
if "sweep" in S:
    WX("after fit")
if (
    S.get("partw") and not BR
):  # what would stand up beside a bare parting, outside the drawn outline, is left out
    g_ = np.ones(N, bool)
    for v in (VIEWS[0], VIEWS[2]):
        xy, _ = v["cam"][0](Y.reshape(-1, 3))
        xi = np.clip(np.rint(xy).astype(int), 0, [v["dh"].shape[1] - 1, v["dh"].shape[0] - 1])
        d_ = v["dh"][xi[:, 1], xi[:, 0]].reshape(N, -1)
        g_ &= ((d_ > 0.30 + 0.25 * rng.random((N, 1))) & (Y[..., 2] > eye + 8.7)).sum(1) < 2
    print("outside the outline, left out", (~g_).sum())
    Y, LEN, l1, l2, baby, fly, edge, dep, grp = (q[g_] for q in (Y, LEN, l1, l2, baby, fly, edge, dep, grp))
    N = len(Y)
if S.get("clean"):  # what stands clear of the drawn outline above her eyes, from the front or the side
    g_ = np.ones(N, bool)
    for v in (VIEWS[0], VIEWS[2]):
        xy, _ = v["cam"][0](Y.reshape(-1, 3))
        xi = np.clip(np.rint(xy).astype(int), 0, [v["dh"].shape[1] - 1, v["dh"].shape[0] - 1])
        d_ = v["dh"][xi[:, 1], xi[:, 0]].reshape(N, -1)
        g_ &= ((d_ > S["clean"] * (0.5 + rng.random((N, 1)))) & (Y[..., 2] > eye + 2)).sum(1) < 3
    print("clear of the outline, left out", (~g_).sum())
    Y, LEN, l1, l2, baby, fly, edge, dep, grp = (q[g_] for q in (Y, LEN, l1, l2, baby, fly, edge, dep, grp))
    N = len(Y)
# off her skin and clothes, smoothly along the strand
rise = (
    np.interp(tt, [0, 0.03, 0.12, 1], [0, 0.05, 0.22, 0.35])[None]
    + 0.35 * rng.random((N, 1)) * st(0, 0.15, tt)[None]
    + (0.10 * st(0, 0.02, tt)[None] if BR else 0)
)
XY = np.c_[(BV[:, 0] + 40) * 4, (BV[:, 2] - 60) * 4]
YB, YF = (lambda r: [np.where(q[1], q[0][..., 0], sg * -99.0) for sg, q in r])(
    [(sg, raster.draw(XY, BT, (320, 480), BV[:, 1:2].astype("f4"), depth=sg * BV[:, 1])) for sg in (-1, 1)]
)  # her back and her front, seen flat
fro = np.array(
    [bool(n != "wisps" and S["groups"][n].get("front")) for n in names] + [False] * (100 - len(names))
)[grp]
ii = np.clip(((Y[..., 0] + 40) * 4).astype(int), 0, 319)
jj = np.clip(((Y[..., 2] - 60) * 4).astype(int), 0, 479)
lo_ = Y[..., 2] < chin - 3.0
hit = lo_ & (YB[jj, ii] < 90) & (Y[..., 1] > YB[jj, ii] - 0.3) & (Y[..., 1] < YF[jj, ii] + 0.3)
k1 = hit.argmax(1)
a_ = np.arange(N)
has = hit.any(1)
d_ = np.where(has, Y[a_, k1, 1] - 0.5 * (YB[jj[a_, k1], ii[a_, k1]] + YF[jj[a_, k1], ii[a_, k1]]), 0)
lk = np.maximum(np.bincount(l1, has, minlength=n1 + 99), 1)
fro = (
    fro
    | (
        (np.bincount(l1, d_, minlength=n1 + 99) / lk > S.get("ridge", 99.0))
        & (np.abs(np.bincount(l1, np.where(has, Y[a_, k1, 0], 0), minlength=n1 + 99) / lk) > 4.5)
    )[l1]
)
print("over the front", fro.mean().round(2))
rest = np.array(
    [bool(n != "wisps" and S["groups"][n].get("rest")) for n in names] + [False] * (100 - len(names))
)[grp]  # these end where they meet the shoulder
for it in range(
    0 if BR else 8
):  # shoulders: hair goes down behind them (or in front, where its group says so), leaning out well before
    ii = np.clip(((Y[..., 0] + 40) * 4).astype(int), 0, 319)
    jj = np.clip(((Y[..., 2] - 60) * 4).astype(int), 0, 479)
    low = Y[..., 2] < chin - 3.0
    need = np.where(
        low & (YB[jj, ii] < 90) & ~fro[:, None], Y[..., 1] - (YB[jj, ii] - 0.25 - dep[:, None] * 0.5), 0
    ) + np.where(
        low & (YF[jj, ii] > -90) & fro[:, None], (YF[jj, ii] + 0.3 + dep[:, None] * 0.4) - Y[..., 1], 0
    )
    need[rest] = 0
    m = np.clip(need, 0, 14)
    dz = np.linalg.norm(np.diff(Y, axis=1), axis=2)
    if it == 0 and m.max() < 0.05:
        break
    for k in range(K - 2, -1, -1):
        m[:, k] = np.maximum(m[:, k], m[:, k + 1] - S.get("steep", 0.40) * dz[:, k])
    for k in range(1, K):
        m[:, k] = np.maximum(m[:, k], m[:, k - 1] - 0.15 * dz[:, k - 1])
    m = gaussian_filter(m, (0, 2.5)) * st(0, 0.1, tt)[None]
    Y[..., 1] += np.where(fro, 1, -1)[:, None] * m
    if np.clip(need, 0, 99).max() < 0.1:
        break
if rest.any():
    ii = np.clip(((Y[..., 0] + 40) * 4).astype(int), 0, 319)
    jj = np.clip(((Y[..., 2] - 60) * 4).astype(int), 0, 479)
    hit = (
        (Y[..., 2] < chin - 3.0)
        & (YB[jj, ii] < 90)
        & (Y[..., 1] > YB[jj, ii] - 0.1)
        & (Y[..., 1] < YF[jj, ii] + 0.1)
    )
    has = hit.any(1) & rest
    c_ = np.where(has, 1 - np.clip(hit.argmax(1) + rng.uniform(-1, 3, N), 8, K - 1) / (K - 1), 0)
    Y = trim(Y, c_)
    LEN = LEN * (1 - c_)
    print("end on the shoulder", has.sum())
if S.get("level"):  # none that runs level across those that hang
    d_ = np.diff(Y, axis=1)
    z_ = Y[:, 1:, 2] - eye
    lv = ((np.abs(d_[..., 2]) < S["level"] * np.linalg.norm(d_, axis=2)) & (z_ < -4) & (z_ > -17)).sum(1) > 3
    lv &= np.array([n in ("chest", "over", "low") for n in names] + [False] * (100 - len(names)))[
        np.minimum(grp, 99)
    ]
    print("level ones dropped", lv.sum())
    g_ = ~lv
    Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise = (
        q[g_] for q in (Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise)
    )
    N = len(Y)


def over_ear(
    Y,
):  # hair that hides the ear lies over it as one sheet: no hair parts round it
    from scipy.ndimage import maximum_filter

    q = FV[(np.abs(FV[:, 0]) > 5.5) & (np.abs(FV[:, 1] - ORI[1]) < 6) & (np.abs(FV[:, 2] - eye + 1) < 9)]
    g = np.zeros((48, 72))
    np.maximum.at(
        g,
        (
            ((q[:, 1] - ORI[1] + 6) * 4).astype(int).clip(0, 47),
            ((q[:, 2] - eye + 10) * 4).astype(int).clip(0, 71),
        ),
        np.abs(q[:, 0]),
    )
    g = gaussian_filter(maximum_filter(g, 7), 2.0)
    at = np.stack([(Y[..., 1] - ORI[1] + 6) * 4 - 0.5, (Y[..., 2] - eye + 10) * 4 - 0.5])
    want = map_coordinates(g, at.reshape(2, -1), order=1, mode="constant", cval=0).reshape(Y.shape[:2]) + S[
        "overear"
    ] * (0.4 + rng.random((len(Y), 1)))
    x_ = np.abs(Y[..., 0] - ORI[0])
    w = np.exp(-(((Y[..., 1] - ORI[1]) / 3.2) ** 4 + ((Y[..., 2] - eye + 1) / 5.0) ** 4))
    m = np.where(x_ > 5.8, np.clip(want - x_, 0, 3.5), 0) * w
    m = np.maximum(m, gaussian_filter(m, (0, 2.0)))
    return np.sign(Y[..., 0] - ORI[0]) * gaussian_filter(m, (0, 1.2))


def off_skin(Y):
    global push
    for it in range(6):
        h0, bn, dd = out(Y.reshape(-1, 3))
        h0, dd = h0.reshape(N, K), dd.reshape(N, K)
        push = np.where((dd < 2.6) & (Y[..., 2] > chin - 9), np.clip(rise - h0, 0, 4), 0)
        push[:, 0] = 0
        if fitnative.LIB is not None:
            m = fitnative.off_skin_propagate(push, tt, decay=0.86, ramp_hi=0.06)
        else:
            m = push.copy()
            for k in range(K - 2, -1, -1):
                m[:, k] = np.maximum(m[:, k], m[:, k + 1] * 0.86)
            for k in range(1, K):
                m[:, k] = np.maximum(m[:, k], m[:, k - 1] * 0.86)
            m *= st(0, 0.06, tt)[None]
        dv = gaussian_filter(bn.reshape(N, K, 3), (0, 3, 0))
        Y = Y + unit(dv) * m[..., None] * 0.8
        if (push > 0.25).mean() < 0.002:
            break
    return Y


if S.get("overear"):
    Y[..., 0] += over_ear(Y)
Y = off_skin(Y)
if S.get(
    "faceline"
):  # the edge of the hair beside her face, as drawn from the front; faceline = heights from the eyes between which it holds
    v = VIEWS[0]
    h_, w_ = v["dh"].shape
    for turn in range(4):
        xy, dz_ = v["cam"][0](Y.reshape(-1, 3))
        xi = np.clip(xy.astype(int), 0, [w_ - 1, h_ - 1])
        see_ = (dz_ < v["bz"][xi[:, 1], xi[:, 0]] + 0.1).reshape(N, K)
        xy = xy.reshape(N, K, 2)
        fc, _ = v["cam"][0](
            np.stack(
                [
                    np.full(60, ORI[0]),
                    np.full(60, ORI[1] + 8.0),
                    eye + np.linspace(-25, 5, 60),
                ],
                1,
            )
        )
        lk_ = np.isin(grp, [i for i, n in enumerate(names) if n == "lock"])[:, None] & (Y[..., 1] > ORI[1] + 3)
        zz = np.arange(-24, 4, 0.5) + 0.25
        zr = ((Y[..., 2] - eye + 24) / 0.5).astype(int)
        for sg in (-1, 1):
            sh = np.full(len(zz), np.nan)
            ed = np.full(len(zz), np.nan)
            for i, z0 in enumerate(zz):
                q = lk_ & see_ & (zr == i) & (sg * (Y[..., 0] - ORI[0]) > 0)
                if q.sum() < 60:
                    continue
                px = sg * xy[q][:, 0]
                at = np.percentile(px, 4)
                yy = int(np.clip(np.median(xy[q][:, 1]), 0, h_ - 1))
                cx = np.interp(z0, np.linspace(-25, 5, 60), fc[:, 0])
                row = v["dh"][yy]
                k = int(cx) + sg * np.arange(int(13 * v["pxcm"]))
                k = k[(k >= 0) & (k < w_)]
                hit = np.nonzero(row[k] < -0.12)[0]
                if len(hit):
                    sh[i] = (at - sg * (cx + sg * hit[0])) / v["pxcm"]
                    ed[i] = np.percentile(sg * (Y[..., 0][q] - ORI[0]), 4)
            ok = np.isfinite(sh) & (np.abs(sh) < 3)
            if ok.sum() < 8:
                continue
            if turn in (0, 3):
                print(
                    "hair beside her face, further out than drawn",
                    sg,
                    np.round(sh[ok][::4], 1),
                )
            sh = gaussian_filter(np.interp(zz, zz[ok], sh[ok]), 1.5)
            ed = gaussian_filter(np.interp(zz, zz[ok], ed[ok]), 1.5)
            r_ = Y[..., 2] - eye
            x_ = sg * (Y[..., 0] - ORI[0])
            w = (
                lk_
                * (x_ > 0)
                * (1 - st(1.5, 4.5, x_ - np.interp(r_, zz, ed)))
                * (1 - st(S["faceline"][1] - 1.5, S["faceline"][1], r_))
                * st(S["faceline"][0], S["faceline"][0] + 4, r_)
            )
            m = np.clip(np.interp(r_, zz, sh), -0.8, 1.5) * w
            Y[..., 0] -= sg * gaussian_filter(m, (0, 1.5))
        Y = (
            Y
            + (off_skin(Y.copy()) - Y)
            * (1 - st(S["faceline"][1] - 1, S["faceline"][1] + 1, Y[..., 2] - eye))[..., None]
            * lk_[..., None]
        )
if S.get("overear"):
    Y[..., 0] += over_ear(Y)
Y = Y * (1 - mb) + YB_ * mb if BR else Y
Y[:, 1:-1] = gaussian_filter(Y, (0, 0.5 if BR else 1.2, 0))[:, 1:-1]
rs_ = ((np.diff(Y[..., 2], axis=1) > 0.02) & (Y[:, 1:, 2] < eye - 5)).sum(1)
print(
    "rising again",
    (rs_ > 2).sum(),
    [(names[i], int(((rs_ > 2) & (grp == i)).sum())) for i in range(len(names))],
)
if "sweep" in S:
    g_ = rs_ <= 2
    Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise = (
        q[g_] for q in (Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise)
    )
    N = len(Y)
    push = push[g_]
if "sweep" in S:  # strands that the skin has crumpled on their way down are left out
    d_ = np.diff(Y, axis=1)
    lo_ = Y[:, 1:, 2] < eye - 6
    tu = unit(d_)
    bend_ = (np.arccos(np.clip((tu[:, 1:] * tu[:, :-1]).sum(2), -1, 1)) * (lo_[:, 1:])).sum(1)
    ups = (np.maximum(d_[..., 2], 0) * lo_).sum(1)
    tuft = (
        (
            np.abs(Y[..., 0] - ORI[0])
            > np.where(
                grp == names.index("up"),
                S["sweep"].get("wide", 99.0),
                S["sweep"].get("hang", S["sweep"].get("wide", 99.0)),
            )[:, None]
        )
        .__and__((Y[..., 2] > eye - 4) & (Y[..., 2] < eye + 2))
        .any(1)
    )
    e_ = Y - ORI
    inear = (
        (np.abs(e_[..., 0]) > 6.6)
        & (e_[..., 1] > -1.7)
        & (e_[..., 1] < 1.7)
        & (e_[..., 2] < 0.5)
        & (e_[..., 2] > -5)
    ).any(1)
    print("inside the ear dropped", inear.sum())
    lv = (bend_ > S.get("bend", (2.4, 0.5))[0]) | (ups > S.get("bend", (2.4, 0.5))[1]) | tuft | inear
    print("tufts beside the ears dropped", tuft.sum())
    g_ = ~lv
    print("crumpled ones dropped", lv.sum(), np.percentile(bend_, [50, 90, 99]).round(2))
    Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise, push = (
        q[g_] for q in (Y, LEN, l1, l2, baby, fly, edge, dep, grp, rise, push)
    )
    N = len(Y)
print(
    "pushed out:",
    "still inside",
    (push > 0.3).mean().round(4),
    "strands",
    N,
    "length",
    np.percentile(LEN, [5, 50, 95]).round(1),
)
if S.get("vee"):  # long hair at her back that ends in a point: how much higher it ends for each cm to the side
    m = np.nonzero((grp == names.index("back")) & ~fro)[0]
    q = Y[m]
    x_ = np.abs(q[:, -1, 0] - ORI[0])
    z0 = np.percentile(q[x_ < 2.5, -1, 2], 20) if (x_ < 2.5).any() else q[..., 2].min()
    lim = z0 + S["vee"] * np.maximum(x_ - 1.5, 0) + rng.exponential(2.0, len(m)) * rng.choice([-0.5, 1], len(m))
    lowr = (q[..., 2] < lim[:, None]) & (tt[None] > 0.4)
    c_ = np.where(lowr.any(1), 1 - (lowr.argmax(1) - rng.random(len(m))) / (K - 1), 0)
    Y[m] = trim(q, c_)
    LEN[m] *= 1 - c_
    print("back ends in a point, shortened", (c_ > 0).mean().round(2))
if S.get("edge"):  # a fringe cut straight: every hair of it ends on one line above her brows
    m = np.nonzero(
        np.isin(grp, [i for i, n in enumerate(names) if n.startswith("fringe")])
        if isinstance(S["edge"], list)
        else grp == names.index("fringe")
    )[0]
    q = Y[m]
    ze = (
        eye + S["edge"] + 0.035 * q[:, -1, 0] ** 2
        if not isinstance(S["edge"], list)
        else eye + np.interp(q[..., 0] - ORI[0], *zip(*S["edge"])).T
    )  # a list: the drawn line, x and height from the eyes
    ze = (ze.T if ze.ndim == 2 else ze[:, None]) + (
        rng.normal(0, 0.13, len(m))
        + (S.get("uneven", 0.9) if isinstance(S["edge"], list) else 0.5)
        * rng.beta(1, 6 if not isinstance(S["edge"], list) else 3, len(m))
    )[:, None]
    lowr = (q[..., 2] < ze) & (tt[None] > 0.4)
    c_ = np.where(lowr.any(1), 1 - (lowr.argmax(1) - 0.5) / (K - 1), 0)
    Y[m] = trim(q, c_)
    LEN[m] *= 1 - c_
    print("fringe: reach the line", lowr.any(1).mean().round(2))
if "sweep" in S:
    WX("pushed out")
# colour: broad light and shade from the drawing that sees the place best; fine streaks per lock and strand; darker in the depth
lin = lambda c: np.where(c > 10.3, ((c / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92).astype("f4")
srgb = lambda c: np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255


def at(im, xy):
    return np.concatenate(
        [
            cv2.remap(
                im,
                q[:, :1].astype("f4"),
                q[:, 1:].astype("f4"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(len(q), -1)
            for q in np.array_split(xy, len(xy) // 30000 + 1)
        ]
    )


P = Y.reshape(-1, 3)
ax = np.stack([P[:, 0] * 0, np.full(len(P), eary - 1.0), np.clip(P[:, 2], 0, eye + 3)], -1)
nn = unit(P - ax)
C = np.zeros((len(P), 3))
Ws = np.zeros(len(P))
POOL = []
for v in VIEWS:
    core = (v["dh"] < -0.55) & ~v["bottom"]
    L = lin(v["D"].astype("f4"))
    s = 0.45 * v["pxcm"]
    s2 = 0.10 * v["pxcm"]
    fine = G(L * core[..., None], (0, 0), s2) / np.maximum(G(core.astype("f4"), (0, 0), s2), 1e-3)[..., None]
    k_ = G(core.astype("f4"), (0, 0), s2)[..., None]
    low = G(L * core[..., None], (0, 0), s) / np.maximum(G(core.astype("f4"), (0, 0), s), 1e-4)[..., None]
    low = np.where(k_ > 0.3, fine, low)
    cov = G(core.astype("f4"), (0, 0), s)
    POOL.append(v["D"][(v["dh"] < -0.5) & ~v["bottom"]][::9])
    for sg in (1,) if v["name"] == "front" else (1, -1):
        f = np.array([sg, 1, 1.0])
        xy, _ = v["cam"][0](P * f)
        d = unit(v["cam"][1] - P * f)
        a = (
            np.clip((d * nn * f).sum(1), 0, 1) ** 6
            * (1.2 if v["name"] == "front" else 1.0)
            * (0.8 if sg < 0 else 1)
        )
        a = a * np.clip(at(cov, xy)[:, 0] * 2 - 0.3, 0, 1) * (xy[:, 0] > 0) * (xy[:, 0] < v["size"][0])
        C += at(low, xy) * a[:, None]
        Ws += a
C = (C / np.maximum(Ws, 1e-6)[:, None]).reshape(N, K, 3)
Ws = Ws.reshape(N, K)
bad = Ws < 0.06
far = np.where(bad, 1e6, 0)
ix = np.tile(np.arange(K), (N, 1))
for r in (range(1, K), range(K - 2, -1, -1)):
    for k in r:
        j = k - 1 if r.step > 0 else k + 1
        b = far[:, j] + 1 < far[:, k]
        far[:, k] = np.where(b, far[:, j] + 1, far[:, k])
        ix[:, k] = np.where(b, ix[:, j], ix[:, k])
C = C[np.arange(N)[:, None], ix]
none = far[:, 0] > 1e5
POOL = np.concatenate(POOL)
C[none] = np.median(lin(POOL.astype("f4")), 0)
C = gaussian_filter(C, (0, S.get("along", 3), 0))
print("no colour of their own", none.mean().round(3))
Pl = lin(POOL.astype("f4"))
lum = lambda c: c @ np.array([0.07, 0.72, 0.21])
sd = np.log(np.percentile(lum(Pl), 84) / np.percentile(lum(Pl), 16)) / 2 * S.get("vary", 1.0)
print("spread of the drawing", sd.round(2))
if fitnative.LIB is not None:
    od = fitnative.hair_ao(P, nn, LEN / K, vox_step=0.25, pad_vox=2, s_min=0.35, s_max=3.6, s_step=0.35, sigma=0.7)
    od = od.reshape(N, K)
else:
    g_ = (P - P.min(0)) / 0.25
    dim = np.ceil(g_.max(0)).astype(int) + 2
    H3 = np.zeros(dim, "f4")
    np.add.at(H3, tuple(g_.astype(int).T), np.repeat(np.linalg.norm(Y[:, -1] - Y[:, 0], axis=1) * 0 + LEN / K, K))
    H3 = gaussian_filter(H3, 0.7)
    od = np.zeros(len(P))
    for s in np.arange(0.35, 3.6, 0.35):
        od += map_coordinates(H3, ((P + nn * s - P.min(0)) / 0.25).T, order=1)
    od = od.reshape(N, K)
od = od / np.percentile(od, 60)
ao = np.exp(-S.get("shade", 0.8) * np.clip(od, 0, 2.4))
ao = gaussian_filter(ao, (0, 1.5))
ao = (
    np.where(mb[..., 0] > 0.01, np.percentile(ao, 70) * ROPE * mb[..., 0] + ao * (1 - mb[..., 0]), ao)
    if BR
    else ao
)
if BR:
    sd = sd * S.get("calm", 0.45)  # the ropes themselves carry the light and shade
var = np.exp(
    rng.normal(0, S.get("lockv", 0.55) * sd, n1 + 99)[l1]
    + rng.normal(0, 0.62 * sd, 18000)[l2]
    + rng.normal(0, S.get("strandv", 0.85) * sd, N)
)
LP = np.log(np.maximum(lum(Pl), 1e-5))
bi = np.linspace(*np.percentile(LP, [1.5, 98.5]), 18)
PAL = np.stack(
    [
        [
            np.median(Pl[np.abs(LP - b) < 0.18 + (bi[1] - bi[0]) / 2][:, c])
            if (np.abs(LP - b) < 0.18 + (bi[1] - bi[0]) / 2).any()
            else np.nan
            for b in bi
        ]
        for c in range(3)
    ],
    1,
)
pal = lambda l: np.stack([np.exp(np.interp(l, bi, np.log(PAL[:, c]))) for c in range(3)], -1)
from scipy.ndimage import gaussian_filter1d


def streaks():  # combed-back hair: light and dark streaks that run the whole way with the strands, told apart by where a strand crosses the plane through the ears. S['streaks']: how wide in cm, how strong
    wd_, am = S["streaks"]
    h = Y - ORI
    k = np.argmin(np.abs(h[..., 1] - 1.0), 1)
    q = h[np.arange(N), k]
    th = np.arctan2(np.abs(q[:, 0]), q[:, 2] + 2.0) + 0.04 * (q[:, 0] > 0)
    r = np.random.default_rng(12)
    f = np.arange(-np.pi, np.pi, 0.004)
    n = sum(
        w
        * (lambda g: g / g.std())(
            gaussian_filter1d(r.normal(0, 1, len(f)), s_ * wd_ / 10.0 / 0.004, mode="wrap")
        )
        for w, s_ in ((0.95, 0.45), (0.3, 1.1))
    )
    jit = r.normal(0, 0.12 * wd_ / 10.0, N)
    up = st(-3.0, 1.0, q[:, 2]) * st(0, 1.0, 2.5 - np.abs(q[:, 1] - 1.0) + 1)
    return (am * np.interp(th + jit, f, n) * up)[:, None]


def sides(
    l, c=0.8, s=1.2
):  # the drawing's lamp stands to one side: the broad light of both halves of her hair is brought to their mean, S['sides']: how far
    q = (P - ORI) * [1, 1, 1]
    g = np.round(q / c).astype(int)
    g -= g.min(0)
    g[:, 0] = np.round(q[:, 0] / c) + 40
    H = np.zeros((81, g[:, 1].max() + 1, g[:, 2].max() + 1))
    n = H.copy()
    np.add.at(H, tuple(g.T), l.ravel())
    np.add.at(n, tuple(g.T), 1.0)
    H, n = gaussian_filter(H, s), gaussian_filter(n, s) + 1e-3
    m = H / n
    o = m[::-1]
    k = np.minimum(n, n[::-1])
    d = 0.5 * (o - m) * np.clip(k / 2.0, 0, 1)
    return l + S["sides"] * map_coordinates(
        d,
        np.stack(
            [
                q[:, 0] / c + 40,
                (q[:, 1] / c) - np.round(q[:, 1] / c).min(),
                (q[:, 2] / c) - np.round(q[:, 2] / c).min(),
            ]
        ),
        order=1,
    ).reshape(l.shape)


if S.get("sides"):
    c0 = lum(C)
    C = C * (np.exp(sides(np.log(np.maximum(c0, 1e-5)))) / np.maximum(c0, 1e-5))[..., None]
l_ = np.log(np.maximum(lum(C), 1e-5))
if (
    "run" in S
):  # light and dark told by how far along its own hair a place lies (root to tie, tie to tip), not by where on the head it is: taken from the place, the drawn streaks became bars across the strands. S['run']: how far, 0 to 1
    T_ = ORI + np.array(S["sweep"]["tie"])
    dt = np.linalg.norm(Y - T_, axis=2)
    kt = np.maximum(dt.argmin(1), 4)
    u_p = (grp == names.index("up")) & (dt.min(1) < 3)
    f_ = np.where(u_p[:, None], np.arange(K)[None] / kt[:, None], tt[None] * LEN[:, None] / 12.0)
    b_ = np.clip((f_ * 12).astype(int), 0, 59)
    for m_ in (u_p, ~u_p & (grp != 99)):
        if not m_.any():
            continue
        n_ = np.bincount(b_[m_].ravel(), minlength=60)
        pr_ = np.bincount(b_[m_].ravel(), l_[m_].ravel(), minlength=60) / np.maximum(n_, 1)
        g_ = n_ > 200
        pr_ = gaussian_filter(np.interp(np.arange(60), np.nonzero(g_)[0], pr_[g_]), 1.2, mode="nearest")
        l_[m_] = l_[m_] * (1 - S["run"]) + np.interp(f_[m_] * 12 - 0.5, np.arange(60), pr_) * S["run"]
        print("along the strand", np.exp(pr_[[0, 4, 8, 12, 18, 30]]).round(3))
if "waves" in S:  # light on the ridge of each wave, dark in the gaps between locks, only where the hair hangs
    sl = tt[None] * LEN[:, None]
    lo_ = (
        st(3, 11, sl)
        * np.where((grp == names.index("up"))[:, None], st(1.0, -1.5, Y[..., 2] - eye), 1)
        * (grp != 99)[:, None]
    )
    q_ = int(K * 0.75)
    c_ = np.stack(
        [
            np.bincount(l1, Y[:, q_, i], minlength=n1 + 99)
            / np.maximum(np.bincount(l1, minlength=n1 + 99), 1)
            for i in range(3)
        ],
        1,
    )
    d_ = np.linalg.norm(Y[:, q_] - c_[l1], axis=1)
    d_ = d_ / np.maximum(np.median(d_), 0.1)
    LW_ = (
        S["waves"][3] * np.cos(wavy(Y, l1) - 0.5) - S["waves"][4] * np.clip(d_ - 1, -1, 1.5)[:, None]
    ) * lo_
    if S.get("under"):
        u_ = np.abs(Y[..., 0] - ORI[0])
        LW_ -= (
            S["under"]
            * np.exp(-(((u_ - 3.6) / 1.5) ** 2))
            * st(-16, -6, Y[..., 2] - eye)
            * st(1.0, -1.5, Y[..., 2] - eye)
            * ((grp != names.index("up")) & (grp != 99))[:, None]
            * (Y[..., 1] < eary - 5)
        )  # the hair beside the gathered tail lies under it
    l_ = (
        l_
        + LW_
        - 0.2 * ((l2 >= 9000)[:, None] * lo_)
        + S.get("taillight", 0) * ((grp == names.index("up"))[:, None] * st(1.0, -3.0, Y[..., 2] - eye))
    )
p0 = pal(l_)
tint = np.clip((C / lum(C)[..., None]) / (p0 / lum(p0)[..., None]), 0.7, 1.4) ** S.get("tint", 0.7)
l_ = l_ + np.log(var)[:, None] + np.log(np.minimum(ao / np.percentile(ao, 93), 1.05))
l_ = l_ + (streaks() if "streaks" in S else 0)
l_ = l_ - (S["roots"][0] * (1 - st(0, S["roots"][1], tt[None] * LEN[:, None])) if "roots" in S else 0)
l_ = np.clip(l_, bi[0], bi[-1])
C = pal(l_) * tint
if "temple" in S:
    m = (grp == 99) & (LEN < 4)
    C[m] = (np.percentile(Pl, S.get("tempc", 62), axis=0) * var[m][:, None])[
        :, None
    ]  # fine single hairs go dark in Unreal
if "wisps" in S["groups"]:
    m = grp == 99
    C[m] = (np.percentile(Pl, S.get("wispc", 38), axis=0) * var[m][:, None])[:, None]
# the notch that the parting leaves in her outline: hair of both sides leans over it
if not S.get("braid") and S.get("notch", 0):
    hd = Y - ORI
    pm = part(hd.reshape(-1, 3)).reshape(hd.shape[:2])
    dx = hd[..., 0] - pm
    m = (np.abs(dx) < 5) & (hd[..., 2] > 7) & (hd[..., 1] > -9) & (hd[..., 1] < 11)
    gx, gy = np.arange(-5, 5.01, 0.25), np.arange(-9, 11.01, 1.0)
    T = np.full((len(gy), len(gx)), np.nan)
    ix_ = np.clip(((dx[m] + 5) / 0.25).round().astype(int), 0, len(gx) - 1)
    iy_ = np.clip((hd[..., 1][m] + 9).round().astype(int), 0, len(gy) - 1)
    o_ = np.lexsort((hd[..., 2][m], ix_, iy_))
    kk = (iy_ * 100 + ix_)[o_]
    zz = hd[..., 2][m][o_]
    u_, a0, n0 = np.unique(kk, return_index=True, return_counts=True)
    for k, a, n in zip(u_, a0, n0):
        if n > 15:
            T[k // 100, k % 100] = zz[a + int(n * 0.95)]
    from scipy.spatial import ConvexHull

    UP = np.zeros_like(T)
    for r_ in range(len(gy)):
        ok = np.isfinite(T[r_])
        if ok.sum() < 12:
            continue
        t_ = np.interp(gx, gx[ok], T[r_][ok])
        q = np.c_[np.r_[gx, gx[0], gx[-1]], np.r_[t_, -50, -50]]
        vv = np.unique(ConvexHull(q).vertices)
        vv = vv[vv < len(gx)]
        UP[r_] = np.clip(
            gaussian_filter(
                np.interp(gx, gx[vv], t_[vv])
                + (0 if "partback" in S else 0.35) * np.exp(-((gx / 2.0) ** 2))
                + S.get("bump", 0.3) * np.exp(-((gx / 1.1) ** 2)),
                1.3,
                mode="nearest",
            )
            - t_,
            0,
            3.5,
        )  # the dip bridged
    UP = gaussian_filter(UP, (1.2, 0.6), mode="nearest") * S.get("fill", 1.0)
    z_ = (
        st(7.5, 10, hd[..., 2])
        * (1 - st(min(9.5, S.get("partback", 99) - 0.5), min(11.5, S.get("partback", 99) + 2.5), hd[..., 1]))
        * st(0.02, 0.07, tt)[None]
    )
    print("dip at the parting filled", UP.max(1).round(1))
    Y[..., 2] += (
        map_coordinates(UP, [(hd[..., 1] + 9).ravel(), ((dx + 5) / 0.25).ravel()], order=1).reshape(dx.shape)
        * z_
    )
    Y[..., 0] -= dx * 0.55 * np.exp(-((dx / 0.9) ** 2)) * z_
    # and a few hundred hairs lie across it
    TOP = (
        np.stack(
            [
                np.interp(gx, gx[np.isfinite(r_)], r_[np.isfinite(r_)])
                if np.isfinite(r_).sum() > 11
                else np.full(len(gx), np.nan)
                for r_ in T
            ]
        )
        + UP
    )
    good = np.nonzero(np.isfinite(TOP).all(1))[0]
    TOP = np.stack([np.interp(gy, gy[good], TOP[good][:, i]) for i in range(len(gx))], 1)
    TOP = gaussian_filter(TOP, (1.0, 2.0))
    nc = S.get("across", 900)
    x0, x1 = rng.uniform(1.0, 4.2, nc), rng.uniform(1.0, 4.2, nc)
    sg = rng.choice([-1, 1], nc)
    y0 = np.clip(rng.normal(1.0, 2.5, nc), -3.5, min(5.5, S.get("partback", 99)))
    u = tt[None]
    xx = sg[:, None] * (-x0[:, None] * (1 - u) + x1[:, None] * u)
    yy = np.maximum(y0[:, None] - rng.uniform(0.5, 4, nc)[:, None] * u**1.3, -5 + 0.3 * u)
    zz = (
        map_coordinates(TOP, [(yy + 9).ravel(), ((xx + 5) / 0.25).ravel()], order=1, mode="nearest").reshape(
            xx.shape
        )
        - 0.55 * np.abs(2 * u - 1) ** 6
        - 0.25 * rng.random(nc)[:, None]
        + 0.12 * rng.random(nc)[:, None] ** 3
    )
    Q = (
        np.stack([xx + part(yy.ravel()[:, None] * [0, 1, 0]).reshape(xx.shape), yy, zz], -1)
        + ORI
        + noise(nc, 8, 0.06)
    )
    j_ = cKDTree(Y[:, ::4].reshape(-1, 3)).query(Q[:, :: K // 2 - 1].reshape(-1, 3))[1].reshape(nc, -1)[:, 1]
    Cq = C[:, ::4].reshape(-1, 3)[j_] * np.exp(rng.normal(0, 0.3 * sd, nc))[:, None]
    Y = np.concatenate([Y, Q])
    C = np.concatenate([C, np.repeat(Cq[:, None], K, 1)])
    N = len(Y)
    baby, fly = (np.r_[q, np.zeros(nc, bool)] for q in (baby, fly))
    edge = np.r_[edge, np.ones(nc) * 3]
    dep = np.r_[dep, np.zeros(nc)]
    grp = np.r_[grp, np.full(nc, 99)]
    LEN = np.r_[LEN, np.full(nc, 6.0)]
if not S.get("braid"):
    Y_ = fit_(fit_(Y.copy()))
    Y = Y + (Y_ - Y) * st(-8, -1, Y[..., 2] - eye)[..., None]  # the crown back to the drawn height
if S.get("slim"):
    x_ = Y[..., 0] - ORI[0]
    Y[..., 0] -= (
        x_ * (1 - S["slim"]) * st(5.5, 9, np.abs(x_)) * (1 - st(6, 10, Y[..., 2] - eye))
    )  # the drawn width without its loose single hairs
# colours by height: what the cameras see of her hair against the drawings
for it in range(3):
    P_ = Y.reshape(-1, 3)
    Cf = C.reshape(-1, 3)
    zb = np.arange(P_[:, 2].min(), P_[:, 2].max() + 2, 2.0)
    A1 = np.zeros((len(zb), 3))
    A2 = np.zeros((len(zb), 3))
    n1_ = np.zeros(len(zb))
    n2_ = np.zeros(len(zb))
    for v in VIEWS:
        xy, z = v["cam"][0](P_)
        c_ = (xy / (0.12 * v["pxcm"])).astype(int)
        w_, h_ = (int(q / (0.12 * v["pxcm"])) + 1 for q in v["size"])
        ok = (c_[:, 0] >= 0) & (c_[:, 1] >= 0) & (c_[:, 0] < w_) & (c_[:, 1] < h_)
        xi = np.clip(xy.astype(int), 0, [v["bz"].shape[1] - 1, v["bz"].shape[0] - 1])
        ok &= z < v["bz"][xi[:, 1], xi[:, 0]] + 0.25
        i = np.nonzero(ok)[0]
        i = i[np.argsort(-z[i])]
        cell = np.full(w_ * h_, -1)
        cell[c_[i, 1] * w_ + c_[i, 0]] = i
        i = cell[cell >= 0]
        a_ = np.polyfit(xy[i, 1], P_[i, 2], 1)
        yy, xx = np.nonzero((v["dh"] < -0.3) & ~v["bottom"])
        zlo = np.polyval(a_, yy.max())
        i = i[P_[i, 2] > zlo]
        b = np.clip(((P_[i, 2] - zb[0]) / 2).astype(int), 0, len(zb) - 1)
        np.add.at(A1, b, Cf[i])
        np.add.at(n1_, b, 1)
        b = np.clip(((np.polyval(a_, yy) - zb[0]) / 2).astype(int), 0, len(zb) - 1)
        k_ = len(i) / len(yy)
        np.add.at(A2, b, lin(v["D"][yy, xx].astype("f4")) * k_)
        np.add.at(n2_, b, k_)
    ok = (n1_ > 150) & (n2_ > 150)
    gn = np.clip((A2[ok] / n2_[ok, None]) / (A1[ok] / n1_[ok, None]), 0.5, 2.0)
    gn = gaussian_filter(gn, (1.0, 0), mode="nearest")
    C = C * np.stack([np.interp(Y[..., 2], zb[ok] + 1, gn[:, c]) for c in range(3)], -1)
    print("colour by height x", gn.min(0).round(2), gn.max(0).round(2))
if "lively" in S:
    g_, e_ = S["lively"]
    L_ = C.mean(-1, keepdims=True)
    C = (
        L_
        * (C / np.maximum(L_, 1e-5)) ** S.get("warm", 1.0)
        * g_
        * np.clip((L_ / np.median(L_)) ** e_, 0.8, 2.4)
    )  # Unreal's picture flattens the light locks
if S.get("top"):
    C = (
        C * (1 - (1 - S["top"]) * st(5.0, 10.5, Y[..., 2] - eye))[..., None]
    )  # the crown, where the light falls straight down
if (
    "sheen" in S
):  # the gloss of combed hair, by the run of each strand (the studio's lamps give white tips instead), and no gap darker than drawn
    a_, p_, f_ = S["sheen"]
    L_ = C @ np.array([0.07, 0.72, 0.21])
    fl = np.percentile(L_, f_)
    C = C * ((L_**3 + fl**3) ** (1 / 3) / np.maximum(L_, 1e-6))[..., None]
    ty = unit(gaussian_filter(np.gradient(Y, axis=1), (0, 1.5, 0)))
    hl = unit(np.array([0, 0.45, 1.0]))
    sh = (
        np.sqrt(np.clip(1 - (ty @ hl) ** 2, 0, 1)) ** p_
        * np.exp(rng.normal(0, 0.45, n1 + 99))[l1 if len(l1) == N else np.r_[l1, np.zeros(N - len(l1), int)]][
            :, None
        ]
    )
    C = C * (1 + a_ * sh[..., None] * np.array([0.75, 0.95, 1.15]))
if S.get("toned") and os.path.exists(f"hair/{W}_tone.npz"):  # hairtone.py: what Unreal's light does to it, taken back
    z_ = dict(np.load(f"hair/{W}_tone.npz"))
    z_["f"] = gaussian_filter(z_["f"], (S.get("tonewide", 0),) * 3 + (0,))
    q_ = (
        (
            (
                np.concatenate(
                    [
                        np.maximum(np.abs(Y[..., :1]), 6.5 * st(1, 4, eary - Y[..., 1:2])),
                        Y[..., 1:],
                    ],
                    -1,
                )
                - [0, eary, eye]
                - z_["lo"]
            )
            / float(z_["c"])
            - 0.5
        )
        .reshape(-1, 3)
        .T
    )
    f_ = np.stack(
        [map_coordinates(z_["f"][..., c], q_, order=1, mode="nearest") for c in range(3)],
        -1,
    ).reshape(Y.shape)
    wb = (st(1, 4, eary - Y[..., 1]) * (1 - st(6, 8.5, np.abs(Y[..., 0]))))[..., None]
    ff_ = z_["f"][np.abs(z_["f"]).sum(-1) > 0.02]
    C = C * np.exp(
        S["toned"] * (f_ * (1 - wb) + np.median(ff_, 0) * wb)
    )  # no portrait shows her from behind: there it takes one even correction
C = np.clip(C, 0, 1)
# lashes, width, writing
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lashes.py"), encoding="utf8").read())
wd = (
    np.where(baby, 0.013, np.where(fly, 0.014, 0.024))
    * (0.75 + 0.5 * rng.random(N))
    * np.where(edge < 1.2, 0.28 + 0.72 * np.clip(edge / 1.2, 0, 1) ** 1.5, 1)
)
taper = (1 - 0.8 * st(0.72, 1, tt))[None] * np.where(baby[:, None], (1 - 0.6 * tt)[None], 1)
W_ = wd[:, None] * taper * np.where(edge[:, None] < 1.6, 0.35 + 0.65 * st(0, 0.16, tt)[None], 1)
np.savez(f"hair/{W}_{STYLE}.npz", pts=Y[:, ::2])
Cv = C.copy()
Yv = Y
LA = lashes()
np.save(f"hair/{W}_{STYLE}_want.npy", Cv.reshape(-1, 3)[::7].astype("f4"))
cv_ = json.load(open(f"hair/{W}_curve.json")) if os.path.exists(f"hair/{W}_curve.json") else None
W_ = W_ * S.get("thin", 1.0)
if cv_:
    C = np.stack(
        [np.exp(np.interp(np.log(np.maximum(C[..., c], 1e-5)), cv_["x"], cv_["y"][c])) for c in range(3)], -1
    )
    C = np.clip(C, 0, 1)


def grown(
    Y, LA
):  # her head is drawn larger on the full-length sheets (final.py HEADS): the hair on it grows with it, not what hangs below
    c_, (t_, *lw_) = (lambda v: (v[:3], v[3:]))(json.load(open(f"ward/{W}_head.json")))
    q_ = np.concatenate([Y, LA])
    q_[..., 2] += S.get("crownup", 0) * st(6.0, 11.0, q_[..., 2] - eye)
    q_ = q_ + ((q_ - c_) * (t_ - 1) - [0, 0, sum(lw_)]) * st(chin - 9, chin - 1, q_[..., 2])[..., None]
    return q_[: len(Y)], q_[len(Y) :]


import subprocess


def put(style, Y, LA):
    lk_ = table("lash_look")[W]
    LW = np.repeat(0.021 * lk_[0] * (1 - 0.75 * tt[None] ** 1.5), len(LA), 0)
    LC = np.broadcast_to(np.array(lk_[1], float), (len(LA), K, 3)).copy()
    with open(f"hair/{W}_{style}.bin", "wb") as f:
        np.array(Y.shape[:2], "<i4").tofile(f)
        [q.astype("<f4").tofile(f) for q in (Y, W_, C[..., ::-1])]
    f = f"hair/{W}_{style}_1"  # the lashes by themselves: they take no light and throw no shadow on her eyes
    with open(f + ".bin", "wb") as g:
        np.array(LA.shape[:2], "<i4").tofile(g)
        [q.astype("<f4").tofile(g) for q in (LA, LW, LC)]
    subprocess.run(
        [os.path.abspath("tool/hair_abc.exe"), f + ".bin", f + ".abc"], check=True, stdout=subprocess.DEVNULL
    )
    os.remove(f + ".bin")
    json.dump(dict(groups=[0, 1], vertex=True), open(f"hair/{W}_{style}_map.json", "w"))


HD_ = os.path.exists(f"ward/{W}_head.json")
if STYLE != "face" and HD_:
    Y, LA = grown(Y, LA)
put(STYLE, Y, LA)
import shutil

shutil.copy(
    f"hair/{W}_{STYLE}.bin", f"hair/{W}_{STYLE}_0.bin"
)  # the copy props.py presses under a hat: hair_abc.exe takes the other
if STYLE == "face" and HD_ and S.get("worn"):
    put(
        "tall", *grown(Y, LA)
    )  # the same hair on her full-length figure, for the outfits that have none of their own
# a quick look
col = np.clip(srgb(Cv), 0, 255)
OUT = []
HMK = []
for v in VIEWS:
    ss = 1
    xy, z = v["cam"][0](Yv.reshape(-1, 3))
    xy = xy.reshape(-1, K, 2)
    z = z.reshape(-1, K)
    b = at(np.minimum(v["bz"], 9e3).astype("f4"), xy.reshape(-1, 2)).reshape(-1, K) + 0.25
    im = v["shot"].copy()
    im[...] = (226, 240, 248)
    f_ = v["bz"] < 9e3
    im[f_] = (150, 175, 205)
    hm_ = np.zeros(im.shape[:2], "u1")
    seg = np.argwhere((z < b)[:, :-1] & (rng.random((len(Yv), 1)) < 0.75))
    q = np.argsort(-z[seg[:, 0], seg[:, 1]])
    a_ = (xy * 8).astype(int)
    for i, k in seg[q]:
        cv2.line(
            im,
            (a_[i, k, 0], a_[i, k, 1]),
            (a_[i, k + 1, 0], a_[i, k + 1, 1]),
            col[i, k].tolist(),
            1,
            cv2.LINE_AA,
            3,
        )
        cv2.line(
            hm_, (a_[i, k, 0] // 8, a_[i, k, 1] // 8), (a_[i, k + 1, 0] // 8, a_[i, k + 1, 1] // 8), 255, 1
        )
    OUT.append(np.vstack([v["D"], im]))
    HMK.append(hm_)
cv2.imwrite(f"hd/{W}_{STYLE}_try.jpg", np.hstack(OUT))

cv2.imwrite(
    f"hd/{W}_{STYLE}_try_m.png",
    np.vstack(
        [np.hstack([((v["dh"] < -0.35) & ~v["bottom"]).astype("u1") * 255 for v in VIEWS]), np.hstack(HMK)]
    ),
)
