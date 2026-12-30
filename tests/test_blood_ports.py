"""Parity tests for standalone Blood CLIs (fitting/cli/) and Wave 2 fitnative kernels
(solve_fit.blood, groom_fit.blood, facepaint_fit.blood, wardrobe_fit.blood)."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

TOOLS = Path(__file__).resolve().parents[1] / "skills/ue5-human/fitting/tools"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, TOOLS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fitnative = _load("_ports_fitnative", "fitnative.py")
needs_lib = pytest.mark.skipif(fitnative.LIB is None, reason="fitnative shared library not built")
EXE_EXT = ".exe" if os.name == "nt" else ""


def _exe(name):
    return TOOLS / f"{name}{EXE_EXT}"


def _st(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@needs_lib
def test_solve_fit_parity():
    rng = np.random.default_rng(42)
    k, nu, m, ml = 24, 90, 140, 160
    bu = rng.normal(size=(k, nu, 3))
    inv = rng.integers(0, nu, size=m).astype(np.int32)
    dirs = rng.normal(size=(m, 3))
    sd = rng.uniform(0.2, 2.0, size=k)
    G_py = np.einsum("kij,ij->ki", bu[:, inv], dirs).T * sd
    G_bl = fitnative.solve_jacobian(bu, inv, dirs, sd)
    assert np.allclose(G_py, G_bl, atol=1e-12)

    w = rng.uniform(0.1, 2.0, size=m)
    y = rng.normal(size=m)
    L = rng.normal(size=(ml, k)) * 0.2
    x = rng.normal(size=k)
    lam, smo = 0.35, 2.4
    A = (G_py * w[:, None]).T @ (G_py * w[:, None]) + lam * np.eye(k) + smo * (L.T @ L)
    rhs = (G_py * w[:, None]).T @ (y * w) - lam * x - smo * (L.T @ (L @ x))
    dx_py = np.linalg.solve(A, rhs)
    assert np.allclose(dx_py, fitnative.solve_step(G_py, w, y, L, x, lam, smo), atol=1e-10)
    assert np.allclose(dx_py, fitnative.solve_linear(A, rhs), atol=1e-10)

    with pytest.raises(np.linalg.LinAlgError):
        fitnative.solve_linear(np.zeros((3, 3)), np.ones(3))


@needs_lib
def test_groom_fit_parity():
    rng = np.random.default_rng(52)
    tt = np.linspace(0.0, 1.0, 48)
    for n_pts in (3, 5, 8):
        P = np.cumsum(rng.normal([0.5, -0.3, -1.5], 0.4, size=(n_pts, 3)), axis=0)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.5)]
        q = CubicSpline(d, P)(np.linspace(0, d[-1], 400))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        sp_py = np.stack([np.interp(tt * s[-1], s, q[:, c]) for c in range(3)], 1)
        assert np.allclose(sp_py, fitnative.cubic_spline_resample(P, tt, dense=400), atol=1e-11)

    push = rng.uniform(0.0, 2.0, size=(120, 48)) * (rng.random((120, 48)) < 0.08)
    push[:, 0] = 0
    mp = push.copy()
    for kk in range(46, -1, -1):
        mp[:, kk] = np.maximum(mp[:, kk], mp[:, kk + 1] * 0.86)
    for kk in range(1, 48):
        mp[:, kk] = np.maximum(mp[:, kk], mp[:, kk - 1] * 0.86)
    mp *= _st(0, 0.06, tt)[None]
    assert np.allclose(mp, fitnative.off_skin_propagate(push, tt, decay=0.86, ramp_hi=0.06), atol=1e-12)


@needs_lib
def test_facepaint_and_wardrobe_fit_parity():
    # Regular grid patch with interior and boundary vertices
    nx, ny = 10, 8
    xs, ys = np.meshgrid(np.linspace(-2, 2, nx), np.linspace(-2, 2, ny))
    zs = 0.25 * (xs**2 - ys**2)
    X = np.stack([xs, ys, zs], -1).reshape(-1, 3)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            tris.append([a, a + 1, a + nx])
            tris.append([a + 1, a + nx + 1, a + nx])
    T = np.array(tris, dtype=np.int32)

    nrm = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    n_py = np.zeros_like(X)
    f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for c in range(3):
        np.add.at(n_py, T[:, c], f)
    n_py = nrm(n_py)
    VN = fitnative.mesh_normals_raw(X, T)
    assert np.allclose(n_py, VN, atol=1e-12)

    # face_hollow
    qv = X[T]
    fc = np.cross(qv[:, 1] - qv[:, 0], qv[:, 2] - qv[:, 0])
    ar = np.linalg.norm(fc, axis=1)
    cen = qv.mean(1)
    fn = nrm(fc)
    fn *= np.sign((fn * VN[T[:, 0]]).sum(1))[:, None]
    u_ = np.unique(T)
    tree = cKDTree(cen)
    h_py = np.zeros(len(X))
    for i, l in zip(u_, tree.query_ball_point(X[u_], 1.1)):
        l = np.array(l, int)
        l = l[(fn[l] @ VN[i]) > -0.3] if len(l) else l
        if len(l) < 4:
            continue
        dd = cen[l] - X[i]
        nn = np.linalg.norm(dd, axis=1)
        wt = ar[l] * (nn > 0.05)
        h_py[i] = (wt * (dd @ VN[i]) / np.maximum(nn, 0.05)).sum() / max(wt.sum(), 1e-9)
    assert np.allclose(h_py, fitnative.face_hollow(X, T, VN, r=1.1), atol=1e-11)

    # mesh_relax
    edges_all = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    Eu, cnts = np.unique(edges_all, axis=0, return_counts=True)
    rim_e = Eu[cnts == 1]
    rim_m = np.zeros(len(X), bool)
    rim_m[rim_e] = True
    dg = np.maximum(np.bincount(rim_e.ravel(), minlength=len(X)), 1)[:, None]
    dE = np.maximum(np.bincount(Eu.ravel(), minlength=len(X)), 1)[:, None]

    def mean_nb(x_, e_, d_):
        mm = np.zeros_like(x_)
        np.add.at(mm, e_[:, 0], x_[e_[:, 1]])
        np.add.at(mm, e_[:, 1], x_[e_[:, 0]])
        return mm / d_

    xr_py = X.copy()
    for i in range(12):
        kk = 0.5 if i % 2 == 0 else -0.52
        xr_py = np.where(rim_m[:, None], xr_py + kk * (mean_nb(xr_py, rim_e, dg) - xr_py), xr_py)
        xr_py = np.where(rim_m[:, None], xr_py, xr_py + (0.35 if i % 2 == 0 else -0.36) * (mean_nb(xr_py, Eu, dE) - xr_py))
    for i in range(60):
        xr_py = np.where(rim_m[:, None], xr_py + (0.5 if i % 2 == 0 else -0.51) * (mean_nb(xr_py, rim_e, dg) - xr_py), xr_py)
    xr_bl = fitnative.mesh_relax(X, rim_m.astype(np.uint8), rim_e, Eu, turns=12, rim_turns=60)
    assert np.allclose(xr_py, xr_bl, atol=1e-11)


@pytest.mark.skipif(not _exe("topology").is_file(), reason="Blood CLI topology not built")
def test_cli_topology_exe(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="<f4")
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype="<i4")
    pts[::-1].tofile(tmp_path / "combined.bin")
    pts.tofile(tmp_path / "body_v.bin")
    tris.tofile(tmp_path / "body_t.bin")
    subprocess.run([str(_exe("topology"))], cwd=tmp_path, check=True)
    got = np.load(tmp_path / "topology.npz")["tris"]
    assert got.dtype == np.int32
    assert got.tolist() == [[3, 2, 1], [3, 1, 0]]


@pytest.mark.skipif(not _exe("nape").is_file(), reason="Blood CLI nape not built")
def test_cli_nape_exe(tmp_path):
    (tmp_path / "shape").mkdir()
    (tmp_path / "heads").mkdir()
    zs = np.linspace(125.0, 156.0, 120)
    verts = np.stack([np.zeros_like(zs), -0.05 * (zs - 125.0) - np.sin(zs * 0.4), zs], 1).astype("<f4")
    verts.tofile(tmp_path / "shape/demo_body_v.bin")
    verts.tofile(tmp_path / "shape/demo_face_v.bin")
    (tmp_path / "fit_demo.json").write_text(json.dumps({"handles": {"64": [0.0, 0.0, 153.0]}}))
    (tmp_path / "heads/demo.json").write_text(json.dumps({"note": "ok"}))
    subprocess.run([str(_exe("nape")), str(tmp_path), "demo"], check=True)
    out = json.loads((tmp_path / "heads/demo.json").read_text())
    assert out["note"] == "ok" and len(out["nape"]) == 44
    Z = np.arange(132.0, 154.0, 0.5)
    back = np.array([verts[np.abs(verts[:, 2] - z) < 0.6, 1].min() for z in Z])
    zn, span = 151.0, 18.5
    yn, yb = float(np.interp(zn, Z, back)), float(np.interp(zn - span, Z, back))
    u = np.clip((zn - Z) / span, 0, 1)
    want = np.where(Z < zn, yn + (yb - yn) * u * u * (3 - 2 * u), back)
    exp_s = gaussian_filter1d(want - back, 1.2) * np.clip((Z - Z[0]) / 2, 0, 1)
    assert np.allclose([r[1] for r in out["nape"]], np.round(exp_s, 3), atol=1e-3)


@pytest.mark.skipif(not _exe("earmove").is_file(), reason="Blood CLI lattice exes not built")
def test_cli_lattice_exes(tmp_path):
    (tmp_path / "ward").mkdir()
    (tmp_path / "heads").mkdir()
    (tmp_path / "roster").mkdir()
    rng = np.random.default_rng(7)
    face = rng.uniform([-8, -5, 145], [8, 10, 165], size=(500, 3)).astype("<f4")
    face.tofile(tmp_path / "ward/posed_demo_face_v.bin")
    (tmp_path / "fit_demo.json").write_text(json.dumps({"handles": {"18": [4.0, 8.0, 156.0], "22": [-4.0, 8.0, 156.0]}}))
    (tmp_path / "posture.json").write_text(json.dumps({"demo": {"fwd": 0.5}}))
    (tmp_path / "roster/demo.py").write_text(
        "{'ear_move': [(-3, 0), (0, 0.3), (3, 0)], 'head_wide': [(-5, 0), (0, 0.2), (5, 0)], 'nose_wide': [(-4, 0), (-1, 0.1), (1, 0)], 'nose_wing': 1.5}\n"
    )
    for name in ("earmove", "headwide", "nosewide"):
        (tmp_path / "heads/demo.json").write_text(json.dumps({"push3": []}))
        subprocess.run([str(_exe(name)), str(tmp_path), "demo"], check=True)
        entry = json.loads((tmp_path / "heads/demo.json").read_text())["push3"][0]
        assert entry["f"] == 0.5
        grid = np.array(entry["grid"])
        assert grid.ndim == 4 and grid.shape[3] == 3 and np.isfinite(grid).all()
        assert np.abs(grid).max() > 0.01


@pytest.mark.skipif(not _exe("jawline").is_file(), reason="Blood CLI jawline not built")
def test_cli_jawline_exe(tmp_path):
    (tmp_path / "ward").mkdir()
    (tmp_path / "heads").mkdir()
    (tmp_path / "roster").mkdir()
    xs, ys = np.meshgrid(np.linspace(2.0, 6.0, 6), np.linspace(0.0, 4.0, 6))
    zs = 148.0 + 0.2 * xs**2 - 0.1 * ys**2
    verts = np.stack([xs, ys, zs], -1).reshape(-1, 3).astype("<f4")
    tris = []
    for j in range(5):
        for i in range(5):
            a = j * 6 + i
            tris.append([a, a + 1, a + 6])
            tris.append([a + 1, a + 7, a + 6])
    tris = np.array(tris, dtype="<i4")
    mats = np.full(len(tris), 8, dtype="<i4")
    verts.tofile(tmp_path / "ward/posed_demo_face_v.bin")
    tris.tofile(tmp_path / "ward/posed_demo_face_t.bin")
    mats.tofile(tmp_path / "ward/posed_demo_face_m.bin")
    (tmp_path / "posture.json").write_text(json.dumps({"demo": {"fwd": 0.2}}))
    (tmp_path / "heads/demo.json").write_text(json.dumps({"push3": []}))
    (tmp_path / "roster/demo.py").write_text(
        "{'jawline': {'line': [(0.0, 149.0), (4.0, 149.0)], 'near': 1.5, 'far': 4.0, 'side': 1.5, 'top': 155.0, 'round': 0.8}}\n"
    )
    subprocess.run([str(_exe("jawline")), str(tmp_path), "demo"], check=True)
    jaw_v = np.fromfile(tmp_path / "tmp/jaw_v.bin", "<f4").reshape(-1, 3)
    assert jaw_v.shape == verts.shape and np.isfinite(jaw_v).all()
    assert len(json.loads((tmp_path / "heads/demo.json").read_text())["push3"]) == 1


@pytest.mark.skipif(not _exe("hd/edges").is_file(), reason="Blood CLI edges not built")
def test_cli_edges_and_checks_headless(tmp_path):
    (tmp_path / "hd").mkdir()
    (tmp_path / "ward").mkdir()
    out = {
        "front": [[z, [[-10.0, 10.0]], [[-10.5, 10.5]]] for z in range(12, 146, 2)],
        "back": [[z, [[-10.0, 10.0]], [[-10.5, 10.5]]] for z in range(12, 146, 2)],
        "side": [[z, [[-8.0, 8.0]], [[-8.2, 8.2]]] for z in range(12, 146, 2)],
    }
    (tmp_path / "hd/demo_out.json").write_text(json.dumps(out))
    r = subprocess.run([str(_exe("hd/edges")), "demo", "--work", str(tmp_path)], capture_output=True, text=True, check=True)
    assert "half" in r.stdout and "0.5" in r.stdout

    # Synthetic standing body vertices for checks_headless
    rng = np.random.default_rng(1)
    pts = rng.uniform([-16, -8, 60], [16, 8, 120], size=(800, 3)).astype("<f4")
    pts.tofile(tmp_path / "ward/posed_demo_body_v.bin")
    rc = subprocess.run([str(_exe("checks_headless")), str(tmp_path), "demo"], capture_output=True, text=True)
    assert "hollow at the outside of the seat" in rc.stdout
    assert "outline from the front" in rc.stdout
    assert "crotch at" in rc.stdout


@pytest.mark.skipif(not _exe("outline").is_file(), reason="Blood CLI image tools not built")
def test_cli_image_tools_png_codec(tmp_path):
    cv2 = pytest.importorskip("cv2")
    (tmp_path / "refs").mkdir()
    (tmp_path / "tex").mkdir()
    (tmp_path / "roster").mkdir()
    (tmp_path / "roster/demo.py").write_text("{'white_sheet': False, 'despot_top': 0.17, 'despot_side': 0.30}\n")

    # outline.exe on a synthetic 2-panel RGB PNG
    sheet = np.full((180, 240, 3), 240, dtype=np.uint8)
    sheet[20:160, 25:85] = (40, 60, 120)
    sheet[20:160, 145:205] = (40, 60, 120)
    cv2.imwrite(str(tmp_path / "refs/demo_body.png"), sheet)
    subprocess.run([str(_exe("outline")), "demo", "--work", str(tmp_path)], check=True)
    mask = cv2.imread(str(tmp_path / "shots/mask_demo.png"), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (180, 240) and (mask > 0).sum() > 10000

    # despot.exe & neckflat.exe round-trip on a real 128x128 RGB PNG
    tex = np.full((128, 128, 3), (120, 150, 190), dtype=np.uint8)
    tex[40:50, 40:50] = (60, 80, 110)
    cv2.imwrite(str(tmp_path / "tex/demo_face_r9.png"), tex)
    subprocess.run([str(_exe("despot")), str(tmp_path), "demo"], check=True)
    out_d = cv2.imread(str(tmp_path / "tex/demo_face_r9.png"), cv2.IMREAD_UNCHANGED)
    assert out_d.shape == (128, 128, 3) and out_d.dtype == np.uint8
    subprocess.run([str(_exe("neckflat")), str(tmp_path), "demo"], check=True)
    out_n = cv2.imread(str(tmp_path / "tex/demo_face_r9.png"), cv2.IMREAD_UNCHANGED)
    assert out_n.shape == (128, 128, 3) and out_n.dtype == np.uint8


@pytest.mark.parametrize("tool", ["court", "sash"])
def test_outfit_cli_paths(tmp_path, tool):
    exe = _exe(tool)
    if not exe.is_file():
        pytest.skip("standalone tool not built")
    for tag in ("x", "../a_01", "demo_1", "demo_aa"):
        result = subprocess.run([str(exe), str(tmp_path), tag], capture_output=True, text=True)
        assert result.returncode == 2 and "usage" in result.stderr
    result = subprocess.run([str(exe), str(tmp_path), "sample_03"], capture_output=True,
                            text=True, env=dict(os.environ, FIT_REVIEW="custom"))
    assert result.returncode == 1
    expected = "sample_03_top.npz" if tool == "sash" else "custom/sample_body_"
    assert expected in result.stderr.replace(chr(92), "/")


@pytest.mark.parametrize("tool", ["seen", "likeface", "facepush"])
def test_measurement_cli_usage(tool):
    if not _exe(tool).is_file():
        pytest.skip("standalone tool not built")
    result = subprocess.run([str(_exe(tool))], capture_output=True, text=True)
    assert result.returncode == 2 and tool in result.stderr


def test_likeface_rejects_incomplete_pairs(tmp_path):
    if not _exe("likeface").is_file():
        pytest.skip("standalone tool not built")
    points = tmp_path / "points.bin"
    points.write_bytes(bytes(468 * 12))
    result = subprocess.run([str(_exe("likeface")), str(points)], capture_output=True, text=True)
    assert result.returncode == 1 and "pairs" in result.stderr
