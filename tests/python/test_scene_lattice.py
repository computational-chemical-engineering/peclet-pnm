"""pnm_scene_lattice, the windows and network parts: P8 window rays and P10 rows of extract_network_flow(segmentation="morse") on a periodic 2x2x2
simple-cubic sphere lattice, L = 2a, 64^3, for R = a/2 and R = 0.45a.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_scene_lattice.py
(registered as the `pnm_scene_lattice` ctest under PECLET_PNM_BUILD_TESTS).

Pores sit at the body centres of the cubes of sphere centres; each square face of such a cube is
a window with the four spheres at its corners. Per case:
- 24 ray-tested windows (2 per neighbouring pore pair), every one passing: 0 cap hits, 0 G-OVL
  failures;
- R_ins = (sqrt(2)/2) a - R to 1e-9 relative;
- the ray normal = +-axis to 1e-9;
- the ray-region centroid (x_w + c_off, and the anchor form of window_c) at the face centre to
  1e-9 a;
- at R = a/2 (touching spheres), the window area a^2 (1 - pi/4) to 5e-5 relative.
Network part (D1p.8), per case:
- 8 merged pores, their centres (pore_center_zyx) at the 8 distinct body centres to 1e-9 a;
- R_p = (sqrt(3)/2) a - R to 1e-12 relative (pore_R of each merged pore's top);
- 24 window throats, 2 per neighbouring pair with distinct throat_image; no status 2/4/5 (no voxel rows);
- legs = +-(a/2) axis (the window's axis) to 1e-9 a;
- G-WRAP clean: (i) no P7 pore or throat with kFrameWraps, (ii) no interior / self-loop wrap and none untracked;
- V_p (pore_fluid_volume) of each pore within 2 % of a^3 - (4/3) pi R^3; scene_sdf_mismatch <= 1e-5.
Throws, per case, on the public entry (RuntimeError naming the cause): an axes-swapped scene
(x <-> z, scene_sdf_mismatch above 0.5), a HollowCylinder leaf and a non-cubic box.
"""

import sys

import numpy as np

import peclet.pnm as pnm

SPHERE, HOLLOW = 1, 2
N, A = 64, 0.5
L = 2 * A
H = L / N
CORNER_XYZ = np.array([0.25, -0.5, 0.125])
fails = []


def check(c, msg):
    if not c:
        fails.append(msg)


def lattice(R):
    cen = [CORNER_XYZ + (np.array([i, j, k]) + 0.5) * A for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    ni = np.array([SPHERE, -1, -1], np.int32)
    nr = np.array([R] + [0.0] * 7 + [0, 0, 0, 0, 0, 0, 1, 1.0], float)
    ii = np.array([[0, -1] for _ in cen], np.int32).ravel()
    ir = np.array([list(c) + [0, 0, 0, 1, 1.0] + [0] * 9 + [0.0] for c in cen], float).ravel()
    c = (np.arange(N) + 0.5) * H
    Z, Y, X = np.meshgrid(c + CORNER_XYZ[2], c + CORNER_XYZ[1], c + CORNER_XYZ[0], indexing="ij")
    P = np.stack([X, Y, Z], -1)
    f = np.full(X.shape, np.inf)
    for q in cen:
        D = P - q
        D -= L * np.round(D / L)
        f = np.minimum(f, np.linalg.norm(D, axis=-1) - R)
    return (ni, nr, ii, ir), f.astype(np.float32)


def entry(sdf, scene):
    """The public Morse entry on the lattice grid (open faces = fluid cells, zero fields)."""
    z = np.zeros(sdf.shape)
    o = np.ascontiguousarray((sdf > 0).astype(float))
    return pnm.extract_network_flow(sdf, list(CORNER_XYZ[::-1] + H / 2), [H] * 3, z, z, z, z, o, o, o,
                                    [0.0, 0.0, 0.0], segmentation="morse", scene=scene)


def raises(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as e:
        return text in str(e)
    return False


def hollow_scene():
    """One HollowCylinder leaf (outside the Morse scope, M.1.1) in core's flat encoding."""
    ni = np.array([HOLLOW, -1, -1], np.int32)
    nr = np.array([0.3, 0.4, 0.05] + [0.0] * 5 + [0, 0, 0, 0, 0, 0, 1, 1.0], float)
    ii = np.array([0, -1], np.int32)
    ir = np.array([0.5, 0.5, 0.5, 0, 0, 0, 1, 1.0] + [0] * 9 + [0.0], float)
    return ni, nr, ii, ir


def throws(scene, sdf, tag):
    """.11: the public call raises on a swapped-axes scene, a HollowCylinder leaf and a non-cubic box."""
    ni, nr, ii, ir = scene
    sw = ir.reshape(-1, 18).copy()
    sw[:, [0, 2]] = sw[:, [2, 0]]
    nc = np.ascontiguousarray(sdf[:, :, :N // 2])
    check(raises(lambda: entry(sdf, (ni, nr, ii, sw.ravel())), "scene_sdf_mismatch"),
          f"{tag}: swapped-axes scene did not raise")
    check(raises(lambda: entry(sdf, hollow_scene()), "hollow_cylinder"), f"{tag}: HollowCylinder did not raise")
    check(raises(lambda: entry(nc, scene), "cubic"), f"{tag}: non-cubic box did not raise")


def face_dist(c_xyz, axis):
    """Distance of c to the nearest face centre whose normal is `axis` (corner + a/2 along it)."""
    off = np.zeros(3)
    off[axis] = A / 2
    m = np.mod(c_xyz - CORNER_XYZ - off, A)
    return float(np.linalg.norm(np.minimum(m, A - m)))


def case(R, tag):
    scene, sdf = lattice(R)
    r = entry(sdf, scene)
    v = np.asarray(r["ray_verdict"])
    t = v >= 0
    rc = r["counters"]["rays"]
    check(int(t.sum()) == 24, f"{tag}: {int(t.sum())} ray-tested windows, expected 24")
    check(bool(np.all(v[t] == 0)), f"{tag}: verdicts {np.unique(v[t]).tolist()} (expected all pass)")
    check(rc["cap"] == 0 and rc["ovl"] == 0, f"{tag}: cap hits {rc['cap']}, G-OVL failures {rc['ovl']}")
    rins = np.asarray(r["window_rins"])[t]
    ref = np.sqrt(2) / 2 * A - R
    e = float(np.max(np.abs(rins / ref - 1)))
    check(e <= 1e-9, f"{tag}: R_ins rel err {e:.3g} > 1e-9")
    nz = np.asarray(r["window_n_zyx"])[t][:, ::-1]           # x-y-z
    ax = np.argmax(np.abs(nz), axis=1)
    en = max(float(np.max(np.abs(np.abs(nz[i, ax[i]]) - 1))) for i in range(len(ax)))
    eo = max(float(np.max(np.abs(np.delete(nz[i], ax[i])))) for i in range(len(ax)))
    check(max(en, eo) <= 1e-9, f"{tag}: normal != +-axis by {max(en, eo):.3g}")
    xw = np.asarray(r["windows"]["xstar_zyx"])[t][:, ::-1]
    co = np.asarray(r["ray_c_off_zyx"])[t][:, ::-1]
    cw = np.asarray(r["window_c_zyx"])[t][:, ::-1]
    anc = np.floor(np.mod(xw - CORNER_XYZ, L) / H).astype(np.int64) % N
    ec = max(face_dist(xw[i] + co[i], ax[i]) for i in range(len(ax)))
    ea = max(face_dist(CORNER_XYZ + (anc[i] + 0.5) * H + cw[i], ax[i]) for i in range(len(ax)))
    check(max(ec, ea) <= 1e-9 * A, f"{tag}: centroid off the face centre by {ec:.3g} / {ea:.3g} (> 1e-9 a)")
    msg = (f"{tag}: windows {int(t.sum())} pass {rc['pass']} cap {rc['cap']} ovl {rc['ovl']}; R_ins {e:.2e}; "
           f"n {max(en, eo):.2e}; centroid {max(ec, ea) / A:.2e} a")
    if R == A / 2:
        area = np.asarray(r["window_area"])[t]
        ea_ = float(np.max(np.abs(area / (A * A * (1 - np.pi / 4)) - 1)))
        check(ea_ <= 5e-5, f"{tag}: area rel err {ea_:.3g} > 5e-5")
        msg += f"; area {ea_:.2e}"
    print(msg)
    network(r, R, tag)
    volume_mismatch(r, R, tag)
    throws(scene, sdf, tag)


def volume_mismatch(r, R, tag):
    """.11: V_p of each of the 8 pores within 2 % of a^3 - (4/3) pi R^3; scene_sdf_mismatch <= 1e-5."""
    vp = np.asarray(r["pore_fluid_volume"])
    ev = float(np.max(np.abs(vp / (A ** 3 - 4 / 3 * np.pi * R ** 3) - 1), initial=0.0))
    check(len(vp) == 8 and ev <= 0.02, f"{tag}: {len(vp)} pore volumes, V_p rel err {ev:.3g} > 2 %")
    mm = float(r["scene_sdf_mismatch"])
    check(mm <= 1e-5, f"{tag}: scene_sdf_mismatch {mm:.3g} > 1e-5")
    print(f"{tag}: V_p rel err {ev:.2e}; scene_sdf_mismatch {mm:.2e}; throws (swapped, hollow, non-cubic) checked")


def network(r, R, tag):
    """.11 network part (P10 rows and pores)."""
    X = np.asarray(r["pore_center_zyx"])[:, ::-1]                # x-y-z
    body = np.array([CORNER_XYZ + np.array([i, j, k]) * A for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    check(len(X) == 8, f"{tag}: {len(X)} merged pores, expected 8")
    D = X[:, None, :] - body[None, :, :]
    D -= L * np.round(D / L)
    dist = np.linalg.norm(D, axis=-1)
    nearest = np.argmin(dist, axis=1)
    ex = float(np.max(np.min(dist, axis=1), initial=0.0))
    check(ex <= 1e-9 * A and len(set(nearest.tolist())) == len(X) == 8,
          f"{tag}: pore centres off the body centres by {ex / A:.3g} a (distinct {len(set(nearest.tolist()))})")
    Rp = np.asarray(r["pore_R"])[np.asarray(r["pore_rep"]) - 1]
    er = float(np.max(np.abs(Rp / (np.sqrt(3) / 2 * A - R) - 1), initial=0.0)) if len(Rp) else np.inf
    check(er <= 1e-12, f"{tag}: R_p rel err {er:.3g} > 1e-12")
    st, th = np.asarray(r["throat_status"]), np.asarray(r["throats"])
    win = np.asarray(r["throat_window"]) >= 0
    img = np.asarray(r["throat_image_zyx"])
    bad = int(np.isin(st, (2, 4, 5)).sum())
    check(bad == 0, f"{tag}: {bad} rows of status 2/4/5")
    check(int(win.sum()) == 24 and len(st) == 24, f"{tag}: {int(win.sum())} window throats of {len(st)} rows, expected 24")
    pairs = {}
    for i in np.flatnonzero(win):
        pairs.setdefault(tuple(sorted(th[i].tolist())), []).append(tuple(img[i].tolist()))
    okp = len(pairs) == 12 and all(len(v) == 2 and v[0] != v[1] for v in pairs.values())
    check(okp, f"{tag}: pairs {len(pairs)} with images {sorted(pairs.values())[:3]}... (expected 12 x 2 distinct)")
    lg = np.asarray(r["legs_zyx"])[:, :, ::-1]                    # (M, 2, 3) x-y-z
    nz = np.asarray(r["window_n_zyx"])[:, ::-1]
    el = 0.0
    for i in range(len(st)):
        ax = int(np.argmax(np.abs(nz[i])))
        for s_ in range(2):
            e_ = np.zeros(3)
            e_[ax] = np.sign(lg[i, s_, ax]) * A / 2
            el = max(el, float(np.max(np.abs(lg[i, s_] - e_))))
    check(el <= 1e-9 * A, f"{tag}: legs off +-(a/2) axis by {el / A:.3g} a")
    ir = r["image_report"]
    w1 = int(np.count_nonzero(np.asarray(r["pnm_pore_frame_status"]) & 1)
             + np.count_nonzero(np.asarray(r["pnm_throat_frame_status"]) & 1))
    w2 = len(ir["wrap2"]) + len(ir["untracked"])
    check(w1 == 0 and w2 == 0, f"{tag}: G-WRAP (i) {w1}, (ii) {w2}")
    print(f"{tag}: network pores {len(X)} centres {ex / A:.2e} a; R_p {er:.2e}; window throats {int(win.sum())}, "
          f"pairs {len(pairs)}; status 2/4/5 {bad}; legs {el / A:.2e} a; G-WRAP (i) {w1} (ii) {w2}")


def main():
    case(A / 2, "R=a/2")
    case(0.45 * A, "R=0.45a")
    if fails:
        print("FAIL\n  " + "\n  ".join(fails))
        return 1
    print("PASS pnm_scene_lattice (windows, network)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
