"""peclet.pnm._morse.cert and the share flag.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_morse_cert.py
(registered as the `pnm_scene_plateau` ctest under PECLET_PNM_BUILD_TESTS).

- pnm_scene_plateau (M.6 .11; DERIV (b)): three z-aligned boxes rotated about z (non-periodic: box
  40, h = 0.25; the reference u5 scene). CERT of the 3-subset with index 2 and the window
  geometry: certified, status 1 (plateau), x_w at the segment midpoint (z = 0 and the xy minimiser
  of the 2-D problem, by SciPy SLSQP as the study's reference) within 1e-6 h.
- a periodic 2x2x2 simple-cubic sphere lattice (L = 2a, R = 0.45a): CERT of 4 corner spheres of
  one cell forming a regular tetrahedron, with index 3 is certified at the body centre (<= 1e-9 a), F = (sqrt3/2)a - R (<= 1e-12
  relative), |Gamma| = 8, key of 8 entries; the same 4 spheres with index 2 are absent (index).
- share flag (M.1.1): an instance of three cylinders through one axis (a trilobe) gets 1, three
  disjoint spheres of one instance get 0, single-leaf instances 0.
The study's gates (classes, x, F and keys on every memo T of the beds) are scripts/d1p/cmp_cert.py.
"""

import sys

import numpy as np

import peclet.pnm as pnm

M = pnm._morse
fails = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def Rz(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def box_dist(x, c, R, hh):
    q = (x - c) @ R
    v = q - np.clip(q, -hh, hh)
    return float(np.linalg.norm(v))


def plateau():
    C = np.array([[0.0, 0, 0], [2.0, 0, 0], [0.9, 1.7, 0]])
    rot = np.array([Rz(t) for t in (0.3, 1.1, 2.0)])
    par = np.tile([0.55, 0.45, 2.0], (3, 1))
    h, Lb = 0.25, 40.0
    tab = dict(typ=np.ones(3, np.int64), cen=C, rot=rot, par=par, part=np.arange(3),
               share=np.zeros(3, np.int8), L=np.full(3, Lb), corner=np.full(3, -Lb / 2), h_min=h,
               h_max=h)
    r = M.cert(tab, np.array([[[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]]]), index=2, window=True)
    try:
        from scipy.optimize import minimize
    except ImportError:  # the midpoint reference needs SciPy
        print("SKIP pnm_scene_plateau: SciPy is not available")
        sys.exit(77)

    def cons(z):
        return z[3] - np.array([box_dist(z[:3], C[i], rot[i], par[i]) for i in range(3)])

    z0 = np.r_[C.mean(0), max(box_dist(C.mean(0), C[i], rot[i], par[i]) for i in range(3))]
    ref = minimize(lambda z: z[3], z0, method="SLSQP", constraints=[dict(type="ineq", fun=cons)],
                   options=dict(ftol=1e-16, maxiter=1000))
    mid = np.r_[ref.x[:2], 0.0]
    d = float(np.linalg.norm(r["xw_xyz"][0] - mid)) / h
    check(r["raw"][0] == 0 and r["cls"][0] == 0, f"plateau: certified (raw {r['raw'][0]}, cls "
          f"{r['cls'][0]}, cause {r['cause'][0]})")
    check(r["status"][0] == 1, f"plateau: status 1 (got {r['status'][0]}; ext {r['ext'][0]}, "
          f"HL*F {r['HL'][0] * r['F'][0]:.2e})")
    check(d <= 1e-6, f"plateau: |x_w - midpoint| = {d:.2e} h <= 1e-6 h")
    check(abs(abs(r["n_xyz"][0][2]) - 1.0) <= 1e-9, f"plateau: axis = +-z ({r['n_xyz'][0]})")


def lattice():
    a, R = 1.0, 0.45
    c = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * a
    n = len(c)
    h = 2 * a / 32
    tab = dict(typ=np.zeros(n, np.int64), cen=c, rot=np.tile(np.eye(3), (n, 1, 1)),
               par=np.c_[np.full(n, R), np.zeros((n, 2))], part=np.arange(n),
               share=np.zeros(n, np.int8), L=np.full(3, 2 * a), corner=np.zeros(3), h_min=h,
               h_max=h)
    # corners (0,0,0), (0,1,1), (1,0,1), (1,1,0) (flat 4i + 2j + k): a regular tetrahedron, whose minimax
    # point is the body centre. (Corners 0, 1, 2, 4 are not: their smallest enclosing ball is centred at
    # (1/3, 1/3, 1/3) with the origin inside, so CERT correctly returns inactive.)
    T = np.array([[[0, 0, 0, 0], [3, 0, 0, 0], [5, 0, 0, 0], [6, 0, 0, 0]]])
    r = M.cert(tab, T, index=3)
    Rp = np.sqrt(3) / 2 * a - R
    dx = float(np.linalg.norm(r["x_xyz"][0] - 0.5 * a))
    check(r["raw"][0] == 0, f"lattice: certified index 3 (raw {r['raw'][0]}, cause {r['cause'][0]})")
    check(dx <= 1e-9 * a, f"lattice: |x - body centre| = {dx:.1e} a <= 1e-9 a")
    check(abs(r["F"][0] - Rp) / Rp <= 1e-12, f"lattice: F rel. error {abs(r['F'][0] - Rp) / Rp:.1e}")
    check(r["nG"][0] == 8 and r["nkey"][0] == 8, f"lattice: |Gamma| {r['nG'][0]}, key {r['nkey'][0]}")
    r2 = M.cert(tab, T, index=2)
    check(r2["raw"][0] == 1 and r2["cause"][0] == 5, f"lattice: index 2 sought -> absent (index) "
          f"(raw {r2['raw'][0]}, cause {r2['cause'][0]})")


def share():
    Ry2z = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    lobes = np.array([[0.3 * np.cos(t), 0.3 * np.sin(t), 0.0] for t in (0, 2.1, 4.2)])
    cen = np.r_[lobes + 2.0, [[5.0, 5.0, 5.0], [6.5, 5.0, 5.0], [5.0, 6.5, 5.0]], [[2.0, 6.0, 6.0]]]
    typ = np.array([2, 2, 2, 0, 0, 0, 0])
    par = np.array([[0.4, 1.0, 0]] * 3 + [[0.5, 0, 0]] * 4)
    rot = np.array([Ry2z] * 3 + [np.eye(3)] * 4)
    tab = dict(typ=typ, cen=cen, rot=rot, par=par, part=np.array([0, 0, 0, 1, 1, 1, 2]),
               L=np.full(3, 8.0), corner=np.zeros(3), h_min=0.125, h_max=0.125)
    sh = M.leaves(tab)["share"]
    check(list(sh) == [1, 1, 1, 0, 0, 0, 0], f"share flags {list(sh)} == [1, 1, 1, 0, 0, 0, 0]")


plateau()
lattice()
share()
print("PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
