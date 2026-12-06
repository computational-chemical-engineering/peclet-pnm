"""peclet.pnm._morse.ascend and minnorm: ASC pass 1.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_morse_ascend.py
(registered as the `pnm_python_morse_ascend` ctest under PECLET_PNM_BUILD_TESTS).

A periodic 2x2x2 simple-cubic lattice of spheres (L = 2a, R = 0.45a, 32^3 cells) as a study leaf
table:
- the start set is the cells with phi(centre) > -sqrt(3) h (numpy, same operation order);
- every ascent stops (flag 0) at a body centre, |y - centre| <= 1e-6 a, f = (sqrt(3)/2) a - R to
  |y - centre| (phi is 1-Lipschitz), with |S| = 8: the 8 corner spheres of that cell, as leaf
  images in canonical order;
- M.1.2 inertness: Verlet radius h and 4h, half the coarse bins and reversed start order give
  bitwise-identical outputs;
- Wolfe's min-norm on small sets: one point, an antipodal pair, the three axes.
The bitwise comparison with the study's numba oracle is the study's gate (scripts/d1p/cmp_asc.py).
"""

import sys

import numpy as np

import peclet.pnm as pnm

M = pnm._morse
A, R, N = 1.0, 0.45, 32
L = 2 * A
H = L / N


def table():
    c = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * A
    n = len(c)
    return dict(typ=np.zeros(n, np.int64), cen=c, rot=np.tile(np.eye(3), (n, 1, 1)),
                par=np.c_[np.full(n, R), np.zeros((n, 2))], part=np.arange(n), share=np.zeros(n, np.int8),
                L=np.full(3, L), corner=np.zeros(3), h_min=H, h_max=H)


GRID = dict(shape_zyx=(N, N, N), spacing_zyx=(H, H, H), corner_zyx=(0.0, 0.0, 0.0))


def phi_numpy(X, t):
    f = np.full(len(X), np.inf)
    for c in t["cen"]:
        for k in np.ndindex(3, 3, 3):
            cc = c + (np.array(k) - 1) * L
            d = X - cc
            f = np.minimum(f, np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) - R)
    return f


def main():
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)

    t = table()
    r = M.ascend(t, **GRID)
    i = np.arange(N * N * N)
    X = np.stack([i % N, (i // N) % N, i // (N * N)], 1) * 1.0
    X = (X + 0.5) * H
    keep = np.flatnonzero(phi_numpy(X, t) > -np.sqrt(3) * H)
    check(np.array_equal(r["flat"], keep), f"start set {len(r['flat'])} != numpy {len(keep)}")
    check(np.array_equal(r["x0_xyz"], X[keep]), "start centres differ")
    y = r["y_xyz"]
    centre = (np.floor(y / A) + 0.5) * A
    dist = np.linalg.norm(y - centre, axis=1)
    fexp = np.sqrt(3) / 2 * A - R
    check(np.all(r["flag"] == 0), f"{int(np.sum(r['flag'] != 0))} ascents capped")
    check(dist.max() <= 1e-6 * A, f"max |y - body centre| {dist.max():.3g} > 1e-6 a")
    check(np.all(np.abs(r["f"] - fexp) <= dist + 1e-12 * A),  # phi is 1-Lipschitz
          f"max |f - f_exp| {np.abs(r['f'] - fexp).max():.3g}")
    check(np.all(r["nS"] == 8), f"nS != 8 at {int(np.sum(r['nS'] != 8))} starts (max {r['max_nS']})")
    S = r["S"]
    check(np.all(S[:, 8:] == -(1 << 40)), "unused S rows not filled with -(1 << 40)")
    j = int(np.argmax(r["f"]))
    Sj = S[j, :8]
    check(sorted(map(tuple, Sj.tolist())) == list(map(tuple, Sj.tolist())), "S not in canonical order")
    corners = t["cen"][Sj[:, 0]] + Sj[:, 1:] * L
    check(np.allclose(np.linalg.norm(corners - centre[j], axis=1), np.sqrt(3) / 2 * A, atol=1e-12),
          "S of a start is not the 8 corner spheres of its cell")
    check(r["verlet_fallbacks"] == 0, f"Verlet fallbacks {r['verlet_fallbacks']}")

    fields = ("y_xyz", "f", "flag", "iterations", "nS", "S")
    x0 = r["x0_xyz"]
    nc = r["bins"]["bins_per_axis_xyz"][0]
    for name, kw, rev in (("Delta=h", dict(verlet_delta=H), False), ("Delta=4h", dict(verlet_delta=4 * H), False),
                          ("n_c/2", dict(bins_per_axis=max(1, nc // 2)), False), ("reversed", {}, True)):
        v = M.ascend(t, x_xyz=x0[::-1].copy() if rev else x0, **GRID, **kw)
        for k in fields:
            a, b = np.asarray(v[k]), np.asarray(r[k])
            if rev:
                a = a[::-1]
            same = np.array_equal(a.view(np.uint64), b.view(np.uint64)) if a.dtype.kind == "f" else np.array_equal(a, b)
            check(same, f"{name}: {k} not bitwise to the default run")

    V = np.zeros((3, 3, 3))
    V[0, 0] = (0.6, 0.0, 0.8)
    V[1, :2] = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)]
    V[2] = np.eye(3)
    g, gn = M.minnorm(V, np.array([1, 2, 3], np.int32))
    check(np.array_equal(g[0], V[0, 0]) and gn[0] == 1.0, f"minnorm one point {g[0]} {gn[0]}")
    check(gn[1] <= 1e-14, f"minnorm antipodal pair |g| = {gn[1]:.3g}")
    check(np.allclose(g[2], 1.0 / 3.0, rtol=0, atol=1e-15), f"minnorm axes {g[2]}")

    for f in fails:
        print("FAIL:", f)
    print(f"test_morse_ascend: {'PASS' if not fails else 'FAIL'} ({len(r['flat'])} starts, "
          f"max iterations {int(r['iterations'].max())}, max active {r['max_active']})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
