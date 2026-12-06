"""peclet.pnm._morse scene ingestion and candidate queries.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_morse_scene.py
(registered as the `pnm_python_morse_scene` ctest under PECLET_PNM_BUILD_TESTS).

A small periodic union of spheres, a box and a two-lobe cylinder union in core's flat encoding
(3 ints + 16 reals per node, 2 ints + 18 reals per instance), against a float32 numpy SDF:
- scene_sdf_mismatch of the right scene <= 1e-5; the axes-swapped scene (x <-> z) RAISES;
- scenes outside M.1.1 raise: a HollowCylinder leaf, an intersection node, a cone with
  rBottom != rTop, a non-cubic box;
- the LeafTable: leaf order instance-major / left to right, owner, share (1 when an instance's leaves
  overlap, else 0), R_l and rho_l;
- the M.1.2 inertness: phi bitwise across bin counts, Verlet radii and through a Verlet list built
  at a nearby reference point.
"""

import sys

import numpy as np

import peclet.pnm as pnm

M = pnm._morse
SPHERE, HOLLOW, BOX, CONE, UNION, INTER = 1, 2, 3, 7, 32, 33
L, N = 2.0, 64
H = L / N


def node(kind, params=(), aux=(-1, -1), t=(0, 0, 0), q=(0, 0, 0, 1)):
    p = list(params) + [0.0] * (8 - len(params))
    return [kind, aux[0], aux[1]], p + list(t) + list(q) + [1.0]


def scene(nodes, insts):
    ni = np.array([n[0] for n in nodes], np.int32).ravel()
    nr = np.array([n[1] for n in nodes], float).ravel()
    ii = np.array([[root, -1] for root, _ in insts], np.int32).ravel()
    ir = np.array([list(t) + [0, 0, 0, 1, 1.0] + [0] * 9 + [0.0] for _, t in insts], float).ravel()
    return ni, nr, ii, ir


SPH = [(0.31, 0.42, 0.55), (1.37, 0.81, 1.12), (0.66, 1.58, 1.71)]
R = 0.35
BOXC, BOXH = (1.52, 1.61, 0.36), (0.22, 0.18, 0.27)


def base_nodes():
    return [node(SPHERE, [R]), node(BOX, list(BOXH)),
            node(CONE, [0.12, 0.12, 0.2], t=(-0.15, 0, 0)), node(CONE, [0.12, 0.12, 0.2], t=(0.15, 0, 0)),
            node(UNION, aux=(2, 3))]


def good_scene():
    insts = [(0, c) for c in SPH] + [(1, BOXC), (4, (1.05, 0.25, 0.4))]
    return scene(base_nodes(), insts)


def sdf_numpy():
    c = (np.arange(N) + 0.5) * H
    Z, Y, X = np.meshgrid(c, c, c, indexing="ij")
    P = np.stack([X, Y, Z], -1)

    def mi(D):
        return D - L * np.round(D / L)

    f = np.full(X.shape, np.inf)
    for s in SPH:
        f = np.minimum(f, np.linalg.norm(mi(P - s), axis=-1) - R)
    q = np.abs(mi(P - BOXC)) - BOXH
    f = np.minimum(f, np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0))
    for dx in (-0.15, 0.15):
        D = mi(P - (1.05 + dx, 0.25, 0.4))
        rr, yy = np.hypot(D[..., 0], D[..., 2]) - 0.12, np.abs(D[..., 1]) - 0.2
        f = np.minimum(f, np.hypot(np.maximum(rr, 0), np.maximum(yy, 0)) + np.minimum(np.maximum(rr, yy), 0))
    return f.astype(np.float32)


GRID = dict(shape_zyx=[N, N, N], spacing_zyx=[H, H, H], corner_zyx=[0.0, 0.0, 0.0])


def raises(fn, needle):
    try:
        fn()
    except RuntimeError as e:
        return needle in str(e)
    return False


def main():
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)

    sdf = sdf_numpy()
    sc = good_scene()
    r = M.phi(sc, sdf=sdf, **GRID)
    check(r["scene_sdf_mismatch"] <= 1e-5, f"mismatch {r['scene_sdf_mismatch']:.3g} > 1e-5")

    ni, nr, ii, ir = sc
    sw = ir.reshape(-1, 18).copy()
    sw[:, [0, 2]] = sw[:, [2, 0]]
    check(raises(lambda: M.phi((ni, nr, ii, sw.ravel()), sdf=sdf, **GRID), "scene_sdf_mismatch"),
          "swapped-axes scene did not raise")

    hol = scene([node(HOLLOW, [0.3, 0.4, 0.05])], [(0, (1, 1, 1))])
    check(raises(lambda: M.leaves(hol, **GRID), "hollow_cylinder"), "HollowCylinder did not raise")
    inter = scene([node(SPHERE, [0.3]), node(BOX, [0.2, 0.2, 0.2]), node(INTER, aux=(0, 1))], [(2, (1, 1, 1))])
    check(raises(lambda: M.leaves(inter, **GRID), "intersection"), "intersection did not raise")
    cone = scene([node(CONE, [0.3, 0.2, 0.2])], [(0, (1, 1, 1))])
    check(raises(lambda: M.leaves(cone, **GRID), "rBottom != rTop"), "true cone did not raise")
    check(raises(lambda: M.leaves(sc, shape_zyx=[N, N, N + 2], spacing_zyx=[H, H, H], corner_zyx=[0, 0, 0]),
                 "cubic"), "non-cubic box did not raise")

    t = M.leaves(sc, **GRID)
    check(t["typ"].tolist() == [0, 0, 0, 1, 2, 2], f"leaf order {t['typ'].tolist()}")
    check(t["owner"].tolist() == [0, 1, 2, 3, 4, 4], f"owner {t['owner'].tolist()}")
    # share (computed): the two lobes of instance 4 are disjoint (centres 0.3 apart,
    # radius 0.12), so they share no interior point: 0.
    check(t["share"].tolist() == [0, 0, 0, 0, 0, 0], f"share {t['share'].tolist()}")
    check(np.allclose(t["cen_xyz"][4:], [[0.9, 0.25, 0.4], [1.2, 0.25, 0.4]], atol=1e-15), "lobe centres")
    check(np.allclose(t["rb"], [R, R, R, np.sqrt(np.sum(np.square(BOXH))), np.hypot(0.12, 0.2), np.hypot(0.12, 0.2)]),
          "bounding radii")
    check(np.allclose(t["rho"], [R, R, R, min(BOXH), 0.12, 0.12]), "inscribed radii")
    d, n = M.leaf_eval(sc, np.array([[0.31, 0.42, 1.25]]), np.array([[0, 0, 0, 0]]), **GRID)
    check(abs(d[0] - (0.7 - R)) < 1e-15 and np.allclose(n[0], [0, 0, 1]), "sphere leaf (d, n)")

    rng = np.random.default_rng(7)
    X = rng.random((20000, 3)) * L - 0.3 * L          # includes points outside the box (images)
    f0 = M.phi(sc, x_xyz=X, **GRID)["phi"]
    for kw in (dict(bins_per_axis=8), dict(bins_per_axis=11), dict(verlet_delta=4 * H), dict(verlet_delta=H)):
        f = M.phi(sc, x_xyz=X, **GRID, **kw)["phi"]
        check(np.array_equal(f.view(np.uint64), f0.view(np.uint64)), f"phi not bitwise with {kw}")
    v = rng.normal(size=X.shape)
    v *= (2 * H * rng.random(len(X)) / np.linalg.norm(v, axis=1))[:, None]
    rv = M.phi(sc, x_xyz=X, ref_xyz=X + v, **GRID)
    check(np.array_equal(rv["phi"].view(np.uint64), f0.view(np.uint64)), "Verlet phi not bitwise to coarse phi")

    if fails:
        print("pnm_python_morse_scene: FAIL —", "; ".join(fails))
        return 1
    print(f"pnm_python_morse_scene: PASS (mismatch {r['scene_sdf_mismatch']:.2e}, "
          f"bins {r['bins']['bins_per_axis_xyz']}, Verlet fallbacks {rv['verlet_fallbacks']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
