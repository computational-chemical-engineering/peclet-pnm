"""peclet.pnm public entry extract_network_flow(segmentation="morse").

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_morse_entry.py
(registered as the `pnm_python_morse_entry` ctest under PECLET_PNM_BUILD_TESTS).

A periodic 2x2x2 simple-cubic sphere lattice (a = 0.5, R = 0.3, 32^3) in a box whose corner is not
the origin:
- E-M1: the corner the route derives (origin_zyx - spacing_zyx / 2) equals the corner the scene was
  built for, bitwise (dyadic values, so the expression is exact);
- 8 merged pores, every cell labelled 1..8, the two body-centre windows of each face pair kept
  (R_ins / R_p = 0.40 < kappa_m: no merge), no near-tie;
- P7: the pnm_* outputs equal a plain labels= call on the merged labels (integers bitwise, floats
  <= 1e-12 relative: atomics at more than one host thread);
- the default segmentation="ascent" path is untouched by the new keywords; wrong combinations raise.
"""

import sys

import numpy as np

import peclet.pnm as pnm

SPHERE = 1
N, A, R = 32, 0.5, 0.3
H = 2 * A / N
CORNER_XYZ = np.array([0.25, -0.5, 0.125])
fails = []


def check(c, msg):
    if not c:
        fails.append(msg)


def raises(fn, text):
    try:
        fn()
    except RuntimeError as e:
        return text in str(e)
    return False


def lattice():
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
        D -= 2 * A * np.round(D / (2 * A))
        f = np.minimum(f, np.linalg.norm(D, axis=-1) - R)
    return (ni, nr, ii, ir), f.astype(np.float32)


def main():
    scene, sdf = lattice()
    origin_zyx = list(CORNER_XYZ[::-1] + H / 2)
    spacing_zyx = [H] * 3
    z = np.zeros(sdf.shape)
    o = np.ascontiguousarray((sdf > 0).astype(float))
    args = (sdf, origin_zyx, spacing_zyx, z, z, z, z, o, o, o, [0.0, 0.0, 0.0])
    r = pnm.extract_network_flow(*args, segmentation="morse", scene=scene)
    check(np.array_equal(r["corner_zyx"], CORNER_XYZ[::-1]), f"corner {r['corner_zyx']} != {CORNER_XYZ[::-1]}")
    lab = np.asarray(r["labels"])
    check(len(r["pore_rep"]) == 8, f"{len(r['pore_rep'])} merged pores, expected 8")
    check(lab.min() == 1 and lab.max() == 8, f"labels span {lab.min()}..{lab.max()}")
    check(r["counters"]["near_ties"] == [], f"near ties {r['counters']['near_ties']}")
    check(r["scene_sdf_mismatch"] <= 1e-5, f"mismatch {r['scene_sdf_mismatch']:.3g}")
    q = pnm.extract_network_flow(*args, labels=np.ascontiguousarray(lab, np.int32))
    for k, v in q.items():
        if k == "pores":
            a = np.array([[p.x, p.y, p.z, p.radius] for p in r["pnm_pores"]])
            b = np.array([[p.x, p.y, p.z, p.radius] for p in v])
        else:
            a, b = np.asarray(r["pnm_" + k]), np.asarray(v)
        if np.issubdtype(b.dtype, np.integer):
            check(np.array_equal(a, b), f"P7 {k} differs")
        else:
            check(a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=1e-12 * max(np.abs(b).max(initial=0), 1e-300)),
                  f"P7 {k} differs")
    d = pnm.extract_network_flow(*args)
    check(np.array_equal(np.asarray(d["throats"]), np.asarray(pnm.extract_network_flow(*args, segmentation="ascent")["throats"])),
          "explicit segmentation='ascent' differs from the default")
    check(raises(lambda: pnm.extract_network_flow(*args, segmentation="watershed"), "segmentation must be"),
          "unknown segmentation did not raise")
    check(raises(lambda: pnm.extract_network_flow(*args, scene=scene), "only for segmentation"),
          "scene= with ascent did not raise")
    check(raises(lambda: pnm.extract_network_flow(*args, segmentation="morse"), "needs scene"),
          "morse without scene did not raise")
    check(raises(lambda: pnm.extract_network_flow(*args, segmentation="morse", scene=scene, max_ascent_step=H),
                 "h_min/2"), "max_ascent_step = h_min did not raise")
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print(f"morse entry: corner exact, 8 pores, {len(r['merge_rows'])} merge rows, P7 = labels= call; throws OK")


if __name__ == "__main__":
    main()
