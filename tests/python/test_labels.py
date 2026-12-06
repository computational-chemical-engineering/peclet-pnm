"""peclet.pnm `labels=` entry of extract_network_flow (docs/network_solve.md).

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_labels.py
(registered as the `pnm_python_labels` ctest under PECLET_PNM_BUILD_TESTS).

Gate: `labels=` fed pnm's OWN ascent segmentation reproduces every output key of the default
extraction BITWISE. The ascent labels are rebuilt here independently in numpy from the public
segment_volume result: every cell follows its steepest 26-neighbour under the (sdf, gid)
lexicographic order (the kernels' `steepest`, periodic) to its root, and takes the root's
segment label, clipped to 0 (solid roots: "no pore"). Float comparisons only, no arithmetic, so
this oracle is exact. Also checked: a merged labelling (label k -> ceil(k/2)) anchors every pore
at its label's largest-(sdf, gid) cell, and out-of-contract inputs raise.

Single-threaded like tests/regression/state_hash.py: the flux, moment and volume-mean sums are
atomic, so their bits depend on the accumulation order. On a host backend at one thread the order
is fixed and every key must match bitwise; on a GPU backend the atomic keys are held to 1e-13 of
max|ref| (the cross-decomposition standard) and the order-independent keys stay bitwise.
"""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("OMP_PROC_BIND", "false")

import numpy as np  # noqa: E402

import peclet.pnm as pnm  # noqa: E402

# keys whose value does not depend on the atomic accumulation order (integer or max reductions)
ORDER_FREE = {"pores", "throats", "pore_pressure", "pore_volume", "pore_volume_centroid_zyx",
              "throat_inscribed_radius", "pore_gyration_zyx"}
DETERMINISTIC = str(pnm.execution_space) in ("OpenMP", "Serial", "Threads")

# the sphere lattice of tests/regression/state_hash.py (x-y-z order there, z-y-x here)
GD_XYZ = (36, 30, 24)
ORIGIN_ZYX = [2.0, -1.0, 0.5]
SPACING_ZYX = [1.5, 1.0, 0.5]
GRAD_P_ZYX = [0.5e-3, -2.0e-3, 1.0e-3]


def sphere_lattice_sdf(gd):
    nx, ny, nz = gd
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    x, y, z = (a.astype(np.float32) for a in (x, y, z))
    R = np.float32(0.22 * min(gd))
    sdf = np.full(x.shape, 1e30, np.float32)
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                cc = [gd[i] * (2 * c + 1) / 4.0 for i, c in enumerate((cx, cy, cz))]
                dx, dy, dz = np.abs(x - cc[0]), np.abs(y - cc[1]), np.abs(z - cc[2])
                dx = np.minimum(dx, gd[0] - dx)
                dy = np.minimum(dy, gd[1] - dy)
                dz = np.minimum(dz, gd[2] - dz)
                sdf = np.minimum(sdf, (np.sqrt(dx * dx + dy * dy + dz * dz) - R).astype(np.float32))
    return sdf


def mac_fields(gd):
    """u, v, w, p, ox, oy, oz of tests/kokkos_mpi/test_pnm_flow_mpi.cpp (not a physical flow)."""
    nx, ny, nz = gd
    gz, gy, gx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

    def fld(c, gx):
        X, Y, Z = (2.0 * np.pi * g / n for g, n in zip((gx, gy, gz), gd))
        if c == 0:
            return np.sin(X) * np.cos(Y) + 0.3 * np.cos(2 * Z)
        if c == 1:
            return np.cos(X) * np.sin(Z) - 0.2 * np.sin(Y)
        if c == 2:
            return np.sin(Y) * np.sin(Z) + 0.1 * np.cos(X)
        if c == 3:
            return np.cos(X + Y) + 0.5 * np.sin(Z - X)
        s = 0.5 + 0.5 * np.sin(X + 2 * Y - Z)
        return np.where(s < 0.02, 0.0, s)

    out = [fld(c, gx) for c in range(4)] + [fld(4, gx + c) for c in (4, 5, 6)]
    return [np.ascontiguousarray(f, dtype=np.float64) for f in out]


def ascent_labels(sdf, seg):
    """The default path's flow-basin labels, in the labels= convention (0 = no pore)."""
    gid = np.arange(sdf.size, dtype=np.int64).reshape(sdf.shape)
    bv, bg = sdf.copy(), gid.copy()
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                nv = np.roll(sdf, (-dz, -dy, -dx), axis=(0, 1, 2))  # nv[z,y,x] = sdf[z+dz,..]
                ng = np.roll(gid, (-dz, -dy, -dx), axis=(0, 1, 2))
                take = (nv > bv) | ((nv == bv) & (ng > bg))
                bv, bg = np.where(take, nv, bv), np.where(take, ng, bg)
    nxt = bg.ravel()
    while True:  # pointer jumping to the forest roots
        n2 = nxt[nxt]
        if np.array_equal(n2, nxt):
            break
        nxt = n2
    return np.ascontiguousarray(np.maximum(seg.ravel()[nxt], 0).reshape(sdf.shape), np.int32)


def pores_array(pores):
    return np.array([(p.x, p.y, p.z, p.radius) for p in pores], np.float64).reshape(-1, 4)


def same(a, b, key):
    """Bitwise equality of two outputs (arrays, or lists of Pore); 1e-13 of max|b| for an
    atomic-order key on a GPU backend."""
    if isinstance(a, list):
        a, b = pores_array(a), pores_array(b)
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if DETERMINISTIC or key in ORDER_FREE:
        return a.tobytes() == b.tobytes()
    return bool(np.all(np.abs(a - b) <= 1e-13 * max(np.abs(b).max(initial=0.0), 1e-300)))


def run(sdf, fields, with_open, labels=None):
    kw = dict(grad_p_zyx=GRAD_P_ZYX)
    if with_open:
        kw.update(ox=fields[4], oy=fields[5], oz=fields[6])
    if labels is not None:
        kw["labels"] = labels
    return pnm.extract_network_flow(sdf, ORIGIN_ZYX, SPACING_ZYX, *fields[:4], **kw)


def check_ascent_bitwise(sdf, fields, lab):
    for with_open in (True, False):
        ref = run(sdf, fields, with_open)
        got = run(sdf, fields, with_open, labels=lab)
        assert sorted(got) == sorted(ref), (sorted(got), sorted(ref))
        bad = [k for k in ref if not same(got[k], ref[k], k)]
        assert not bad, f"open={with_open}: keys differ: {bad}"
        how = "bitwise" if DETERMINISTIC else "bitwise/1e-13 (atomic keys, GPU)"
        print(f"ascent labels (open={with_open}): {len(ref)} keys {how}, "
              f"{len(ref['pores'])} pores, {len(ref['throats'])} throats")


def check_merged(sdf, fields, lab):
    merged = np.ascontiguousarray((lab + 1) // 2, np.int32)
    n = int(merged.max())
    net = run(sdf, fields, True, labels=merged)
    assert len(net["pores"]) == n
    th = net["throats"]
    assert th.size == 0 or (th.min() >= 1 and th.max() <= n and np.all(th[:, 0] < th[:, 1]))
    f, m, g = sdf.ravel(), merged.ravel(), np.arange(sdf.size)
    for k in range(1, n + 1):
        cells = np.flatnonzero(m == k)
        a = cells[np.lexsort((g[cells], f[cells]))[-1]]  # largest (sdf, gid)
        assert net["pores"][k - 1].radius == f[a], (k, net["pores"][k - 1].radius, f[a])
    print(f"merged labels: {n} pores anchored at their largest-(sdf, gid) cell, "
          f"{len(th)} throats")


def check_rejects(sdf, fields, lab):
    bad = {
        "negative label": np.where(lab == 1, -1, lab).astype(np.int32),
        "missing label": np.where(lab == 1, 0, lab).astype(np.int32),
        "wrong shape": np.ascontiguousarray(lab[:, :, :-1]),
    }
    for what, b in bad.items():
        try:
            run(sdf, fields, False, labels=b)
        except (RuntimeError, ValueError) as e:
            print(f"rejects {what}: {e}")
            continue
        raise AssertionError(f"labels= accepted a {what}")


def main():
    sdf = sphere_lattice_sdf(GD_XYZ)
    fields = mac_fields(GD_XYZ)
    seg = pnm.segment_volume(sdf, SPACING_ZYX)
    lab = ascent_labels(sdf, seg)
    assert int(lab.max()) == int(seg.max()) > 0
    check_ascent_bitwise(sdf, fields, lab)
    check_merged(sdf, fields, lab)
    check_rejects(sdf, fields, lab)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
