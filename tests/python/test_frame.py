"""peclet.pnm moment frame of extract_network_flow: offsets unwrapped by connectivity.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_frame.py
(registered as the `pnm_python_frame` ctest under PECLET_PNM_BUILD_TESTS).

The pore and throat moments take every cell's / face's integer offset from the peak voxel. A
min-image about the peak splits a pore or patch that reaches L/2 from it; the offsets are now
carried by connectivity. Two synthetic `labels=` fixtures on an all-fluid grid with exact answers:

* BAR: pore 1 is a bar 22 cells long in a box of 32 (longer than L/2) plus a separate 2x2x2 speck
  (a second fluid component of the label), pore 2 the rest. The patches are the bar's surface and
  the speck's. The bar patch's area centroid is the bar centre; its area moment, flux moment
  (uniform u = e_x), the speck patch's centroid and the pore's volume centroid and gyration follow
  from the faces/cells in their own (non-wrapping) coordinates: the speck is unwrapped from its
  cell nearest the peak (status 2). The old min-image about the bar's peak voxel (x = 23) splits
  the bar at x = 7; every value is checked against the exact one. Pore 2 wraps the box.
* SLAB: two slabs; each pore and both patches are connected to their own periodic images. They
  are flagged and keep the old frame: the result equals the integer min-image about the peak.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "false")

import numpy as np  # noqa: E402

import peclet.pnm as pnm  # noqa: E402

ORIGIN_ZYX = [1.0, -2.0, 0.25]
SPACING_ZYX = [0.5, 0.75, 1.25]
H_XYZ = np.array(SPACING_ZYX[::-1])
ORG_XYZ = np.array(ORIGIN_ZYX[::-1])
SYM = ((2, 2), (2, 1), (2, 0), (1, 1), (1, 0), (0, 0))  # zz, zy, zx, yy, yx, xx as xyz indices


def extract(lab, u_x=0.0):
    nz, ny, nx = lab.shape
    sdf = np.ones(lab.shape, np.float32)
    zero = np.zeros(lab.shape)
    one = np.ones(lab.shape)
    u = np.full(lab.shape, u_x)
    return pnm.extract_network_flow(sdf, ORIGIN_ZYX, SPACING_ZYX, u, zero, zero, zero, ox=one,
                                    oy=one, oz=one, grad_p_zyx=[0.0, 0.0, 0.0],
                                    labels=np.ascontiguousarray(lab, np.int32))


def faces_between(lab, a, b):
    """Every +d face (cell xyz, d) separating labels a and b, periodic; the cell coordinates are
    the raw grid indices of the -side cell."""
    out = []
    for d in range(3):
        nb = np.roll(lab, -1, axis=2 - d)
        z, y, x = np.nonzero(((lab == a) & (nb == b)) | ((lab == b) & (nb == a)))
        for c in zip(x, y, z):
            out.append((np.array(c), d))
    return out


def area_of(d):
    h = H_XYZ
    return [h[1] * h[2], h[0] * h[2], h[0] * h[1]][d]


def sym6(m):
    return np.array([m[i, j] for i, j in SYM])


def close(got, ref, tol, what):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    dev = float(np.max(np.abs(got - ref))) if got.size else 0.0
    assert dev <= tol, f"{what}: max dev {dev:.3e} > {tol:.1e}\n got {got}\n ref {ref}"
    return dev


def check_bar():
    nx, ny, nz = 32, 8, 8
    lab = np.full((nz, ny, nx), 2, np.int32)
    x0, x1, y0, y1, z0, z1 = 2, 24, 2, 5, 3, 5
    lab[z0:z1, y0:y1, x0:x1] = 1
    bar = lab == 1
    lab[0:2, 6:8, 28:30] = 1  # the speck: not 26-adjacent to the bar
    net = extract(lab, u_x=1.0)
    assert net["throats"].tolist() == [[1, 2], [1, 2]], net["throats"]
    assert net["throat_frame_status"].dtype == np.int8 and net["pore_frame_status"].dtype == np.int8
    assert net["throat_frame_status"].tolist() == [0, 0], net["throat_frame_status"]
    assert net["pore_frame_status"].tolist() == [2, 1], net["pore_frame_status"]
    # exact references in raw grid coordinates: neither the bar (x in [2, 24)) nor the speck wraps,
    # and the speck's cell nearest the peak (23, 4, 4) places it at its raw position
    F = [(c, d) for c, d in faces_between(lab, 1, 2)
         if bar[c[2], c[1], c[0]] or bar[(c[2] + (d == 2)) % nz, (c[1] + (d == 1)) % ny,
                                         (c[0] + (d == 0)) % nx]]
    sp = [(c, d) for c, d in faces_between(lab, 1, 2) if not any(np.array_equal(c, e) and d == f
                                                                 for e, f in F)]
    tb = int(np.argmax(net["throat_area"]))  # the bar patch is the larger one
    ts = 1 - tb
    psp = np.array([c + 0.5 * np.eye(3)[d] for c, d in sp])
    psp[:, 2] = np.where(psp[:, 2] > 4, psp[:, 2] - nz, psp[:, 2])  # the speck's -z face: z = -0.5
    wsp = np.array([area_of(d) for _, d in sp])
    csp = ORG_XYZ + H_XYZ * (wsp[:, None] * psp).sum(0) / wsp.sum()
    assert np.allclose(csp, ORG_XYZ + H_XYZ * [28.5, 6.5, 0.5])
    d0 = close(net["throat_centroid_zyx"][ts], csp[::-1], 1e-12, "speck throat_centroid_zyx")
    pos = np.array([c + 0.5 * np.eye(3)[d] for c, d in F]) * H_XYZ  # face centres, xyz
    w = np.array([area_of(d) for _, d in F])
    # oriented normal 1 -> 2: +e_d when the -side cell is in the bar
    sgn = np.array([1.0 if lab[c[2], c[1], c[0]] == 1 else -1.0 for c, d in F])
    un = np.array([s * (1.0 if d == 0 else 0.0) for s, (_, d) in zip(sgn, F)])  # u = e_x
    A = w.sum()
    c = (w[:, None] * pos).sum(0) / A
    S = ((w[:, None, None] * (pos - c)[:, :, None] * (pos - c)[:, None, :])).sum(0)
    M1 = (w[:, None] * (pos - c) * un[:, None]).sum(0)
    cen_ref = ORG_XYZ + c
    assert np.allclose(cen_ref, ORG_XYZ + H_XYZ * [12.5, 3.0, 3.5])  # the bar centre
    tol = 1e-12 * max(1.0, float(np.abs(S).max()))
    d1 = close(net["throat_area"][tb], A, 1e-12 * A, "throat_area")
    d2 = close(net["throat_centroid_zyx"][tb], cen_ref[::-1], 1e-12, "throat_centroid_zyx")
    d3 = close(net["throat_area_moment_zyx"][tb], sym6(S), tol, "throat_area_moment_zyx")
    d4 = close(net["throat_flux_moment_zyx"][tb], M1[::-1], 1e-12 * A * 30,
               "throat_flux_moment_zyx")
    close(net["throat_flow"], [0.0, 0.0], 1e-12 * A, "throat_flow")
    # pore 1 = bar + speck: volume centroid and gyration over its cells (raw coordinates)
    z, y, x = np.nonzero(lab == 1)
    cells = np.stack([x, y, z], 1) * H_XYZ
    X = cells.mean(0)
    vol = float(np.prod(H_XYZ))
    G = vol * ((cells - X)[:, :, None] * (cells - X)[:, None, :]).sum(0)
    d5 = close(net["pore_volume_centroid_zyx"][0], (ORG_XYZ + X)[::-1], 1e-12,
               "pore_volume_centroid_zyx")
    d6 = close(net["pore_gyration_zyx"][0], sym6(G), 1e-12 * float(np.abs(G).max()),
               "pore_gyration_zyx")
    # the bar leg: c_t - X_1 in one image
    d7 = close(net["throat_leg_zyx"][tb, 0], (cen_ref - ORG_XYZ - X)[::-1], 1e-12,
               "throat_leg_zyx[bar,0]")
    # the old min-image about the bar's peak voxel (23, 4, 4) would split it: offsets x - 23 in
    # [-21, 0] wrap for x <= 6; check the reference is indeed far from that
    xb = np.nonzero(bar)[2]
    old = np.where(xb - 23 < -16, xb - 23 + nx, xb - 23)
    assert abs(23 + old.mean() - 12.5) > 5.0
    print(f"bar (22 > L/2 = 16) + speck: speck centroid {d0:.1e}; status throat {net['throat_frame_status'].tolist()} pores "
          f"{net['pore_frame_status'].tolist()}; exact: area {d1:.1e}, centroid {d2:.1e}, area "
          f"moment {d3:.1e}, flux moment {d4:.1e}, pore centroid {d5:.1e}, gyration {d6:.1e}, "
          f"leg {d7:.1e}")


def check_slab():
    nx, ny, nz = 16, 12, 8
    lab = np.full((nz, ny, nx), 2, np.int32)
    lab[:4] = 1
    net = extract(lab)
    assert len(net["throats"]) == 2 and net["throats"].tolist() == [[1, 2], [1, 2]]
    st = net["throat_frame_status"].tolist()
    assert st == [5, 5], st  # wraps (old frame) + started from the nearest face
    assert net["pore_frame_status"].tolist() == [1, 1], net["pore_frame_status"]
    # the old frame: integer min-image about the peak voxel (the largest gid of the label)
    gd = np.array([nx, ny, nz])
    for k in (1, 2):
        z, y, x = np.nonzero(lab == k)
        g = (z * ny + y) * nx + x
        pk = np.array([x[g.argmax()], y[g.argmax()], z[g.argmax()]])
        off = np.stack([x, y, z], 1) - pk
        off = (off + gd // 2) % gd - gd // 2
        ref = ORG_XYZ + H_XYZ * (pk + off.mean(0))
        close(net["pore_volume_centroid_zyx"][k - 1], ref[::-1], 1e-12, f"slab pore {k} centroid")
    print(f"slab (wraps the box): status throats {st} pores {net['pore_frame_status'].tolist()}, "
          f"old min-image frame kept")


def main():
    check_bar()
    check_slab()
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
