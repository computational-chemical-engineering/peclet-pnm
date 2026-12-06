"""peclet.pnm film ties of extract_network_flow.

Run:  PYTHONPATH=<pnm build dir> python tests/python/test_film_split.py
(registered as the `pnm_python_film_split` ctest under PECLET_PNM_BUILD_TESTS).

A film face (one cell solid-centred) joins the core patches (both cells fluid-centred) of its pair
nearest to it in face hops; at equal hops it belongs to all m of them with weight 1/m. Checked
against an independent numpy oracle (per-patch breadth-first hop distances over the film faces,
S_f = argmin_X D_X(f)) on a `labels=` fixture with exact answers:

* STRIPS: labels 1 | 2 split at x = nx/2 (two periodic interface planes); solid slabs along x at
  two y and two z positions (5 cells wide), so each plane holds four core rectangles separated by
  film strips. The middle row of a strip is a 2-way tie; the centre of a strip crossing a 4-way
  tie. Per throat: the face count, flow and area (each 1/m), the tie-face count and the inscribed
  radius (unweighted max) equal the oracle; the pair totals equal the unsplit totals (Kirchhoff).
* OVERFLOW: five isolated core faces at hop distance 2 from one film face: |S| = 5 > 4 raises.
"""

import itertools
import os
import sys
from collections import deque

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "false")

import numpy as np  # noqa: E402

import peclet.pnm as pnm  # noqa: E402

ORIGIN_ZYX = [0.5, -1.0, 2.0]
SPACING_ZYX = [1.5, 1.0, 0.5]
H_XYZ = np.array(SPACING_ZYX[::-1])


def adjacent_combos():
    """(dx, dy, dz, d, d2) of pnm kernels::facesAdjacent: |2 dc + e_d2 - e_d|^2 <= 8."""
    out = []
    for dz, dy, dx in itertools.product((-1, 0, 1), repeat=3):
        for d in range(3):
            for d2 in range(3):
                if (dx, dy, dz) == (0, 0, 0) and d == d2:
                    continue
                D = [2 * dx + (d2 == 0) - (d == 0), 2 * dy + (d2 == 1) - (d == 1),
                     2 * dz + (d2 == 2) - (d == 2)]
                if sum(v * v for v in D) <= 8:
                    out.append((dx, dy, dz, d, d2))
    return out


def oracle(sdf, lab, u):
    """Per patch (root fid): faces with weights, flow, area, tie faces, inscribed radius."""
    nz, ny, nx = lab.shape
    faces = {}  # fid -> (pair, core, q, area, rins)
    for z, y, x in itertools.product(range(nz), range(ny), range(nx)):
        a = lab[z, y, x]
        for d in range(3):
            n = [x, y, z]
            n[d] = (n[d] + 1) % [nx, ny, nz][d]
            b = lab[n[2], n[1], n[0]]
            if a == b or a <= 0 or b <= 0:
                continue
            f = 3 * ((z * ny + y) * nx + x) + d
            area = [H_XYZ[1] * H_XYZ[2], H_XYZ[0] * H_XYZ[2], H_XYZ[0] * H_XYZ[1]][d]
            q = u[d][n[2], n[1], n[0]] * area  # the -d face of the +d neighbour; fully open
            core = sdf[z, y, x] > 0 and sdf[n[2], n[1], n[0]] > 0
            pair = (min(a, b), max(a, b))
            r = 0.5 * (float(sdf[z, y, x]) + float(sdf[n[2], n[1], n[0]]))
            faces[f] = (pair, core, q if a < b else -q, area, r)
    adj = {f: [] for f in faces}
    for f in faces:
        c, d = divmod(f, 3)
        z, r_ = divmod(c, ny * nx)
        y, x = divmod(r_, nx)
        for dx, dy, dz, d0, d2 in COMBOS:
            if d0 != d:
                continue
            c2 = (((z + dz) % nz) * ny + (y + dy) % ny) * nx + (x + dx) % nx
            f2 = 3 * c2 + d2
            if f2 in faces and faces[f2][0] == faces[f][0]:
                adj[f].append(f2)
    # core patches: CCL over core faces, root = min fid
    root = {}
    for f in sorted(faces):
        if not faces[f][1] or f in root:
            continue
        comp, dq = [f], deque([f])
        root[f] = f
        while dq:
            g = dq.popleft()
            for h in adj[g]:
                if faces[h][1] and h not in root:
                    root[h] = f
                    comp.append(h)
                    dq.append(h)
    # hop distance of every film face from each core patch, through film faces only
    dist = {}
    for X in sorted(set(root.values())):
        seen = {f: 0 for f in faces if root.get(f) == X}
        dq = deque(seen)
        while dq:
            g = dq.popleft()
            for h in adj[g]:
                if not faces[h][1] and h not in seen:
                    seen[h] = seen[g] + 1
                    dq.append(h)
        for f, k in seen.items():
            if not faces[f][1]:
                dist.setdefault(f, {})[X] = k
    S = {f: [root[f]] for f in root}
    for f, dx_ in dist.items():
        k = min(dx_.values())
        S[f] = sorted(X for X, v in dx_.items() if v == k)
    assert len(S) == len(faces), "fixture has unreached films (leftover tier not modelled)"
    pat = {}
    for f, mem in S.items():
        m = len(mem)
        for X in mem:
            p = pat.setdefault(X, dict(pair=faces[f][0], w=0.0, Q=0.0, A=0.0, tie=0, rins=-np.inf))
            p["w"] += 1.0 / m
            p["Q"] += faces[f][2] / m
            p["A"] += faces[f][3] / m
            p["tie"] += m >= 2
            p["rins"] = max(p["rins"], faces[f][4])
    mult = np.bincount([len(v) for v in S.values()])
    tot = {}
    for f, (pair, _, q, a, _) in faces.items():
        t = tot.setdefault(pair, [0.0, 0.0])
        t[0] += q
        t[1] += a
    return pat, mult, tot


COMBOS = adjacent_combos()


def extract(sdf, lab, u):
    zero = np.zeros(lab.shape)
    one = np.ones(lab.shape)
    return pnm.extract_network_flow(sdf, ORIGIN_ZYX, SPACING_ZYX, u[0], u[1], u[2], zero, ox=one,
                                    oy=one, oz=one, grad_p_zyx=[0.0, 0.0, 0.0],
                                    labels=np.ascontiguousarray(lab, np.int32))


def strips():
    nx, ny, nz = 8, 20, 20
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

    def slab(v, c, n):  # periodic distance to the slab centre c minus the half width 2.5
        dd = np.abs(v - c)
        return np.minimum(dd, n - dd) - 2.5

    fy = np.minimum(slab(y, 5, ny), slab(y, 15, ny))
    fz = np.minimum(slab(z, 5, nz), slab(z, 15, nz))
    sdf = np.minimum(fy, fz).astype(np.float32)  # solid (negative) inside either slab family
    lab = np.where(x < nx // 2, 1, 2).astype(np.int32)
    u = [1.0 + 0.25 * np.cos(2 * np.pi * y / ny) + 0.125 * np.sin(2 * np.pi * z / nz),
         0.1 * np.sin(2 * np.pi * x / nx), -0.2 * np.cos(2 * np.pi * x / nx)]
    return sdf, lab, u


def check_strips():
    sdf, lab, u = strips()
    net = extract(sdf, lab, u)
    pat, mult, tot = oracle(sdf, lab, u)
    assert mult.tolist() == [0, mult[1], mult[2], 0, mult[4]] and mult[2] > 0 and mult[4] > 0, mult
    # pnm's throat order: (pair, root fid)
    keys = sorted(pat, key=lambda X: (pat[X]["pair"], X))
    th = [tuple(t) for t in np.asarray(net["throats"]).tolist()]
    assert th == [pat[X]["pair"] for X in keys], (th, keys)
    ref = lambda c: np.array([pat[X][c] for X in keys])  # noqa: E731
    tol = 1e-13 * max(1.0, float(np.abs(ref("Q")).max()))
    dq = float(np.abs(net["throat_flow"] - ref("Q")).max())
    da = float(np.abs(net["throat_area"] - ref("A")).max())
    assert dq <= tol and da <= 1e-13 * float(ref("A").max()), (dq, da)
    assert net["throat_tie_faces"].dtype == np.int32
    assert net["throat_tie_faces"].tolist() == ref("tie").astype(int).tolist(), net["throat_tie_faces"]
    assert net["num_tie_faces"] == int(mult[2:].sum()), (net["num_tie_faces"], mult)
    assert np.array_equal(net["throat_inscribed_radius"], ref("rins")), "inscribed radius"
    # pair totals (Kirchhoff): the weights of every face sum to 1
    for pair, (q, a) in tot.items():
        sel = [i for i, t in enumerate(th) if t == pair]
        assert abs(net["throat_flow"][sel].sum() - q) <= tol and \
            abs(net["throat_area"][sel].sum() - a) <= 1e-12 * a, pair
    # ties never move a centroid off the strip-symmetric position: |n| = 1 and residuals vanish
    assert float(np.abs(net["pore_residual"]).max()) <= 1e-12, net["pore_residual"]
    print(f"strips: {len(th)} throats, faces by |S| {mult.tolist()}, tie faces "
          f"{net['num_tie_faces']}; flow {dq:.1e}, area {da:.1e} vs the oracle; pair totals exact")


def check_overflow():
    nx, ny, nz = 4, 12, 12
    sdf = -np.ones((nz, ny, nx), np.float32)
    for oy, oz in ((2, 0), (0, 2), (-2, 0), (0, -2), (2, 2)):  # five isolated core columns
        sdf[(6 + oz) % nz, (6 + oy) % ny, :] = 1.0
    lab = np.where(np.arange(nx)[None, None, :] < nx // 2, 1, 2).astype(np.int32) * \
        np.ones((nz, ny, nx), np.int32)
    zero = np.zeros(lab.shape)
    try:
        extract(sdf, lab, [zero, zero, zero])
    except RuntimeError as e:
        assert "film-tie capacity" in str(e), e
        print(f"overflow: raised ({str(e)[:90]}...)")
        return
    raise AssertionError("|S| = 5 did not raise")


def main():
    check_strips()
    check_overflow()
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
