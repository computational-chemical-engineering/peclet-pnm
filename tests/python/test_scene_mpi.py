"""ctest pnm_scene_mpi_np{1,2,4}: the distributed Morse entry extract_network_flow_mpi(segmentation="morse",
scene=...) against the single-rank extract_network_flow on the periodic 2x2x2 simple-cubic sphere lattice of
pnm_scene_lattice (L = 2a, 64^3; R = a/2 and R = 0.45a), float sums included. Run under mpirun; rank 0 also makes the single-rank call (np 1: the MPI entry
against the serial entry).

Clause (E-M9), every output of the public entry except the `counters` timings:
- integer, bool and string outputs and every per-point float output (and pore_fluid_volume): bitwise;
- throat rows q (throat_flow), W (throat_pressure_work_flux), K (throat_kinetic_energy_flux), P7 and P10:
  <= 1e-12 relative or <= 1e-14 max|x| absolute;
- throat M1 (throat_flux_moment_zyx), P7 and P10: <= 1e-12 (||M1|| + |q| r_t) per row;
- pore centroid (pore_fluid_centroid_zyx and, as the same quantity about the pore centre,
  pore_fluid_centroid_offset_zyx): <= 1e-12 L;
- pore gyration G (pore_fluid_gyration_zyx): <= 1e-12 ||S2|| per pore, S2 = G + V c c^T;
- the pnm_ keys of the plain P7 pressure solve (pressure, residual, mean kinetic energy, mean velocity,
  dp_mean) are printed, not asserted.
The label grids are assembled from the rank blocks. Any other float key is asserted bitwise.
"""
import json
import sys

import numpy as np
from mpi4py import MPI

import peclet.pnm as pnm

SPHERE = 1
N, A = 64, 0.5
L = 2 * A
H = L / N
CORNER_XYZ = np.array([0.25, -0.5, 0.125])
SKIP = ("counters",)
LABELS = ("labels", "premerge_labels")
ROWSUM = {"throat_flow": "throat_flow", "throat_pressure_work_flux": "throat_flow",
          "throat_kinetic_energy_flux": "throat_flow", "pnm_throat_flow": "pnm_throat_flow",
          "pnm_throat_pressure_work_flux": "pnm_throat_flow", "pnm_throat_kinetic_energy_flux": "pnm_throat_flow"}
M1 = {"throat_flux_moment_zyx": ("throat_flow", "throat_r_t"),
      "pnm_throat_flux_moment_zyx": ("pnm_throat_flow", "pnm_throat_inscribed_radius")}
CENTROID = ("pore_fluid_centroid_zyx", "pore_fluid_centroid_offset_zyx")
PRINTED = ("pnm_pore_pressure", "pnm_pore_residual", "pnm_pore_mean_pressure", "pnm_pore_mean_kinetic_energy",
           "pnm_pore_mean_velocity_zyx", "pnm_throat_dp", "pnm_throat_dp_mean")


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


def fields(sdf):
    z = np.zeros(sdf.shape)
    o = np.ascontiguousarray((sdf > 0).astype(float))
    return (z, z, z, z, o, o, o)


def flat(r, pre=""):
    """Every output as plain arrays; dicts flattened to "k.kk"; ragged or nested values as one JSON string."""
    out = {}
    for k, v in r.items():
        if not pre and k in SKIP:
            continue
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
            continue
        try:
            a = np.asarray(v)
            if a.dtype == object:
                raise ValueError(k)
        except ValueError:
            a = np.asarray(json.dumps(v, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        out[pre + k] = a
    return out


def run_mpi(R):
    """The distributed call on this rank's ORB block; rank 0 returns (flat output, label grids assembled)."""
    comm = MPI.COMM_WORLD
    scene, sdf = lattice(R)
    gs = list(sdf.shape)
    (oz, oy, ox), (sz, sy, sx) = pnm.mpi_block(gs)
    blk = (slice(oz, oz + sz), slice(oy, oy + sy), slice(ox, ox + sx))
    loc = [np.ascontiguousarray(a[blk]) for a in (sdf,) + fields(sdf)]
    r = pnm.extract_network_flow_mpi(loc[0], gs, list(CORNER_XYZ[::-1] + H / 2), [H] * 3, *loc[1:],
                                     [0.0, 0.0, 0.0], segmentation="morse", scene=scene)
    fo = flat(r)
    labs = {k: fo.pop(k) for k in LABELS}
    blocks = comm.gather(((oz, oy, ox), labs), root=0)
    if comm.rank != 0:
        return None
    for k in LABELS:
        G = np.zeros(sdf.shape, np.int32)
        for (bz, by, bx), lb in blocks:
            nz, ny, nx = lb[k].shape
            G[bz:bz + nz, by:by + ny, bx:bx + nx] = lb[k]
        fo[k] = G
    return fo


def run_serial(R):
    scene, sdf = lattice(R)
    return flat(pnm.extract_network_flow(sdf, list(CORNER_XYZ[::-1] + H / 2), [H] * 3, *fields(sdf),
                                         [0.0, 0.0, 0.0], segmentation="morse", scene=scene))


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def rowsum_err(a, b):
    """max over rows of the error relative to max(|b|, 1e-14 max|b|): the <= 1e-12 rel or <= 1e-14 max|x| clause."""
    den = np.maximum(np.abs(b), 1e-14 / 1e-12 * np.abs(b).max(initial=0.0))
    return float(np.max(np.abs(a - b) / np.where(den > 0, den, 1.0), initial=0.0))


def m1_err(a, b, q, rt):
    scale = np.linalg.norm(b, axis=-1) + np.abs(q) * rt
    return float(np.max(np.linalg.norm(a - b, axis=-1) / np.where(scale > 0, scale, 1.0), initial=0.0))


def s2(r):
    g6, c = r["pore_fluid_gyration_zyx"], r["pore_fluid_centroid_zyx"]
    V = r["pore_fluid_volume"]
    G = np.zeros((len(g6), 3, 3))
    for n, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        G[:, i, j] = G[:, j, i] = g6[:, n]
    return G + V[:, None, None] * c[:, :, None] * c[:, None, :]


def gyration_err(a, b):
    S2, G = s2(b), a["pore_fluid_gyration_zyx"] - b["pore_fluid_gyration_zyx"]
    Gd = np.zeros((len(G), 3, 3))
    for n, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        Gd[:, i, j] = Gd[:, j, i] = G[:, n]
    return float(np.max(np.linalg.norm(Gd, axis=(1, 2)) / np.linalg.norm(S2, axis=(1, 2)), initial=0.0))


def judge(a, b, tag):
    """Compare the MPI output `a` with the single-rank output `b`: (failure messages, printed lines)."""
    fails, shown = [], []
    if set(a) != set(b):
        fails.append(f"{tag}: key sets differ {sorted(set(a) ^ set(b))}")
    loose = set(ROWSUM) | set(M1) | set(CENTROID) | {"pore_fluid_gyration_zyx"}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if k in PRINTED:
            dif = float(np.max(np.abs(x - y), initial=0.0)) if x.shape == y.shape else np.nan
            shown.append(f"{k} max abs diff {dif:.2e}")
        elif k not in loose and not same(x, y):
            d = float(np.max(np.abs(x - y))) if x.shape == y.shape and x.dtype.kind == "f" else "shape/dtype/int"
            fails.append(f"{tag}: {k} not bitwise (max abs diff {d})")
    fails += loose_fails(a, b, tag, shown)
    return fails, shown


def loose_fails(a, b, tag, shown):
    """The E-M9 tolerance clauses (row sums, M1, centroid, gyration)."""
    fails = []
    for k, qk in ROWSUM.items():
        e = rowsum_err(a[k], b[k])
        shown.append(f"{k} {e:.2e}")
        if e > 1e-12:
            fails.append(f"{tag}: {k} row-sum error {e:.3g} > 1e-12 rel / 1e-14 max|x|")
    for k, (qk, rk) in M1.items():
        e = m1_err(a[k], b[k], b[qk], b[rk])
        shown.append(f"{k} {e:.2e}")
        if e > 1e-12:
            fails.append(f"{tag}: {k} M1 error {e:.3g} > 1e-12 (|M1| + |q| r_t)")
    for k in CENTROID:
        e = float(np.max(np.abs(a[k] - b[k]), initial=0.0)) / L
        shown.append(f"{k} {e:.2e} L")
        if e > 1e-12:
            fails.append(f"{tag}: {k} {e:.3g} L > 1e-12 L")
    e = gyration_err(a, b)
    shown.append(f"pore_fluid_gyration_zyx {e:.2e} |S2|")
    if e > 1e-12:
        fails.append(f"{tag}: pore_fluid_gyration_zyx {e:.3g} |S2| > 1e-12 |S2|")
    return fails


def main():
    comm = MPI.COMM_WORLD
    fails = []
    for R, tag in ((A / 2, "R=a/2"), (0.45 * A, "R=0.45a")):
        am = run_mpi(R)
        if comm.rank == 0:
            f, shown = judge(am, run_serial(R), f"np{comm.size} {tag}")
            fails += f
            print(f"np{comm.size} {tag}: {len(am)} outputs; " + "; ".join(shown), flush=True)
    fails = comm.bcast(fails, root=0)
    if comm.rank == 0:
        print(("FAIL\n  " + "\n  ".join(fails)) if fails else f"PASS pnm_scene_mpi np{comm.size}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
