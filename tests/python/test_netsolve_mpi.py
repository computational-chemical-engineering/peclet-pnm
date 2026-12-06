"""ctest pnm_netsolve_mpi_np{1,2,4}: the distributed junction-law solve (docs/network_solve.md) against the single-rank solve on the pnm_netsolve fixture (tests/data/netsolve_fixture.npz: 3x3x3 periodic
lattice + diagonals, a parallel throat, a dead end, a non-wrapping pair, an isolated pore; random v2 coefficients,
P1 and P2, two drives). Run under mpirun; every rank also runs the single-rank solve as the reference.

Partitions (any partition is a valid one; these maximise the halo traffic): pore blocks p * np // N and the
scattered p % np. Criteria (G6.4): max|dq|/max|q| <= 1e-10, U rel <= 1e-12, Newton count +-1, adjoint z_q
rel <= 1e-9; np 1: every output bitwise equal to the single-rank solve; three distributed solves bitwise equal;
the outputs identical on every rank.
"""
import hashlib
import os
import sys

from mpi4py import MPI
import numpy as np

import peclet.pnm as pnm
from peclet.pnm import _pnm

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "..", "data", "netsolve_fixture.npz")
NET_KEYS = ("throats", "pore_volume", "throat_area", "throat_normal_zyx", "throat_leg_zyx")
COEFF_KEYS = ("a", "c", "beta", "xc", "A", "beta_v", "xc_v", "a_sigma", "beta_sigma", "xc_sigma")
OUT_KEYS = ("throat_flow", "throat_potential", "pore_potential", "pore_dissipation", "superficial_velocity_zyx",
            "pcg_iterations")


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def digest(r, z=None):
    h = hashlib.sha256()
    for k in OUT_KEYS:
        h.update(np.ascontiguousarray(r[k]).tobytes())
    for k in sorted(r["residuals"]):
        v = r["residuals"][k]
        h.update(v.encode() if isinstance(v, str) else np.ascontiguousarray(v).tobytes())
    if z is not None:
        h.update(np.ascontiguousarray(z).tobytes())
    return h.hexdigest()


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    d = np.load(FIX)
    net = {k: d[k] for k in NET_KEYS}
    N = len(net["pore_volume"])
    mu, rho, Vb = float(d["mu"]), float(d["rho"]), float(d["box_volume"])
    fails = []

    def check(name, ok, value):
        ok = comm.allreduce(bool(ok), op=MPI.LAND)
        if rank == 0:
            print(f"{'PASS' if ok else 'FAIL'}  np{size} {name}: {value}")
        if not ok:
            fails.append(name)

    parts = {"blocks": [p * size // N for p in range(N)], "scattered": [p % size for p in range(N)]}
    for prof in ("P1", "P2"):
        coeff = {k: d[f"{prof}/{k}"] for k in COEFF_KEYS}
        coeff["profile"] = prof
        for i, dp in enumerate(d["drives"]):
            kw = dict(rho=rho, mu=mu, grad_p_zyx=[-float(dp), 0.0, 0.0], box_volume=Vb)
            r1 = pnm.solve_network_flow(net, coeff, **kw)
            z1 = r1["state"].adjoint(d["adjoint_load"])
            for pname, owner in parts.items():
                key = f"{prof}/{i}/{pname}"
                r = _pnm._solve_network_flow_mpi(net, coeff, pore_owner=owner, **kw)
                z = r["state"].adjoint(d["adjoint_load"])
                eq = rel(r["throat_flow"], r1["throat_flow"])
                eU = rel(r["superficial_velocity_zyx"], r1["superficial_velocity_zyx"])
                dn = int(r["newton_iterations"]) - int(r1["newton_iterations"])
                ez = rel(z, z1)
                check(f"{key} max|dq|/max|q| <= 1e-10", eq <= 1e-10, eq)
                check(f"{key} U rel <= 1e-12", eU <= 1e-12, eU)
                check(f"{key} Newton count +-1", abs(dn) <= 1, (int(r["newton_iterations"]),
                                                                 int(r1["newton_iterations"])))
                check(f"{key} adjoint z_q rel <= 1e-9", ez <= 1e-9, ez)
                pi = r["pore_potential"]
                iso = np.bincount((net["throats"] - 1).ravel(), minlength=N) == 0
                check(f"{key} NaN at k_p = 0", bool(np.isnan(pi[iso]).all() and np.isfinite(pi[~iso]).all()),
                      int(iso.sum()))
                dg = digest(r, z)
                check(f"{key} identical on every rank", len(set(comm.allgather(dg))) == 1, dg[:12])
                if size == 1:
                    same = digest(r, z) == digest(r1, z1)
                    check(f"{key} np 1 == single-rank bitwise", same, same)
                if i == 1:
                    reps = [digest(_pnm._solve_network_flow_mpi(net, coeff, pore_owner=owner, **kw))
                            for _ in range(3)]
                    check(f"{key} bitwise run-to-run (3 repeats)", len(set(reps + [digest(r)])) == 1, reps[0][:12])
    if rank == 0:
        print(f"pnm_netsolve_mpi np{size}:", "PASS" if not fails else f"FAIL ({len(fails)}): {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
