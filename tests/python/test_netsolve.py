"""ctest pnm_netsolve: the single-rank junction-law solve (docs/network_solve.md) against the
reference oracle on a small fixture (G6.1-small, G6.5-small) and bitwise run-to-run (G6.2-small).

tests/data/netsolve_fixture.npz holds the inputs and the solutions of an independent reference implementation of
the solve (the oracle): a 3x3x3 periodic lattice network (+ diagonals, a parallel throat, a dead end, a
two-pore non-wrapping component, an isolated pore), random family-v2 coefficients under P1 and P2, two drives.

Criteria (G6.1, G6.5): max|dq|/max|q| <= 1e-10, U rel <= 1e-12, Newton count +-1, adjoint z_q rel <= 1e-9;
G6.2: three solves give identical bytes. Plus the degenerate-pore contract: NaN pore outputs at k_p = 0, q = 0 on
the non-wrapping component, and the output gauge sum_{p in comp} V_p pi_p = 0.
"""
import os
import sys

import numpy as np

import peclet.pnm as pnm

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "..", "data", "netsolve_fixture.npz")
NET_KEYS = ("throats", "pore_volume", "throat_area", "throat_normal_zyx", "throat_leg_zyx")
COEFF_KEYS = ("a", "c", "beta", "xc", "A", "beta_v", "xc_v", "a_sigma", "beta_sigma", "xc_sigma")


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def main():
    d = np.load(FIX)
    net = {k: d[k] for k in NET_KEYS}
    mu, rho, Vb = float(d["mu"]), float(d["rho"]), float(d["box_volume"])
    fails = []

    def check(name, ok, value):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}")
        if not ok:
            fails.append(name)

    for prof in ("P1", "P2"):
        coeff = {k: d[f"{prof}/{k}"] for k in COEFF_KEYS}
        coeff["profile"] = prof
        for i, dp in enumerate(d["drives"]):
            key = f"{prof}/{i}"
            r = pnm.solve_network_flow(net, coeff, rho=rho, mu=mu, grad_p_zyx=[-float(dp), 0.0, 0.0],
                                       box_volume=Vb)
            q = d[f"{key}/q"]
            check(f"{key} converged", bool(r["converged"]), r["converged"])
            check(f"{key} max|dq|/max|q| <= 1e-10", rel(r["throat_flow"], q) <= 1e-10, rel(r["throat_flow"], q))
            eU = rel(r["superficial_velocity_zyx"], d[f"{key}/U"])
            check(f"{key} U rel <= 1e-12", eU <= 1e-12, eU)
            dn = int(r["newton_iterations"]) - int(d[f"{key}/newton"])
            check(f"{key} Newton count +-1", abs(dn) <= 1, (int(r["newton_iterations"]), int(d[f"{key}/newton"])))
            z = r["state"].adjoint(d["adjoint_load"])
            check(f"{key} adjoint z_q rel <= 1e-9", rel(z, d[f"{key}/z"]) <= 1e-9, rel(z, d[f"{key}/z"]))
            pi = r["pore_potential"]
            iso = np.bincount((net["throats"] - 1).ravel(), minlength=len(pi)) == 0
            check(f"{key} NaN at k_p = 0", bool(np.isnan(pi[iso]).all() and np.isnan(r["pore_dissipation"][iso]).all()
                                                and np.isfinite(pi[~iso]).all()), int(iso.sum()))
            check(f"{key} gauge sum V pi over the lattice component", abs(float(
                np.dot(net["pore_volume"][:28], pi[:28]))) <= 1e-12 * np.abs(pi[:28]).max() * net["pore_volume"].sum(),
                float(np.dot(net["pore_volume"][:28], pi[:28])))
            qa = np.abs(r["throat_flow"][-1])            # the two-pore non-wrapping component's throat
            check(f"{key} non-wrapping component q -> 0", qa <= 1e-12 * np.abs(q).max(), qa)
            if i == 1:
                reps = [pnm.solve_network_flow(net, coeff, rho=rho, mu=mu, grad_p_zyx=[-float(dp), 0.0, 0.0],
                                               box_volume=Vb) for _ in range(3)]
                same = all(np.ascontiguousarray(x[k]).tobytes() == np.ascontiguousarray(reps[0][k]).tobytes()
                           for x in reps for k in ("throat_flow", "throat_potential", "pore_potential",
                                                   "pore_dissipation", "superficial_velocity_zyx", "pcg_iterations"))
                check(f"{key} bitwise run-to-run (3 repeats)", same, same)
    # input contract: an unknown profile and a missing coefficient raise
    for bad in ({"profile": "P3"}, {"a": None}):
        coeff = {k: d[f"P1/{k}"] for k in COEFF_KEYS}
        coeff["profile"] = "P1"
        for k, v in bad.items():
            if v is None:
                del coeff[k]
            else:
                coeff[k] = v
        try:
            pnm.solve_network_flow(net, coeff, rho=rho, mu=mu, grad_p_zyx=[-1.0, 0.0, 0.0])
            check(f"bad coefficients {bad} raise", False, "no exception")
        except RuntimeError as ex:
            check(f"bad coefficients {bad} raise", True, type(ex).__name__)
    print("pnm_netsolve:", "PASS" if not fails else f"FAIL ({len(fails)}): {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
