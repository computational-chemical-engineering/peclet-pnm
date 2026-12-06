"""Quantitative validation of pnm.extract_network_flow against a peclet.flow DNS.

Geometry: a periodic chamber-tube chain — two spherical chambers connected by a straight
cylindrical tube along x (also through the periodic boundary). The watershed segments this into
4 pores (2 chambers + 2 tube segments) in a single loop, so by mass conservation EVERY pore-pore
throat must carry the full DNS flux F (measured independently as the openness-weighted x-flux
through a grid plane). Checks:
  1. per-pore residual (signed flux over the whole pore boundary) ~ solver tolerance,
  2. |Q_throat| == F for every throat (small leakage through near-wall faces allowed),
  3. Q and the total-pressure drop dp agree in sign on every throat (g = Q/dp > 0),
  4. the DNS plane flux is x-independent (steady, converged).

Run:  PYTHONPATH=<pnm/build>:<flow/build> python scripts/verify_network_flow.py
"""
import sys

import numpy as np

import peclet.flow
import peclet.pnm as pnm

# ---- geometry: two chambers + periodic tube (pnm/flow convention: sdf > 0 in the PORE space) ---
NX, NY, NZ = 48, 32, 32
RC, RT = 9.0, 4.0
CY, CZ = NY / 2.0, NZ / 2.0
CENTERS_X = (12.0, 36.0)

x, y, z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
x = x.astype(np.float64); y = y.astype(np.float64); z = z.astype(np.float64)
sdf = np.full((NX, NY, NZ), -1e30)
for cx in CENTERS_X:
    dx = np.abs(x - cx)
    dx = np.minimum(dx, NX - dx)  # periodic in x
    d = np.sqrt(dx**2 + (y - CY) ** 2 + (z - CZ) ** 2)
    sdf = np.maximum(sdf, RC - d)
sdf = np.maximum(sdf, RT - np.sqrt((y - CY) ** 2 + (z - CZ) ** 2))  # tube along x

# ---- DNS: Stokes flow driven by a body force in x (grad_p_macro = -f) ----------------------
MU, FX = 0.05, 1.0e-3
s = peclet.flow.Solver(NX, NY, NZ)
s.set_rho(1.0)
s.set_mu(MU)
s.set_dt(100.0)
s.set_body_force((FX, 0.0, 0.0))   # one 3-sequence since 1.0.0 (the clean break)
s.set_advection(False)  # Stokes: flow advects by default since 2026-10-23
s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)  # openness-weighted flux o*u*A
for _ in range(60):
    s.step()

u, v, w = s.get_uf(), s.get_vf(), s.get_wf()
p = s.get_p()
ox, oy, oz = s.get_ox(), s.get_oy(), s.get_oz()

# DNS flux through every x-plane (openness-weighted -x face fluxes of plane i)
F_planes = np.array([(ox[i, :, :] * u[i, :, :]).sum() for i in range(NX)])
F = F_planes.mean()
plane_dev = np.abs(F_planes - F).max() / abs(F)
print(f"DNS flux F = {F:.6e}  (max plane deviation {plane_dev:.2e})")

# ---- network extraction ------------------------------------------------------------------------
net = pnm.extract_network_flow(
    np.ascontiguousarray(sdf.T, dtype=np.float32), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
    np.ascontiguousarray(u.T), np.ascontiguousarray(v.T), np.ascontiguousarray(w.T),
    np.ascontiguousarray(p.T), np.ascontiguousarray(ox.T), np.ascontiguousarray(oy.T),
    np.ascontiguousarray(oz.T), grad_p_zyx=[0.0, 0.0, -FX])

pores = net["pores"]
Q = np.array(net["throat_flow"])
dp = np.array(net["throat_dp"])
res = np.array(net["pore_residual"])
print(f"pores: {len(pores)}  throats: {len(net['throats'])}")
for k, po in enumerate(pores):
    print(f"  pore {k+1}: x=({po.x:6.2f},{po.y:6.2f},{po.z:6.2f}) r={po.radius:5.2f} "
          f"p={net['pore_pressure'][k]: .4e} residual={res[k]: .3e}")
for t, (a, b) in enumerate(net["throats"]):
    print(f"  throat {a}-{b}: Q={Q[t]: .6e}  dp={dp[t]: .4e}  A={net['throat_area'][t]:7.2f}  "
          f"g=Q/dp={Q[t]/dp[t]: .4e}")

# ---- checks ------------------------------------------------------------------------------------
fails = 0
def check(name, ok, detail):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    fails += 0 if ok else 1


def check_momentum(tag, net, sdf_xyz, symmetric, on_axis=None):
    """The momentum/volume extension on a tube network (Stokes, all tubes along x).

    * Cauchy-Schwarz with the SAME discrete weights w = o*A as Q and A_t: on a PLANAR throat (all
      faces share one normal, |n| = 1) M.n = sum w*un^2 >= Q^2/A_t. (A chamber-tube watershed
      interface is a staircased cone, |n| ~ 0.5: there M.n is not sum w*un^2 and the bound is not
      a theorem, so it is only reported.)
    * Jensen with u.n > 0 (Stokes tube flow, throats oriented along Q): KE flux
      sum w*|u|^2/2*un >= sum w*un^3/2 >= Q^3/(2 A_t^2), on every throat.
    * the mean normal points along the tube axis (n/|n| = +-e_x) on the throats of on-axis tubes
      (`on_axis`, default all; an off-axis capsule meets its chamber on a tilted interface), and
      on the mirror-symmetric chain (`symmetric`) the momentum flux has no component across it
      (|M_t| <= 1e-8 |M.n^|);
    * the pore volumes partition the fluid (sdf > 0 cells) exactly;
    * the volume-mean total pressure falls along the flow: throat_dp_mean has the sign of Q."""
    Q = np.asarray(net["throat_flow"])
    At = np.asarray(net["throat_area"])
    M = np.asarray(net["throat_momentum_flux_zyx"])[:, ::-1]  # -> x, y, z columns
    K = np.asarray(net["throat_kinetic_energy_flux"])
    N = np.asarray(net["throat_normal_zyx"])[:, ::-1]
    dpm = np.asarray(net["throat_dp_mean"])
    nrm = np.linalg.norm(N, axis=1)
    Nh = N / nrm[:, None]
    planar = np.abs(nrm - 1.0) < 1e-12
    Mn = np.einsum("ij,ij->i", M, Nh)
    Mt = np.linalg.norm(M - Mn[:, None] * Nh, axis=1)
    cs = Mn / (Q**2 / At)
    je = K / (Q**3 / (2 * At**2))
    for t in range(len(Q)):
        print(f"  {tag} throat {t}: |n|={nrm[t]:.6f} n^_x={Nh[t,0]: .12f} M.n^/(Q^2/A)={cs[t]:.6f} "
              f"K/(Q^3/2A^2)={je[t]:.6f} |M_t|/|M.n^|={Mt[t]/abs(Mn[t]):.2e} dp_mean={dpm[t]: .4e}")
    eps = 1e-12
    check(f"{tag} momentum flux >= Q^2/A_t on planar throats (Cauchy-Schwarz)",
          bool(planar.any() and np.all(cs[planar] >= 1 - eps)),
          f"{int(planar.sum())}/{len(Q)} planar, min ratio {np.min(cs[planar]):.6f}")
    check(f"{tag} KE flux >= Q^3/(2 A_t^2) (Jensen, u.n > 0)", bool(np.all(je >= 1 - eps)),
          f"min ratio {np.min(je):.6f}")
    ax = np.arange(len(Q)) if on_axis is None else np.asarray(on_axis, int)
    dev = np.abs(np.abs(Nh[ax, 0]) - 1)
    check(f"{tag} throat normal along the tube axis", bool(np.all(dev < 1e-12)),
          f"{len(ax)} on-axis throats, max ||n^_x|-1| = {np.max(dev):.2e}")
    if symmetric:
        check(f"{tag} tangential momentum flux ~ 0 (mirror-symmetric tube)",
              bool(np.all(Mt <= 1e-8 * np.abs(Mn))), f"max |M_t|/|M.n^| = {np.max(Mt / np.abs(Mn)):.2e}")
    nfluid = int((sdf_xyz.astype(np.float32) > 0).sum())
    vol = np.asarray(net["pore_volume"])
    check(f"{tag} pore volumes partition the fluid", abs(vol.sum() - nfluid) <= 1e-12 * nfluid,
          f"sum = {vol.sum():.1f} vs {nfluid} fluid cells")
    check(f"{tag} volume-mean pressure falls along the flow", bool(np.all(Q * dpm > 0)),
          f"signs Q*dp_mean: {np.sign(Q * dpm).astype(int).tolist()}")
    # per-pore mechanical-energy balance (rho = 1, body force FX along x, periodic p):
    # D_p = -sum_t s_t (W_t + rho*KE_t) + f <u_x>_p V_p, s_t = +1 when p is throats[t,0]
    W = np.asarray(net["throat_pressure_work_flux"])
    th = np.asarray(net["throats"])
    npo = len(net["pores"])
    out = np.zeros(npo)
    np.add.at(out, th[:, 0] - 1, W + K)
    np.add.at(out, th[:, 1] - 1, -(W + K))
    Vp = np.asarray(net["pore_volume"])
    ux = np.asarray(net["pore_mean_velocity_zyx"])[:, 2]
    power = FX * ux * Vp
    D = power - out
    print(f"  {tag} pore energy: body-force power {np.round(power, 6).tolist()}, "
          f"net (pW + KE) outflow {np.round(out, 6).tolist()}, D_p {np.round(D, 6).tolist()}")
    check(f"{tag} per-pore dissipation D_p > 0", bool(np.all(D > 0)),
          f"min D_p / body-force power = {np.min(D / power):.4f}")
    # globally the throat terms cancel pairwise: sum D_p == f * int u_x dV over the fluid cells
    check(f"{tag} throat energy fluxes cancel globally", abs(out.sum()) <= 1e-12 * power.sum(),
          f"|sum net outflow| / sum power = {abs(out.sum()) / power.sum():.2e}")

def check_junction(tag, net, sdf_xyz, symmetric):
    """The junction-law outputs (docs/network_solve.md, gate G1 (a)-(d)).

    (a) on the mirror-symmetric chain (`symmetric`), every PLANAR throat (|n| = 1: a tube
        cross-section) has a vanishing flux moment, |M1_t| <= 1e-12 |q_t| r_t, r_t = sqrt(A_t/pi);
    (b) the legs reproduce throat_dp_mean's drive term: dp_mean = P_a - P_b + f.(leg0 - leg1)
        (P = pore_mean_pressure, f = -grad_p) to <= 1e-12 max|dp_mean|;
    (c) pore_gyration_zyx equals a numpy recomputation (two-pass central moment about the
        cells' own mean, integer min-image about the voxel of the pore's centre — a chamber
        pore spans ~half the box, so the anchor must be the pore's own) from
        extract_pore_network's pores + segmentation + the SDF, to <= 1e-12 of max|G|;
    (d) 0 < throat_inscribed_radius <= min(R_a, R_b)(1 + 1e-6), R = the pore radii."""
    th = np.asarray(net["throats"]) - 1
    q = np.asarray(net["throat_flow"])
    At = np.asarray(net["throat_area"])
    M1 = np.asarray(net["throat_flux_moment_zyx"])
    leg = np.asarray(net["throat_leg_zyx"])
    if symmetric:
        nrm = np.linalg.norm(np.asarray(net["throat_normal_zyx"]), axis=1)
        planar = np.abs(nrm - 1.0) < 1e-12
        rt = np.sqrt(At / np.pi)
        ratio = np.linalg.norm(M1, axis=1) / (np.abs(q) * rt)
        check(f"{tag} (a) flux moment ~ 0 on planar throats of the symmetric tube",
              bool(planar.any() and np.all(ratio[planar] <= 1e-12)),
              f"{int(planar.sum())} planar, max |M1|/(|q| r_t) = {np.max(ratio[planar]):.2e}")
    P = np.asarray(net["pore_mean_pressure"])
    f = np.array([0.0, 0.0, FX])
    dpm = np.asarray(net["throat_dp_mean"])
    rec = P[th[:, 0]] - P[th[:, 1]] + (leg[:, 0] - leg[:, 1]) @ f
    dev = np.max(np.abs(dpm - rec)) / np.max(np.abs(dpm))
    check(f"{tag} (b) legs reproduce throat_dp_mean", dev <= 1e-12,
          f"max |dp_mean - (P_a - P_b + f.dx)| / max|dp_mean| = {dev:.2e}")
    sdf_zyx = np.ascontiguousarray(sdf_xyz.T, dtype=np.float32)
    epores, seg, _ = pnm.extract_pore_network(sdf_zyx, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    ctr = {}  # label -> centre voxel (z, y, x); extract_pore_network returns pores unordered
    for po in epores:
        v = np.array([round(po.z), round(po.y), round(po.x)]) % np.array(sdf_zyx.shape)
        ctr[int(seg[tuple(v)])] = v
    seg = np.asarray(seg).reshape(sdf_zyx.shape)
    G = np.asarray(net["pore_gyration_zyx"])
    shp = np.array(sdf_zyx.shape)
    Gn = np.zeros_like(G)
    for k in range(len(net["pores"])):
        cells = np.argwhere((seg == k + 1) & (sdf_zyx > 0)).astype(np.int64)  # (z, y, x)
        off = cells - ctr[k + 1]
        off = (off + shp // 2) % shp - shp // 2
        dd = off - off.mean(axis=0)
        S = dd.T @ dd  # h = 1
        Gn[k] = [S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]]
    devG = np.max(np.abs(G - Gn)) / np.max(np.abs(Gn))
    check(f"{tag} (c) pore_gyration_zyx = numpy recomputation", devG <= 1e-12,
          f"max |G - G_numpy| / max|G| = {devG:.2e}")
    ri = np.asarray(net["throat_inscribed_radius"])
    R = np.array([po.radius for po in net["pores"]], np.float64)
    Rmin = np.minimum(R[th[:, 0]], R[th[:, 1]])
    check(f"{tag} (d) 0 < inscribed radius <= min(R_a, R_b)",
          bool(np.all(ri > 0) and np.all(ri <= Rmin * (1 + 1e-6))),
          f"min r_ins {ri.min():.4f}, max r_ins/min(R_a,R_b) {np.max(ri / Rmin):.6f}")


check("steady plane flux", plane_dev < 1e-6, f"max deviation {plane_dev:.2e}")
# Watershed topology: the chambers + the wrap tube segment (the mid-tube plateau drains into the
# chamber basins — only the wrap segment keeps a gid-seam peak). A single loop: #throats == #pores.
check("pore count", len(pores) == 3, f"{len(pores)} (expect 3: 2 chambers + wrap tube segment)")
check("single loop", len(net["throats"]) == len(pores),
      f"{len(net['throats'])} throats vs {len(pores)} pores")
check("mass residuals", np.abs(res).max() < 1e-4 * abs(F),
      f"max |residual|/F = {np.abs(res).max()/abs(F):.2e}")
check("throat flux = DNS flux", np.abs(np.abs(Q) - abs(F)).max() < 1e-3 * abs(F),
      f"max ||Q|-F|/F = {np.abs(np.abs(Q)-abs(F)).max()/abs(F):.2e}")
check("Q, dp sign-consistent (g>0)", bool(np.all(Q * dp > 0)),
      f"signs: {np.sign(Q*dp).astype(int).tolist()}")
check_momentum("case1", net, sdf, symmetric=True)
check_junction("case1", net, sdf, symmetric=True)

# ================= case 2: asymmetric chamber lattice (a genuine network) ======================
# 4 chambers in a 2x2 (y,z) arrangement, connected along x by tubes of DIFFERENT radii through
# the periodic boundary — a multi-loop resistor network with real constrictions. On such
# geometry the throat data must behave like a network: g = Q/dp > 0 on every throat.
print("\n=== case 2: asymmetric tube lattice ===")
del s
NX2, NY2, NZ2 = 48, 48, 48
sdf2 = np.full((NX2, NY2, NZ2), -1e30)
x, y, z = np.meshgrid(*(np.arange(d, dtype=np.float64) for d in (NX2, NY2, NZ2)), indexing="ij")
tubes = []  # (cy, cz, radius) — one x-tube per chamber column, different radii
for (cy, cz, rt) in ((12.0, 12.0, 3.0), (12.0, 36.0, 4.0), (36.0, 12.0, 5.0), (36.0, 36.0, 6.0)):
    for cx in (12.0, 36.0):
        dx = np.abs(x - cx); dx = np.minimum(dx, NX2 - dx)
        sdf2 = np.maximum(sdf2, 9.0 - np.sqrt(dx**2 + (y - cy) ** 2 + (z - cz) ** 2))
    sdf2 = np.maximum(sdf2, rt - np.sqrt((y - cy) ** 2 + (z - cz) ** 2))
s = peclet.flow.Solver(NX2, NY2, NZ2)
s.set_rho(1.0); s.set_mu(MU); s.set_dt(100.0)
s.set_body_force((FX, 0.0, 0.0))   # one 3-sequence since 1.0.0 (the clean break)
s.set_advection(False)  # Stokes: flow advects by default since 2026-10-23
s.set_solid(np.asfortranarray(sdf2), cutcell_pressure=True)
for _ in range(60):
    s.step()
u, v, w, p = s.get_uf(), s.get_vf(), s.get_wf(), s.get_p()
ox, oy, oz = s.get_ox(), s.get_oy(), s.get_oz()
net2 = pnm.extract_network_flow(
    np.ascontiguousarray(sdf2.T, dtype=np.float32), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
    np.ascontiguousarray(u.T), np.ascontiguousarray(v.T), np.ascontiguousarray(w.T),
    np.ascontiguousarray(p.T), np.ascontiguousarray(ox.T), np.ascontiguousarray(oy.T),
    np.ascontiguousarray(oz.T), grad_p_zyx=[0.0, 0.0, -FX])
Q2 = np.array(net2["throat_flow"])
dp2 = np.array(net2["throat_dp"])
res2 = np.array(net2["pore_residual"])
F2 = np.array([(ox[i, :, :] * u[i, :, :]).sum() for i in range(NX2)]).mean()
print(f"pores {len(net2['pores'])}, throats {len(Q2)}, F = {F2:.4e}")
for t, (a, b) in enumerate(net2["throats"]):
    print(f"  throat {a}-{b}: Q={Q2[t]: .4e} dp={dp2[t]: .4e} g={Q2[t]/dp2[t]: .4e}")
check("case2 mass residuals", np.abs(res2).max() < 1e-4 * abs(F2),
      f"max |residual|/F = {np.abs(res2).max()/abs(F2):.2e}")
check("case2 g>0 on all throats", bool(np.all(Q2 * dp2 > 0)),
      f"{int((Q2*dp2 > 0).sum())}/{len(Q2)}")
# the four tube columns are independent parallel channels of 3 throats each, every throat in a
# column carrying that column's full flux: sum |Q| = 3 * F_total
check("case2 total flux", abs(np.abs(Q2).sum() / 3.0 - abs(F2)) < 1e-2 * abs(F2),
      f"sum|Q|/3 = {np.abs(Q2).sum()/3.0:.4e} vs F = {F2:.4e}")
check_junction("case2", net2, sdf2, symmetric=False)

# ================= case 3: ghost-cell IBM variant (set_ghost_projection) =======================
# Same chamber-tube chain, solved with the directional ghost-cell projection. The projection
# there conserves fluxes through the BINARY (COUPLED) openness — flow's get_*_proj getters
# return the operative openness in either mode, so the same extraction call works for both IBMs.
print("\n=== case 3: chamber-tube chain, ghost-cell IBM ===")
del s
s = peclet.flow.Solver(NX, NY, NZ)
s.set_rho(1.0); s.set_mu(MU); s.set_dt(100.0)
s.set_body_force((FX, 0.0, 0.0))   # one 3-sequence since 1.0.0 (the clean break)
s.set_advection(False)  # Stokes: flow advects by default since 2026-10-23
s.diagnostics.set_ghost_projection(True)  # diagnostics tier since 1.0.0
s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)
for _ in range(60):
    s.step()
u, v, w, p = s.get_uf(), s.get_vf(), s.get_wf(), s.get_p()
ox, oy, oz = s.get_ox_proj(), s.get_oy_proj(), s.get_oz_proj()
F3_planes = np.array([(ox[i, :, :] * u[i, :, :]).sum() for i in range(NX)])
F3 = F3_planes.mean()
plane_dev3 = np.abs(F3_planes - F3).max() / abs(F3)
net3 = pnm.extract_network_flow(
    np.ascontiguousarray(sdf.T, dtype=np.float32), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
    np.ascontiguousarray(u.T), np.ascontiguousarray(v.T), np.ascontiguousarray(w.T),
    np.ascontiguousarray(p.T), np.ascontiguousarray(ox.T), np.ascontiguousarray(oy.T),
    np.ascontiguousarray(oz.T), grad_p_zyx=[0.0, 0.0, -FX])
Q3 = np.array(net3["throat_flow"])
dp3 = np.array(net3["throat_dp"])
res3 = np.array(net3["pore_residual"])
print(f"ghost DNS flux F = {F3:.6e} (vs cut-cell {F:.6e}); "
      f"{len(net3['pores'])} pores, {len(Q3)} throats")
for t, (a, b) in enumerate(net3["throats"]):
    print(f"  throat {a}-{b}: Q={Q3[t]: .6e}  dp={dp3[t]: .4e}")
# Ghost-cell IBM is pointwise 2nd-order but NOT locally mass-conserving at the wall (the
# closure rows absorb truncation error as wall transpiration), so the network bookkeeping is
# truncation-accurate here, not machine-exact: pore_residual becomes the per-pore wall leak.
# Measured on this geometry: residual/F 3.2e-2 (h) -> 4.9e-3 (h/2), order ~2.7; ||Q|-F|/F
# order ~1.8. Tolerances below are set for THIS resolution (tube radius = 4 cells).
check("case3 steady plane flux (truncation)", plane_dev3 < 5e-2,
      f"max deviation {plane_dev3:.2e} (wall transpiration, converges ~O(h^2))")
check("case3 mass residuals (truncation)", np.abs(res3).max() < 5e-2 * abs(F3),
      f"max |residual|/F = {np.abs(res3).max()/abs(F3):.2e}")
check("case3 throat flux = DNS flux (truncation)",
      np.abs(np.abs(Q3) - abs(F3)).max() < 6e-2 * abs(F3),
      f"max ||Q|-F|/F = {np.abs(np.abs(Q3)-abs(F3)).max()/abs(F3):.2e}")
check("case3 g>0 on all throats", bool(np.all(Q3 * dp3 > 0)),
      f"signs: {np.sign(Q3*dp3).astype(int).tolist()}")
check("case3 flux agrees with cut-cell IBM", abs(F3 - F) < 0.10 * abs(F),
      f"rel diff {(F3-F)/F:.2%} (coarse tube: r = 4 cells)")

# ================= case 4: PARALLEL throats (per-patch resolution) =============================
# Two chambers connected by TWO capsule tubes of different radii (same pore pair, two disjoint
# interfaces -> two parallel throats) + a wrap tube as the return path. Pair-keyed throats would
# merge the capsules into one entry; per-patch must report pair (1,2) twice, with Q_A + Q_B = F
# and the fatter capsule carrying more.
print("\n=== case 4: parallel capsule throats ===")
del s
NX4, NY4, NZ4 = 48, 32, 32
x, y, z = np.meshgrid(*(np.arange(d, dtype=np.float64) for d in (NX4, NY4, NZ4)), indexing="ij")
sdf4 = np.full((NX4, NY4, NZ4), -1e30)
for cx in (12.0, 36.0):  # chambers
    dx = np.abs(x - cx); dx = np.minimum(dx, NX4 - dx)
    sdf4 = np.maximum(sdf4, 8.0 - np.sqrt(dx**2 + (y - 16.0) ** 2 + (z - 16.0) ** 2))
# capsule ridges must DRAIN into the chamber basins (no own pore): needs chamber sdf >= r one
# cell off the ridge at the junction, i.e. 8 - |16-cy| + 1 >= r — hence cy near the axis.
for (cy, rt) in ((12.0, 3.0), (20.0, 4.2)):  # capsules between the chambers (no wrap)
    xs = np.clip(x, 12.0, 36.0)
    sdf4 = np.maximum(sdf4, rt - np.sqrt((x - xs) ** 2 + (y - cy) ** 2 + (z - 16.0) ** 2))
xw = np.where(x < 12.0, x + NX4, x)  # wrap capsule: the return path, own pore at the gid seam
xs = np.clip(xw, 36.0, 12.0 + NX4)
sdf4 = np.maximum(sdf4, 4.0 - np.sqrt((xw - xs) ** 2 + (y - 16.0) ** 2 + (z - 16.0) ** 2))

s = peclet.flow.Solver(NX4, NY4, NZ4)
s.set_rho(1.0); s.set_mu(MU); s.set_dt(100.0)
s.set_body_force((FX, 0.0, 0.0))   # one 3-sequence since 1.0.0 (the clean break)
s.set_advection(False)  # Stokes: flow advects by default since 2026-10-23
s.set_solid(np.asfortranarray(sdf4), cutcell_pressure=True)
for _ in range(60):
    s.step()
u, v, w, p = s.get_uf(), s.get_vf(), s.get_wf(), s.get_p()
ox, oy, oz = s.get_ox(), s.get_oy(), s.get_oz()
F4 = np.array([(ox[i, :, :] * u[i, :, :]).sum() for i in range(NX4)]).mean()
net4 = pnm.extract_network_flow(
    np.ascontiguousarray(sdf4.T, dtype=np.float32), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
    np.ascontiguousarray(u.T), np.ascontiguousarray(v.T), np.ascontiguousarray(w.T),
    np.ascontiguousarray(p.T), np.ascontiguousarray(ox.T), np.ascontiguousarray(oy.T),
    np.ascontiguousarray(oz.T), grad_p_zyx=[0.0, 0.0, -FX])
Q4 = np.array(net4["throat_flow"])
dp4 = np.array(net4["throat_dp"])
res4 = np.array(net4["pore_residual"])
th4 = net4["throats"].tolist()  # (M,2) int32 array -> [[a, b], ...] for the == tests below
print(f"pores {len(net4['pores'])}, throats {len(Q4)}, F = {F4:.4e}")
for t, (a, b) in enumerate(th4):
    print(f"  throat {a}-{b}: Q={Q4[t]: .6e} dp={dp4[t]: .4e} A={net4['throat_area'][t]:7.2f}")
par = [t for t, ab in enumerate(th4) if ab == [1, 2]]
check("case4 pore count", len(net4["pores"]) == 3, f"{len(net4['pores'])} (2 chambers + wrap pore)")
check("case4 parallel pair (1,2) twice", len(par) == 2,
      f"pair (1,2) appears {len(par)}x of {len(Q4)} throats")
check("case4 mass residuals", np.abs(res4).max() < 1e-4 * abs(F4),
      f"max |residual|/F = {np.abs(res4).max()/abs(F4):.2e}")
if len(par) == 2:
    qA, qB = Q4[par[0]], Q4[par[1]]
    check("case4 parallel split sums to F", abs(qA + qB - F4) < 1e-3 * abs(F4),
          f"Q_A + Q_B = {qA+qB:.6e} vs F = {F4:.6e}")
    check("case4 both capsules carry forward flow", qA > 0 and qB > 0,
          f"Q_A = {qA:.3e}, Q_B = {qB:.3e}")
    check("case4 fatter capsule carries more", max(qA, qB) > 1.5 * min(qA, qB),
          f"ratio {max(qA,qB)/min(qA,qB):.2f} (radii 4.5 vs 3)")
wrapT = [t for t, ab in enumerate(th4) if ab != [1, 2]]
check("case4 wrap throats carry F", bool(np.all(np.abs(np.abs(Q4[wrapT]) - abs(F4)) < 1e-3 * abs(F4))),
      f"|Q| = {np.abs(Q4[wrapT]).tolist()}")
check("case4 g>0 on all throats", bool(np.all(Q4 * dp4 > 0)),
      f"signs: {np.sign(Q4*dp4).astype(int).tolist()}")
check_momentum("case4", net4, sdf4, symmetric=False, on_axis=wrapT)
check_junction("case4", net4, sdf4, symmetric=False)

print("PASS" if fails == 0 else f"FAIL ({fails})")
del s  # release the solver's device Views BEFORE interpreter exit (flow's finalize contract)
sys.exit(1 if fails else 0)
