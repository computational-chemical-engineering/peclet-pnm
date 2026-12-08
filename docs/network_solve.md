# Network flow: extraction and solve

`peclet.pnm` turns a resolved flow field on a voxel grid into a pore network with per-throat and per-pore flow
data, and solves flow on such a network with a convex per-pore law. This note states what each entry point
computes, its inputs and outputs with units, the conventions it relies on, and its known limits. The per-key
definitions of every output array are in the docstrings (`help(peclet.pnm.extract_network_flow)`).

## Conventions

- **Units.** Everything is in the caller's consistent unit system: lengths in the units of the SDF, `origin_zyx` and
  `spacing_zyx`; velocities and pressures in the units of the flow solver's fields. Volumes are length cubed, areas
  length squared, a throat flow rate is velocity times area. The network solve takes a density `rho` and a dynamic
  viscosity `mu` in the same system. Nothing is in cells unless stated (`mpi_block` returns voxel offsets).
  `origin_zyx` is the position of the center of cell `(0, 0, 0)`, where `sdf[0, 0, 0]` is sampled.
- **Axis order.** Every array on the grid is `(Nz, Ny, Nx)`, C order (x fastest). Every coordinate or vector triple
  is z-y-x and carries the `_zyx` suffix; `(count, 3)` arrays have columns z, y, x. Symmetric tensors are
  `(count, 6)` in the order zz, zy, zx, yy, yx, xx.
- **SDF sign.** The SDF is the signed distance to the solid: positive in the fluid, negative in the solid. A pore is
  a maximum of the SDF; its inscribed radius is the SDF there.
- **Periodicity.** The box is periodic in all three directions. Differences between positions are taken in the
  image frame of an integer anchor voxel (the pore's peak voxel), never by a floating-point minimum image.
- **Labels.** Pores are numbered 1..N; 0 means no pore. Throats are `(M, 2)` label pairs `a < b`, oriented `a -> b`;
  a positive throat flow goes from `a` to `b`.
- **MAC fields.** `u(k, j, i)` is the velocity on the -x face of cell `(k, j, i)` (peclet.flow's staggered layout;
  pass flow's `get_uf().T`, likewise `v`, `w`, `p` and the face openness `ox`, `oy`, `oz`). The conserved flux
  through a face is `o * u * A`.

## extract_network_flow(sdf, origin_zyx, spacing_zyx, u, v, w, p, ...)

**Pores.** By default the grid is segmented by steepest ascent of the SDF: every cell, cut cells included, belongs
to the flow basin of the SDF maximum its ascent reaches. The pore center is the refined position of that maximum,
the pore pressure the trilinear periodic `p` there.

**Throats.** A throat is a connected patch of open interface faces between two basins, not a label pair: two pores
that touch at two disjoint places have two parallel throats. Faces whose two cells are both fluid-centered (core
faces) form the patches; faces with a solid-centered cell (films along the wall) attach to the core patch nearest in
face hops, and a film face at equal distance from `m` core patches contributes `1/m` of every summed quantity to each
(`throat_tie_faces`, `num_tie_faces`; more than 4 raises). Per throat the extraction returns the flow rate (sum of
`o u A` over the patch), the open area, the oriented mean normal, the area centroid, the momentum, kinetic-energy
and pressure-work fluxes, the first and second area moments, the flux moment and the inscribed radius; per pore the
fluid volume, mean pressure, mean kinetic energy, mean velocity, volume centroid and gyration tensor; and the
pressure drops `throat_dp` (pore-center) and `throat_dp_mean` (volume means at the volume centroids), each with
`grad_p_zyx` added along the throat's two-leg path. `pore_residual` is the net flux out of each pore; for a
projected, divergence-free field it is at the level of the pressure solver's tolerance, which is the built-in check
of the bookkeeping.

**Moment frame.** A pore's cell offsets from its peak voxel and a patch's face offsets from its lower pore are
carried by connectivity, so a pore or patch reaching half the box from its peak stays in one image.
`pore_frame_status` and `throat_frame_status` (int8 bits) report where that was not possible.

**Inputs.** `ox, oy, oz` must be the face openness the velocity was projected with (peclet.flow's cut-cell solid
with `cutcell_pressure=True`, or `get_ox_proj()` etc. for the ghost-cell immersed boundary); omit all three for a
fully open grid. `grad_p_zyx` is the macroscopic pressure gradient (pressure per length) of a periodic run. Inputs
are validated: a triple of the wrong length, a non-finite value or a non-positive spacing raises `ValueError`.

**`labels=`** (int32 `(Nz, Ny, Nx)`, 1..N, 0 = none) replaces the segmentation: every downstream stage runs on the
given labels, which must be the flow basin of every cell (cut cells included) and, on the fluid cells, the pore
segment. Pore `k`'s anchor is the cell of label `k` with the largest `(sdf, voxel index)`. pnm's own ascent labels
reproduce the default result bitwise. A shape mismatch, a negative label or a label in 1..N that no cell carries
raises.

**`segmentation="morse"`** with `scene=` replaces the voxel ascent by the partition of the analytic distance
function of the particles. `scene` is the 4-tuple `(node_ints, node_reals, instance_ints, instance_reals)` that
`peclet.flow.Solver.set_scene` takes, in the grid's frame; each particle must be a union of spheres, boxes and
finite cylinders, the box periodic and cubic. The route:
1. ascends the analytic distance function from every cell center (steps of at most `max_ascent_step`, a length in
   `(0, h_min/2]`, default `h_min/8` for an all-sphere scene, else `h_min/32`) to a certified maximum, identified
   by the set of nearest particle surfaces; cells that are not ascended take the label of their neighbours;
2. finds, per contact between two basins, the window: the saddle of the distance function between the two maxima
   (a small convex solve), validated by ascending from either side of it;
3. merges two pores across a window whose inscribed radius is at least 0.95 of the smaller pore radius;
4. runs the `labels=` pipeline above on the merged labels (its outputs carry the prefix `pnm_`);
5. measures each window in its plane by 4096 rays from the saddle to the wall (area, centroid, area moment,
   inscribed radius) and computes sub-voxel pore moments.
The result dict adds the merged and pre-merge labels, the pore, merge and window tables, the ray features, the
throat statuses and per-stage counters (see the docstring). `scene_sdf_mismatch` reports the largest difference
between `sdf` and the scene's distance function at the cell centers; a mismatch above half a cell raises.

## extract_network_flow_mpi(sdf_local, global_shape_zyx, origin_zyx, spacing_zyx, u, v, w, p, ...)

The same computation, collective over `MPI_COMM_WORLD`, on the ORB decomposition shared with peclet.flow: every
array is this rank's block (`mpi_block(global_shape_zyx)` gives its voxel offset and shape), `origin_zyx` and
`spacing_zyx` are the global grid's, and the returned network is global and identical on every rank. Labels,
throats and integer sums are independent of the rank count; floating-point sums agree with the single-rank result
to round-off. Invalid arguments raise `ValueError` on every rank together.

## solve_network_flow(network, coefficients, rho, mu, grad_p_zyx, ...)

Solves for the throat flows `q` that minimize the total dissipation potential of the network minus the work of
the drive `f = -grad_p_zyx`, subject to mass conservation at every pore:

    minimize  J(q) = sum_t [Psi_t(q_t) - q_t f . dx_t] + sum_p Phi_p(q)   subject to  B q = 0.

`dx_t` is the throat's pore-to-pore vector (its two legs, `throat_leg_zyx`), so the drive is the body-force work
on the pore momentum. `Psi_t = psi_{2t}(q_t) + psi_{2t+1}(-q_t)` is the sum of the two half-edge profiles of the
throat; each profile combines a Stokes term, a first-order inertial term (the throat's contraction/expansion
asymmetry) and a term that crosses over from weak-inertia quartic to Forchheimer cubic growth, scaled with the
throat radius `r_t = sqrt(A_t / pi)`, `rho` and `mu`. `Phi_p` couples the throats of a pore through its mean
velocity (a Darcy term with a pore permeability tensor plus a pore-scale Forchheimer term) and, optionally, through
the variance of the throat velocities around that mean. Every term is convex by construction, so the minimizer is
unique; the pore potentials `pi` (the Lagrange multipliers of `B q = 0`) are unique up to one constant per
connected component, fixed by `sum_p V_p pi_p = 0`.

- **network:** the dict of `extract_network_flow` (`throats`, `pore_volume`, `throat_area`, `throat_normal_zyx`,
  `throat_leg_zyx` are read).
- **coefficients:** `profile` (`'P1'` or `'P2'`); per half-edge (`2M`, half-edge `2t` at `throats[t, 0]`, `2t+1`
  at `throats[t, 1]`) `a`, `c`, `beta`, `xc`; per pore `A` (`(N, 6)` or `(N, 3, 3)`, symmetric positive definite),
  `beta_v`, `xc_v`; optionally all three of `a_sigma`, `beta_sigma`, `xc_sigma` for the variance term. All are
  dimensionless.
- **Method:** damped Newton on the element-condensed system (per-pore dense blocks, throat system by Jacobi
  preconditioned CG), stopped when the flow update and the mass defect are below `1e-12` and `1e-10` of the flow
  scale; `tol` is fixed at its default. `initial=` warm-starts from a feasible `throat_flow`.
- **Returns:** `throat_flow`, `throat_potential`, `pore_potential` (NaN for isolated pores), `pore_dissipation`,
  `drive_power`, `superficial_velocity_zyx` (when `box_volume`, the periodic box volume, is given), iteration
  counts, residuals, `converged`, `timing`, and `state`, whose `adjoint(dl_dq)` returns the adjoint throat flows
  for gradients of a loss through the solve.
- **Determinism:** no atomics; bitwise run to run for a fixed backend, device, host thread count and rank count;
  different thread counts agree to about `1e-13` in `max|dq| / max|q|`.

## Known limits

- **Box-wrapping pores and patches.** A pore or patch connected to its own periodic image cannot be unwrapped; it
  keeps the minimum-image frame about its peak voxel and is flagged by bit 1 of `pore_frame_status` /
  `throat_frame_status`. Its centroid, moments and legs are in that frame.
- **Second leg of a long throat.** `throat_leg_zyx[t, 1]` places the second pore in the minimum image of the
  throat centroid. A throat whose legs exceed half the box (small boxes) can get the wrong image; the Morse route's
  own legs, built from the ascent ends, do not have this limit.
- **Run-to-run reproducibility of the extraction.** The per-throat and per-pore floating-point sums accumulate with
  atomics, so their last bits depend on the order threads reach them. With one host thread the extraction is
  bitwise run to run; with several host threads, or on CUDA, those sums agree to round-off only (about `1e-14`
  relative; `pore_residual`, itself a round-off quantity for a divergence-free field, can differ at order one
  relative). This holds alike for the default segmentation and for `labels=` (the same accumulation stage), in
  `extract_network_flow` and in the `pnm_` outputs of the Morse route, whose sub-voxel pore moments and voxel throat
  sums are atomic sums of the same kind. The affected outputs are `throat_flow`, `throat_area`, the throat centroid,
  normal, flux and area moments and legs, `throat_dp_mean`, the pore means and `pore_residual`; labels, throats,
  integer counts, `pore_pressure` and `throat_dp` are bitwise. Accumulating in a fixed order would make them bitwise
  for every thread count and backend at the price of one sort; it is not done because it would change the last bits
  of the default output.
- **Morse route on CUDA.** The window solves are a tolerance class (saddle positions agree to about `1e-9 h_min`
  across backends); integer outputs are equal.


## Reproducibility of the Morse route

- **Measured, not by construction.** On one backend, across rank counts (host 1, 2, 4; CUDA 1, 2), host thread
  counts and repeated runs, the Morse route's integer outputs (labels, merges, windows, throats, statuses, images,
  counts), its per-point floats (ascent ends, saddles, rays and the ray features) and the sub-voxel pore volumes
  have been measured bitwise equal; between the host and CUDA backends the integer outputs are equal and the window
  solves are a tolerance class (see Known limits). The float sums are not bitwise: the `pnm_` per-throat sums (`q`,
  `W`, `K`, the flux moment), the voxel-row area, centroid and area moment, and the sub-voxel first and second pore
  moments are atomic sums and agree to about `1e-12` relative.
- **Host runs** are bitwise run to run, every output, only with one OpenMP thread; with several, the float sums
  above change in their last bits from run to run.
- **Decisions that read float sums.** A few discrete outputs compare such a sum, or a value within an ulp of its
  threshold, with a fixed threshold, and would flip at a tie within round-off: the status 4 to 5 test
  `lambda_2 / h_min^2 >= 1/3` on a voxel row's second moment; the image choices and the `map_fails` bits, which
  round `d / L` of the pore-throat centroid offsets; the fallback of a voxel row's normal (`nv >= 1e-12 W`); and the
  window overlap verdict (`E <= nv - 2 h_max`, ray verdict 2). This is why the integer equality above is a
  measurement rather than a guarantee.
- **`counters["margins"]`** reports, per call, how far each of those tests was from its tie: `lam2`
  (`|lambda_2 / h_min^2 - 1/3|` over the status 4 and 5 rows), `map_half` (`|frac(d / L) - 1/2|` over the image and
  map decisions), `nv_wt` (the smallest `nv / W`) with `nv_wt_log10` (`|log10(nv / W) + 12|`), and `ovl_h`
  (`|window_ovl_margin + 2 h_max| / h_max`); NaN when no row or window takes the test. A margin far above round-off
  (say `1e-10`) means no discrete output of that call can depend on summation order.
- **`counters["film_tie_partial"]`** counts the film faces tied between several patches of which some, but not all,
  labels are a throat; such a face would lose the share of the missing ones. It is expected to be 0.
