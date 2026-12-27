/// @file
/// @brief nanobind module `pnm` — Kokkos pore-network extraction from SDF geometry.
///
/// Matches the numpy convention: SDF is (Nz,Ny,Nx) C-order, and every triple that describes it
/// (`origin_zyx`, `spacing_zyx`, `shape_zyx`, `grad_p_zyx`) is stated in that order and carries the
/// `_zyx` suffix (NAMING.md §1.7). VTI reading (SDFReader) is pure C++ (sdf_reader.cpp,
/// backend-free); the pore / segmentation / topology / network-flow compute is Kokkos (any
/// backend). Exposes `SDFReader`, `Pore`, `extract_pores`, `segment_volume`, `extract_topology`,
/// `extract_pore_network`, `extract_network_flow` (+ `mpi_block` and the `*_mpi` collectives when
/// built with PECLET_PNM_MPI). A C-order (Nz,Ny,Nx) buffer is contiguous x-fastest, so it maps
/// onto the flat layout directly via the shared bridge (peclet::core::python, core).
///
/// Arrays in, arrays out: a segmentation is returned as an int32 (Nz,Ny,Nx) C-order ndarray
/// (the flat x-fastest label vector re-shaped in place — no copy, no reshape on the caller's
/// side), a connection / throat list as an (M,2) int32 ndarray, and the network-flow scalars as
/// float64 ndarrays; the host vectors are moved into the capsule that backs the array
/// (vector_to_ndarray). `extract_topology` takes that segmentation back without a copy. Only the
/// pores stay a Python list of `Pore` objects (small, and each carries four named scalars).
///
/// Precision policy: the SDF is float32 (the VTI's storage type; the kernels compute in float),
/// `origin_zyx` / `spacing_zyx` are taken as Python floats (double) and NARROWED to float32 before
/// the kernels, so pore centres and radii are float32 in the input unit system; the MAC fields of
/// the network-flow extraction (u, v, w, p, openness) are float64 and the flow sums are double.
///
/// Kokkos teardown follows the suite-wide pattern of peclet/core/python/kokkos_teardown.hpp: Kokkos
/// is initialized at import and the module's single atexit hook (also `pnm.finalize()`) releases
/// every registered View owner and THEN calls Kokkos::finalize. pnm keeps no Kokkos state between
/// calls (its registry stays empty), but the finalize is still REQUIRED on CUDA (else
/// cudaErrorCudartUnloading at exit).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>  // optional openness arrays, optional shape_zyx
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>  // list[Pore] and the z-y-x triples

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <Kokkos_Core.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "morse/stages.hpp"
#include "network_solve.hpp"
#ifdef PECLET_PNM_MPI
#include "network_solve_mpi.hpp"
#endif
#include "peclet/core/python/kokkos_teardown.hpp"
#include "peclet/core/python/ndarray_interop.hpp"
#include "pore_extraction.hpp"
#include "sdf_reader.h"

#ifdef PECLET_PNM_MPI
#include <mpi.h>

#include "pore_extraction_mpi.hpp"
#endif

namespace nb = nanobind;
using pnm::Pore;

#include "pnm_bindings_checks.hpp"  // input validation of the entry points (ValueError)
namespace chk = pnm::binding_checks;

#ifdef PECLET_PNM_MPI
// Ensure MPI_Init has been called (mirrors the flow/dem idiom); safe to call repeatedly. If WE
// initialized MPI (no mpi4py in the driver), also finalize it at exit so mpirun sees a clean
// shutdown; when mpi4py did the init, its own atexit hook finalizes.
static void ensure_mpi_init() {
  int inited = 0;
  MPI_Initialized(&inited);
  if (!inited) {
    int argc = 0;
    char** argv = nullptr;
    MPI_Init(&argc, &argv);
    std::atexit([]() {
      int fin = 0;
      MPI_Finalized(&fin);
      if (!fin)
        MPI_Finalize();
    });
  }
}

// The binding's input checks of a collective entry, run on every rank: all ranks raise together,
// the failing rank its own ValueError, the others one naming the entry (a rank raising alone
// would leave the rest blocked in the extraction's first collective).
template <class Checks>
static void collective_checks(const char* who, Checks&& checks) {
  std::string err;
  try {
    checks();
  } catch (const std::invalid_argument& e) {
    err = e.what();
  }
  int bad = err.empty() ? 0 : 1, any = 0;
  MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (any)
    throw std::invalid_argument(
        err.empty() ? std::string(who) + ": an argument was refused on another rank" : err);
}
#endif

// C-order (Nz,Ny,Nx) float SDF -> flat x-fastest vector + res = (Nx,Ny,Nz).
static std::vector<float> to_sdf(nb::ndarray<float, nb::c_contig> a, std::array<int, 3>& res) {
  if (a.ndim() != 3)
    throw std::runtime_error("SDF array must be 3D (Nz,Ny,Nx)");
  res = {(int)a.shape(2), (int)a.shape(1), (int)a.shape(0)};
  return peclet::core::python::ndarray_to_vector<float>(nb::ndarray<>(a));
}

// C-order (Nz,Ny,Nx) double field -> flat x-fastest vector, shape-checked against the SDF's res.
static std::vector<double> to_field(nb::ndarray<double, nb::c_contig> a,
                                    const std::array<int, 3>& res, const char* name) {
  if (a.ndim() != 3 || (int)a.shape(2) != res[0] || (int)a.shape(1) != res[1] ||
      (int)a.shape(0) != res[2])
    throw std::runtime_error(std::string(name) + " must be (Nz,Ny,Nx) matching the SDF");
  return peclet::core::python::ndarray_to_vector<double>(nb::ndarray<>(a));
}

// labels= (design D.1.8): int32 (Nz,Ny,Nx) C-order, same shape as the SDF -> flat x-fastest.
static bool labels_shape_ok(const nb::ndarray<const int, nb::c_contig>& a,
                            const std::array<int, 3>& res) {
  return a.ndim() == 3 && (int)a.shape(2) == res[0] && (int)a.shape(1) == res[1] &&
         (int)a.shape(0) == res[2];
}
static std::vector<int> to_labels(const nb::ndarray<const int, nb::c_contig>& a) {
  return std::vector<int>(a.data(), a.data() + a.size());
}

// ---- outputs: host vectors moved into capsule-owned NumPy arrays (no element-wise boxing) ----

// Flat x-fastest labels of an (Nx,Ny,Nz) grid -> int32 (Nz,Ny,Nx) C-order array over the SAME
// memory (an (Nz,Ny,Nx) C-order buffer is x-fastest, so this is a re-shape, not a transpose).
static nb::ndarray<nb::numpy, int> labels_to_ndarray(std::vector<int>&& seg,
                                                     const std::array<int, 3>& res) {
  const std::size_t nx = res[0], ny = res[1], nz = res[2];
  if (seg.size() != nx * ny * nz)
    throw std::runtime_error("internal: segmentation size does not match the grid");
  return peclet::core::python::vector_to_ndarray<int>(std::move(seg), {nz, ny, nx},
                                                      {std::int64_t(ny * nx), std::int64_t(nx), 1});
}

// Label pairs -> (M,2) int32 array over the pair vector's own storage.
static nb::ndarray<nb::numpy, int> pairs_to_ndarray(std::vector<std::pair<int, int>>&& v) {
  using P = std::pair<int, int>;
  static_assert(sizeof(P) == 2 * sizeof(int) && std::is_standard_layout_v<P>,
                "std::pair<int,int> must be two adjacent ints to alias it as an (M,2) array");
  const std::size_t m = v.size();
  auto* held = new std::vector<P>(std::move(v));
  nb::capsule owner(held, [](void* p) noexcept { delete static_cast<std::vector<P>*>(p); });
  return nb::ndarray<nb::numpy, int>(reinterpret_cast<int*>(held->data()), {m, 2}, owner, {2, 1},
                                     nb::dtype<int>(), nb::device::cpu::value, 0);
}

// Per-pore / per-throat scalars -> 1-D float64 array.
static nb::ndarray<nb::numpy, double> doubles_to_ndarray(std::vector<double>&& v) {
  const std::size_t n = v.size();
  return peclet::core::python::vector_to_ndarray<double>(std::move(v), {n}, {1});
}

// Per-item status codes -> (count,) int8 array.
static nb::ndarray<nb::numpy, std::int8_t> int8s_to_ndarray(std::vector<std::int8_t>&& v) {
  const std::size_t n = v.size();
  return peclet::core::python::vector_to_ndarray<std::int8_t>(std::move(v), {n}, {1});
}

// Flat z-y-x-interleaved triples -> (count,3) float64 array over the vector's own storage.
static nb::ndarray<nb::numpy, double> triples_to_ndarray(std::vector<double>&& v) {
  const std::size_t m = v.size() / 3;
  return peclet::core::python::vector_to_ndarray<double>(std::move(v), {m, 3}, {3, 1});
}

// Flat symmetric tensors (6 per item: zz, zy, zx, yy, yx, xx) -> (count,6) float64 array.
static nb::ndarray<nb::numpy, double> sym6_to_ndarray(std::vector<double>&& v) {
  const std::size_t m = v.size() / 6;
  return peclet::core::python::vector_to_ndarray<double>(std::move(v), {m, 6}, {6, 1});
}

// Flat per-throat leg pairs ([t][end][z, y, x]) -> (M,2,3) float64 array.
static nb::ndarray<nb::numpy, double> legs_to_ndarray(std::vector<double>&& v) {
  const std::size_t m = v.size() / 6;
  return peclet::core::python::vector_to_ndarray<double>(std::move(v), {m, 2, 3}, {6, 3, 1});
}

// The network-flow result as the documented dict (pores: list[Pore]; everything else ndarray).
static nb::dict network_flow_dict(pnm::NetworkFlow&& net) {
  nb::dict d;
  d["pores"] = net.pores;
  d["pore_pressure"] = doubles_to_ndarray(std::move(net.pore_pressure));
  d["pore_residual"] = doubles_to_ndarray(std::move(net.pore_residual));
  d["throats"] = pairs_to_ndarray(std::move(net.throats));
  d["throat_flow"] = doubles_to_ndarray(std::move(net.throat_flow));
  d["throat_area"] = doubles_to_ndarray(std::move(net.throat_area));
  d["throat_dp"] = doubles_to_ndarray(std::move(net.throat_dp));
  d["throat_momentum_flux_zyx"] = triples_to_ndarray(std::move(net.throat_momentum_flux_zyx));
  d["throat_kinetic_energy_flux"] = doubles_to_ndarray(std::move(net.throat_kinetic_energy_flux));
  d["throat_pressure_work_flux"] = doubles_to_ndarray(std::move(net.throat_pressure_work_flux));
  d["throat_normal_zyx"] = triples_to_ndarray(std::move(net.throat_normal_zyx));
  d["throat_centroid_zyx"] = triples_to_ndarray(std::move(net.throat_centroid_zyx));
  d["throat_dp_mean"] = doubles_to_ndarray(std::move(net.throat_dp_mean));
  d["pore_volume"] = doubles_to_ndarray(std::move(net.pore_volume));
  d["pore_mean_pressure"] = doubles_to_ndarray(std::move(net.pore_mean_pressure));
  d["pore_mean_kinetic_energy"] = doubles_to_ndarray(std::move(net.pore_mean_kinetic_energy));
  d["pore_mean_velocity_zyx"] = triples_to_ndarray(std::move(net.pore_mean_velocity_zyx));
  d["pore_volume_centroid_zyx"] = triples_to_ndarray(std::move(net.pore_volume_centroid_zyx));
  d["throat_flux_moment_zyx"] = triples_to_ndarray(std::move(net.throat_flux_moment_zyx));
  d["throat_leg_zyx"] = legs_to_ndarray(std::move(net.throat_leg_zyx));
  d["throat_area_moment_zyx"] = sym6_to_ndarray(std::move(net.throat_area_moment_zyx));
  d["throat_inscribed_radius"] = doubles_to_ndarray(std::move(net.throat_inscribed_radius));
  d["pore_gyration_zyx"] = sym6_to_ndarray(std::move(net.pore_gyration_zyx));
  d["throat_frame_status"] = int8s_to_ndarray(std::move(net.throat_frame_status));
  d["pore_frame_status"] = int8s_to_ndarray(std::move(net.pore_frame_status));
  {
    const std::size_t m = net.throat_tie_faces.size();
    d["throat_tie_faces"] =
        peclet::core::python::vector_to_ndarray<int>(std::move(net.throat_tie_faces), {m}, {1});
  }
  d["num_tie_faces"] = net.num_tie_faces;
  if (net.has_face_table) {  // face table (requested only; absent from the default dict)
    namespace py = peclet::core::python;
    const std::size_t r = net.face_fid.size();
    d["face_fid"] = py::vector_to_ndarray<std::int64_t>(std::move(net.face_fid), {r}, {1});
    d["face_patch"] = py::vector_to_ndarray<int>(std::move(net.face_patch), {r}, {1});
    d["face_mult"] = py::vector_to_ndarray<std::int8_t>(std::move(net.face_mult), {r}, {1});
  }
  return d;
}

// Common docstring tail of extract_network_flow / extract_network_flow_mpi (nanobind keeps the
// doc POINTER, so the assembled strings below are function-local statics).
static constexpr const char* kNetworkFlowDictDoc =
    "\n\nReturns a dict: 'pores' (list[Pore], ordered by label: pores[k] is label k+1), "
    "'pore_pressure' and 'pore_residual' (float64 (N,)), 'throats' ((M,2) int32 label pairs "
    "a < b, per PATCH), 'throat_flow', 'throat_area' and 'throat_dp' (float64 (M,)).\n\n"
    "Momentum/volume extension (per unit density; a throat is oriented throats[t,0] -> "
    "throats[t,1] as throat_flow; every *_zyx array is (count,3) float64 with columns z, y, x): "
    "'throat_momentum_flux_zyx' (M,3) = sum over the patch faces of o*A*u_vec*(u.n), u_vec the "
    "face-centre velocity (normal = the MAC face value, each tangential component the mean of "
    "the 4 nearest staggered values); 'throat_kinetic_energy_flux' (M,) = sum o*A*|u_vec|^2/2*"
    "(u.n); 'throat_pressure_work_flux' (M,) = sum o*A*p_f*(u.n), p_f the mean of the two "
    "adjacent cell pressures (periodic part); 'throat_normal_zyx' (M,3) = sum o*A*n / sum o*A "
    "(oriented, NOT normalised: |n| < 1 "
    "on a curved patch); 'throat_centroid_zyx' (M,3), open-area weighted, in the moment frame "
    "of pore throats[t,0] (not wrapped into the box); 'throat_dp_mean' (M,) = "
    "throat_dp evaluated with pore_mean_pressure at the volume centroids. Per pore, over the "
    "fluid cells (sdf > 0) of its watershed segment: 'pore_volume' (N,), 'pore_mean_pressure' "
    "(N,) (periodic part of p, as pore_pressure), 'pore_mean_kinetic_energy' (N,) = mean "
    "|u_c|^2/2 and 'pore_mean_velocity_zyx' (N,3) with u_c the cell-centred velocity (mean of "
    "the cell's two faces per component), 'pore_volume_centroid_zyx' (N,3) in the image of the "
    "pore's peak voxel.\n\n"
    "Junction-law extension (symmetric tensors as (count,6) in the order zz, zy, zx, yy, yx, xx; "
    "every face/cell offset integer-anchored on the peak voxel and unwrapped by connectivity, "
    "see the frame status below): 'throat_flux_moment_zyx' (M,3) = sum o*A*(x_f - c_t)*(u.n), "
    "oriented as "
    "throat_flow, c_t the open-area centroid; 'throat_leg_zyx' (M,2,3): [t,0] = c_t - X_a and "
    "[t,1] = c_t - X_b (X = pore_volume_centroid_zyx), each in its pore's image frame, the "
    "periodic image decided as for throat_dp, so leg[t,0] - leg[t,1] is throat_dp_mean's drive "
    "leg; 'throat_area_moment_zyx' (M,6) = sum o*A*(x_f - c_t)(x_f - c_t)^T; "
    "'throat_inscribed_radius' (M,) = max over the throat's faces of (sdf_i + sdf_j)/2; "
    "'pore_gyration_zyx' (N,6) = sum over the pore's fluid cells of h^3 (x_c - X_p)(x_c - "
    "X_p)^T.\n\n"
    "Moment frame: every pore's cell offsets from its peak voxel are carried by connectivity "
    "over its fluid cells, every patch's face offsets from its lower pore's frame over the patch, "
    "so a pore or patch reaching L/2 or more from the peak stays in one image. "
    "'throat_frame_status' (M,) and 'pore_frame_status' (N,) int8 bits: 0 = unwrapped; 1 = "
    "connected to its own periodic image (wraps the box): the old min-image frame about the "
    "peak voxel; 2 = cells (faces) not connected to the start: a pore's further fluid "
    "components, each unwrapped from its cell nearest the peak (a patch keeps the old frame); "
    "4 (throats) = the patch started from its "
    "face nearest the peak, not from its lower pore's frame. The volume and throat centroids and "
    "every moment are in that frame.\n\n"
    "Film ties: a film face (one cell solid-centred) joins the core patches (both cells "
    "fluid-centred) of its pair nearest to it in face hops; at equal hops it belongs to all m of "
    "them, adding 1/m of every summed quantity (flow, area, centroid, momentum, moments) to each "
    "and its inscribed radius unweighted. 'throat_tie_faces' (M,) int32 = the number of such "
    "shared faces in the patch; 'num_tie_faces' (int) = their total (each face once). More "
    "than 4 nearest core patches raises.\n\n"
    "PRECONDITION (cross-repo, not checkable here): the openness arrays must be the face "
    "openness the velocity field was projected with. For peclet.flow's cut-cell IBM that means "
    "the solid was set with set_solid(..., cutcell_pressure=True) — without it every openness "
    "flow reports is 0, so every throat_flow and throat_area comes back 0; for the ghost-cell "
    "IBM (set_ghost_projection) pass get_ox_proj()/get_oy_proj()/get_oz_proj() instead.";

#include "pnm_bindings_netsolve.hpp"  // solve_network_flow(_mpi) glue (ns_bind)

// ------------------------------------------------------------------ peclet.pnm._morse (private)
// The Morse route's stage entry points for staged oracle tests and the reference gates. NOT
// public API (that is extract_network_flow(segmentation="morse")). Every function takes the scene
// 4-tuple (core's flat encoding, flow.Solver.set_scene's arrays) with the grid (shape_zyx,
// spacing_zyx, corner_zyx), OR a reference leaf table (a dict of morse_asc.Scene's arrays: typ,
// cen, rot, par, part|owner, share, L, corner, h_min, h_max), which isolates kernel faithfulness
// from ingestion.
// Points are x-y-z (`_xyz`); grid triples z-y-x (`_zyx`). Marshalling only: the numerics live in
// src/morse/stages.cpp (its own flags).
namespace morse_bind {
namespace pm = pnm::morse;

#include "pnm_bindings_morse.hpp"         // _morse stage glue (P0-P9)
#include "pnm_bindings_morse_public.hpp"  // public Morse network glue (P9-P11)

/// _morse.moments (staged): P11 on the given merged labels (this rank's ORB block
/// with mpi=True), X_p (n_merged, 3) x-y-z, the pre-merge key table and lab_map.
static nb::dict moments(nb::handle scene, nb::handle labels, nb::handle X_xyz, nb::handle keys,
                        nb::handle nkey, nb::handle lab_map, nb::handle shape_zyx,
                        nb::handle spacing_zyx, nb::handle corner_zyx, nb::handle max_ascent_step,
                        int bins_per_axis, double verlet_delta, const std::string& hypot, bool mpi,
                        bool subpoints) {
  mpi_ready(mpi, "_morse.moments");
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  pm::AscentParams p;
  if (!max_ascent_step.is_none())
    p.max_step = nb::cast<double>(max_ascent_step);
  const auto lab = flat<std::int32_t>(labels, "int32");
  const auto kk = flat<std::int64_t>(keys, "int64");
  const auto kn = flat<std::int32_t>(nkey, "int32");
  const auto vl = flat<std::int64_t>(lab_map, "int64");
  const auto xp = flat<double>(X_xyz, "float64");
  const std::size_t n_pre = kn.size();
  if (kk.size() != n_pre * pm::kCertKeyCap * 4 || vl.size() != n_pre + 1 || xp.size() % 3)
    throw std::runtime_error(
        "_morse.moments: keys (n_pre, 32, 4), nkey (n_pre), lab_map (n_pre + 1) "
        "and X_xyz (n_merged, 3) must agree");
  const std::vector<std::uint64_t> pk = packKeys(kk, kn);
  pm::MomentTables tb;
  tb.n_pre = long(n_pre);
  tb.n_merged = long(xp.size() / 3);
  tb.keys = pk.data();
  tb.key_n = kn.data();
  tb.lab_map = vl.data();
  tb.Xp = xp.data();
  const auto sh = triple(shape_zyx, "shape_zyx", true);
  const auto t0 = std::chrono::steady_clock::now();
  pm::MomentsOut mo = q.moments(lab.data(), long(lab.size()), {int(sh[0]), int(sh[1]), int(sh[2])},
                                triple(spacing_zyx, "spacing_zyx", true),
                                triple(corner_zyx, "corner_zyx", true), tb, p, mpi, subpoints);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  nb::dict d;
  const std::size_t n = mo.V.size();
  d["sums"] = arr<double>(std::vector<double>(mo.S), {n, std::size_t(pm::kMomSums)});
  d["counts"] = arr<std::int64_t>(std::vector<std::int64_t>(mo.N.begin(), mo.N.end()), {n, 2});
  if (subpoints) {
    const std::size_t m = mo.sub_own.size();
    d["sub_x_xyz"] = arr<double>(std::move(mo.sub_x), {m, 3});
    d["sub_own"] = arr<std::int32_t>(std::move(mo.sub_own), {m});
    d["sub_pre"] = arr<std::int64_t>(std::move(mo.sub_pre), {m});
    d["sub_label"] = arr<std::int32_t>(std::move(mo.sub_lab), {m});
  }
  const long ids = mo.ident_solves, vf = mo.verlet_fallbacks, ma = mo.max_active;
  nb::dict c = momentsPublic(std::move(mo), d);
  c["ident_solves"] = ids;  // this rank's
  c["verlet_fallbacks"] = vf;
  c["max_active"] = ma;
  c["seconds"] = sec;
  d["counters"] = c;
  return d;
}

static nb::tuple hypot_cr(nb::handle x, nb::handle y) {
  const auto xv = flat<double>(x, "float64");
  const auto yv = flat<double>(y, "float64");
  if (xv.size() != yv.size())
    throw std::runtime_error("_morse.hypot_cr: x and y must match");
  const std::size_t n = xv.size();
  std::vector<double> dev(n), host(n);
  pm::hypotCrProbe(xv.data(), yv.data(), long(n), dev.data(), host.data());
  return nb::make_tuple(arr<double>(std::move(dev), {n}), arr<double>(std::move(host), {n}));
}

static void bind(nb::module_& m) {
  nb::module_ mm = m.def_submodule(
      "_morse",
      "PRIVATE: the Morse route's stage entry points for "
      "staged oracle tests and study gates. Not public API. Scenes: core's 4-tuple with the grid "
      "(shape_zyx, spacing_zyx, corner_zyx) or a study leaf table dict. Points x-y-z. Every "
      "scene entry takes hypot=\"cr\" (the correctly rounded hypot of design M.10 E-M4, default) "
      "or "
      "\"libm\" (std::hypot, the study oracle's; host execution spaces only, raises on a device).");
  mm.def("leaves", &leaves, nb::arg("scene"), nb::arg("shape_zyx") = nb::none(),
         nb::arg("spacing_zyx") = nb::none(), nb::arg("corner_zyx") = nb::none(),
         nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         "The LeafTable of a scene (M.1.1: typ, cen_xyz, rot, par, rb, rho, owner, share (a leaf "
         "table without `share` gets M.1.1's flag from M.3 Phase 1), box) and its coarse-bin "
         "statistics (M.1.2).");
  mm.def("leaf_eval", &leaf_eval, nb::arg("scene"), nb::arg("x_xyz"), nb::arg("lk"),
         nb::arg("shape_zyx") = nb::none(), nb::arg("spacing_zyx") = nb::none(),
         nb::arg("corner_zyx") = nb::none(), nb::arg("hypot") = "cr",
         "(d, n_xyz) of leaf image lk[i] = (l, kx, ky, kz) (centre c_l + k L) at x_xyz[i].");
  mm.def("phi", &phi, nb::arg("scene"), nb::arg("x_xyz") = nb::none(),
         nb::arg("ref_xyz") = nb::none(), nb::arg("sdf") = nb::none(),
         nb::arg("shape_zyx") = nb::none(), nb::arg("spacing_zyx") = nb::none(),
         nb::arg("corner_zyx") = nb::none(), nb::arg("bins_per_axis") = 0,
         nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         "phi at x_xyz (coarse list; through a Verlet list built at ref_xyz when given, with "
         "verlet_fallbacks), and with sdf= (float32 (Nz,Ny,Nx)) phi_cells at the cell centres "
         "corner + (i + 1/2) h and scene_sdf_mismatch (D.1.8 A1), raising above 0.5.");
  mm.def("ascend", &ascend, nb::arg("scene"), nb::arg("x_xyz") = nb::none(),
         nb::arg("shape_zyx") = nb::none(), nb::arg("spacing_zyx") = nb::none(),
         nb::arg("corner_zyx") = nb::none(), nb::arg("max_ascent_step") = nb::none(),
         nb::arg("initial_step") = nb::none(), nb::arg("bins_per_axis") = 0,
         nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         "ASC pass 1 from x_xyz, or from the start set of the grid (cells with "
         "phi(centre) > -sqrt(3) h_max; returns flat and x0_xyz): y_xyz, f, flag (0 stop, 1 cap), "
         "iterations, nS, S (n, 10, 4) leaf images (l, kx, ky, kz) in canonical order (unused "
         "rows -(1 << 40)), the constants (s0, s_max, s_min, cap) and Verlet counters. "
         "max_ascent_step defaults to h_min/8, initial_step to h_min/20.");
  mm.def("cert", &cert, nb::arg("scene"), nb::arg("T"), nb::arg("k") = nb::none(),
         nb::arg("index") = 3, nb::arg("window") = false, nb::arg("shape_zyx") = nb::none(),
         nb::arg("spacing_zyx") = nb::none(), nb::arg("corner_zyx") = nb::none(),
         nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         "CERT of leaf subsets T (m, kmax, 4) of (l, kx, ky, kz), k[i] entries per "
         "row (default kmax): Phase 1, the KKT polish, H.8.2 and (c1)-(c4) with `index` sought; "
         "window=True adds isolation / plateau (status 0/1, xw, xp, xm, n, ext, HL, wkey). raw: 0 "
         "certified, 1 absent, 2 uncertified, 3 nopoint, 4 inactive; cause: 0 certified, 1 "
         "nopoint, 2 inactive, 3 c2, 4 c3, 5 index, 6 c1, 7 c1+c2, 8 desc_cap, 9 plateau_cap; cls "
         "the window class 0/1/2. key / wkey (m, 32, 4) with nkey / nwkey entries; TR (m, 4, 4).");
  mm.def(
      "partition", &partition, nb::arg("scene"), nb::arg("shape_zyx"), nb::arg("spacing_zyx"),
      nb::arg("corner_zyx"), nb::arg("max_ascent_step") = nb::none(),
      nb::arg("initial_step") = nb::none(), nb::arg("bins_per_axis") = 0,
      nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr", nb::arg("mpi") = false,
      "The partition of this rank's ORB block (mpi=True; else the whole "
      "grid): start set, ASC pass 1, IDENT pass 2 with rungs 1-3, global key table and "
      "representatives. Per start (ascending flat): flat, y_xyz, f, flag, iterations, nS, lab "
      "(1-based key index, -1 unresolved), cause (0 ok, 1 cap, 2 multi, 3 notmax), rung (-1 "
      "cap, 4 notmax). Replicated: keys (K, 32, 4) with nkey, rep_T (K, 4, 4), rep_x_xyz, rep_F. "
      "This rank's counters: groups, solves, cls (by raw class), rung_groups, rung_starts.");
  mm.def("complete", &complete, nb::arg("sdf"), nb::arg("labels"), nb::arg("spacing_zyx"),
         nb::arg("shape_zyx") = nb::none(), nb::arg("mpi") = false,
         "Completion (flood_seg.flood): float32 sdf and int32 pre-completion "
         "labels (> 0 labelled) of the grid (or, mpi=True, of this rank's ORB block of the global "
         "shape_zyx); returns labels (0 = unreached) and the counters delta, f_low, k_low, k_max, "
         "bands, sweeps, pending, unlabelled.");
  mm.def("windows", &windows, nb::arg("scene"), nb::arg("labels"), nb::arg("openness"),
         nb::arg("keys"), nb::arg("nkey"), nb::arg("shape_zyx"), nb::arg("spacing_zyx"),
         nb::arg("corner_zyx"), nb::arg("max_ascent_step") = nb::none(),
         nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         nb::arg("mpi") = false,
         "The window stage P5a-P5f on the completed pre-merge labels (int32 "
         "(Nz,Ny,Nx), or with mpi=True this rank's ORB block of the global shape_zyx; 1-based into "
         "keys (K, 32, 4) with nkey entries, the replicated sorted key table) and the openness "
         "(ox, oy, oz) of the same block. faces (this rank, ascending fid = 3 flat + d): fid, lo, "
         "hi, x_xyz, phi, nK, K (n, 16, 4); triples (this rank's distinct canonical T (m, 3, 4) "
         "and their CERT(T, 2) arrays as _morse.cert); contacts (replicated, ascending (P, Q)): "
         "nfaces, nsets, nmax, maxset, ntriples, over, complete, why (0 ok, 1 oversize, 2 "
         "uncertified, 3 unattributed, 4 mor1); windows (replicated, window index order; positions "
         "in the key frame): key, T (representative), nT, k0, status, attr (0 pair, 1 self-loop, 2 "
         "unattributed), F, x/xw/xp/xm/n/n_or (oriented lower -> higher pre-merge id), ext, HL, "
         "t_a, and per side (0 minus, 1 plus) end_key/nkey (-1 unresolved), end_cause, end_rung, "
         "end_flag, end_iterations, end_y_xyz, end_M_xyz; mor1 (G-MOR.1 misses, labels), has_cell. "
         "max_ascent_step is the attribution s_max (default h_min / 8).");
  mm.def("merge", &merge, nb::arg("n_pre"), nb::arg("a"), nb::arg("b"), nb::arg("F"),
         nb::arg("keys"), nb::arg("nkey"), nb::arg("R"), nb::arg("has_cell"),
         nb::arg("labels") = nb::none(),
         "P6 on pre-merge pores 1..n_pre (R, has_cell) and pair "
         "windows (ends a, b; R_ins F; keys (nw, 32, 4) with nkey): lab_map, reps, dropped, rows, "
         "near ties; labels (pre-merge ids) -> merged by the device map.");
  mm.def(
      "rays", &rays, nb::arg("scene"), nb::arg("xw_xyz"), nb::arg("n_xyz"), nb::arg("ends"),
      nb::arg("F"), nb::arg("shape_zyx"), nb::arg("spacing_zyx"), nb::arg("corner_zyx"),
      nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
      nb::arg("mpi") = false,
      "P8 on a window table: x_w (m, 3) and the raw CERT axis "
      "n (m, 3) x-y-z, ends (m, 2) the merged ids of side 0 and side 1, F = R_ins (m). A window "
      "with distinct positive ends is ray-tested with n oriented from the lower merged id "
      "(morse_net3.build), any other is untested (ray_verdict -1). Per window: window_area, "
      "window_r_t, window_rins, window_grazing, window_ovl_margin, window_c_zyx (x_w - its "
      "anchor cell centre + the ray centroid offset), window_n_zyx, window_S_zyx, rays (float32, "
      "NaN: none) and rays64 (float64), ray_verdict (0 pass, 1 cap, 2 G-OVL), ray_v5_long, "
      "ray_half, ray_r50, ray_rmax, ray_capw, ray_c_off_zyx, ray_images, ray_band; v5_rays and "
      "windows_dropped (every ray-test failure by window index: the (o2)/(o3) split is P10's); "
      "counters['rays'].");
  mm.def("patches", &patches, nb::arg("scene"), nb::arg("sdf"), nb::arg("labels"),
         nb::arg("origin_zyx"), nb::arg("spacing_zyx"), nb::arg("u"), nb::arg("v"), nb::arg("w"),
         nb::arg("p"), nb::arg("ox"), nb::arg("oy"), nb::arg("oz"), nb::arg("grad_p_zyx"),
         nb::arg("keys"), nb::arg("nkey"), nb::arg("X_xyz"), nb::arg("anchor_xyz"),
         nb::arg("offset_xyz"), nb::arg("lab_map"), nb::arg("reps"),
         nb::arg("global_shape_zyx") = nb::none(), nb::arg("max_ascent_step") = nb::none(),
         nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         nb::arg("mpi") = false,
         "P9 staged: P7 (the labels= body with its "
         "per-face table) on the merged labels, then per P7 patch (slot order) the top face "
         "(top_fid, top_anc_xyz, top_d), the net voxel geometry of scene_path_g.patch_table (pair, "
         "ntie, nfaces12, cnt12_xyz in units of 1/12, vmax, area, avec_xyz, cen_xyz about the top "
         "face's lower cell, mom_xyz, n0_xyz) and morse_net3.patch_images (c_xyz, image_xyz, "
         "arm_shift_xyz, ell_xyz, res, rx2, why: bit 0/1 ascent misses A/B, bit 2 centroid past "
         "L/2 - h_max; epre, x0_xyz, xM_xyz), counters, and this rank's face table (face_fid, "
         "face_patch, face_mult). P6 tables: keys (n_pre, 32, 4) + nkey, X / anchor / offset "
         "(n_pre, 3) x-y-z, lab_map (n_pre + 1), reps. max_ascent_step: the attribution s_max "
         "(default h_min / 8).");
  mm.def(
      "network", &network, nb::arg("scene"), nb::arg("sdf"), nb::arg("labels"),
      nb::arg("origin_zyx"), nb::arg("spacing_zyx"), nb::arg("u"), nb::arg("v"), nb::arg("w"),
      nb::arg("p"), nb::arg("ox"), nb::arg("oy"), nb::arg("oz"), nb::arg("grad_p_zyx"),
      nb::arg("keys"), nb::arg("nkey"), nb::arg("X_xyz"), nb::arg("anchor_xyz"),
      nb::arg("offset_xyz"), nb::arg("lab_map"), nb::arg("reps"), nb::arg("win_key"),
      nb::arg("win_key_len"), nb::arg("win_kind"), nb::arg("win_pre"), nb::arg("win_status"),
      nb::arg("xw_xyz"), nb::arg("n_xyz"), nb::arg("F"), nb::arg("exM_xyz"), nb::arg("contacts"),
      nb::arg("contact_complete"), nb::arg("contact_why"), nb::arg("max_ascent_step") = nb::none(),
      nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
      nb::arg("ext") = nb::none(),
      "Staged P10: P7 + P9 on the given merged labels, P8 + P10 on the given window "
      "table (kind 0 kept pair, 1 interior, 2 self-loop, 3 unattributed; pre-merge ends, 0 none; "
      "exM NaN = untracked), contacts in pre-merge ids; P10 in the port's patch order (T1, "
      "`patch_order`).");
  mm.def("moments", &moments, nb::arg("scene"), nb::arg("labels"), nb::arg("X_xyz"),
         nb::arg("keys"), nb::arg("nkey"), nb::arg("lab_map"), nb::arg("shape_zyx"),
         nb::arg("spacing_zyx"), nb::arg("corner_zyx"), nb::arg("max_ascent_step") = nb::none(),
         nb::arg("bins_per_axis") = 0, nb::arg("verlet_delta") = 0.0, nb::arg("hypot") = "cr",
         nb::arg("mpi") = false, nb::arg("subpoints") = false,
         "P11 staged: morse_net3.moments at nsub = 2 on the given merged "
         "labels (z-y-x grid; this rank's ORB block with mpi=True), X_xyz (n_merged, 3) the pores' "
         "X_p, the pre-merge key table keys (n_pre, 32, 4) + nkey and lab_map (n_pre + 1). Returns "
         "pore_fluid_volume, pore_fluid_centroid_offset_zyx, pore_fluid_centroid_zyx, "
         "pore_fluid_gyration_zyx (zz, zy, zx, yy, yx, xx), sums (n_merged, 10: S0, S1 x-y-z, S2 "
         "00 10 11 20 21 22, Allreduced) and counters (whole_fluid, sampled_cells, "
         "subpoint_ascents, subpoint_unresolved global; ident_solves, verlet_fallbacks, max_active "
         "this rank's; seconds). max_ascent_step: the sub-point ASC s_max (default h_min / 8). "
         "subpoints=True adds this rank's IDENT sub-points ((cell, k) order): sub_x_xyz, sub_own, "
         "sub_pre (key-mapped pre-merge id, 0 unresolved) and sub_label (the label accumulated).");
  mm.def("minnorm", &minnorm, nb::arg("V"), nb::arg("k"),
         "Wolfe's minimum-norm point of each set V[i, :k[i]] (V (m, kmax, 3), kmax <= 32): "
         "(g (m, 3), |g| (m,)).");
  mm.def("hypot_cr", &hypot_cr, nb::arg("x"), nb::arg("y"),
         "Gate .1d (E-M4): hypot_cr(x[i], y[i]) as (computed in a kernel of the build's execution "
         "space, computed in a host loop), both from the Morse stage TU (no contraction).");
}
}  // namespace morse_bind

NB_MODULE(_pnm, m) {
  m.attr("__doc__") =
      "pnm — pore-network extraction from SDF geometry (Kokkos).\n\n"
      "Arrays are (Nz,Ny,Nx) C-order and every describing triple is z-y-x with a `_zyx` suffix. "
      "Precision: the SDF is float32 and the geometry kernels compute in float32; origin_zyx / "
      "spacing_zyx are doubles narrowed to float32 (pore centres and radii are float32 in the "
      "input "
      "unit system); the network-flow MAC fields (u, v, w, p, ox, oy, oz) are float64 and their "
      "sums are double. SDF sign: negative inside the solid, positive in the pore space.";
  // Kokkos init + the release-then-finalize atexit hook + finalize() + execution_space: the
  // suite-wide teardown pattern (peclet/core/python/kokkos_teardown.hpp). pnm's functions hold no
  // Kokkos state between calls and return host-vector-backed arrays, so its registry stays empty;
  // the atexit Kokkos::finalize is still REQUIRED on CUDA (else cudaErrorCudartUnloading at exit).
  peclet::core::python::install(m);
  morse_bind::bind(m);  // peclet.pnm._morse (private)

  // VTI reader (pure C++; sdf_reader.cpp). Returns (sdf_3d[nz,ny,nx], origin_zyx, spacing_zyx).
  nb::class_<SDFReader>(m, "SDFReader",
                        "VTI (VTK ImageData) reader for a signed-distance-field volume. Stateless: "
                        "the class exists only to hold read_vti as a static method, not to be "
                        "instantiated — call SDFReader.read_vti(filename) directly.")
      .def_static(
          "read_vti",
          [](const std::string& filename) {
            auto* data = new SDFData(SDFReader::read_vti(filename));
            std::size_t shape[3]{(std::size_t)data->resolution[2], (std::size_t)data->resolution[1],
                                 (std::size_t)data->resolution[0]};
            std::vector<double> org{data->origin[2], data->origin[1], data->origin[0]};
            std::vector<double> spc{data->spacing[2], data->spacing[1], data->spacing[0]};
            // C-contiguous (nz,ny,nx) float array referencing the reader's buffer; the capsule
            // keeps the SDFData alive for exactly as long as Python holds the array.
            nb::capsule owner(data, [](void* p) noexcept { delete static_cast<SDFData*>(p); });
            nb::ndarray<nb::numpy, float> sdf_3d(data->sdf_values.data(), 3, shape, owner);
            return nb::make_tuple(sdf_3d, org, spc);
          },
          "Reads a VTI (VTK ImageData) SDF volume. Returns the tuple (sdf, origin_zyx, "
          "spacing_zyx), in that order: sdf a float32 (Nz,Ny,Nx) C-order array over the "
          "reader's buffer (no copy), origin_zyx and spacing_zyx the z-y-x lists of the file's "
          "Origin (the position of the first value; 0 when absent) and Spacing (float64). Raises "
          "RuntimeError on a header whose WholeExtent, Origin or Spacing does not hold its "
          "numbers.");

  nb::class_<Pore>(m, "Pore",
                   "One detected pore: a strict local maximum of the SDF over its 26-neighbourhood "
                   "(periodic in all three directions). The centre is the peak voxel's position "
                   "plus a squared-SDF-weighted sub-voxel offset over the 3x3x3 stencil, in the "
                   "unit system of origin_zyx / spacing_zyx; the radius is the SDF value at the "
                   "peak, i.e. the physical inscribed-sphere radius. All fields are float32. "
                   "The centre is exposed as three self-named scalars x, y, z (not a triple), so "
                   "no axis order is implied and no _zyx suffix applies — the documented "
                   "exception to NAMING.md 1.7.")
      .def(nb::init<>())
      .def("__init__", &chk::initPore, nb::arg("x"), nb::arg("y"), nb::arg("z"), nb::arg("radius"))
      .def_rw("x", &Pore::x, "Centre x coordinate (physical units of origin_zyx / spacing_zyx).")
      .def_rw("y", &Pore::y, "Centre y coordinate (physical units of origin_zyx / spacing_zyx).")
      .def_rw("z", &Pore::z, "Centre z coordinate (physical units of origin_zyx / spacing_zyx).")
      .def_rw("radius", &Pore::radius,
              "Inscribed-sphere radius = the SDF value at the peak voxel (physical units).")
      .def("__repr__", [](const Pore& p) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "Pore(x=%g, y=%g, z=%g, radius=%g)", (double)p.x,
                      (double)p.y, (double)p.z, (double)p.radius);
        return std::string(buf);
      });

  m.def(
      "extract_pores",
      [](nb::ndarray<float, nb::c_contig> sdf, std::vector<double> origin_zyx,
         std::vector<double> spacing_zyx) {
        chk::grid("extract_pores", origin_zyx, spacing_zyx);
        std::array<int, 3> res;
        auto v = to_sdf(sdf, res);
        std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        return pnm::extract_pores_k(v, res, org, spc);
      },
      nb::arg("sdf"), nb::arg("origin_zyx"), nb::arg("spacing_zyx"),
      "Pore detection: every voxel with sdf > 0 that is a strict local maximum of the SDF over its "
      "26 neighbours (periodic wrap in x, y, z; ties broken towards the higher flat index) becomes "
      "a Pore. sdf is a float32 (Nz,Ny,Nx) C-order array; origin_zyx / spacing_zyx are the grid's "
      "z-y-x origin and cell size (narrowed to float32). Returns the list of Pore(x, y, z, radius) "
      "in the input unit system, in device-completion order (NOT sorted; sort by (z, y, x) for a "
      "reproducible order). Capped at 1e6 pores.");

  m.def(
      "segment_volume",
      [](nb::ndarray<float, nb::c_contig> sdf, std::vector<double> spacing_zyx) {
        chk::spacingZyx("segment_volume", spacing_zyx);
        std::array<int, 3> res;
        auto v = to_sdf(sdf, res);
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        return labels_to_ndarray(pnm::segment_volume_k(v, res, spc), res);
      },
      nb::arg("sdf"), nb::arg("spacing_zyx"),
      "Marker-controlled watershed segmentation of the SDF grid. Returns an int32 (Nz,Ny,Nx) "
      "C-order label array (sdf.shape; the same memory as the kernels' flat x-fastest label "
      "vector — no copy, no reshape needed): pore voxels (sdf > 0) carry the "
      "id of the pore basin they belong to, 1, 2, ... in first-encounter (flat-index) order of the "
      "basin peaks — the same peaks extract_pores finds — assigned by a gradient-ascent path to "
      "the local SDF maximum; solid voxels (sdf <= 0) carry the NEGATIVE id -1, -2, ... of their "
      "connected solid grain (26-connected components of the deep solid, sdf < -1.5 * min "
      "spacing, flooded outwards by a Jacobi min-label sweep), and 0 marks solid debris no grain "
      "reached. Periodic in all three directions. spacing_zyx (the cell size per axis, in the "
      "SDF's length units) only sets the deep-solid marker threshold.");

  m.def(
      "extract_topology",
      [](nb::ndarray<const int, nb::c_contig> segmentation,
         std::optional<std::vector<int>> shape_zyx) {
        chk::topologyShape(shape_zyx);
        std::array<int, 3> res;
        if (segmentation.ndim() == 3) {
          res = {(int)segmentation.shape(2), (int)segmentation.shape(1),
                 (int)segmentation.shape(0)};
          if (shape_zyx && (shape_zyx->size() != 3 || (*shape_zyx)[0] != res[2] ||
                            (*shape_zyx)[1] != res[1] || (*shape_zyx)[2] != res[0]))
            throw std::runtime_error("shape_zyx does not match the (Nz,Ny,Nx) segmentation");
        } else if (segmentation.ndim() == 1) {
          if (!shape_zyx)
            throw std::runtime_error("a flat segmentation needs shape_zyx = (Nz, Ny, Nx)");
          if (shape_zyx->size() != 3)
            throw std::runtime_error("shape_zyx must be (Nz, Ny, Nx)");
          res = {(*shape_zyx)[2], (*shape_zyx)[1], (*shape_zyx)[0]};
          if (segmentation.size() != std::size_t(res[0]) * res[1] * res[2])
            throw std::runtime_error("segmentation length does not match shape_zyx");
        } else {
          throw std::runtime_error("segmentation must be (Nz,Ny,Nx) or flat");
        }
        return pairs_to_ndarray(
            pnm::extract_topology_k(segmentation.data(), segmentation.size(), res));
      },
      nb::arg("segmentation"), nb::arg("shape_zyx") = nb::none(),
      "Label adjacency of a segment_volume result: the sorted, unique (a, b) pairs with a < b of "
      "labels that share a voxel face (+x, +y, +z, periodic wrap), as an (M,2) int32 array. "
      "segmentation is the int32 (Nz,Ny,Nx) array segment_volume returned (read in place, no "
      "copy); a flat x-fastest label vector is accepted too, then shape_zyx = (Nz, Ny, Nx) of "
      "the grid it was made on (= sdf.shape) is required. Rows with a label <= 0 are pore-solid "
      "(or grain-grain / debris) contacts; the pore-to-pore throats are the rows with both "
      "labels > 0. One row per label pair (a per-PATCH throat list, which can repeat a pair, is "
      "what extract_network_flow returns).");

  // Fused pipeline (F1): SDF uploaded once, segmentation device-resident across all three stages.
  m.def(
      "extract_pore_network",
      [](nb::ndarray<float, nb::c_contig> sdf, std::vector<double> origin_zyx,
         std::vector<double> spacing_zyx) {
        chk::grid("extract_pore_network", origin_zyx, spacing_zyx);
        std::array<int, 3> res;
        auto v = to_sdf(sdf, res);
        std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        pnm::PoreNetwork net = pnm::extract_pore_network_k(v, res, org, spc);
        return nb::make_tuple(net.pores, labels_to_ndarray(std::move(net.seg), res),
                              pairs_to_ndarray(std::move(net.connections)));
      },
      nb::arg("sdf"), nb::arg("origin_zyx"), nb::arg("spacing_zyx"),
      "Fused extraction (SDF uploaded once, segmentation device-resident across stages): returns "
      "the tuple (pores, segmentation, connections), in that order, each element exactly what "
      "extract_pores, segment_volume and extract_topology return (list[Pore]; int32 (Nz,Ny,Nx) "
      "array; (M,2) int32 array).\n\n"
      "UNITS: everything is in the system `origin_zyx` / `spacing_zyx` and the SDF are stated in "
      "(the VTI's own, straight from SDFReader.read_vti) — pore centres are physical coordinates "
      "and a pore radius is the physical inscribed radius, not a voxel count. Pass "
      "spacing_zyx = [1,1,1] and origin_zyx = [0,0,0] to work in voxels. Measured on "
      "flow/data/packing_ring.vti: doubling the spacing, the origin and the SDF together leaves "
      "the pore count (7199) and the throat-connection count (53020) unchanged and doubles every "
      "radius BITWISE. One sub-voxel caveat: the centre's intra-cell offset is guarded by an "
      "absolute `sw > 1e-6` on a squared-distance weight sum, so a near-degenerate peak's centre "
      "can shift by a fraction of a cell (measured up to 0.37 cells) under a change of unit "
      "system. Radii, counts and topology are unaffected.");

  // Network flow: throat flow rates + pore-center pressures from a peclet.flow MAC field (the
  // method transferred from the Voronoi PNM). Pass flow's fields transposed to (Nz,Ny,Nx):
  // u = s.get_uf().T etc. (zero-copy view of the [x,y,z] Fortran array).
  static const std::string kNetworkFlowDoc =
      std::string(
          "Pore-network FLOW data from a MAC field on the same grid as the SDF: segments the SDF, "
          "then returns per-pore-label centers/pressures (trilinear p at the basin peak, periodic) "
          "and per-throat flow rates (sum of openness-weighted MAC face fluxes o*u*A over the "
          "label-interface faces; positive from the lower to the higher label). All arrays are "
          "(Nz,Ny,Nx) C-order on the SDF grid: pass flow's fields as get_uf().T, get_p().T, "
          "get_ox().T, ... u(i,j,k) is the -x face velocity of cell (i,j,k) (flow's MAC layout); "
          "omit ox/oy/oz for a fully open grid. grad_p_zyx adds the macroscopic gradient along "
          "the min-image pore-to-pore vector to throat_dp (= P_i - P_j, drives flow i->j when "
          "positive). pore_residual is the signed flux sum over each pore's whole boundary — "
          "~solver tolerance when u is flow's projected divergence-free field. Throats are "
          "PER-PATCH (a connected patch of interface faces): two disjoint interfaces between the "
          "same two pores are separate parallel throats, so the throat list can repeat a label "
          "pair.\n\n"
          "Units: physical, in the caller's consistent system. origin_zyx (the center of cell "
          "(0,0,0)) and spacing_zyx (> 0) are lengths in the SDF's length units; u, v, w are "
          "velocities and p a pressure in the flow solver's units; grad_p_zyx is pressure per "
          "length. Volumes, areas and flow rates follow (length^3, length^2, "
          "velocity*length^2).\n\n"
          "labels (optional, int32 (Nz,Ny,Nx); pores 1..N, 0 = none): skip the segmentation and "
          "run "
          "every downstream stage on these labels instead — they are the flow basin of EVERY cell "
          "(cut cells included) and, on the fluid cells (sdf > 0), the pore segments of the "
          "volume sums. Pore k's center is computed at its anchor, the cell of label k with the "
          "largest (sdf, voxel index), as at a peak. pnm's own ascent labels reproduce the "
          "default result bitwise. Raises on a shape mismatch, a negative label, or a label in "
          "1..N that no cell carries.\n\n"
          "segmentation (keyword): \"ascent\" (default, the voxel ascent above; scene and "
          "max_ascent_step must be None) or \"morse\" (the "
          "Morse partition of the analytic scene, scene = (node_ints, node_reals, instance_ints, "
          "instance_reals) as flow.set_scene takes, in the grid's frame, periodic cubic box, "
          "labels=None; max_ascent_step a physical length in (0, h_min/2], default h_min/8 for "
          "an all-sphere scene, else h_min/32). The morse dict carries labels (merged), "
          "premerge_labels, scene_sdf_mismatch, the pore and merge tables, windows, counters, "
          "the window rays per window of the windows table (window_area, window_r_t, "
          "window_rins, window_grazing, window_ovl_margin, window_c_zyx, window_n_zyx, "
          "window_S_zyx, rays (float32, NaN: none), ray_verdict (-1 untested, 0 pass, 1 cap, 2 "
          "G-OVL), ray_*, v5_rays, windows_dropped), and the labels= outputs below under "
          "pnm_<name>.") +
      kNetworkFlowDictDoc;
  m.def(
      "extract_network_flow",
      [](nb::ndarray<float, nb::c_contig> sdf, std::vector<double> origin_zyx,
         std::vector<double> spacing_zyx, nb::ndarray<double, nb::c_contig> u,
         nb::ndarray<double, nb::c_contig> v, nb::ndarray<double, nb::c_contig> w,
         nb::ndarray<double, nb::c_contig> p, std::optional<nb::ndarray<double, nb::c_contig>> ox,
         std::optional<nb::ndarray<double, nb::c_contig>> oy,
         std::optional<nb::ndarray<double, nb::c_contig>> oz, std::vector<double> grad_p_zyx,
         std::optional<nb::ndarray<const int, nb::c_contig>> labels,
         const std::string& segmentation, nb::handle scene, nb::handle max_ascent_step) {
        chk::networkFlowArgs("extract_network_flow", origin_zyx, spacing_zyx, grad_p_zyx, nullptr);
        morse_bind::collective(false,
                               morse_bind::morseArgs(segmentation, !scene.is_none(), (bool)labels,
                                                     max_ascent_step, spacing_zyx),
                               "extract_network_flow");
        if (segmentation == "morse")
          return morse_bind::morsePublic(sdf, std::nullopt, origin_zyx, spacing_zyx, u, v, w, p, ox,
                                         oy, oz, grad_p_zyx, scene, max_ascent_step);
        std::array<int, 3> res;
        auto sv = to_sdf(sdf, res);
        if ((bool)ox != (bool)oy || (bool)ox != (bool)oz)
          throw std::runtime_error("pass all three openness arrays (ox,oy,oz) or none");
        if (labels && !labels_shape_ok(*labels, res))
          throw std::runtime_error("labels must be int32 (Nz,Ny,Nx) matching the SDF");
        const std::vector<int> lab = labels ? to_labels(*labels) : std::vector<int>{};
        std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        std::array<double, 3> gp{grad_p_zyx[2], grad_p_zyx[1], grad_p_zyx[0]};
        auto net = pnm::extract_network_flow_k(
            sv, res, org, spc, to_field(u, res, "u"), to_field(v, res, "v"), to_field(w, res, "w"),
            to_field(p, res, "p"), ox ? to_field(*ox, res, "ox") : std::vector<double>{},
            oy ? to_field(*oy, res, "oy") : std::vector<double>{},
            oz ? to_field(*oz, res, "oz") : std::vector<double>{}, gp, labels ? &lab : nullptr);
        return network_flow_dict(std::move(net));
      },
      nb::arg("sdf"), nb::arg("origin_zyx"), nb::arg("spacing_zyx"), nb::arg("u"), nb::arg("v"),
      nb::arg("w"), nb::arg("p"), nb::arg("ox") = nb::none(), nb::arg("oy") = nb::none(),
      nb::arg("oz") = nb::none(), nb::arg("grad_p_zyx") = std::vector<double>{0.0, 0.0, 0.0},
      nb::arg("labels") = nb::none(), nb::kw_only(), nb::arg("segmentation") = "ascent",
      nb::arg("scene") = nb::none(), nb::arg("max_ascent_step") = nb::none(),
      kNetworkFlowDoc.c_str());

#ifdef PECLET_PNM_MPI
  // Distributed path (built with -DPECLET_PNM_MPI=ON): the SDF is decomposed over ranks by the
  // shared core ORB (same deterministic partition as flow/dem). Query this rank's block with
  // mpi_block, pass the LOCAL block's SDF to extract_pore_network_mpi. Bit-exact to single-rank.
  // Rank / size queries are mpi4py's job (MPI.COMM_WORLD.rank / .size), not this module's.
  m.def(
      "mpi_block",
      [](std::vector<int> global_shape_zyx) {
        ensure_mpi_init();
        if (global_shape_zyx.size() != 3)
          throw std::runtime_error("global_shape_zyx must be (Nz, Ny, Nx)");
        chk::globalShapeZyx("mpi_block", global_shape_zyx, /*sized=*/true);
        std::array<int, 3> gd{global_shape_zyx[2], global_shape_zyx[1], global_shape_zyx[0]};
        std::array<int, 3> o{}, s{};
        pnm::mpi_block_of(gd, MPI_COMM_WORLD, o, s);
        return nb::make_tuple(nb::make_tuple(o[2], o[1], o[0]), nb::make_tuple(s[2], s[1], s[0]));
      },
      nb::arg("global_shape_zyx"),
      "This rank's ORB block of the global (Nz,Ny,Nx) grid (collective; MPI_Init is called if "
      "needed): returns the tuple (offset_zyx, shape_zyx), in that order — two int 3-tuples, the "
      "block's first VOXEL index per axis and its voxel count per axis. offset_zyx is an integer "
      "grid offset, NOT the physical origin_zyx the extraction functions take (that stays the "
      "global grid's). Slice the global SDF as sdf[oz:oz+sz, oy:oy+sy, ox:ox+sx] and pass the "
      "block to extract_pore_network_mpi / extract_network_flow_mpi.");
  m.def(
      "extract_pore_network_mpi",
      [](nb::ndarray<float, nb::c_contig> sdf_local, std::vector<int> global_shape_zyx,
         std::vector<double> origin_zyx, std::vector<double> spacing_zyx) {
        chk::globalShapeZyx("extract_pore_network_mpi", global_shape_zyx, /*sized=*/false);
        chk::grid("extract_pore_network_mpi", origin_zyx, spacing_zyx);
        ensure_mpi_init();
        std::array<int, 3> res;
        auto v = to_sdf(sdf_local, res);
        std::array<int, 3> gd{global_shape_zyx[2], global_shape_zyx[1], global_shape_zyx[0]};
        std::array<int, 3> bo{}, bs{};
        pnm::mpi_block_of(gd, MPI_COMM_WORLD, bo, bs);
        if (res != bs)
          throw std::runtime_error("sdf_local shape does not match this rank's mpi_block");
        std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        auto net = pnm::extract_pore_network_mpi(v, gd, org, spc, MPI_COMM_WORLD);
        return nb::make_tuple(net.pores, labels_to_ndarray(std::move(net.seg), res),
                              pairs_to_ndarray(std::move(net.connections)));
      },
      nb::arg("sdf_local"), nb::arg("global_shape_zyx"), nb::arg("origin_zyx"),
      nb::arg("spacing_zyx"),
      "Distributed fused extraction (collective over MPI_COMM_WORLD). sdf_local is this rank's "
      "ORB block (Nz,Ny,Nx C-order, from mpi_block); origin_zyx / spacing_zyx are the GLOBAL "
      "grid's, in the SDF's length units (as for extract_pore_network). Returns the tuple "
      "(pores, segmentation, connections), in that order: the pores "
      "whose peak this rank owns (list[Pore]), this rank's block of the segmentation (int32 "
      "array of sdf_local.shape, global label ids), and the GLOBAL connection list ((M,2) int32, "
      "identical on every rank). Bit-exact to the single-rank extract_pore_network on the "
      "gathered grid.");
  static const std::string kNetworkFlowMpiDoc =
      std::string(
          "Distributed network-flow extraction (collective over MPI_COMM_WORLD): all arrays are "
          "this rank's ORB block (Nz,Ny,Nx C-order, from mpi_block; MAC fields from a distributed "
          "peclet.flow run on the SAME BlockDecomposer); origin_zyx / spacing_zyx are the GLOBAL "
          "grid's, and every unit is as for extract_network_flow (physical lengths, velocities, "
          "pressures). Returns the same dict as "
          "extract_network_flow, GLOBAL and identical on every rank. labels, when given, is this "
          "rank's block of the global labels (same shape as sdf_local).") +
      kNetworkFlowDictDoc;
  m.def(
      "extract_network_flow_mpi",
      [](nb::ndarray<float, nb::c_contig> sdf_local, std::vector<int> global_shape_zyx,
         std::vector<double> origin_zyx, std::vector<double> spacing_zyx,
         nb::ndarray<double, nb::c_contig> u, nb::ndarray<double, nb::c_contig> v,
         nb::ndarray<double, nb::c_contig> w, nb::ndarray<double, nb::c_contig> p,
         std::optional<nb::ndarray<double, nb::c_contig>> ox,
         std::optional<nb::ndarray<double, nb::c_contig>> oy,
         std::optional<nb::ndarray<double, nb::c_contig>> oz, std::vector<double> grad_p_zyx,
         std::optional<nb::ndarray<const int, nb::c_contig>> labels,
         const std::string& segmentation, nb::handle scene, nb::handle max_ascent_step) {
        ensure_mpi_init();
        collective_checks("extract_network_flow_mpi", [&] {
          chk::networkFlowArgs("extract_network_flow_mpi", origin_zyx, spacing_zyx, grad_p_zyx,
                               &global_shape_zyx);
        });
        morse_bind::collective(true,
                               morse_bind::morseArgs(segmentation, !scene.is_none(), (bool)labels,
                                                     max_ascent_step, spacing_zyx),
                               "extract_network_flow_mpi");
        if (segmentation == "morse")
          return morse_bind::morsePublic(sdf_local, global_shape_zyx, origin_zyx, spacing_zyx, u, v,
                                         w, p, ox, oy, oz, grad_p_zyx, scene, max_ascent_step);
        std::array<int, 3> res;
        auto sv = to_sdf(sdf_local, res);
        std::array<int, 3> gd{global_shape_zyx[2], global_shape_zyx[1], global_shape_zyx[0]};
        std::array<int, 3> bo{}, bs{};
        pnm::mpi_block_of(gd, MPI_COMM_WORLD, bo, bs);
        if (res != bs)
          throw std::runtime_error("sdf_local shape does not match this rank's mpi_block");
        if ((bool)ox != (bool)oy || (bool)ox != (bool)oz)
          throw std::runtime_error("pass all three openness arrays (ox,oy,oz) or none");
        if (labels) {  // collective: every rank raises together
          int bad = labels_shape_ok(*labels, res) ? 0 : 1, gbad = 0;
          MPI_Allreduce(&bad, &gbad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
          if (gbad)
            throw std::runtime_error(
                "labels must be int32 (Nz,Ny,Nx) matching sdf_local on every rank");
        }
        const std::vector<int> lab = labels ? to_labels(*labels) : std::vector<int>{};
        std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
        std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1],
                                 (float)spacing_zyx[0]};
        std::array<double, 3> gp{grad_p_zyx[2], grad_p_zyx[1], grad_p_zyx[0]};
        auto net = pnm::extract_network_flow_mpi(
            sv, gd, org, spc, to_field(u, res, "u"), to_field(v, res, "v"), to_field(w, res, "w"),
            to_field(p, res, "p"), ox ? to_field(*ox, res, "ox") : std::vector<double>{},
            oy ? to_field(*oy, res, "oy") : std::vector<double>{},
            oz ? to_field(*oz, res, "oz") : std::vector<double>{}, gp, MPI_COMM_WORLD,
            labels ? &lab : nullptr);
        return network_flow_dict(std::move(net));
      },
      nb::arg("sdf_local"), nb::arg("global_shape_zyx"), nb::arg("origin_zyx"),
      nb::arg("spacing_zyx"), nb::arg("u"), nb::arg("v"), nb::arg("w"), nb::arg("p"),
      nb::arg("ox") = nb::none(), nb::arg("oy") = nb::none(), nb::arg("oz") = nb::none(),
      nb::arg("grad_p_zyx") = std::vector<double>{0.0, 0.0, 0.0}, nb::arg("labels") = nb::none(),
      nb::kw_only(), nb::arg("segmentation") = "ascent", nb::arg("scene") = nb::none(),
      nb::arg("max_ascent_step") = nb::none(), kNetworkFlowMpiDoc.c_str());
#endif

  // Junction-law network solve (docs/network_solve.md),
  // single rank.
  nb::class_<ns_bind::NetworkFlowState>(
      m, "NetworkFlowState",
      "Solver state of one solve_network_flow result (device-resident network and law).")
      .def("adjoint", &ns_bind::NetworkFlowState::adjoint, nb::arg("dl_dq"),
           "z_q (M,) at the converged q* (B.1.7 adjoint): H z - B'nu = dl_dq, B z = 0.");
  m.def(
      "solve_network_flow", &ns_bind::solve, nb::arg("network"), nb::arg("coefficients"),
      nb::arg("rho"), nb::arg("mu"), nb::arg("grad_p_zyx"), nb::arg("tol") = 1e-10,
      nb::arg("max_newton") = 50, nb::arg("initial") = nb::none(),
      nb::arg("box_volume") = nb::none(),
      "Junction-law network flow (element-condensed Newton, stop rule "
      "and line search; see docs/network_solve.md), single rank, on the device.\n\n"
      "network: the extract_network_flow dict (throats (M,2) 1-based, pore_volume, throat_area, "
      "throat_normal_zyx, throat_leg_zyx). coefficients: profile 'P1'|'P2'; per half-edge (2M,) a, "
      "c, beta, "
      "xc (h = 2t at throats[t,0], 2t+1 at throats[t,1]); per pore A (N,6 zz,zy,zx,yy,yx,xx or "
      "N,3,3), "
      "beta_v, xc_v and, for family v2, a_sigma, beta_sigma, xc_sigma. Drive f = -grad_p_zyx. "
      "initial: a dict "
      "with throat_flow (feasible) and optionally pore_potential. box_volume: periodic box volume "
      "(superficial_velocity_zyx is returned only when given).\n\n"
      "Returns a dict: throat_flow, throat_potential, pore_potential (gauge sum V pi = 0 per "
      "component; NaN "
      "for isolated pores), pore_dissipation, superficial_velocity_zyx, drive_power, "
      "newton_iterations, "
      "pcg_iterations (per Newton iteration), residuals, converged, timing, state "
      "(state.adjoint(dl_dq) -> z_q).");
#ifdef PECLET_PNM_MPI
  nb::class_<ns_bind::DistributedNetworkFlowState>(
      m, "DistributedNetworkFlowState",
      "Solver state of one distributed solve (collective adjoint; global arrays on every rank).")
      .def("adjoint", &ns_bind::DistributedNetworkFlowState::adjoint, nb::arg("dl_dq"),
           "z_q (M,) at the converged q* (collective; dl_dq and z_q global on every rank).");
  m.def(
      "_solve_network_flow_mpi", &ns_bind::solveMpiOwned, nb::arg("network"),
      nb::arg("coefficients"), nb::arg("rho"), nb::arg("mu"), nb::arg("grad_p_zyx"),
      nb::arg("pore_owner"), nb::arg("tol") = 1e-10, nb::arg("max_newton") = 50,
      nb::arg("initial") = nb::none(), nb::arg("box_volume") = nb::none(),
      "PROVISIONAL (not public API): the distributed junction-law solve (collective over "
      "MPI_COMM_WORLD), the global network and coefficients on every rank as for "
      "solve_network_flow, pore_owner (N,) the rank owning each pore (design §6.6: the peak "
      "voxel's ORB block). Returns the solve_network_flow dict with global arrays on every rank.");
#endif
}
