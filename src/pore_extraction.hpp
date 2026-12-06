/// @file
/// @brief peclet.pnm — portable (Kokkos) single-rank pore-network extraction from an SDF.
///
/// Pore detection (local maxima of the SDF + weighted centroid), marker-controlled watershed
/// segmentation of the solid (init markers -> union-find CCL -> flood fill), gradient-path pore
/// basins, boundary-pair throat topology, and the network-flow extraction from a peclet.flow MAC
/// field. The stage kernels live in pore_kernels.hpp (shared with the distributed pipeline,
/// instantiated here on the trivial `GridGeo` geometry — the field is the whole periodic grid);
/// this file is the single-rank orchestration: device-resident buffers, the fixpoint loops, the
/// device renumbering and the host topology sort/unique. The distributed pipeline
/// (pore_extraction_mpi.hpp) runs the SAME kernels on the core block decomposition, bit-exact.
#ifndef PECLET_PNM_PORE_EXTRACTION_HPP
#define PECLET_PNM_PORE_EXTRACTION_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pore_kernels.hpp"

namespace pnm {

// ---- pore detection (local maxima of the SDF + weight-centroid sub-voxel position) ----
// Device core: operates on an already-uploaded device SDF, so a fused pipeline uploads the SDF
// once.
inline std::vector<Pore> extractPoresView(const Kokkos::View<float*, Mem>& sdf,
                                          std::array<int, 3> resolution,
                                          std::array<float, 3> origin,
                                          std::array<float, 3> spacing) {
  const GridGeo geo = GridGeo::of(I3{resolution[0], resolution[1], resolution[2]});
  const int max_pores = 1000000;
  Kokkos::View<Pore*, Mem> pores("pores", max_pores);
  Kokkos::View<int, Mem> counter("counter");
  Kokkos::deep_copy(counter, 0);
  Exec space;
  kernels::detectPores(space, geo, sdf, origin, spacing, pores, counter, max_pores);
  const int h_count = std::min(readScalar(counter), max_pores);
  return downloadN(pores, static_cast<std::size_t>(h_count));
}

// Host wrapper: upload the SDF, then run the device core.
inline std::vector<Pore> extract_pores_k(const std::vector<float>& sdf_h,
                                         std::array<int, 3> resolution, std::array<float, 3> origin,
                                         std::array<float, 3> spacing) {
  if (sdf_h.empty())
    return {};
  Kokkos::View<float*, Mem> sdf("sdf", sdf_h.size());
  uploadVec(sdf_h, sdf);
  return extractPoresView(sdf, resolution, origin, spacing);
}

// ---- marker-controlled watershed segmentation of the solid + gradient-path pore basins ----
// Device core: takes an uploaded device SDF, returns the (device-resident) segmentation View.
// `rootsOut` (optional) receives the gradient-path pore roots (roots(i)==i at the pore peaks) —
// the network-flow extraction uses them to locate pore centers per label.
inline Kokkos::View<int*, Mem> segmentVolumeView(const Kokkos::View<float*, Mem>& sdf,
                                                 std::array<int, 3> resolution,
                                                 std::array<float, 3> spacing,
                                                 Kokkos::View<int*, Mem>* rootsOut = nullptr) {
  const GridGeo geo = GridGeo::of(I3{resolution[0], resolution[1], resolution[2]});
  const std::size_t n = sdf.extent(0);
  const float min_sp = std::min(spacing[0], std::min(spacing[1], spacing[2]));
  const float thr = -1.5f * min_sp;

  Kokkos::View<int*, Mem> labels("labels", n), roots("roots", n);
  Kokkos::View<int, Mem> changed("changed");
  Exec space;

  // 1. init markers (deep solid -> own index, else -1)
  kernels::initMarkers(space, geo, sdf, thr, labels);

  // 2. union-find CCL on markers (26-connectivity, 13 forward neighbours) + path compression, to
  // fixpoint. Labels are voxel ids, so the fixpoint label of a component is its min voxel id.
  kernels::cclFixpoint(space, labels, n, changed,
                       [&]() { kernels::cclMergeMarkers(space, geo, labels, changed); });

  // 3. flood-fill the remaining (shallow) solid voxels (26-connectivity, smallest neighbour label),
  // to fixpoint. Jacobi (double-buffered) — deterministic, and sweep-for-sweep identical to the
  // distributed flood, which is what makes the multi-rank segmentation bit-exact to this path.
  {
    Kokkos::View<int*, Mem> labelsN("labelsN", n);
    kernels::floodFixpoint(space, geo, sdf, labels, labelsN, changed, [](int c) { return c; });
  }

  // 4. gradient-path pore basins (ascent for pores, descent for solids; 26-connectivity, tie-break
  // on index)
  kernels::gradientWalk(
      space, geo, sdf, false, KOKKOS_LAMBDA(Index i, Index walker) { roots(i) = int(walker); });

  // 5. combine + renumber ON DEVICE (pores >0 ascending, solids <0 descending, debris 0), matching
  // the host first-encounter relabel exactly (F2). A label's id is its rank in voxel-index order of
  // first appearance — which equals the exclusive prefix sum of a "first-occurrence" flag, so it
  // parallelises without the host std::map + the two full-volume D2Hs (labels/roots stay on
  // device). The root/label values ARE voxel indices, so per-label scratch is size-n arrays indexed
  // by that value.
  Kokkos::View<int*, Mem> seg("seg", n);
  Kokkos::View<int*, Mem> minPoreIdx("minPoreIdx", n), minSolidIdx("minSolidIdx", n);
  Kokkos::View<int*, Mem> poreFirst("poreFirst", n), solidFirst("solidFirst", n);
  Kokkos::View<int*, Mem> poreRank("poreRank", n), solidRank("solidRank", n);
  Kokkos::View<int*, Mem> poreId("poreId", n), solidId("solidId", n);
  constexpr int kBig = 0x7fffffff;
  Kokkos::deep_copy(minPoreIdx, kBig);
  Kokkos::deep_copy(minSolidIdx, kBig);
  const std::size_t nn = n;
  using R1 = kernels::R1;
  // (a) per-root/label min voxel index of first appearance (pores use `roots`, solids use
  // `labels`).
  Kokkos::parallel_for(
      "pnm::relabel_min", R1(space, 0, nn), KOKKOS_LAMBDA(std::size_t i) {
        if (sdf(i) > 0.0f)
          Kokkos::atomic_min(&minPoreIdx(roots(i)), static_cast<int>(i));
        else if (labels(i) != -1)
          Kokkos::atomic_min(&minSolidIdx(labels(i)), static_cast<int>(i));
      });
  space.fence();
  // (b) flag the voxel that is the first appearance of its label.
  Kokkos::parallel_for(
      "pnm::relabel_first", R1(space, 0, nn), KOKKOS_LAMBDA(std::size_t i) {
        poreFirst(i) = (sdf(i) > 0.0f && minPoreIdx(roots(i)) == static_cast<int>(i)) ? 1 : 0;
        solidFirst(i) =
            (sdf(i) <= 0.0f && labels(i) != -1 && minSolidIdx(labels(i)) == static_cast<int>(i))
                ? 1
                : 0;
      });
  space.fence();
  // (c) exclusive prefix sums ⇒ the 0-based rank (= first-encounter order) of each first voxel.
  Kokkos::parallel_scan(
      "pnm::relabel_porescan", R1(space, 0, nn),
      KOKKOS_LAMBDA(std::size_t i, int& upd, const bool fin) {
        const int v = poreFirst(i);
        if (fin)
          poreRank(i) = upd;
        upd += v;
      });
  Kokkos::parallel_scan(
      "pnm::relabel_solidscan", R1(space, 0, nn),
      KOKKOS_LAMBDA(std::size_t i, int& upd, const bool fin) {
        const int v = solidFirst(i);
        if (fin)
          solidRank(i) = upd;
        upd += v;
      });
  space.fence();
  // (d) assign each label its signed id at its first voxel (pores 1,2,…; solids −1,−2,…).
  Kokkos::parallel_for(
      "pnm::relabel_assign", R1(space, 0, nn), KOKKOS_LAMBDA(std::size_t i) {
        if (poreFirst(i))
          poreId(roots(i)) = poreRank(i) + 1;
        if (solidFirst(i))
          solidId(labels(i)) = -(solidRank(i) + 1);
      });
  space.fence();
  // (e) scatter ids to every voxel: pore→poreId, labelled solid→solidId, unlabelled solid
  // (debris)→0.
  Kokkos::parallel_for(
      "pnm::relabel_seg", R1(space, 0, nn), KOKKOS_LAMBDA(std::size_t i) {
        seg(i) = (sdf(i) > 0.0f) ? poreId(roots(i)) : (labels(i) == -1 ? 0 : solidId(labels(i)));
      });
  space.fence();
  if (rootsOut)
    *rootsOut = roots;
  return seg;  // device-resident; the fused pipeline feeds it straight to the topology stage
}

// Host wrapper: upload the SDF, segment on device, download the segmentation.
inline std::vector<int> segment_volume_k(const std::vector<float>& sdf_h,
                                         std::array<int, 3> resolution,
                                         std::array<float, 3> spacing) {
  if (sdf_h.empty())
    return {};
  Kokkos::View<float*, Mem> sdf("sdf", sdf_h.size());
  uploadVec(sdf_h, sdf);
  return downloadN(segmentVolumeView(sdf, resolution, spacing), sdf_h.size());
}

// ---- boundary-pair topology (unique adjacent-label pairs across +x/+y/+z faces) ----
// Device core: takes the (device-resident) segmentation View directly — no re-upload.
inline std::vector<std::pair<int, int>> extractTopologyView(const Kokkos::View<int*, Mem>& seg,
                                                            std::array<int, 3> resolution) {
  const GridGeo geo = GridGeo::of(I3{resolution[0], resolution[1], resolution[2]});
  const std::size_t n = seg.extent(0);
  const Index max_pairs = Index(n) * 3;
  Kokkos::View<int*, Mem> pairs("pairs",
                                (std::size_t)max_pairs * 2);  // flattened (l1,l2) interleaved
  Kokkos::View<int, Mem> cnt("cnt");
  Kokkos::deep_copy(cnt, 0);
  Exec space;
  kernels::boundaryPairs(space, geo, seg, pairs, cnt, max_pairs);
  const Index h_count = std::min<Index>(readScalar(cnt), max_pairs);
  return kernels::uniquePairs(pairs, static_cast<std::size_t>(h_count));  // only the used slots
}

// Host wrapper: upload the segmentation from a caller-owned buffer (the binding hands over the
// NumPy array's memory directly), then run the device core.
inline std::vector<std::pair<int, int>> extract_topology_k(const int* seg_h, std::size_t n,
                                                           std::array<int, 3> resolution) {
  if (n == 0)
    return {};
  Kokkos::View<int*, Mem> seg("seg", n);
  Kokkos::deep_copy(
      seg, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
               seg_h, n));
  return extractTopologyView(seg, resolution);
}

inline std::vector<std::pair<int, int>> extract_topology_k(const std::vector<int>& seg_h,
                                                           std::array<int, 3> resolution) {
  return extract_topology_k(seg_h.data(), seg_h.size(), resolution);
}

// ---- network flow: throat flow rates + pore-center pressures from a MAC flow field ----
// The method transferred from the Voronoi PNM (pnm_voronoi/pnm_voro): there, the throat flow was
// the integral of u·n over the Voronoi facet (facet sliced against the grid, MAC velocities
// interpolated) and the pore pressure a trilinear interpolation of the cell-centered periodic p
// at the pore center (Voronoi vertex), with the macroscopic gradient added along the min-image
// pore-to-pore vector. On the segmentation network both transfer EXACTLY and more simply:
//   * a throat (label pair) is a set of grid-aligned voxel faces, and on flow's staggered MAC
//     grid the openness-weighted face velocity IS the discrete flux carrier (div = sum of
//     o·u·A over the cell faces) — so Q_ij = sum over interface faces of o·u·A, no slicing or
//     interpolation, and the per-pore signed boundary sum reproduces the solver's divergence
//     (~0 to solve tolerance) — reported as `pore_residual`, the built-in correctness check.
//   * the pore center is the basin's SDF peak (the gradient-path root) with the same sub-voxel
//     centroid refinement as extract_pores; p is trilinearly interpolated there (periodic).
// Conventions (flow's MAC layout): u(i,j,k) lives on the -x face of cell (i,j,k); ox is that
// face's openness (fluid area fraction); cell centers sit at origin + i*spacing (pnm convention).
// Throats are PER-PATCH: a throat is a CONNECTED patch of interface faces, so two disjoint
// interfaces between the same two pores (e.g. once directly and once through the periodic wrap)
// are separate parallel throats — `throats` can repeat the same label pair. Like the Voronoi
// network, where each throat was its own facet object.
struct NetworkFlow {
  std::vector<Pore> pores;                   // ordered by pore label id (pores[k] <-> label k+1)
  std::vector<double> pore_pressure;         // periodic-part p at the pore center (trilinear)
  std::vector<double> pore_residual;         // net signed outflow over the pore's WHOLE boundary
  std::vector<std::pair<int, int>> throats;  // pore-pore label pairs (li < lj)
  std::vector<double> throat_flow;           // Q through the interface, positive li -> lj
  std::vector<double> throat_area;           // open area of the interface (sum o·A over faces)
  std::vector<double> throat_dp;             // total-pressure drop P_i - P_j =
                                             //   (p_i - p_j) - grad_p · minimage(x_j - x_i)
  // Momentum / energy extension (paper A7). Per unit density; orientation li -> lj as throat_flow.
  // Every *_zyx vector is flat (3*count), row k = (z, y, x) — the binding's (count,3) array.
  std::vector<double> throat_momentum_flux_zyx;  // sum o·A·u_vec·(u·n), u_vec at the face centre
  std::vector<double> throat_kinetic_energy_flux;  // sum o·A·½|u_vec|²·(u·n)
  std::vector<double> throat_pressure_work_flux;   // sum o·A·p_f·(u·n), p_f = face-mean p
  std::vector<double> throat_normal_zyx;    // sum o·A·n / sum o·A (oriented, not normalised)
  std::vector<double> throat_centroid_zyx;  // area-weighted, in the image frame of pore li
  std::vector<double> throat_dp_mean;       // as throat_dp, from pore_mean_pressure + centroids
  std::vector<double> pore_volume;          // fluid volume (sdf > 0 cells) of the segment
  std::vector<double> pore_mean_pressure;   // volume mean of the periodic-part p
  std::vector<double> pore_mean_kinetic_energy;  // volume mean of ½|u_c|²
  std::vector<double> pore_mean_velocity_zyx;    // volume mean of u_c
  std::vector<double> pore_volume_centroid_zyx;  // in the image frame of the pore's peak voxel
  // Junction-law extension (docs/network_solve.md); symmetric tensors 6 per item in
  // the order zz, zy, zx, yy, yx, xx; offsets integer-anchored (no float image decision).
  std::vector<double> throat_flux_moment_zyx;  // sum o·A·(x_f − c_t)(u·n), oriented li -> lj
  std::vector<double> throat_leg_zyx;  // (M,2,3): c_t − X_li, c_t − X_lj (volume centroids)
  std::vector<double> throat_area_moment_zyx;   // sum o·A·(x_f − c_t)(x_f − c_t)ᵀ
  std::vector<double> throat_inscribed_radius;  // max over the faces of ½(sdf_c + sdf_nb)
  std::vector<double> pore_gyration_zyx;  // sum h³ (x_c − X_p)(x_c − X_p)ᵀ over the fluid cells
  // Moment frame: kernels::kFrame* status bits per item. 0 = the cell / face offsets
  // from the peak voxel are unwrapped by connectivity; kFrameWraps = connected to its own
  // periodic image, the old min-image frame is kept; kFrameUnreached = cells (faces) not
  // connected to the start (a pore's further fluid components, each unwrapped from its cell
  // nearest the peak; a patch keeps the old frame); kFrameNearestSeed (throats) = the patch
  // started from its face nearest the peak.
  std::vector<std::int8_t> throat_frame_status;
  std::vector<std::int8_t> pore_frame_status;
  // Film ties: a film face at equal hop distance from m >= 2 core patches
  // of its pair belongs to each with weight 1/m. Per throat, the number of such faces in its
  // patch; in total, the number of such faces (each counted once).
  std::vector<int> throat_tie_faces;
  long long num_tie_faces = 0;
  // Optional per-face patch membership (off by default, `face_table`): one row per
  // (owned face, patch of S_f): global fid = 3*gid+d, patch slot (index into `throats`), |S_f|.
  // MPI: this rank's owned faces only. Empty and absent from the binding dict unless requested.
  bool has_face_table = false;
  std::vector<std::int64_t> face_fid;
  std::vector<int> face_patch;
  std::vector<std::int8_t> face_mult;
};

/// Move the host finishers' results into the NetworkFlow (both pipelines).
inline void assignExtras(NetworkFlow& out, kernels::ThroatExtras&& te,
                         kernels::PoreVolumeStats&& ps, std::vector<double>&& dpMean,
                         std::vector<double>&& legs, std::vector<double>&& rins) {
  out.throat_flux_moment_zyx = std::move(te.flux_moment_zyx);
  out.throat_leg_zyx = std::move(legs);
  out.throat_area_moment_zyx = std::move(te.area_moment_zyx);
  out.throat_inscribed_radius = std::move(rins);
  out.pore_gyration_zyx = std::move(ps.gyration_zyx);
  out.throat_momentum_flux_zyx = std::move(te.momentum_flux_zyx);
  out.throat_kinetic_energy_flux = std::move(te.kinetic_energy_flux);
  out.throat_pressure_work_flux = std::move(te.pressure_work_flux);
  out.throat_normal_zyx = std::move(te.normal_zyx);
  out.throat_centroid_zyx = std::move(te.centroid_zyx);
  out.throat_dp_mean = std::move(dpMean);
  out.pore_volume = std::move(ps.volume);
  out.pore_mean_pressure = std::move(ps.mean_pressure);
  out.pore_mean_kinetic_energy = std::move(ps.mean_kinetic_energy);
  out.pore_mean_velocity_zyx = std::move(ps.mean_velocity_zyx);
  out.pore_volume_centroid_zyx = std::move(ps.centroid_zyx);
}

/// The moment-frame status per throat / pore as int8 (both pipelines).
inline void assignFrameStatus(NetworkFlow& out, const std::vector<int>& tstat,
                              const std::vector<int>& pstat) {
  out.throat_frame_status.assign(tstat.begin(), tstat.end());
  out.pore_frame_status.assign(pstat.begin(), pstat.end());
}

/// Flow-basin labels of the default (ascent) segmentation for EVERY cell: gradient ascent from ALL
/// cells (not just sdf>0). Cut cells whose CENTER is inside the solid still carry real
/// openness-weighted flux (the near-wall staircase); keyed on seg alone that flux bypasses the
/// pore-pore interface (measured: 6% of the tube flux through the wall annulus, exactly the pore
/// residual). Ascent assigns each such cell to the pore basin whose flow it carries; deep solid
/// ends at a solid peak (label <= 0) and carries no flux.
inline Kokkos::View<int*, Mem> flowBasinView(const Kokkos::View<float*, Mem>& sdf,
                                             const Kokkos::View<int*, Mem>& seg,
                                             std::array<int, 3> resolution) {
  const GridGeo geo = GridGeo::of(I3{resolution[0], resolution[1], resolution[2]});
  Kokkos::View<int*, Mem> flowLab("nf::flowLab", sdf.extent(0));
  kernels::gradientWalk(
      Exec(), geo, sdf, true, KOKKOS_LAMBDA(Index i, Index walker) {
        flowLab(i) = seg(walker);  // seg at a pore peak == its pore label id
      });
  return flowLab;
}

/// pnm's own ascent segmentation in the `labels=` convention (flat x-fastest, pores 1..N, 0 =
/// none): the flow-basin labels above with every non-pore label mapped to 0. Feeding it to
/// extract_network_flow_k(..., &labels) reproduces the default extraction bitwise (the C++
/// tests use it as the oracle input).
inline std::vector<int> ascent_labels_k(const std::vector<float>& sdf_h,
                                        std::array<int, 3> resolution,
                                        std::array<float, 3> spacing) {
  if (sdf_h.empty())
    return {};
  Kokkos::View<float*, Mem> sdf("al::sdf", sdf_h.size());
  uploadVec(sdf_h, sdf);
  Kokkos::View<int*, Mem> seg = segmentVolumeView(sdf, resolution, spacing);
  Kokkos::View<int*, Mem> lab = flowBasinView(sdf, seg, resolution);
  std::vector<int> h = downloadN(lab, sdf_h.size());
  for (int& l : h)
    l = l > 0 ? l : 0;
  return h;
}

/// `labels` (optional, flat x-fastest, int32; pores 1..N, 0 = none): when given, the
/// segmentation stage is SKIPPED and every downstream stage (face CCL, tiers, fluxes, moments, the
/// §5.1 keys) runs on the supplied labels — they are the flow-basin labels of every cell (cut cells
/// included) and, on the fluid cells, the pore segments. Pore anchors = per label the cell with
/// the largest (sdf, gid). Throws on a size mismatch, a negative label, or a label in 1..N that
/// no cell carries.
/// extract_network_flow_k's labels: seg = the pore segments (read on the fluid cells), flowLab =
/// the flow basin of every cell, peak = the anchor cell (pore centre voxel) per label; np = 0 when
/// there is no pore. Without `labels` pnm's ascent segmentation, else the given labels' anchors.
struct FlowLabels {
  Kokkos::View<int*, Mem> seg, flowLab, peak;
  int np = 0;
};
inline FlowLabels flowLabels(const Exec& space, const GridGeo& geo, Kokkos::View<float*, Mem> sdf,
                             std::array<int, 3> resolution, std::array<float, 3> spacing,
                             const std::vector<int>* labels) {
  namespace kn = kernels;
  using R1 = kn::R1;
  const std::size_t n = sdf.extent(0);
  FlowLabels fl;
  Kokkos::View<int*, Mem>&seg = fl.seg, &flowLab = fl.flowLab, &peak = fl.peak;
  int& np = fl.np;
  if (!labels) {
    Kokkos::View<int*, Mem> roots;
    seg = segmentVolumeView(sdf, resolution, spacing, &roots);

    // number of pore labels
    np = kn::maxLabel(space, geo, seg);
    if (np == 0)
      return fl;

    // pore centers: the basin peak (gradient-path root) per label + centroid refinement
    peak = Kokkos::View<int*, Mem>("nf::peak", np);
    Kokkos::parallel_for(
        "nf::peaks", R1(space, 0, n), KOKKOS_LAMBDA(std::size_t i) {
          if (sdf(i) > 0.0f && roots(i) == static_cast<int>(i))
            peak(seg(i) - 1) = static_cast<int>(i);
        });
    space.fence();
    flowLab = flowBasinView(sdf, seg, resolution);
  } else {
    Kokkos::View<int*, Mem> lab("nf::labels", n);
    uploadVec(*labels, lab);
    const int mn = kn::minLabel(space, geo, lab);
    if (mn < 0)
      throw std::runtime_error("labels: negative label " + std::to_string(mn) +
                               " (pores are 1..N, 0 = none)");
    np = kn::maxLabel(space, geo, lab);
    if (np == 0)
      return fl;
    seg = lab;
    flowLab = lab;
    Kokkos::View<float*, Mem> best("nf::anchor_sdf", np);
    Kokkos::View<Index*, Mem> agid("nf::anchor_gid", np);
    Kokkos::deep_copy(best, -Kokkos::Experimental::infinity_v<float>);
    Kokkos::deep_copy(agid, Index(-1));
    kn::labelAnchorValue(space, geo, lab, sdf, best);
    kn::labelAnchorGid(space, geo, lab, sdf, best, agid);
    const auto ah = downloadN(agid, static_cast<std::size_t>(np));
    std::vector<int> pk(np);
    for (int k = 0; k < np; ++k) {
      if (ah[k] < 0)
        throw std::runtime_error("labels: label " + std::to_string(k + 1) + " of 1.." +
                                 std::to_string(np) + " has no cell (pores must be 1..N)");
      pk[k] = static_cast<int>(ah[k]);  // GridGeo: gid == cell index
    }
    peak = Kokkos::View<int*, Mem>("nf::peak", np);
    uploadVec(pk, peak);
  }
  return fl;
}

/// The interface-face patches of extract_network_flow_k: fpar = the final patch label per face
/// (-1 = none), fpair = the (lo<<32|hi) pair key per face, ftie = the film-tie labels.
struct InterfacePatches {
  Kokkos::View<Index*, Mem> fpar, fpair, ftie;
};
inline InterfacePatches interfacePatches(
    const Exec& space, const GridGeo& geo, Kokkos::View<int*, Mem> flowLab,
    Kokkos::View<float*, Mem> sdf, const kernels::FaceOpenness<Kokkos::View<double*, Mem>>& openD) {
  namespace kn = kernels;
  const std::size_t n = sdf.extent(0);
  // ---- per-patch throats: CCL over the interface FACES -------------------------------------
  // A throat is a CONNECTED patch of open interface faces, not the whole label pair: two pores
  // touching at two disjoint places (e.g. once directly and once through the periodic wrap) are
  // two parallel throats — pair-keyed, their fluxes would merge and can cancel. Faces are
  // identified by fid = 3*cell + d (the +d face of `cell`); adjacency is kernels::facesAdjacent.
  // Each patch is keyed by its minimum fid, so the throat list is grid-deterministic.
  // Two-tier patching: CORE faces — both cells FLUID-centered (sdf > 0) — define the patches by
  // CCL; FILM faces (at least one solid-centered cell; they exist only because the flow basins
  // extend into the cut-cell staircase) then ATTACH face by face to the core patch nearest in face
  // hops, so a film can never bridge two core patches into one, and a film
  // touching two is split along its hop bisector; a face at equal hops from several core patches
  // belongs to all of them with weight 1/m (`ftie`). The fluid-centered
  // criterion is geometric and parameter-free: a wall-hugging film cannot contain a core face by
  // construction (measured: an openness threshold could not separate two capsule throats bridged
  // by a wall film whose staircase faces reach openness ~0.7). Films reaching no core patch
  // become their own patches. Every interface face's weights sum to 1 — exact bookkeeping.
  const std::size_t nf = 3 * n;
  Kokkos::View<Index*, Mem> fpar("nf::fpar", nf);    // final patch label per face, -1 = none
  Kokkos::View<Index*, Mem> fpair("nf::fpair", nf);  // (lo<<32|hi) pair key per face
  Kokkos::View<Index*, Mem> ftie("nf::ftie", kn::kTieExtra * nf);  // film-tie labels, -1 = none
  Kokkos::deep_copy(ftie, Index(-1));
  const kn::FaceLabels<decltype(fpar), decltype(ftie)> faceLabs{fpar, ftie};
  {
    Kokkos::View<Index*, Mem> par("nf::fccl", nf);  // CCL parents (core, then leftover)
    Kokkos::View<char*, Mem> core("nf::fcore", nf);
    Kokkos::View<int, Mem> changed("nf::fchanged");
    kn::faceInit(space, geo, flowLab, sdf, openD, core, par, fpair);
    // one CCL fixpoint over the faces with par >= 0 (used twice: core tier, then leftover films)
    auto cclPass = [&]() {
      kn::cclFixpoint(space, par, nf, changed,
                      [&]() { kn::faceMerge(space, geo, par, fpair, changed); });
    };
    // single-rank: the CCL root IS the min fid of the patch (parents are fids, union-by-min)
    auto rootOf = KOKKOS_LAMBDA(Index parent) {
      return parent;
    };
    cclPass();  // core tier
    kn::faceLabelCore(space, nf, par, fpair, fpar, rootOf);
    // film attachment: each film face joins the core patches
    // nearest to it in face hops (level-synchronous sweeps k = 1, 2, ...; equal hops: all of them)
    Kokkos::View<int*, Mem> fdist("nf::fdist", nf);
    kn::filmDistInit(space, nf, core, fdist);
    const kn::FlatFaces<Kokkos::View<Index*, Mem>> nbLab{fpar}, nbPair{fpair};
    const kn::FlatTies<Kokkos::View<Index*, Mem>> nbTie{ftie};
    const kn::FlatFaces<Kokkos::View<int*, Mem>> nbDist{fdist};
    Kokkos::View<int, Mem> nover("nf::tie_over");
    Kokkos::View<Index*, Mem> overFid("nf::tie_over_fid", kn::kTieOverList);
    int h_changed = 1;
    for (int k = 1; h_changed; ++k) {
      Kokkos::deep_copy(changed, 0);
      kn::filmAttachSweep(space, geo, faceLabs, fpair, fdist, nbLab, nbTie, nbPair, nbDist, k,
                          changed, nover, overFid);
      h_changed = readScalar(changed);
    }
    const int h_over = readScalar(nover);
    if (h_over > 0)
      throw std::runtime_error(kn::tieOverflowMessage(
          h_over, downloadN(overFid, std::size_t(std::min(h_over, kn::kTieOverList)))));
    // leftover films (no core patch reachable): their own patches by a second CCL tier
    kn::leftoverInit(space, nf, fpar, par);
    cclPass();
    kn::faceLabelLeftover(space, nf, par, fpar, rootOf);
  }
  return {fpar, fpair, ftie};
}

/// Unique patch roots -> throat slots, ordered by (pair, root fid).
inline kernels::ThroatSlots throatSlotTable(const Exec& space, Kokkos::View<Index*, Mem> fpar,
                                            Kokkos::View<Index*, Mem> fpair) {
  namespace kn = kernels;
  using R1 = kn::R1;
  const std::size_t nf = fpar.extent(0);
  kn::ThroatSlots slots;
  {
    Kokkos::View<Index*, Mem> rbuf("nf::rbuf", nf ? nf : 1), pbuf("nf::pbuf", nf ? nf : 1);
    Kokkos::View<int, Mem> rcnt("nf::rcnt");
    Kokkos::deep_copy(rcnt, 0);
    Kokkos::parallel_for(
        "nf::face_roots", R1(space, 0, nf), KOKKOS_LAMBDA(std::size_t f) {
          if (fpar(f) == Index(f)) {
            const int s0 = Kokkos::atomic_fetch_add(&rcnt(), 1);
            rbuf(s0) = f;
            pbuf(s0) = fpair(f);
          }
        });
    space.fence();
    const std::size_t nr = std::size_t(readScalar(rcnt));
    auto hr = downloadN(rbuf, nr);
    auto hp = downloadN(pbuf, nr);
    std::vector<std::pair<Index, Index>> rootPair(nr);
    for (std::size_t i = 0; i < nr; ++i)
      rootPair[i] = {hr[i], hp[i]};
    slots = kn::throatSlots(std::move(rootPair));
  }
  return slots;
}

/// Per pore its peak voxel: the centre in physical coordinates (host and device) and the integer
/// global voxel coordinates (device).
struct PeakAnchors {
  std::vector<double> x, y, z;
  Kokkos::View<double*, Mem> xD, yD, zD;
  Kokkos::View<int*, Mem> ixD, iyD, izD;
};
inline PeakAnchors peakAnchors(Kokkos::View<int*, Mem> peak, int np, const I3& res,
                               std::array<float, 3> origin, std::array<float, 3> spacing) {
  PeakAnchors a;
  // Min-image anchor per pore: its PEAK VOXEL center — integer coordinates, so the periodic-image
  // branch is deterministic (the refined float centroid wobbles ~1e-8 under CUDA FMA
  // contraction, which flips the image of faces exactly half a period away — measured on a
  // symmetric sphere lattice).
  const auto peakH = downloadN(peak, static_cast<std::size_t>(np));
  std::vector<double>&ancX = a.x, &ancY = a.y, &ancZ = a.z;
  ancX.resize(np);
  ancY.resize(np);
  ancZ.resize(np);
  for (int k = 0; k < np; ++k) {
    const int pk = peakH[k];
    ancX[k] = origin[0] + (pk % res.x) * double(spacing[0]);
    ancY[k] = origin[1] + ((pk / res.x) % res.y) * double(spacing[1]);
    ancZ[k] = origin[2] + (pk / (res.x * res.y)) * double(spacing[2]);
  }
  a.xD = Kokkos::View<double*, Mem>("nf::ancX", np);
  a.yD = Kokkos::View<double*, Mem>("nf::ancY", np);
  a.zD = Kokkos::View<double*, Mem>("nf::ancZ", np);
  uploadVec(ancX, a.xD);
  uploadVec(ancY, a.yD);
  uploadVec(ancZ, a.zD);
  // the same anchors as integer global coords (integer-anchored offsets: throat moments, pore
  // volume sums)
  a.ixD = Kokkos::View<int*, Mem>("nf::pkX", np);
  a.iyD = Kokkos::View<int*, Mem>("nf::pkY", np);
  a.izD = Kokkos::View<int*, Mem>("nf::pkZ", np);
  {
    std::vector<int> pkx(np), pky(np), pkz(np);
    for (int k = 0; k < np; ++k) {
      pkx[k] = peakH[k] % res.x;
      pky[k] = (peakH[k] / res.x) % res.y;
      pkz[k] = peakH[k] / (res.x * res.y);
    }
    uploadVec(pkx, a.ixD);
    uploadVec(pky, a.iyD);
    uploadVec(pkz, a.izD);
  }
  return a;
}

/// The moment frame of extract_network_flow_k: poff/foff = the cell offsets of every pore from its
/// peak voxel and the face offsets of every patch, unwrapped by connectivity; pstat/tstat = the
/// pore/throat frame status bits.
struct MomentFrames {
  Kokkos::View<Index*, Mem> poff, foff;
  Kokkos::View<int*, Mem> pstat, tstat;
};
template <class SlotsView>
inline MomentFrames momentFrames(const Exec& space, const GridGeo& geo,
                                 std::array<int, 3> resolution, Kokkos::View<float*, Mem> sdf,
                                 const FlowLabels& fl, const InterfacePatches& ip,
                                 const kernels::PeakVoxels<Kokkos::View<int*, Mem>>& pkD,
                                 const SlotsView& slotsD) {
  namespace kn = kernels;
  using R1 = kn::R1;
  const std::size_t n = sdf.extent(0), nf = 3 * n, nt = slotsD.n;
  const int np = fl.np;
  Kokkos::View<int*, Mem> seg = fl.seg, flowLab = fl.flowLab;
  Kokkos::View<Index*, Mem> fpar = ip.fpar, ftie = ip.ftie;
  const kn::FaceLabels<decltype(fpar), decltype(ftie)> faceLabs{fpar, ftie};
  // moment frame (kernels "moment frame"): the cell offsets of every pore from its peak
  // voxel, then the face offsets of every patch, unwrapped by connectivity
  kn::frameCheckDims(resolution);
  Kokkos::View<Index*, Mem> poff("nf::poff", n), pdist("nf::pdist", n);
  Kokkos::View<Index*, Mem> foff("nf::foff", nf), fdistF("nf::fdistF", nf);
  const kn::MomentFrame<Kokkos::View<Index*, Mem>, Kokkos::View<Index*, Mem>> poreFrame{poff,
                                                                                        pdist},
      faceFrame{foff, fdistF};
  Kokkos::View<int*, Mem> pstat("nf::pstat", np), tstat("nf::tstat", nt);
  {
    Kokkos::View<int, Mem> changed("nf::frame_changed");
    auto sweepToFixpoint = [&](const char* what, auto&& sweep) {
      for (int k = 1;; ++k) {
        if (k > kn::kFrameMaxSweeps)
          throw std::runtime_error(std::string("network flow: the ") + what +
                                   " frame did not converge in " +
                                   std::to_string(kn::kFrameMaxSweeps) + " sweeps");
        Kokkos::deep_copy(changed, 0);
        sweep(k);
        if (!readScalar(changed))
          break;
      }
    };
    kn::poreFrameInit(space, geo, seg, sdf, pkD, poreFrame);
    // the component of the peak; then every further fluid component of a pore at once, from its
    // cell nearest the peak (component minimum of poreSeedKey by Jacobi min sweeps)
    auto poreSweeps = [&]() {
      sweepToFixpoint(
          "pore", [&](int k) { kn::poreFrameSweep(space, geo, seg, sdf, poreFrame, k, changed); });
    };
    poreSweeps();
    {
      Kokkos::View<Index*, Mem> ka("nf::frame_ckeyA", n), kb("nf::frame_ckeyB", n);
      kn::poreCompKeyInit(space, geo, seg, sdf, pkD, resolution, pdist, ka);
      sweepToFixpoint("component", [&](int) {
        kn::poreCompKeySweep(space, geo, seg, sdf, pdist, ka, kb, changed);
        std::swap(ka, kb);
      });
      kn::poreCompSeed(space, geo, seg, sdf, pkD, resolution, poreFrame, ka, pstat);
    }
    poreSweeps();
    kn::poreFrameCheck(space, geo, seg, sdf, poreFrame, pstat);
    Kokkos::View<int*, Mem> hasSeed("nf::frame_seed", nt);
    Kokkos::View<Index*, Mem> nearKey("nf::frame_near", nt);
    Kokkos::deep_copy(nearKey, Index(0x7fffffffffffffffLL));
    kn::faceFrameSeed(space, geo, flowLab, seg, sdf, fpar, slotsD, pkD, resolution, poreFrame,
                      pstat, faceFrame, hasSeed, nearKey);
    kn::poreFrameFinish(space, geo, seg, sdf, pkD, resolution, poreFrame, pstat);
    kn::faceFrameSeedNearest(space, geo, flowLab, fpar, slotsD, pkD, resolution, faceFrame, hasSeed,
                             nearKey);
    const kn::FlatFaces<Kokkos::View<Index*, Mem>> nbLab{fpar}, nbOff{foff}, nbDist{fdistF};
    sweepToFixpoint("patch", [&](int k) {
      kn::faceFrameSweep(space, geo, fpar, faceFrame, nbLab, nbOff, nbDist, k, changed);
    });
    const kn::FlatTies<Kokkos::View<Index*, Mem>> nbTie{ftie};
    kn::faceFrameCheck(space, geo, faceLabs, slotsD, faceFrame, nbLab, nbTie, nbOff, nbDist, tstat);
    Kokkos::parallel_for(
        "nf::frame_nearest_flag", R1(space, 0, nt), KOKKOS_LAMBDA(std::size_t t) {
          if (hasSeed(t) == 0)
            tstat(t) |= kn::kFrameNearestSeed;
        });
    space.fence();
  }
  return {poff, foff, pstat, tstat};
}

/// The grid of extract_network_flow_k as its host stages read it: the cell geometry, the physical
/// placement (origin and spacing of the cell centers) and the execution space.
struct FlowGrid {
  GridGeo geo;
  std::array<float, 3> origin, spacing;
  Exec space;
};

/// The pore records of extract_network_flow_k: per pore label its basin peak with the sub-voxel
/// centroid refinement of extract_pores (kernels::poreAt).
inline Kokkos::View<Pore*, Mem> poreCenters(const FlowGrid& fg, Kokkos::View<float*, Mem> sdf,
                                            const FlowLabels& fl) {
  namespace kn = kernels;
  using R1 = kn::R1;
  const Exec& space = fg.space;
  Kokkos::View<int*, Mem> peak = fl.peak;
  Kokkos::View<Pore*, Mem> poresD("nf::pores", fl.np);
  const float oxo = fg.origin[0], oyo = fg.origin[1], ozo = fg.origin[2];
  const float sx = fg.spacing[0], sy = fg.spacing[1], sz = fg.spacing[2];
  const GridGeo g = fg.geo;
  Kokkos::parallel_for(
      "nf::centers", R1(space, 0, fl.np), KOKKOS_LAMBDA(int k) {
        int ix, iy, iz;
        g.ownedCoords(peak(k), ix, iy, iz);
        poresD(k) = kn::poreAt(g, sdf, {ix, iy, iz}, oxo, oyo, ozo, sx, sy, sz);
      });
  space.fence();
  return poresD;
}

/// One flow field on the device (n cells); an absent optional field (empty `h`) stays empty.
inline Kokkos::View<double*, Mem> uploadFlowField(const std::vector<double>& h, const char* nm,
                                                  bool required, std::size_t n) {
  Kokkos::View<double*, Mem> d(nm, required || !h.empty() ? n : 0);
  if (!h.empty())
    uploadVec(h, d);
  return d;
}

/// The periodic-part p at every pore center: trilinear interpolation of the cell-centered
/// periodic p.
inline std::vector<double> porePressures(const FlowGrid& fg, Kokkos::View<Pore*, Mem> poresD,
                                         Kokkos::View<double*, Mem> p, int np) {
  namespace kn = kernels;
  using R1 = kn::R1;
  const Exec& space = fg.space;
  Kokkos::View<double*, Mem> ppres("nf::ppres", np);
  {
    const float oxo = fg.origin[0], oyo = fg.origin[1], ozo = fg.origin[2];
    const float sx = fg.spacing[0], sy = fg.spacing[1], sz = fg.spacing[2];
    const GridGeo g = fg.geo;
    Kokkos::parallel_for(
        "nf::pore_pressure", R1(space, 0, np), KOKKOS_LAMBDA(int k) {
          const Pore po = poresD(k);
          const double gp[3] = {(po.x - oxo) / sx, (po.y - oyo) / sy, (po.z - ozo) / sz};
          ppres(k) = kn::trilinear(g, p, gp);
        });
    space.fence();
  }
  auto hv = downloadN(ppres, static_cast<std::size_t>(np));
  return std::vector<double>(hv.begin(), hv.end());
}

/// The device dual of a throat-slot table (both pipelines); its two Views are labelled
/// `prefix` + "keys" / "slots".
inline kernels::ThroatSlotsView<Kokkos::View<Index*, Mem>, Kokkos::View<int*, Mem>>
uploadThroatSlots(const kernels::ThroatSlots& slots, const std::string& prefix) {
  const std::size_t nt = slots.throats.size();
  Kokkos::View<Index*, Mem> keyD(prefix + "keys", nt);
  Kokkos::View<int*, Mem> slotD(prefix + "slots", nt);
  uploadVec(slots.keySorted, keyD);
  uploadVec(slots.slotOf, slotD);
  return {keyD, slotD, nt};
}

/// The per-throat / per-pore sums one extraction hands to the host finishers (both pipelines;
/// global, i.e. reduced over the ranks) for `np` pores: the pore volume sums `vol` (kPoreVol*np)
/// and integer second moments `gyr` (kPoreGyr*np), the throat sums `ext` (kThroatExt*nt), the
/// inscribed radii `rins` and the moment-frame status `tstat` / `pstat`.
struct NetworkFlowSums {
  int np = 0;
  std::vector<double> vol;
  std::vector<std::int64_t> gyr;
  std::vector<double> ext, rins;
  std::vector<int> tstat, pstat;
};

/// The periodic box of the min-image pressure drops (both pipelines): the cell spacing, the global
/// cell counts and the imposed mean pressure gradient.
struct FlowBox {
  std::array<float, 3> spacing;
  std::array<int, 3> gdims;
  std::array<double, 3> grad_p;
};

/// The host finishers of both pipelines: pore volume statistics, the mean-pressure drops, the
/// throat extras and legs, and the moment-frame status, moved into `out` (which already holds
/// the throats, their flow and area). `tcen` = the throat centroid sums, `panc` = the pore anchors.
inline void finishNetworkFlow(NetworkFlow& out, NetworkFlowSums&& sums,
                              const kernels::CoordColumns& tcen, const kernels::CoordColumns& panc,
                              const FlowBox& box) {
  namespace kn = kernels;
  const std::array<float, 3> spacing = box.spacing;
  const std::array<int, 3> gdims = box.gdims;
  auto ps = kn::poreVolumeStats(sums.vol, sums.gyr, sums.np, spacing, panc);
  const kn::CoordColumns ppos{ps.cx, ps.cy, ps.cz};
  auto dpMean = kn::throatPressureDrops(out.throats, ppos, ps.mean_pressure, out.throat_area, tcen,
                                        panc, spacing, gdims, box.grad_p);
  auto te = kn::throatExtras(out.throats, sums.ext, out.throat_area, out.throat_flow, tcen, panc);
  auto legs =
      kn::throatLegs(out.throats, ppos, sums.ext, out.throat_area, tcen, panc, spacing, gdims);
  assignExtras(out, std::move(te), std::move(ps), std::move(dpMean), std::move(legs),
               std::move(sums.rins));
  assignFrameStatus(out, sums.tstat, sums.pstat);
}

/// Film-tie counters over the owned faces (both pipelines; rank-local in the MPI one): per throat
/// the tie faces of its patch, and their total. The two Views are labelled `prefix` +
/// "tie_count" / "tie_total".
struct TieCounts {
  std::vector<int> perThroat;
  long long total = 0;
};
template <class Geo, class FaceLabs, class SlotsView>
inline TieCounts filmTieCounts(const Exec& space, const Geo& geo, const FaceLabs& faceLabs,
                               const SlotsView& slotsD, const std::string& prefix) {
  const std::size_t nt = slotsD.n;
  TieCounts tc;
  Kokkos::View<int*, Mem> tcount(prefix + "tie_count", nt);
  Kokkos::View<int, Mem> ntie(prefix + "tie_total");
  kernels::throatTieFaces(space, geo, faceLabs, slotsD, tcount, ntie);
  tc.perThroat = downloadN(tcount, nt);
  tc.total = readScalar(ntie);
  return tc;
}

inline NetworkFlow extract_network_flow_k(
    const std::vector<float>& sdf_h, std::array<int, 3> resolution, std::array<float, 3> origin,
    std::array<float, 3> spacing, const std::vector<double>& u_h, const std::vector<double>& v_h,
    const std::vector<double>& w_h, const std::vector<double>& p_h, const std::vector<double>& ox_h,
    const std::vector<double>& oy_h,
    const std::vector<double>& oz_h,  // pass empty vectors for a fully-open (non-cut-cell) grid
    std::array<double, 3> grad_p, const std::vector<int>* labels = nullptr,
    bool face_table = false) {
  namespace kn = kernels;
  NetworkFlow out;
  if (labels && labels->size() != sdf_h.size())
    throw std::runtime_error("labels: " + std::to_string(labels->size()) +
                             " values for a grid of " + std::to_string(sdf_h.size()) + " cells");
  if (sdf_h.empty())
    return out;
  const I3 res{resolution[0], resolution[1], resolution[2]};
  const GridGeo geo = GridGeo::of(res);
  const std::size_t n = sdf_h.size();
  Exec space;

  Kokkos::View<float*, Mem> sdf("nf::sdf", n);
  uploadVec(sdf_h, sdf);
  FlowLabels fl = flowLabels(space, geo, sdf, resolution, spacing, labels);
  if (fl.np == 0)
    return out;
  Kokkos::View<int*, Mem> seg = fl.seg, flowLab = fl.flowLab, peak = fl.peak;
  int np = fl.np;
  const FlowGrid fg{geo, origin, spacing, space};
  const Kokkos::View<Pore*, Mem> poresD = poreCenters(fg, sdf, fl);
  out.pores = downloadN(poresD, static_cast<std::size_t>(np));

  // fields on device
  Kokkos::View<double*, Mem> u = uploadFlowField(u_h, "nf::u", true, n),
                             v = uploadFlowField(v_h, "nf::v", true, n),
                             w = uploadFlowField(w_h, "nf::w", true, n),
                             p = uploadFlowField(p_h, "nf::p", true, n);
  const kn::MacField<Kokkos::View<double*, Mem>> macD{u, v, w, p};
  const bool hasOpen = !ox_h.empty();
  Kokkos::View<double*, Mem> ox = uploadFlowField(ox_h, "nf::ox", false, n),
                             oy = uploadFlowField(oy_h, "nf::oy", false, n),
                             oz = uploadFlowField(oz_h, "nf::oz", false, n);
  const kn::FaceOpenness<Kokkos::View<double*, Mem>> openD{ox, oy, oz, hasOpen};

  // pore-center pressures: trilinear interpolation of the cell-centered periodic p
  out.pore_pressure = porePressures(fg, poresD, p, np);

  // per-patch throats: CCL over the interface faces, films attached to the nearest core patch
  const InterfacePatches ip = interfacePatches(space, geo, flowLab, sdf, openD);
  Kokkos::View<Index*, Mem> fpar = ip.fpar, fpair = ip.fpair, ftie = ip.ftie;
  const kn::FaceLabels<decltype(fpar), decltype(ftie)> faceLabs{fpar, ftie};
  const kn::ThroatSlots slots = throatSlotTable(space, fpar, fpair);
  out.throats = slots.throats;
  const std::size_t nt = out.throats.size();
  const auto slotsD = uploadThroatSlots(slots, "nf::");

  // min-image anchor per pore: its peak voxel (integer coordinates, so the periodic-image branch is
  // deterministic)
  const PeakAnchors anc = peakAnchors(peak, np, res, origin, spacing);
  const kn::CoordColumns panc{anc.x, anc.y, anc.z};
  const kn::PeakVoxels<Kokkos::View<int*, Mem>> pkD{anc.ixD, anc.iyD, anc.izD};

  const MomentFrames frames = momentFrames(space, geo, resolution, sdf, fl, ip, pkD, slotsD);
  Kokkos::View<Index*, Mem> poff = frames.poff, foff = frames.foff;
  Kokkos::View<int*, Mem> pstat = frames.pstat, tstat = frames.tstat;

  // accumulate: openness-weighted MAC face fluxes over every flow-basin boundary face, plus the
  // area-weighted throat centroid (relative to the lower pore's anchor, in the moment frame).
  Kokkos::View<double*, Mem> Q("nf::Q", nt), A("nf::A", nt), resid("nf::resid", np);
  Kokkos::View<double*, Mem> Cx("nf::Cx", nt), Cy("nf::Cy", nt), Cz("nf::Cz", nt);
  Kokkos::View<double*, Mem> ext("nf::ext", kn::kThroatExt * nt), rins("nf::rins", nt);
  Kokkos::deep_copy(rins, -Kokkos::Experimental::infinity_v<double>);
  const kn::PoreAnchors<decltype(anc.xD), Kokkos::View<int*, Mem>> ancD{anc.xD, anc.yD, anc.zD,
                                                                        pkD};
  const kn::ThroatAccumulators<decltype(Q)> fluxAcc{Q, A, Cx, Cy, Cz, resid, ext, rins};
  kn::throatFlux(space, geo, flowLab, sdf, macD, openD, faceLabs, slotsD, ancD, foff, tstat, origin,
                 spacing, resolution, fluxAcc);
  std::vector<double> hcx = downloadN(Cx, nt), hcy = downloadN(Cy, nt), hcz = downloadN(Cz, nt);
  const kn::CoordColumns tcen{hcx, hcy, hcz};
  {
    auto hq = downloadN(Q, nt);
    auto ha = downloadN(A, nt);
    auto hr = downloadN(resid, static_cast<std::size_t>(np));
    out.throat_flow.assign(hq.begin(), hq.end());
    out.throat_area.assign(ha.begin(), ha.end());
    out.pore_residual.assign(hr.begin(), hr.end());
  }

  // total-pressure drop per throat (throat-anchored two-leg min-image path)
  out.throat_dp = kn::throatPressureDrops(out.throats, out.pores, out.pore_pressure,
                                          out.throat_area, tcen, panc, spacing, resolution, grad_p);

  // per-pore volume means over the watershed segment's fluid cells (sdf > 0)
  NetworkFlowSums sums;
  sums.np = np;
  {
    Kokkos::View<double*, Mem> acc("nf::pvol", std::size_t(kn::kPoreVol) * np);
    Kokkos::View<std::int64_t*, Mem> gyr("nf::pgyr", std::size_t(kn::kPoreGyr) * np);
    kn::poreVolume(space, geo, seg, sdf, macD, poff, np, acc, gyr);
    sums.vol = downloadN(acc, std::size_t(kn::kPoreVol) * np);
    sums.gyr = downloadN(gyr, std::size_t(kn::kPoreGyr) * np);
  }
  sums.ext = downloadN(ext, kn::kThroatExt * nt);
  sums.rins = downloadN(rins, nt);
  sums.tstat = downloadN(tstat, nt);
  sums.pstat = downloadN(pstat, static_cast<std::size_t>(np));
  finishNetworkFlow(out, std::move(sums), tcen, panc, {spacing, resolution, grad_p});
  TieCounts tc = filmTieCounts(space, geo, faceLabs, slotsD, "nf::");
  out.throat_tie_faces = std::move(tc.perThroat);
  out.num_tie_faces = tc.total;
  if (face_table) {  // read-only, after every P7 output above
    out.has_face_table = true;
    kn::patchFaceTable(space, geo, faceLabs, slotsD, out.face_fid, out.face_patch, out.face_mult);
  }
  return out;
}

/// The full pore network from one extraction: pores, the per-voxel segmentation (flat), and the
/// label-adjacency connections.
struct PoreNetwork {
  std::vector<Pore> pores;
  std::vector<int> seg;
  std::vector<std::pair<int, int>> connections;
};

// ---- fused pipeline (F1): upload the SDF ONCE, keep it + the segmentation device-resident across
// all three stages (extract_pores → segment_volume → extract_topology), so neither the SDF nor seg
// is re-uploaded or round-tripped between stages. Only the final results cross back to the host.
// Each stage's result is identical to calling the three functions separately. ----
inline PoreNetwork extract_pore_network_k(const std::vector<float>& sdf_h,
                                          std::array<int, 3> resolution,
                                          std::array<float, 3> origin,
                                          std::array<float, 3> spacing) {
  PoreNetwork out;
  if (sdf_h.empty())
    return out;
  Kokkos::View<float*, Mem> sdf("sdf", sdf_h.size());
  uploadVec(sdf_h, sdf);
  out.pores = extractPoresView(sdf, resolution, origin, spacing);
  Kokkos::View<int*, Mem> seg = segmentVolumeView(sdf, resolution, spacing);  // stays on device
  out.connections = extractTopologyView(seg, resolution);
  out.seg = downloadN(seg, sdf_h.size());
  return out;
}

}  // namespace pnm

#endif  // PECLET_PNM_PORE_EXTRACTION_HPP
