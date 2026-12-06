/// @file
/// @brief peclet.pnm stage kernels — segmentation stages: pore detection, the marker-controlled
/// watershed (union-find CCL, Jacobi flood), the gradient-path basins and the topology pairs.
///
/// One part of the stage-kernel set; include `pore_kernels.hpp` (the whole set and its contract).

#ifndef PECLET_PNM_PORE_KERNELS_SEGMENT_HPP
#define PECLET_PNM_PORE_KERNELS_SEGMENT_HPP

#include "pore_kernels_base.hpp"

namespace pnm {
namespace kernels {

// ---------------------------------------------------------------------------------------------
// pore detection
// ---------------------------------------------------------------------------------------------

/// Emit the owned peaks (local SDF maxima, sdf > 0) as Pore records into `pores` (atomic slot
/// counter `counter`, capacity `maxPores`).
template <class Geo, class SdfView, class PoreView, class CountView>
inline void detectPores(const Exec& space, const Geo& geo, const SdfView& sdf,
                        std::array<float, 3> origin, std::array<float, 3> spacing,
                        const PoreView& pores, const CountView& counter, int maxPores) {
  const Geo g = geo;
  const float ox = origin[0], oy = origin[1], oz = origin[2];
  const float sx = spacing[0], sy = spacing[1], sz = spacing[2];
  Kokkos::parallel_for(
      "pnm::extract_pores", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const float cv = sdf(g.cell(lx, ly, lz));
        if (cv <= 0.0f)
          return;
        if (!isPeak(g, sdf, {lx, ly, lz}, cv, g.gid(lx, ly, lz)))
          return;
        const int slot = Kokkos::atomic_fetch_add(&counter(), 1);
        if (slot < maxPores)
          pores(slot) = poreAt(g, sdf, {lx, ly, lz}, ox, oy, oz, sx, sy, sz);
      });
  space.fence();
}

// ---------------------------------------------------------------------------------------------
// marker-controlled watershed: markers -> union-find CCL -> flood
// ---------------------------------------------------------------------------------------------

/// Deep-solid markers: parent(o) = o where sdf < thr, else -1 (owned-dense).
template <class Geo, class SdfView, class ParentView>
inline void initMarkers(const Exec& space, const Geo& geo, const SdfView& sdf, float thr,
                        const ParentView& parent) {
  using L = typename ParentView::non_const_value_type;
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::init_markers", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        parent(o) = (sdf(g.cell(ix + g.g, iy + g.g, iz + g.g)) < thr) ? L(o) : L(-1);
      });
  space.fence();
}

/// Path compression: every labelled entry points at its root.
template <class ParentView>
inline void cclFlatten(const Exec& space, const ParentView& parent, std::size_t n) {
  using L = typename ParentView::non_const_value_type;
  Kokkos::parallel_for(
      "pnm::flatten", R1(space, 0, n), KOKKOS_LAMBDA(std::size_t idx) {
        L l = parent(idx);
        if (l >= 0) {
          while (l != parent(l))
            l = parent(l);
          parent(idx) = l;
        }
      });
  space.fence();
}

/// One union sweep of the marker CCL (26-connectivity, 13 forward neighbours, union-by-min via
/// atomic_min on the larger root). Owned-owned adjacency only: a periodic neighbour is owned
/// single-rank; a block's cross-block pairs go through its boundary graph.
template <class Geo, class ParentView, class FlagView>
inline void cclMergeMarkers(const Exec& space, const Geo& geo, const ParentView& parent,
                            const FlagView& changed) {
  using L = typename ParentView::non_const_value_type;
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::merge_markers", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        const L my = parent(o);
        if (my == -1)
          return;
        const int dz_l[13] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0};
        const int dy_l[13] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0};
        const int dx_l[13] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1};
        for (int k = 0; k < 13; ++k) {
          const int jx = ix + dx_l[k], jy = iy + dy_l[k], jz = iz + dz_l[k];
          if (!g.inOwned(jx, jy, jz))
            continue;
          const L nl = parent(g.owned(jx, jy, jz));
          if (nl != -1 && my != nl) {
            L rm = my;
            while (rm != parent(rm))
              rm = parent(rm);
            L rn = nl;
            while (rn != parent(rn))
              rn = parent(rn);
            if (rm != rn) {
              const L small = rm < rn ? rm : rn, large = rm < rn ? rn : rm;
              Kokkos::atomic_min(&parent(large), small);
              changed() = 1;
            }
          }
        }
      });
  space.fence();
}

/// Union-find to fixpoint: `merge()` launches one union sweep (setting `changed`), then a
/// flatten; repeat until a sweep changes nothing.
template <class ParentView, class FlagView, class MergeFn>
inline void cclFixpoint(const Exec& space, const ParentView& parent, std::size_t n,
                        const FlagView& changed, const MergeFn& merge) {
  int h_changed = 1;
  while (h_changed) {
    Kokkos::deep_copy(changed, 0);
    merge();
    cclFlatten(space, parent, n);
    h_changed = readScalar(changed);
  }
}

/// One Jacobi flood sweep: every unlabelled solid voxel takes the smallest labelled 26-neighbour
/// (reads `labels`, writes `labelsN`; the caller swaps). Labels are voxel ids in the field's
/// label type.
template <class Geo, class SdfView, class LabelView, class FlagView>
inline void floodSweep(const Exec& space, const Geo& geo, const SdfView& sdf,
                       const LabelView& labels, const LabelView& labelsN, const FlagView& changed) {
  using L = typename LabelView::non_const_value_type;
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::flood", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index e = g.cell(lx, ly, lz);
        if (sdf(e) >= 0.0f)
          return;  // pore: ignore
        if (labels(e) != -1)
          return;  // already labelled
        L best = -1;
        for (int dz = -1; dz <= 1; ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0 && dz == 0)
                continue;
              const L nl = labels(g.cell(lx + dx, ly + dy, lz + dz));
              if (nl != -1 && (best == -1 || nl < best))
                best = nl;
            }
        if (best != -1) {
          labelsN(e) = best;
          changed() = 1;
        }
      });
  space.fence();
}

/// Jacobi flood to fixpoint. Double-buffered: each sweep reads only the previous sweep's labels,
/// so the result is DETERMINISTIC (an in-place sweep could observe same-sweep writes — a device
/// race) and sweep-for-sweep identical between the single-rank and the distributed pipeline.
/// `sync(localChanged) -> globalChanged` lets a block Allreduce the flag and exchange its ghosts
/// between sweeps (identity single-rank). `labels` holds the result on return (the views are
/// swapped per sweep).
template <class Geo, class SdfView, class LabelView, class FlagView, class SyncFn>
inline void floodFixpoint(const Exec& space, const Geo& geo, const SdfView& sdf, LabelView& labels,
                          LabelView& labelsN, const FlagView& changed, const SyncFn& sync) {
  int h_changed = 1;
  while (h_changed) {
    Kokkos::deep_copy(changed, 0);
    Kokkos::deep_copy(labelsN, labels);
    floodSweep(space, geo, sdf, labels, labelsN, changed);
    std::swap(labels, labelsN);
    h_changed = sync(readScalar(changed));
  }
}

// ---------------------------------------------------------------------------------------------
// gradient-path basins
// ---------------------------------------------------------------------------------------------

/// Single-rank gradient walk: from every owned cell follow the steepest neighbour (ascent for
/// pores, descent for solids; `ascentAll` = ascent from every cell, the flow-basin variant) for
/// at most 512 steps; `emit(o, walker)` receives the end point (a gid == field index here).
/// GridGeo only — the walk itself does not distribute (its RESULT is the forest root that
/// forestInit + resolveHoldAtGhost compute on a block).
template <class SdfView, class EmitFn>
inline void gradientWalk(const Exec& space, const GridGeo& geo, const SdfView& sdf, bool ascentAll,
                         const EmitFn& emit) {
  const GridGeo g = geo;
  Kokkos::parallel_for(
      "pnm::gradient_path", R1(space, 0, g.numOwned()), KOKKOS_LAMBDA(std::size_t i0) {
        const Index ci = Index(i0);
        const bool ascent = ascentAll || (sdf(ci) > 0.0f);
        Index walker = ci;
        const int MAX_STEPS = 512;
        for (int s = 0; s < MAX_STEPS; ++s) {
          int wx, wy, wz;
          g.ownedCoords(walker, wx, wy, wz);
          const Index best = steepest(g, sdf, {wx, wy, wz}, walker, ascent);
          if (best == walker)
            break;
          walker = best;
        }
        emit(ci, walker);
      });
  space.fence();
}

/// Steepest-neighbour forest for the hold-at-ghost root resolution. `target(e)` per owned cell:
/// cells with `chase(e)` false finalize immediately as `finalOf(e, gid)`; chasing cells store the
/// gid of their steepest ascent neighbour, or `peakOf(e, gid)` when they are a peak. (Negative
/// values are the finalized encoding; a non-negative value is a pending gid.)
template <class Geo, class SdfView, class TargetView, class ChaseFn, class FinalFn, class PeakFn>
inline void forestInit(const Exec& space, const Geo& geo, const SdfView& sdf,
                       const TargetView& target, const ChaseFn& chase, const FinalFn& finalOf,
                       const PeakFn& peakOf) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::grad_step", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ci = g.cell(lx, ly, lz);
        const Index cgid = g.gid(lx, ly, lz);
        if (!chase(ci)) {
          target(ci) = finalOf(ci, cgid);
          return;
        }
        const Index best = steepest(g, sdf, {lx, ly, lz}, cgid, true);
        target(ci) = (best == cgid) ? peakOf(ci, cgid) : best;
      });
  space.fence();
}

/// One round of pointer jumping with the hold-at-ghost invariant: chase within the field, adopt a
/// finalized (negative) value, or HOLD at the last in-field cell when the next hop leaves the
/// field (never store a gid the field cannot reach — that strands the chase outside the ghost
/// ring). Returns the number of owned cells still pending.
template <class Geo, class TargetView>
inline int resolveHoldAtGhost(const Exec& space, const Geo& geo, const TargetView& target) {
  const Geo g = geo;
  int pending = 0;
  Kokkos::parallel_reduce(
      "pnm::resolve_roots", R1(space, 0, g.numOwned()),
      KOKKOS_LAMBDA(std::size_t o, int& pend) {
        int ix, iy, iz;
        g.ownedCoords(Index(o), ix, iy, iz);
        const Index ci = g.cell(ix + g.g, iy + g.g, iz + g.g);
        Index t = target(ci);
        if (t < 0)
          return;  // finalized
        for (int s = 0; s < 64; ++s) {
          const Index tl = g.localOf(t);  // in-field by invariant
          if (tl < 0)
            break;
          const Index tv = target(tl);
          if (tv < 0) {  // that cell knows its root: adopt, finalized
            t = tv;
            break;
          }
          const Index nl = g.localOf(tv);
          if (nl < 0)
            break;  // next hop leaves the field: hold at tl, wait for its owner
          t = tv;   // advance within the field
        }
        if (t != target(ci))
          target(ci) = t;
        if (t >= 0)
          pend += 1;
      },
      pending);
  space.fence();
  return pending;
}

// ---------------------------------------------------------------------------------------------
// topology
// ---------------------------------------------------------------------------------------------

/// Boundary pairs: for every owned cell, the (min,max) label pairs across its +x/+y/+z faces
/// where the label changes, appended to the interleaved `pairs` (atomic `cnt`, capacity
/// `maxPairs`).
template <class Geo, class SegView, class PairView, class CountView>
inline void boundaryPairs(const Exec& space, const Geo& geo, const SegView& seg,
                          const PairView& pairs, const CountView& cnt, Index maxPairs) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::boundary_pairs", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const int my = seg(g.cell(lx, ly, lz));
        const int dx_l[3] = {1, 0, 0}, dy_l[3] = {0, 1, 0}, dz_l[3] = {0, 0, 1};
        for (int k = 0; k < 3; ++k) {
          const int nl = seg(g.cell(lx + dx_l[k], ly + dy_l[k], lz + dz_l[k]));
          if (my != nl) {
            const int slot = Kokkos::atomic_fetch_add(&cnt(), 1);
            if (slot < maxPairs) {
              pairs(2 * slot) = my < nl ? my : nl;
              pairs(2 * slot + 1) = my < nl ? nl : my;
            }
          }
        }
      });
  space.fence();
}

/// Interleaved device pairs -> host (l1,l2) list, sorted and unique.
template <class PairView>
inline std::vector<std::pair<int, int>> uniquePairs(const PairView& pairs, std::size_t count) {
  std::vector<int> flat = downloadN(pairs, 2 * count);
  std::vector<std::pair<int, int>> result(count);
  for (std::size_t i = 0; i < count; ++i)
    result[i] = {flat[2 * i], flat[2 * i + 1]};
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

/// The largest label over the owned box (= the number of pore labels).
template <class Geo, class SegView>
inline int maxLabel(const Exec& space, const Geo& geo, const SegView& seg) {
  const Geo g = geo;
  int np = 0;
  Kokkos::parallel_reduce(
      "pnm::max_label", R1(space, 0, g.numOwned()),
      KOKKOS_LAMBDA(std::size_t o, int& m) {
        int ix, iy, iz;
        g.ownedCoords(Index(o), ix, iy, iz);
        const int sv = seg(g.cell(ix + g.g, iy + g.g, iz + g.g));
        if (sv > m)
          m = sv;
      },
      Kokkos::Max<int>(np));
  space.fence();
  return np;
}

/// The smallest label over the owned box (the `labels=` entry rejects negative labels).
template <class Geo, class SegView>
inline int minLabel(const Exec& space, const Geo& geo, const SegView& seg) {
  const Geo g = geo;
  int mn = 0;
  Kokkos::parallel_reduce(
      "pnm::min_label", R1(space, 0, g.numOwned()),
      KOKKOS_LAMBDA(std::size_t o, int& m) {
        int ix, iy, iz;
        g.ownedCoords(Index(o), ix, iy, iz);
        const int sv = seg(g.cell(ix + g.g, iy + g.g, iz + g.g));
        if (sv < m)
          m = sv;
      },
      Kokkos::Min<int>(mn));
  space.fence();
  return mn;
}

/// `labels=` entry (docs/network_solve.md): the anchor of pore label k+1 is its cell
/// with the largest (sdf, gid) — the order of isPeak/steepest, so on pnm's own ascent labels it
/// is the basin peak. Pass 1: `best(k)` = the largest sdf over the owned cells labelled k+1
/// (caller initialises -inf). The MPI pipeline Allreduces (MAX) `best` before pass 2.
template <class Geo, class LabView, class SdfView, class BestView>
inline void labelAnchorValue(const Exec& space, const Geo& geo, const LabView& lab,
                             const SdfView& sdf, const BestView& best) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::label_anchor_value", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index ce = g.cell(ix + g.g, iy + g.g, iz + g.g);
        const int k = lab(ce) - 1;
        if (k >= 0)
          Kokkos::atomic_max(&best(k), sdf(ce));
      });
  space.fence();
}

/// Pass 2: `gidOf(k)` = the largest gid among the owned cells labelled k+1 whose sdf equals the
/// (global) `best(k)` (caller initialises -1; -1 after the MPI MAX means label k+1 is empty).
template <class Geo, class LabView, class SdfView, class BestView, class GidView>
inline void labelAnchorGid(const Exec& space, const Geo& geo, const LabView& lab,
                           const SdfView& sdf, const BestView& best, const GidView& gidOf) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::label_anchor_gid", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = lab(ce) - 1;
        if (k >= 0 && sdf(ce) == best(k))
          Kokkos::atomic_max(&gidOf(k), g.gid(lx, ly, lz));
      });
  space.fence();
}

}  // namespace kernels
}  // namespace pnm

#endif  // PECLET_PNM_PORE_KERNELS_SEGMENT_HPP
