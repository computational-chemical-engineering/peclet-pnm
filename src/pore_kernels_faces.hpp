/// @file
/// @brief peclet.pnm stage kernels — network-flow face stages: per-patch throats over the interface
/// faces (face init, face CCL merge, core/leftover labelling, film attachment, throat slots).
///
/// One part of the stage-kernel set; include `pore_kernels.hpp` (the whole set and its contract).

#ifndef PECLET_PNM_PORE_KERNELS_FACES_HPP
#define PECLET_PNM_PORE_KERNELS_FACES_HPP

#include "pore_kernels_segment.hpp"

namespace pnm {
namespace kernels {

// ---------------------------------------------------------------------------------------------
// network flow: per-patch throats over the interface FACES (fid = 3*cell + d, the +d face)
// ---------------------------------------------------------------------------------------------

/// peclet.flow's MAC field as passed in: the face velocities u, v, w (u(i,j,k) on the -x face of
/// cell (i,j,k)) and the cell-centred periodic pressure p.
template <class FieldView>
struct MacField {
  FieldView u, v, w, p;
};

/// The face openness of a cut-cell grid (flow's ox/oy/oz: the -d face of each cell, as the MAC
/// velocities) and `on` = it was passed; without it every face is fully open.
template <class OpenView>
struct FaceOpenness {
  OpenView ox, oy, oz;
  bool on;
};

/// Interface predicate + CORE tier per owned face: an interface face separates two different
/// positive flow-basin labels with positive openness; CORE = both cells fluid-centered (sdf > 0),
/// which defines the patches by CCL; the rest are FILM faces that attach later. Writes (owned-
/// dense 3*o+d) `core`, `parent` (= f for core faces, -1 otherwise) and `fpair`
/// ((lo<<32|hi) pair key, -1 for a non-interface face).
template <class Geo, class LabView, class SdfView, class OpenView, class CoreView, class ParentView,
          class PairView>
inline void faceInit(const Exec& space, const Geo& geo, const LabView& flowLab, const SdfView& sdf,
                     const FaceOpenness<OpenView>& fo, const CoreView& core,
                     const ParentView& parent, const PairView& fpair) {
  using L = typename ParentView::non_const_value_type;
  const Geo g = geo;
  const auto ox = fo.ox, oy = fo.oy, oz = fo.oz;
  const bool hasOpen = fo.on;
  const bool ho = hasOpen;
  Kokkos::parallel_for(
      "pnm::face_init", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index o = g.owned(ix, iy, iz);
        const Index ce = g.cell(lx, ly, lz);
        const int a = flowLab(ce);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          const Index nb = g.cell(lx + (d == 0), ly + (d == 1), lz + (d == 2));
          const int b = flowLab(nb);
          const double opn = ho ? (d == 0 ? ox(nb) : (d == 1 ? oy(nb) : oz(nb))) : 1.0;
          const bool itf = (a != b && a > 0 && b > 0 && opn > 0.0);
          core(f) = (itf && sdf(ce) > 0.0f && sdf(nb) > 0.0f) ? 1 : 0;
          parent(f) = core(f) ? L(f) : L(-1);
          fpair(f) = itf ? ((Index(a < b ? a : b) << 32) | (a < b ? b : a)) : Index(-1);
        }
      });
  space.fence();
}

/// The root of x's tree in the CCL forest `parent` (walk to the self-parented node).
template <class ParentView, class L>
KOKKOS_INLINE_FUNCTION L cclRoot(const ParentView& parent, L x) {
  L r = x;
  while (r != parent(r))
    r = parent(r);
  return r;
}

/// One union sweep of the face CCL over the faces with parent >= 0 (same pair key + adjacency;
/// owned-owned adjacency only, see cclMergeMarkers).
template <class Geo, class ParentView, class PairView, class FlagView>
inline void faceMerge(const Exec& space, const Geo& geo, const ParentView& parent,
                      const PairView& fpair, const FlagView& changed) {
  using L = typename ParentView::non_const_value_type;
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::face_merge", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          if (parent(f) < 0)
            continue;
          const Index pk = fpair(f);
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const int jx = ix + dx, jy = iy + dy, jz = iz + dz;
                if (!g.inOwned(jx, jy, jz))
                  continue;
                const Index o2 = g.owned(jx, jy, jz);
                for (int d2 = 0; d2 < 3; ++d2) {
                  const Index f2 = 3 * o2 + d2;
                  if (f2 == f || parent(f2) < 0 || fpair(f2) != pk)
                    continue;
                  if (!facesAdjacent(dx, dy, dz, d, d2))
                    continue;
                  const L rm = cclRoot(parent, L(f));
                  const L rn = cclRoot(parent, L(f2));
                  if (rm != rn) {
                    const L sml = rm < rn ? rm : rn, lrg = rm < rn ? rn : rm;
                    Kokkos::atomic_min(&parent(lrg), sml);
                    changed() = 1;
                  }
                }
              }
        }
      });
  space.fence();
}

/// Per-component minimum GLOBAL face id (3*gid+d) of the local face CCL, keyed by the component
/// root: the decomposition-independent patch label. `mg` must be pre-filled with a large value.
template <class Geo, class ParentView, class MinView>
inline void faceMinGid(const Exec& space, const Geo& geo, const ParentView& parent,
                       const MinView& mg) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::face_mingid", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        const Index gid = g.gid(ix + g.g, iy + g.g, iz + g.g);
        for (int d = 0; d < 3; ++d)
          if (parent(3 * o + d) >= 0)
            Kokkos::atomic_min(&mg(parent(3 * o + d)), 3 * gid + d);
      });
  space.fence();
}

/// Core-tier labels: faceLab = rootOf(parent) for the CCL'd faces, kSent for the remaining
/// interface (film) faces, -1 for non-interface faces. `rootOf(parentValue)` maps a component
/// root to its patch label (identity single-rank; the min global fid of faceMinGid on a block).
template <class ParentView, class PairView, class LabView, class RootFn>
inline void faceLabelCore(const Exec& space, std::size_t nf, const ParentView& parent,
                          const PairView& fpair, const LabView& faceLab, const RootFn& rootOf) {
  Kokkos::parallel_for(
      "pnm::face_label", R1(space, 0, nf), KOKKOS_LAMBDA(std::size_t f) {
        faceLab(f) = parent(f) >= 0 ? rootOf(parent(f)) : (fpair(f) >= 0 ? kSent : Index(-1));
      });
  space.fence();
}

/// Leftover-tier labels: the still-kSent films (their own CCL tier) get rootOf(parent).
template <class ParentView, class LabView, class RootFn>
inline void faceLabelLeftover(const Exec& space, std::size_t nf, const ParentView& parent,
                              const LabView& faceLab, const RootFn& rootOf) {
  Kokkos::parallel_for(
      "pnm::leftover_label", R1(space, 0, nf), KOKKOS_LAMBDA(std::size_t f) {
        if (faceLab(f) == kSent)
          faceLab(f) = rootOf(parent(f));
      });
  space.fence();
}

/// Leftover tier init: parent = f for the films no core patch reached, -1 otherwise.
template <class ParentView, class LabView>
inline void leftoverInit(const Exec& space, std::size_t nf, const LabView& faceLab,
                         const ParentView& parent) {
  using L = typename ParentView::non_const_value_type;
  Kokkos::parallel_for(
      "pnm::leftover_init", R1(space, 0, nf),
      KOKKOS_LAMBDA(std::size_t f) { parent(f) = (faceLab(f) == kSent) ? L(f) : L(-1); });
  space.fence();
}

/// The label set S_f of every owned face: the primary patch label `lab`
/// (faceLab: -1 none, kSent unattached film) and the kTieExtra further labels `tie` (ftie, -1 =
/// none; read by faceLabels).
template <class LabView, class TieView>
struct FaceLabels {
  LabView lab;
  TieView tie;
};

/// Hop distance of a face from the core patches in the film attachment:
/// 0 for core faces, kFarHop for every other face (film faces until reached; unused elsewhere).
constexpr int kFarHop = 0x7fffffff;

/// Film-attachment init: fdist = 0 on core faces, kFarHop elsewhere.
template <class CoreView, class DistView>
inline void filmDistInit(const Exec& space, std::size_t nf, const CoreView& core,
                         const DistView& fdist) {
  Kokkos::parallel_for(
      "pnm::film_dist_init", R1(space, 0, nf),
      KOKKOS_LAMBDA(std::size_t f) { fdist(f) = core(f) ? 0 : kFarHop; });
  space.fence();
}

/// Insert the film tie labels of the neighbour face (e2, d2) (ascending, -1 = unused) into the
/// set s[0..m) (tieInsert; `over` on capacity overflow).
template <class NbTie>
KOKKOS_INLINE_FUNCTION void insertTieLabels(const NbTie& nbTie, Index e2, int d2, Index s[kTieCap],
                                            int& m, bool& over) {
  for (int j = 0; j < kTieExtra; ++j) {
    const Index lj = nbTie(e2, d2, j);
    if (lj < 0)
      break;
    tieInsert(s, m, lj, over);
  }
}

/// Store the tie labels s[1..m) of face f in `ftie` (kTieExtra slots, -1 = unused).
template <class TieView>
KOKKOS_INLINE_FUNCTION void storeTieLabels(const TieView& ftie, Index f, const Index s[kTieCap],
                                           int m) {
  for (int j = 0; j < kTieExtra; ++j)
    ftie(kTieExtra * f + j) = j + 1 < m ? s[j + 1] : Index(-1);
}

/// Sweep k (= 1, 2, ...) of the film attachment: a film face joins
/// every core patch nearest to it in face hops. Every film face not yet reached (faceLab == kSent,
/// fdist == kFarHop) looks at its adjacent same-pair faces with fdist == k - 1, takes the union S_f
/// of their label sets (ascending: the smallest in faceLab, the rest in `ftie`) and sets fdist = k.
/// S_f = argmin_X D_X(f) (D_X the hop distance to core patch X), so a hop tie is shared equally
/// and S_f is invariant under every automorphism of the face graph; faceLab is the G.6.3 label
/// (the minimum) on every face. The caller repeats with k + 1 until no face changes; films never
/// reached stay kSent (the leftover tier). In place and race-free: a sweep writes only unreached
/// faces and reads only faces of distance k - 1. `nbLab(e, d)` / `nbTie(e, d, j)` / `nbPair(e, d)`
/// / `nbDist(e, d)` read the neighbour faces (flat single-rank, per-direction exchanged fields on a
/// block). A film can never bridge two core patches: it only ever adopts, never unions. A set
/// that would exceed kTieCap labels is counted in `nover` and its global fid (3*gid+d) listed in
/// `overFid` (first overFid.extent(0)); the caller fails the run.
template <class Geo, class LabView, class TieView, class PairView, class DistView, class NbLab,
          class NbTie, class NbPair, class NbDist, class FlagView, class OverView>
inline void filmAttachSweep(const Exec& space, const Geo& geo,
                            const FaceLabels<LabView, TieView>& fl, const PairView& fpair,
                            const DistView& fdist, const NbLab& nbLab, const NbTie& nbTie,
                            const NbPair& nbPair, const NbDist& nbDist, int k,
                            const FlagView& changed, const FlagView& nover,
                            const OverView& overFid) {
  const Geo g = geo;
  const auto faceLab = fl.lab;
  const auto ftie = fl.tie;
  const Index prev = Index(k - 1);
  const int ncap = int(overFid.extent(0));
  Kokkos::parallel_for(
      "pnm::film_attach", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          if (fdist(f) != kFarHop || faceLab(f) != kSent)
            continue;
          Index s[kTieCap];
          int m = 0;
          bool over = false;
          const Index pk = fpair(f);
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const Index e2 = g.cell(ix + g.g + dx, iy + g.g + dy, iz + g.g + dz);
                for (int d2 = 0; d2 < 3; ++d2) {
                  if (Index(nbDist(e2, d2)) != prev)
                    continue;
                  const Index l2 = nbLab(e2, d2);
                  if (l2 < 0 || l2 >= kSent)
                    continue;
                  if (nbPair(e2, d2) != pk)
                    continue;
                  if (!facesAdjacent(dx, dy, dz, d, d2))
                    continue;
                  tieInsert(s, m, l2, over);
                  insertTieLabels(nbTie, e2, d2, s, m, over);
                }
              }
          if (m > 0) {
            faceLab(f) = s[0];
            storeTieLabels(ftie, f, s, m);
            fdist(f) = k;
            changed() = 1;
          }
          if (over) {
            const int c = Kokkos::atomic_fetch_add(&nover(), 1);
            if (c < ncap)
              overFid(c) = 3 * g.gid(ix + g.g, iy + g.g, iz + g.g) + d;
          }
        }
      });
  space.fence();
}

/// The device dual of the host ThroatSlots (below): the ascending patch root keys `key`, the
/// (key position -> throat slot) map `slot`, and the throat count `n` (the length of both).
template <class KeyView, class SlotView>
struct ThroatSlotsView {
  KeyView key;
  SlotView slot;
  std::size_t n;
};

/// Tie counters (H.8.3) over the owned faces after the attachment: `ntie` += the faces with
/// |S_f| >= 2; `tcount(slot)` += 1 for each such face of every patch in its S_f.
template <class Geo, class LabView, class TieView, class KeyView, class SlotView, class CountView,
          class FlagView>
inline void throatTieFaces(const Exec& space, const Geo& geo,
                           const FaceLabels<LabView, TieView>& fl,
                           const ThroatSlotsView<KeyView, SlotView>& ts, const CountView& tcount,
                           const FlagView& ntie) {
  const Geo g = geo;
  const auto faceLab = fl.lab;
  const auto ftie = fl.tie;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const Index ntl = Index(nt);
  Kokkos::parallel_for(
      "pnm::throat_tie_faces", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        for (int d = 0; d < 3; ++d) {
          Index s[kTieCap];
          const int m = faceLabels(faceLab, ftie, 3 * o + d, s);
          if (m < 2)
            continue;
          Kokkos::atomic_add(&ntie(), 1);
          for (int t = 0; t < m; ++t) {
            const Index kk = bsearchKey(keyD, ntl, s[t]);
            if (kk >= 0)
              Kokkos::atomic_add(&tcount(slotD(kk)), 1);
          }
        }
      });
  space.fence();
}

/// Optional per-face membership table after the attachment: one
/// row (global fid, patch slot, |S_f|) per (owned face, label of S_f) whose label is a patch key,
/// in owned-cell order, then d, then S_f order (primary label first, then the ties ascending).
/// Read-only on every P7 view; two passes (count, exclusive scan, fill), so the order is
/// independent of the backend and the thread count. Returns the local row count.
template <class Geo, class LabView, class TieView, class KeyView, class SlotView>
inline std::size_t patchFaceTable(const Exec& space, const Geo& geo,
                                  const FaceLabels<LabView, TieView>& fl,
                                  const ThroatSlotsView<KeyView, SlotView>& ts,
                                  std::vector<std::int64_t>& fidH, std::vector<int>& slotH,
                                  std::vector<std::int8_t>& multH) {
  const Geo g = geo;
  const auto faceLab = fl.lab;
  const auto ftie = fl.tie;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const Index ntl = Index(nt);
  const std::size_t no = std::size_t(g.nx) * std::size_t(g.ny) * std::size_t(g.nz);
  Kokkos::View<std::int64_t*, Mem> off("pnm::pft::off", no + 1);
  Kokkos::parallel_scan(
      "pnm::patch_face_count", R1(space, 0, no),
      KOKKOS_LAMBDA(std::size_t o, std::int64_t & acc, const bool fin) {
        if (fin)
          off(o) = acc;
        for (int d = 0; d < 3; ++d) {
          Index s[kTieCap];
          const int m = faceLabels(faceLab, ftie, 3 * Index(o) + d, s);
          for (int t = 0; t < m; ++t)
            acc += bsearchKey(keyD, ntl, s[t]) >= 0 ? 1 : 0;
        }
        if (fin && o + 1 == no)
          off(no) = acc;
      });
  space.fence();
  std::int64_t nrow = 0;
  if (no)
    Kokkos::deep_copy(nrow, Kokkos::subview(off, no));
  const std::size_t nr = std::size_t(nrow);
  Kokkos::View<std::int64_t*, Mem> fidD("pnm::pft::fid", nr ? nr : 1);
  Kokkos::View<int*, Mem> slotO("pnm::pft::slot", nr ? nr : 1);
  Kokkos::View<std::int8_t*, Mem> multD("pnm::pft::mult", nr ? nr : 1);
  Kokkos::parallel_for(
      "pnm::patch_face_fill", R1(space, 0, no), KOKKOS_LAMBDA(std::size_t o) {
        int ix, iy, iz;
        g.ownedCoords(Index(o), ix, iy, iz);
        const Index gid = g.gid(ix + g.g, iy + g.g, iz + g.g);
        std::int64_t r = off(o);
        for (int d = 0; d < 3; ++d) {
          Index s[kTieCap];
          const int m = faceLabels(faceLab, ftie, 3 * Index(o) + d, s);
          for (int t = 0; t < m; ++t) {
            const Index kk = bsearchKey(keyD, ntl, s[t]);
            if (kk < 0)
              continue;
            fidD(r) = 3 * std::int64_t(gid) + d;
            slotO(r) = slotD(kk);
            multD(r) = std::int8_t(m);
            ++r;
          }
        }
      });
  space.fence();
  fidH = downloadN(fidD, nr);
  slotH = downloadN(slotO, nr);
  multH = downloadN(multD, nr);
  return nr;
}

}  // namespace kernels
}  // namespace pnm

#endif  // PECLET_PNM_PORE_KERNELS_FACES_HPP
