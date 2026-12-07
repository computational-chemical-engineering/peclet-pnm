/// @file
/// @brief peclet.pnm stage kernels — moment frames: integer offsets from the peak voxel, unwrapped
/// by connectivity (pore frames and face frames).
///
/// One part of the stage-kernel set; include `pore_kernels.hpp` (the whole set and its contract).

#ifndef PECLET_PNM_PORE_KERNELS_FRAMES_HPP
#define PECLET_PNM_PORE_KERNELS_FRAMES_HPP

#include "pore_kernels_faces.hpp"

namespace pnm {
namespace kernels {

// ---------------------------------------------------------------------------------------------
// moment frame: integer offsets from the peak voxel, unwrapped by connectivity
// ---------------------------------------------------------------------------------------------
// The per-pore and per-throat moments (pore centroid and gyration, throat centroid, flux and
// area moments) need every cell's / face's INTEGER offset from its pore's peak voxel in one
// periodic image. A min-image about the peak splits any pore or patch that reaches about L/2 from
// it (and no single point can place a patch longer than L/2). The offsets are therefore carried
// by connectivity, one +-1 step per hop, in level-synchronous sweeps (the filmAttachSweep
// pattern): a pore from its peak voxel over its fluid cells (26-neighbour), a patch from the
// faces whose lower-label cell is a fluid cell of an unwrapped lower pore (the pore's own frame,
// so the legs c_t - X_p are taken in one image) over the patch faces (facesAdjacent). A patch
// with no such face starts from its face nearest the peak (min-image distance, then min global
// fid). A check pass then compares every adjacent pair: a component connected to its own
// periodic image (it wraps the box) cannot be unwrapped, is flagged and keeps the old min-image
// frame. A pore whose fluid cells are not all connected to its peak (supplied labels can give a
// label several fluid components) unwraps each further component from its cell nearest the peak
// (min-image distance, then min gid; found for all components at once by a Jacobi min-key
// propagation), flagged. Where the unwrapped
// offset equals the min-image one (everything within L/2 of its peak) the moment arithmetic is
// unchanged. All integer: bitwise across thread counts, backends and decompositions.

/// Frame status bits (per pore and per throat): kFrameWraps = connected to its own periodic image
/// (inconsistent unwrapping): the old min-image frame is used for the whole item. kFrameUnreached
/// = cells (faces) not connected to the start: a pore's further fluid components are each
/// unwrapped from their cell nearest the peak (informational); a patch (connected by
/// construction, so never expected) keeps the old frame. kFrameNearestSeed (throats only,
/// informational): the patch started from its face nearest the peak, not from its lower pore's
/// frame. kFrameOld = the bits for which a throat keeps the old frame.
constexpr int kFrameWraps = 1;
constexpr int kFrameUnreached = 2;
constexpr int kFrameNearestSeed = 4;
constexpr int kFrameOld = kFrameWraps | kFrameUnreached;

/// Packed integer offset triple: three 21-bit fields, each biased by 2^20 (|offset| < 2^20).
constexpr Index kOffBias = Index(1) << 20;
KOKKOS_INLINE_FUNCTION Index packOff(int x, int y, int z) {
  return (Index(x) + kOffBias) | ((Index(y) + kOffBias) << 21) | ((Index(z) + kOffBias) << 42);
}
KOKKOS_INLINE_FUNCTION void unpackOff(Index p, int o[3]) {
  const Index m = (Index(1) << 21) - 1;
  o[0] = int((p & m) - kOffBias);
  o[1] = int(((p >> 21) & m) - kOffBias);
  o[2] = int(((p >> 42) & m) - kOffBias);
}

/// The old frame: integer min-image of a coordinate difference, wrapped to [-n/2, n/2).
KOKKOS_INLINE_FUNCTION int minImageOff(int a, int n) {
  return wrapc(a + n / 2, n) - n / 2;
}

/// Nearest-face seed key of a face (owned cell gx,gy,gz, direction d) about the peak voxel pk:
/// the squared doubled min-image distance of the face centre, then the global fid (< 2^33).
KOKKOS_INLINE_FUNCTION Index frameSeedKey(I3 gc, int d, I3 pk, I3 gn, Index gfid) {
  const int gx = gc.x, gy = gc.y, gz = gc.z;
  const int pkx = pk.x, pky = pk.y, pkz = pk.z;
  const int gnx = gn.x, gny = gn.y, gnz = gn.z;
  const Index ex = 2 * minImageOff(gx - pkx, gnx) + (d == 0);
  const Index ey = 2 * minImageOff(gy - pky, gny) + (d == 1);
  const Index ez = 2 * minImageOff(gz - pkz, gnz) + (d == 2);
  return ((ex * ex + ey * ey + ez * ez) << 33) | gfid;
}
constexpr Index kFrameFidMask = (Index(1) << 33) - 1;

/// Limits of the frame arithmetic, checked by both pipelines before the sweeps.
inline void frameCheckDims(std::array<int, 3> gdims) {
  const Index nf = 3 * Index(gdims[0]) * gdims[1] * gdims[2];
  if (gdims[0] > 16384 || gdims[1] > 16384 || gdims[2] > 16384 || nf >= (Index(1) << 33))
    throw std::runtime_error(
        "network flow: grid " + std::to_string(gdims[0]) + "x" + std::to_string(gdims[1]) + "x" +
        std::to_string(gdims[2]) +
        " exceeds the moment-frame limits (<= 16384 per axis, 3*cells < 2^33)");
}
/// Sweep cap: an offset grows by at most 1 per sweep and must stay below the 2^20 packing bias.
constexpr int kFrameMaxSweeps = 1 << 19;

/// The peak voxel of every pore as integer global coords (one entry per pore): the anchor of the
/// moment frame, of the further-component seeds and of the throat face offsets.
template <class PkView>
struct PeakVoxels {
  PkView x, y, z;
};

/// A moment frame over cells (the pore frame) or owned faces (the face frame): the packed integer
/// offset (packOff) of every item from its anchor, and its hop distance from the frame's start
/// (kFarHop = unreached).
template <class OffView, class DistView>
struct MomentFrame {
  OffView off;
  DistView dist;
};

/// Pore frame init over the owned cells: the peak voxel of pore k (a fluid cell with seg == k+1)
/// starts at offset 0 (pdist 0); every other cell is unreached (kFarHop). Ghost cells of a block
/// must be preset to kFarHop by the caller.
template <class Geo, class SegView, class SdfView, class PkView, class OffView, class DistView>
inline void poreFrameInit(const Exec& space, const Geo& geo, const SegView& seg, const SdfView& sdf,
                          const PeakVoxels<PkView>& pk,
                          const MomentFrame<OffView, DistView>& poreFrame) {
  const Geo g = geo;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  Kokkos::parallel_for(
      "pnm::pore_frame_init", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = seg(ce) - 1;
        int gx, gy, gz;
        g.gcoord(lx, ly, lz, gx, gy, gz);
        const bool start = k >= 0 && sdf(ce) > 0.0f && gx == pkX(k) && gy == pkY(k) && gz == pkZ(k);
        poff(ce) = start ? packOff(0, 0, 0) : Index(0);
        pdist(ce) = start ? 0 : kFarHop;
      });
  space.fence();
}

/// Key of a cell for the further-component seeds: (squared min-image cell offset from the peak)
/// << 33 | gid (gid < 2^33 by frameCheckDims); the minimum over a component is its seed.
KOKKOS_INLINE_FUNCTION Index poreSeedKey(I3 gc, I3 pk, I3 gn, Index gid) {
  const int gx = gc.x, gy = gc.y, gz = gc.z;
  const int pkx = pk.x, pky = pk.y, pkz = pk.z;
  const int gnx = gn.x, gny = gn.y, gnz = gn.z;
  const Index ex = minImageOff(gx - pkx, gnx), ey = minImageOff(gy - pky, gny),
              ez = minImageOff(gz - pkz, gnz);
  return ((ex * ex + ey * ey + ez * ez) << 33) | gid;
}
constexpr Index kNoKey = 0x7fffffffffffffffLL;

/// Further pore components (fluid cells of a pore not connected to its peak), init: `ckey` =
/// poreSeedKey on the owned unreached fluid cells, kNoKey elsewhere (block ghosts: preset kNoKey).
template <class Geo, class SegView, class SdfView, class PkView, class DistView, class KeyField>
inline void poreCompKeyInit(const Exec& space, const Geo& geo, const SegView& seg,
                            const SdfView& sdf, const PeakVoxels<PkView>& pk,
                            std::array<int, 3> gdims, const DistView& pdist, const KeyField& ckey) {
  const Geo g = geo;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  Kokkos::parallel_for(
      "pnm::pore_comp_key_init", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = seg(ce) - 1;
        if (k < 0 || !(sdf(ce) > 0.0f) || pdist(ce) != kFarHop) {
          ckey(ce) = kNoKey;
          return;
        }
        int gx, gy, gz;
        g.gcoord(lx, ly, lz, gx, gy, gz);
        ckey(ce) =
            poreSeedKey({gx, gy, gz}, {pkX(k), pkY(k), pkZ(k)}, {gnx, gny, gnz}, g.gid(lx, ly, lz));
      });
  space.fence();
}

/// Further pore components, one Jacobi min sweep (double-buffered, so the fixpoint and the sweep
/// count are decomposition-independent, as the flood): every owned unreached fluid cell takes the
/// minimum `in` key over itself and its unreached 26-neighbours of the same segment. At the
/// fixpoint every cell holds its component's minimum key.
template <class Geo, class SegView, class SdfView, class DistView, class KeyField, class FlagView>
inline void poreCompKeySweep(const Exec& space, const Geo& geo, const SegView& seg,
                             const SdfView& sdf, const DistView& pdist, const KeyField& in,
                             const KeyField& out, const FlagView& changed) {
  const Geo g = geo;
  Kokkos::parallel_for(
      "pnm::pore_comp_key_sweep", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        Index m = in(ce);
        const int s = seg(ce);
        if (m != kNoKey) {
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const Index e2 = g.cell(lx + dx, ly + dy, lz + dz);
                if (seg(e2) == s && sdf(e2) > 0.0f && pdist(e2) == kFarHop && in(e2) < m)
                  m = in(e2);
              }
          if (m < in(ce))
            changed() = 1;
        }
        out(ce) = m;
      });
  space.fence();
}

/// Further pore components, seeds: the unreached fluid cell whose own key is its component's
/// minimum starts at its min-image offset (pdist 0) and its pore gets kFrameUnreached; the caller
/// sweeps again from k = 1 (no cell of a new component touches a reached cell of its pore, so the
/// level-synchronous sweep stays exact).
template <class Geo, class SegView, class SdfView, class PkView, class OffView, class DistView,
          class KeyField, class StatView>
inline void poreCompSeed(const Exec& space, const Geo& geo, const SegView& seg, const SdfView& sdf,
                         const PeakVoxels<PkView>& pk, std::array<int, 3> gdims,
                         const MomentFrame<OffView, DistView>& poreFrame, const KeyField& ckey,
                         const StatView& pstat) {
  const Geo g = geo;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  Kokkos::parallel_for(
      "pnm::pore_comp_seed", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = seg(ce) - 1;
        if (k < 0 || !(sdf(ce) > 0.0f) || pdist(ce) != kFarHop)
          return;
        int gx, gy, gz;
        g.gcoord(lx, ly, lz, gx, gy, gz);
        if (ckey(ce) !=
            poreSeedKey({gx, gy, gz}, {pkX(k), pkY(k), pkZ(k)}, {gnx, gny, gnz}, g.gid(lx, ly, lz)))
          return;
        poff(ce) = packOff(minImageOff(gx - pkX(k), gnx), minImageOff(gy - pkY(k), gny),
                           minImageOff(gz - pkZ(k), gnz));
        pdist(ce) = 0;
        Kokkos::atomic_or(&pstat(k), kFrameUnreached);
      });
  space.fence();
}

/// Pore frame sweep k: every unreached owned fluid cell of a pore takes the offset of the first
/// (dz, dy, dx order) 26-neighbour of the same segment reached in sweep k - 1, minus the step.
/// In place and race-free (writes only unreached cells, reads only cells at distance k - 1).
template <class Geo, class SegView, class SdfView, class OffView, class DistView, class FlagView>
inline void poreFrameSweep(const Exec& space, const Geo& geo, const SegView& seg,
                           const SdfView& sdf, const MomentFrame<OffView, DistView>& poreFrame,
                           int k, const FlagView& changed) {
  const Geo g = geo;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  const auto prev = typename DistView::non_const_value_type(k - 1);
  Kokkos::parallel_for(
      "pnm::pore_frame_sweep", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int s = seg(ce);
        if (s <= 0 || !(sdf(ce) > 0.0f) || pdist(ce) != kFarHop)
          return;
        for (int dz = -1; dz <= 1; ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const Index e2 = g.cell(lx + dx, ly + dy, lz + dz);
              if (pdist(e2) != prev || seg(e2) != s)
                continue;
              int o[3];
              unpackOff(poff(e2), o);
              poff(ce) = packOff(o[0] - dx, o[1] - dy, o[2] - dz);
              pdist(ce) = k;
              changed() = 1;
              return;
            }
      });
  space.fence();
}

/// Pore frame check: `pstat(k)` |= kFrameUnreached for an unreached fluid cell of pore k (none
/// after the component rounds), and kFrameWraps for two reached adjacent cells whose offsets differ
/// from their step (the pore is connected to its own periodic image).
template <class Geo, class SegView, class SdfView, class OffView, class DistView, class StatView>
inline void poreFrameCheck(const Exec& space, const Geo& geo, const SegView& seg,
                           const SdfView& sdf, const MomentFrame<OffView, DistView>& poreFrame,
                           const StatView& pstat) {
  const Geo g = geo;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  Kokkos::parallel_for(
      "pnm::pore_frame_check", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int s = seg(ce);
        if (s <= 0 || !(sdf(ce) > 0.0f))
          return;
        if (pdist(ce) == kFarHop) {
          Kokkos::atomic_or(&pstat(s - 1), kFrameUnreached);
          return;
        }
        int o[3];
        unpackOff(poff(ce), o);
        for (int dz = -1; dz <= 1; ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const Index e2 = g.cell(lx + dx, ly + dy, lz + dz);
              if (pdist(e2) == kFarHop || seg(e2) != s)
                continue;
              int o2[3];
              unpackOff(poff(e2), o2);
              if (o2[0] != o[0] + dx || o2[1] != o[1] + dy || o2[2] != o[2] + dz) {
                Kokkos::atomic_or(&pstat(s - 1), kFrameWraps);
                return;
              }
            }
      });
  space.fence();
}

/// Pore frame finish (after the global `pstat`): every fluid cell of a wrapping pore and every
/// unreached fluid cell gets its integer min-image offset about the peak (the old frame), so
/// `poff` holds the offset poreVolume sums for every fluid cell of a pore. Owned cells only; runs
/// after faceFrameSeed, which reads only reached cells of non-wrapping pores.
template <class Geo, class SegView, class SdfView, class PkView, class OffView, class DistView,
          class StatView>
inline void poreFrameFinish(const Exec& space, const Geo& geo, const SegView& seg,
                            const SdfView& sdf, const PeakVoxels<PkView>& pk,
                            std::array<int, 3> gdims,
                            const MomentFrame<OffView, DistView>& poreFrame,
                            const StatView& pstat) {
  const Geo g = geo;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  Kokkos::parallel_for(
      "pnm::pore_frame_finish", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = seg(ce) - 1;
        if (k < 0 || !(sdf(ce) > 0.0f))
          return;
        if ((pstat(k) & kFrameWraps) == 0 && pdist(ce) != kFarHop)
          return;
        int gx, gy, gz;
        g.gcoord(lx, ly, lz, gx, gy, gz);
        poff(ce) = packOff(minImageOff(gx - pkX(k), gnx), minImageOff(gy - pkY(k), gny),
                           minImageOff(gz - pkZ(k), gnz));
      });
  space.fence();
}

/// Throat slot of the patch root label rt (-1 when the patch has none).
template <class KeyView, class SlotView>
KOKKOS_INLINE_FUNCTION int throatSlotOf(const KeyView& keyD, Index ntl, const SlotView& slotD,
                                        Index rt) {
  const Index kk = bsearchKey(keyD, ntl, rt);
  return kk >= 0 ? slotD(kk) : -1;
}

/// Seed offset of the +d face of a cell from its lower-label cell lc: lc's pore offset, minus e_d
/// when lc is the +d neighbour nb.
template <class OffView>
KOKKOS_INLINE_FUNCTION Index faceSeedOffset(const OffView& poff, Index lc, Index nb, int d) {
  int po[3];
  unpackOff(poff(lc), po);
  if (lc == nb)
    po[d] -= 1;
  return packOff(po[0], po[1], po[2]);
}

/// Patch frame seeds over the owned throat faces (faceLab >= 0 with a slot). A face whose
/// lower-label cell is a REACHED fluid cell of a non-wrapping lower pore starts
/// at that cell's pore offset (the face offset is the offset of the face's own -side cell c, so
/// minus e_d when the lower cell is the +d neighbour); `hasSeed(slot)` = 1. Every face also
/// offers its nearest-face key (frameSeedKey) to `nearKey(slot)` (atomic min; preset to the max).
/// `foff`/`fdist` are owned-dense face fields (3*o+d); unseeded faces get kFarHop.
template <class Geo, class LabView, class SegView, class SdfView, class FaceLabView, class KeyView,
          class SlotView, class PkView, class OffView, class DistView, class StatView,
          class FOffView, class FDistView, class SeedView, class NearView>
inline void faceFrameSeed(const Exec& space, const Geo& geo, const LabView& flowLab,
                          const SegView& seg, const SdfView& sdf, const FaceLabView& faceLab,
                          const ThroatSlotsView<KeyView, SlotView>& ts,
                          const PeakVoxels<PkView>& pk, std::array<int, 3> gdims,
                          const MomentFrame<OffView, DistView>& poreFrame, const StatView& pstat,
                          const MomentFrame<FOffView, FDistView>& faceFrame,
                          const SeedView& hasSeed, const NearView& nearKey) {
  const Geo g = geo;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const auto poff = poreFrame.off;
  const auto pdist = poreFrame.dist;
  const auto foff = faceFrame.off;
  const auto fdist = faceFrame.dist;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  const Index ntl = Index(nt);
  Kokkos::parallel_for(
      "pnm::face_frame_seed", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index o = g.owned(ix, iy, iz);
        const Index ce = g.cell(lx, ly, lz);
        int gx, gy, gz;
        g.gcoord(lx, ly, lz, gx, gy, gz);
        const Index gid = g.gid(lx, ly, lz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          fdist(f) = kFarHop;
          foff(f) = Index(0);
          const Index rt = faceLab(f);
          if (rt < 0)
            continue;
          const int slot = throatSlotOf(keyD, ntl, slotD, rt);
          if (slot < 0)
            continue;
          const Index nb = g.cell(lx + (d == 0), ly + (d == 1), lz + (d == 2));
          const int a = flowLab(ce), b = flowLab(nb);
          const int lo = a < b ? a : b;
          const int la = lo - 1;
          Kokkos::atomic_min(&nearKey(slot),
                             frameSeedKey({gx, gy, gz}, d, {pkX(la), pkY(la), pkZ(la)},
                                          {gnx, gny, gnz}, 3 * gid + d));
          const Index lc = a == lo ? ce : nb;  // the lower-label cell
          if ((pstat(la) & kFrameWraps) != 0 || seg(lc) != lo || !(sdf(lc) > 0.0f) ||
              pdist(lc) == kFarHop)
            continue;
          foff(f) = faceSeedOffset(poff, lc, nb, d);
          fdist(f) = 0;
          hasSeed(slot) = 1;
        }
      });
  space.fence();
}

/// Nearest-face seeds of the patches without a pore-frame seed (`hasSeed(slot)` == 0, global):
/// the face whose global fid is that of `nearKey(slot)` starts at its min-image offset.
template <class Geo, class LabView, class FaceLabView, class KeyView, class SlotView, class PkView,
          class FOffView, class FDistView, class SeedView, class NearView>
inline void faceFrameSeedNearest(const Exec& space, const Geo& geo, const LabView& flowLab,
                                 const FaceLabView& faceLab,
                                 const ThroatSlotsView<KeyView, SlotView>& ts,
                                 const PeakVoxels<PkView>& pk, std::array<int, 3> gdims,
                                 const MomentFrame<FOffView, FDistView>& faceFrame,
                                 const SeedView& hasSeed, const NearView& nearKey) {
  const Geo g = geo;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const auto foff = faceFrame.off;
  const auto fdist = faceFrame.dist;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  const Index ntl = Index(nt);
  Kokkos::parallel_for(
      "pnm::face_frame_seed_nearest", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index o = g.owned(ix, iy, iz);
        const Index gid = g.gid(lx, ly, lz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          const Index rt = faceLab(f);
          if (rt < 0)
            continue;
          const Index kk = bsearchKey(keyD, ntl, rt);
          const int slot = kk >= 0 ? slotD(kk) : -1;
          if (slot < 0 || hasSeed(slot) != 0 || (nearKey(slot) & kFrameFidMask) != 3 * gid + d)
            continue;
          const int a = flowLab(g.cell(lx, ly, lz));
          const int b = flowLab(g.cell(lx + (d == 0), ly + (d == 1), lz + (d == 2)));
          const int la = (a < b ? a : b) - 1;
          int gx, gy, gz;
          g.gcoord(lx, ly, lz, gx, gy, gz);
          foff(f) = packOff(minImageOff(gx - pkX(la), gnx), minImageOff(gy - pkY(la), gny),
                            minImageOff(gz - pkZ(la), gnz));
          fdist(f) = 0;
        }
      });
  space.fence();
}

/// Patch frame sweep k (the filmAttachSweep pattern): every unreached owned face of a patch takes
/// the offset of the first adjacent face (facesAdjacent, dz/dy/dx/d2 order) of the same patch
/// reached in sweep k - 1, minus the cell step. `nbLab/nbOff/nbDist(e, d)` read the neighbour
/// faces (flat single-rank, per-direction exchanged fields on a block).
template <class Geo, class FaceLabView, class FOffView, class FDistView, class NbLab, class NbOff,
          class NbDist, class FlagView>
inline void faceFrameSweep(const Exec& space, const Geo& geo, const FaceLabView& faceLab,
                           const MomentFrame<FOffView, FDistView>& faceFrame, const NbLab& nbLab,
                           const NbOff& nbOff, const NbDist& nbDist, int k,
                           const FlagView& changed) {
  const Geo g = geo;
  const auto foff = faceFrame.off;
  const auto fdist = faceFrame.dist;
  const Index prev = Index(k - 1);
  Kokkos::parallel_for(
      "pnm::face_frame_sweep", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          const Index lbl = faceLab(f);
          if (lbl < 0 || fdist(f) != kFarHop)
            continue;
          bool done = false;
          for (int dz = -1; dz <= 1 && !done; ++dz)
            for (int dy = -1; dy <= 1 && !done; ++dy)
              for (int dx = -1; dx <= 1 && !done; ++dx) {
                const Index e2 = g.cell(ix + g.g + dx, iy + g.g + dy, iz + g.g + dz);
                for (int d2 = 0; d2 < 3 && !done; ++d2) {
                  if (Index(nbDist(e2, d2)) != prev || nbLab(e2, d2) != lbl ||
                      !facesAdjacent(dx, dy, dz, d, d2))
                    continue;
                  int o2[3];
                  unpackOff(nbOff(e2, d2), o2);
                  foff(f) = packOff(o2[0] - dx, o2[1] - dy, o2[2] - dz);
                  fdist(f) = k;
                  changed() = 1;
                  done = true;
                }
              }
        }
      });
  space.fence();
}

/// Throat slots of the m patch labels s of one face (slot[t] = -1 for a label without one);
/// returns the number of labels with a slot.
template <class KeyView, class SlotView>
KOKKOS_INLINE_FUNCTION int patchSlots(const KeyView& keyD, Index ntl, const SlotView& slotD,
                                      const Index s[kTieCap], int m, int slot[kTieCap]) {
  int ns = 0;
  for (int t = 0; t < m; ++t) {
    const Index kk = bsearchKey(keyD, ntl, s[t]);
    slot[t] = kk >= 0 ? slotD(kk) : -1;
    ns += slot[t] >= 0;
  }
  return ns;
}

/// `tstat(slot)` |= kFrameUnreached for every slotted patch of an unreached face.
template <class StatView>
KOKKOS_INLINE_FUNCTION void markSlotsUnreached(const StatView& tstat, const int slot[kTieCap],
                                               int m) {
  for (int t = 0; t < m; ++t)
    if (slot[t] >= 0)
      Kokkos::atomic_or(&tstat(slot[t]), kFrameUnreached);
}

/// `tstat(slot)` |= kFrameWraps for every slotted patch of a face found to wrap (bad[t]).
template <class StatView>
KOKKOS_INLINE_FUNCTION void markSlotsWrapping(const StatView& tstat, const int slot[kTieCap],
                                              const bool bad[kTieCap], int m) {
  for (int t = 0; t < m; ++t)
    if (bad[t] && slot[t] >= 0)
      Kokkos::atomic_or(&tstat(slot[t]), kFrameWraps);
}

/// bad[t] |= (patch label s[t] is a label of the neighbour face (e2, d2)): its primary label l2 or
/// one of its tie labels `nbTie(e2, d2, j)` (faceFrameCheck, a face off its step).
template <class NbTie>
KOKKOS_INLINE_FUNCTION void markTieMembers(int m, Index l2, const Index s[kTieCap],
                                           const NbTie& nbTie, Index e2, int d2,
                                           bool bad[kTieCap]) {
  for (int t = 0; t < m; ++t) {
    bool member = l2 == s[t];
    for (int j = 0; j < kTieExtra && !member; ++j) {
      const Index lj = nbTie(e2, d2, j);
      if (lj < 0)
        break;
      member = lj == s[t];
    }
    bad[t] = bad[t] || member;
  }
}

/// Patch frame check: `tstat(slot)` |= kFrameUnreached for an unreached face of a patch, and
/// kFrameWraps for two reached adjacent faces of the same patch whose offsets differ from their
/// step (connected to its own periodic image, or seeded from two images of its pore). A film tie
/// face (H.8.3) is a face of every patch in its S_f: its offset (carried in the frame of its
/// primary label) is checked against the adjacent faces of each of those patches, so a patch
/// whose frame disagrees with a shared face keeps the old frame. Faces with |S| = 1 next to faces
/// with |S| = 1 are checked exactly as before the split.
template <class Geo, class FaceLabView, class TieView, class KeyView, class SlotView,
          class FOffView, class FDistView, class NbLab, class NbTie, class NbOff, class NbDist,
          class StatView>
inline void faceFrameCheck(const Exec& space, const Geo& geo,
                           const FaceLabels<FaceLabView, TieView>& fl,
                           const ThroatSlotsView<KeyView, SlotView>& ts,
                           const MomentFrame<FOffView, FDistView>& faceFrame, const NbLab& nbLab,
                           const NbTie& nbTie, const NbOff& nbOff, const NbDist& nbDist,
                           const StatView& tstat) {
  const Geo g = geo;
  const auto faceLab = fl.lab;
  const auto ftie = fl.tie;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const auto foff = faceFrame.off;
  const auto fdist = faceFrame.dist;
  const Index ntl = Index(nt);
  Kokkos::parallel_for(
      "pnm::face_frame_check", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const Index o = g.owned(ix, iy, iz);
        for (int d = 0; d < 3; ++d) {
          const Index f = 3 * o + d;
          Index s[kTieCap];
          const int m = faceLabels(faceLab, ftie, f, s);
          int slot[kTieCap];
          const int ns = patchSlots(keyD, ntl, slotD, s, m, slot);
          if (ns == 0)
            continue;
          if (fdist(f) == kFarHop) {
            markSlotsUnreached(tstat, slot, m);
            continue;
          }
          int of[3];
          unpackOff(foff(f), of);
          bool bad[kTieCap] = {false, false, false, false};
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const Index e2 = g.cell(ix + g.g + dx, iy + g.g + dy, iz + g.g + dz);
                for (int d2 = 0; d2 < 3; ++d2) {
                  if (Index(nbDist(e2, d2)) == Index(kFarHop) || !facesAdjacent(dx, dy, dz, d, d2))
                    continue;
                  const Index l2 = nbLab(e2, d2);
                  if (l2 < 0)
                    continue;
                  int o2[3];
                  unpackOff(nbOff(e2, d2), o2);
                  const bool step =
                      o2[0] == of[0] + dx && o2[1] == of[1] + dy && o2[2] == of[2] + dz;
                  if (step)
                    continue;
                  markTieMembers(m, l2, s, nbTie, e2, d2, bad);
                }
              }
          markSlotsWrapping(tstat, slot, bad, m);
        }
      });
  space.fence();
}

}  // namespace kernels
}  // namespace pnm

#endif  // PECLET_PNM_PORE_KERNELS_FRAMES_HPP
