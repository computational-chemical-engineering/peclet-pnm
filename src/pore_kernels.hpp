/// @file
/// @brief peclet.pnm — the ONE set of stage kernels shared by the single-rank
/// (pore_extraction.hpp) and the distributed (pore_extraction_mpi.hpp) pipelines.
///
/// Every stage kernel is templated on a small GEOMETRY POLICY that maps the owned box a rank
/// iterates over onto the field it reads (the whole periodic grid for a single rank, a
/// ghost-extended block for an MPI rank) and onto GLOBAL voxel ids (the tie-break identity that
/// makes every fixpoint decomposition-independent):
///
///   nx, ny, nz              owned box (the cells this rank iterates over and writes)
///   g                       offset of owned (0,0,0) in field coordinates (0 single-rank, the
///                           ghost width for a block)
///   cell(lx,ly,lz)          field index of FIELD coords (periodic wrap single-rank; plain for a
///                           block — ghosts hold the wrapped neighbours)
///   gid(lx,ly,lz)           global voxel id of field coords (== cell single-rank)
///   gcoord(lx,ly,lz,...)    wrapped global integer coords (the float positions come from these)
///   inOwned(ix,iy,iz)       owned coords inside the owned box? (always single-rank: a periodic
///                           neighbour IS owned; a block routes cross-block adjacency through its
///                           boundary graph instead)
///   owned(ix,iy,iz)         dense owned-box index (== cell single-rank)
///   ownedCoords(o,...)      the inverse of owned()
///   localOf(gid)            field index of a global id or -1 when it has no image in the field
///   cellAtGlobal(gx,gy,gz)  field index of (wrapped) global coords
///
/// `GridGeo` is the single-rank policy (trivial: everything is the grid itself); `BlockGeo` the
/// extended-block policy of the MPI pipeline. The MPI file adds only the halo exchanges, the
/// ownership/merge orchestration and the distributed reductions around these kernels.
///
/// Arithmetic is IDENTICAL between the two instantiations by construction (same expression, same
/// evaluation order) — that is what keeps the multi-rank results bit-exact to single-rank.
///
/// Parts split out by topic so far, in pipeline order (each part includes the one before it; the
/// remaining stages follow below):
///   `pore_kernels_base.hpp`     shared types, geometry policies, device stencil primitives
///   `pore_kernels_segment.hpp`  pore detection, watershed, gradient-path basins, topology
///   `pore_kernels_faces.hpp`    network-flow interface faces and per-patch throats
///   `pore_kernels_frames.hpp`   moment frames (pore and face offsets from the peak voxel)
#ifndef PECLET_PNM_PORE_KERNELS_HPP
#define PECLET_PNM_PORE_KERNELS_HPP

#include "pore_kernels_frames.hpp"  // includes the parts before it

namespace pnm {
namespace kernels {

/// Global unique (patch root, pair key) list -> the throat list ordered by (pair, root fid), the
/// sorted root keys and the (key position -> throat slot) map for the device lookup.
struct ThroatSlots {
  std::vector<std::pair<int, int>> throats;  // (li, lj) per slot
  std::vector<Index> keySorted;              // patch roots, ascending
  std::vector<int> slotOf;                   // keySorted position -> throat slot
};
inline ThroatSlots throatSlots(std::vector<std::pair<Index, Index>> rootPair) {
  std::sort(rootPair.begin(), rootPair.end(),
            [](const std::pair<Index, Index>& x, const std::pair<Index, Index>& y) {
              return x.second != y.second ? x.second < y.second : x.first < y.first;
            });
  ThroatSlots ts;
  std::vector<Index> rootF;
  for (const auto& rp : rootPair) {
    ts.throats.push_back({int(rp.second >> 32), int(rp.second & 0x7fffffff)});
    rootF.push_back(rp.first);
  }
  ts.keySorted = rootF;
  std::sort(ts.keySorted.begin(), ts.keySorted.end());
  ts.slotOf.resize(rootF.size());
  for (std::size_t t = 0; t < rootF.size(); ++t) {
    const auto it = std::lower_bound(ts.keySorted.begin(), ts.keySorted.end(), rootF[t]);
    ts.slotOf[std::size_t(it - ts.keySorted.begin())] = int(t);
  }
  return ts;
}

/// Number of per-throat momentum/energy sums of throatFlux (`ext`, layout [c*nt + slot]):
/// c = 0..2 momentum flux x,y,z; 3 kinetic-energy flux; 4..6 open-area-weighted oriented normal
/// x,y,z; 7 pressure-work flux; the face-position moments about the throat anchor (the LOWER
/// pore's peak voxel; d = the integer-anchored face offset, see throatFlux): 8..10 Σw0·d x,y,z;
/// 11..13 Σw0·d·(u·n) x,y,z; 14..19 Σw0·d_i·d_j in the order xx, xy, xz, yy, yz, zz.
constexpr int kThroatExt = 20;

/// Full velocity vector at the centre of the +d face of field cell (lx,ly,lz) (the shared face
/// with the +d neighbour, where the normal MAC component `un` lives): each tangential component
/// d2 != d is the plain average of the 4 nearest d2-face values — the -d2 and +d2 faces of the
/// cell and of its +d neighbour (u(i,j,k) is the -x face of cell (i,j,k)). Unweighted by
/// openness: a face value is the fluid velocity of its open part. Reaches field offsets up to
/// +1 along two axes, so a g=1 block suffices.
template <class Geo, class FieldView>
KOKKOS_INLINE_FUNCTION void faceVelocity(const Geo& g, const FieldView& u, const FieldView& v,
                                         const FieldView& w, I3 l, int d, double un, double uf[3]) {
  const int lx = l.x, ly = l.y, lz = l.z;
  for (int d2 = 0; d2 < 3; ++d2) {
    if (d2 == d) {
      uf[d2] = un;
      continue;
    }
    const FieldView& f = d2 == 0 ? u : (d2 == 1 ? v : w);
    const int ex = (d2 == 0), ey = (d2 == 1), ez = (d2 == 2);
    const int nx = lx + (d == 0), ny = ly + (d == 1), nz = lz + (d == 2);
    uf[d2] = 0.25 * ((f(g.cell(lx, ly, lz)) + f(g.cell(lx + ex, ly + ey, lz + ez))) +
                     (f(g.cell(nx, ny, nz)) + f(g.cell(nx + ex, ny + ey, nz + ez))));
  }
}

/// Integer-anchored face offset dd of the +d face from the throat anchor (throatFlux, ext 8..19):
/// the face cell's integer offset io plus the in-cell fraction 1/2 along e_d, times the spacing.
KOKKOS_INLINE_FUNCTION void faceAnchorOffset(const int io[3], int d, float sx, float sy, float sz,
                                             double dd[3]) {
  dd[0] = (io[0] + (d == 0 ? 0.5 : 0.0)) * double(sx);
  dd[1] = (io[1] + (d == 1 ? 0.5 : 0.0)) * double(sy);
  dd[2] = (io[2] + (d == 2 ? 0.5 : 0.0)) * double(sz);
}

/// Accumulate over every owned +face where the flow-basin label changes: the openness-weighted
/// MAC flux o·u·A into the per-pore residual (signed) and, for interface faces of a throat patch,
/// into the throat's flow (positive lower -> higher label), open area and area-weighted centroid
/// (relative to the LOWER pore's peak-voxel anchor `anc{X,Y,Z}`, in the periodic image of the
/// integer face offset below — integer-derived, so the image branch is deterministic under FMA
/// wobble; a patch in the old frame (`tstat & kFrameOld`) keeps the float min-image). `ext`
/// (kThroatExt*nt, zeroed) takes, per throat face of open-area weight w0 = o·A and oriented normal
/// n (+-e_d, lower -> higher label): the momentum flux w0·u_vec·(u·n), the kinetic-energy flux
/// w0·½|u_vec|²·(u·n) (u_vec from faceVelocity), w0·n and the pressure-work flux w0·p_f·(u·n), p_f
/// the mean of the two adjacent cell pressures (the periodic p as passed in). Per unit density; Q,
/// A and the centroid sums are accumulated exactly as before the extension (separate views, same
/// expressions).
/// Face-position moments (ext 8..19, the junction-law outputs): the face offset d from the
/// throat anchor is INTEGER-anchored — the face's cell minus the lower pore's peak voxel
/// `pk{X,Y,Z}` (global coords) as unwrapped by connectivity (`foff`, the moment frame; the
/// integer min-image to [-n/2, n/2) per axis when the patch keeps the old frame), plus the
/// in-cell fraction 1/2 along the face normal, times the spacing — so no float image decision
/// enters. `rins` (nt, preset to -inf) takes the max over the throat's faces of
/// ½(sdf_c + sdf_nb), the face's inscribed-radius estimate (order-independent max-reduction).
/// Film ties (H.8.3): a face with label set S_f (faceLab + `ftie`), |S_f| = m, adds q/m and w0/m —
/// hence 1/m of every additive sum above — to each patch of S_f, in the face offset `foff` (its
/// primary label's frame, checked against each patch by faceFrameCheck); `rins` takes the face
/// unweighted in each. Σ weights = 1 per face, so pair totals and the pore residuals are unchanged.
template <class Geo, class LabView, class SdfView, class FieldView, class OpenView,
          class FaceLabView, class TieView, class KeyView, class SlotView, class AncView,
          class PkView, class FOffView, class StatView, class AccView>
inline void throatFlux(const Exec& space, const Geo& geo, const LabView& flowLab,
                       const SdfView& sdf, const MacField<FieldView>& mac,
                       const FaceOpenness<OpenView>& fo, const FaceLabels<FaceLabView, TieView>& fl,
                       const ThroatSlotsView<KeyView, SlotView>& ts, const AncView& ancX,
                       const AncView& ancY, const AncView& ancZ, const PeakVoxels<PkView>& pk,
                       const FOffView& foff, const StatView& tstat, std::array<float, 3> origin,
                       std::array<float, 3> spacing, std::array<int, 3> gdims, const AccView& Q,
                       const AccView& A, const AccView& Cx, const AccView& Cy, const AccView& Cz,
                       const AccView& resid, const AccView& ext, const AccView& rins) {
  const Geo g = geo;
  const auto ox = fo.ox, oy = fo.oy, oz = fo.oz;
  const bool hasOpen = fo.on;
  const auto u = mac.u, v = mac.v, w = mac.w, p = mac.p;
  const auto faceLab = fl.lab;
  const auto ftie = fl.tie;
  const auto keyD = ts.key;
  const auto slotD = ts.slot;
  const std::size_t nt = ts.n;
  const auto pkX = pk.x, pkY = pk.y, pkZ = pk.z;
  const int gnx = gdims[0], gny = gdims[1], gnz = gdims[2];
  const double Ax = double(spacing[1]) * spacing[2], Ay = double(spacing[0]) * spacing[2],
               Az = double(spacing[0]) * spacing[1];
  const std::int64_t ntl = static_cast<std::int64_t>(nt);
  const bool ho = hasOpen;
  const float oxo = origin[0], oyo = origin[1], ozo = origin[2];
  const float sx = spacing[0], sy = spacing[1], sz = spacing[2];
  const double Lx = double(gdims[0]) * sx, Ly = double(gdims[1]) * sy, Lz = double(gdims[2]) * sz;
  Kokkos::parallel_for(
      "pnm::throat_flux", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index o = g.owned(ix, iy, iz);
        const int a = flowLab(g.cell(lx, ly, lz));
        for (int d = 0; d < 3; ++d) {
          const Index nb = g.cell(lx + (d == 0), ly + (d == 1), lz + (d == 2));
          const int b = flowLab(nb);
          if (a == b)
            continue;
          // the shared face is the -d face of the +d neighbour: velocity/openness live there
          const double vel = d == 0 ? u(nb) : (d == 1 ? v(nb) : w(nb));
          const double opn = ho ? (d == 0 ? ox(nb) : (d == 1 ? oy(nb) : oz(nb))) : 1.0;
          const double area = d == 0 ? Ax : (d == 1 ? Ay : Az);
          const double q = opn * vel * area;  // positive = flow from c to the +d neighbour
          if (a > 0)
            Kokkos::atomic_add(&resid(a - 1), q);
          if (b > 0)
            Kokkos::atomic_add(&resid(b - 1), -q);
          // the face's patches (film ties, H.8.3: every patch of S_f, each with weight 1/m; m = 1
          // on every other face, where q / m and w0 / m are q and w0 exactly)
          Index mem[kTieCap];
          const int m = faceLabels(faceLab, ftie, 3 * o + d, mem);
          for (int t = 0; t < m; ++t) {
            const Index k = bsearchKey(keyD, ntl, mem[t]);
            const int slot = k >= 0 ? slotD(k) : -1;
            const int lo = a < b ? a : b;
            if (slot >= 0) {
              const double w0 = opn * area / m;
              const double qs = q / m;
              Kokkos::atomic_add(&Q(slot), a < b ? qs : -qs);
              Kokkos::atomic_add(&A(slot), w0);
              // the face cell's integer offset from the lower pore's peak voxel: unwrapped by
              // connectivity (the moment frame), or the integer min-image when the patch keeps
              // the old frame (wraps the box)
              int gx, gy, gz;
              g.gcoord(lx, ly, lz, gx, gy, gz);
              const int la = lo - 1;
              const bool oldFrame = (tstat(slot) & kFrameOld) != 0;
              int io[3];
              if (oldFrame) {
                io[0] = minImageOff(gx - pkX(la), gnx);
                io[1] = minImageOff(gy - pkY(la), gny);
                io[2] = minImageOff(gz - pkZ(la), gnz);
              } else {
                unpackOff(foff(3 * o + d), io);
              }
              // face center relative to the lower pore's peak voxel center, in the image of the
              // integer offset (old frame: the float min-image)
              double fp[3] = {oxo + (gx + (d == 0 ? 0.5 : 0.0)) * double(sx),
                              oyo + (gy + (d == 1 ? 0.5 : 0.0)) * double(sy),
                              ozo + (gz + (d == 2 ? 0.5 : 0.0)) * double(sz)};
              const double pc[3] = {ancX(lo - 1), ancY(lo - 1), ancZ(lo - 1)};
              const double Lw[3] = {Lx, Ly, Lz};
              const int img[3] = {(gx - pkX(la) - io[0]) / gnx, (gy - pkY(la) - io[1]) / gny,
                                  (gz - pkZ(la) - io[2]) / gnz};
              for (int a2 = 0; a2 < 3; ++a2) {
                double dv = fp[a2] - pc[a2];
                dv -= Lw[a2] * (oldFrame ? Kokkos::round(dv / Lw[a2]) : double(img[a2]));
                fp[a2] = dv;
              }
              Kokkos::atomic_add(&Cx(slot), w0 * fp[0]);
              Kokkos::atomic_add(&Cy(slot), w0 * fp[1]);
              Kokkos::atomic_add(&Cz(slot), w0 * fp[2]);
              // momentum / kinetic-energy flux and the oriented normal (n = s*e_d)
              const double sgn = a < b ? 1.0 : -1.0;
              const double un = sgn * vel;  // u·n
              double uf[3];
              faceVelocity(g, u, v, w, {lx, ly, lz}, d, vel, uf);
              const double wun = w0 * un;
              for (int a2 = 0; a2 < 3; ++a2)
                Kokkos::atomic_add(&ext(a2 * ntl + slot), wun * uf[a2]);
              const double ke = 0.5 * (uf[0] * uf[0] + uf[1] * uf[1] + uf[2] * uf[2]);
              Kokkos::atomic_add(&ext(3 * ntl + slot), wun * ke);
              Kokkos::atomic_add(&ext((4 + d) * ntl + slot), w0 * sgn);
              const double pf = 0.5 * (p(g.cell(lx, ly, lz)) + p(nb));
              Kokkos::atomic_add(&ext(7 * ntl + slot), wun * pf);
              // face-position moments about the anchor, integer-anchored offset (see above)
              double dd[3];
              faceAnchorOffset(io, d, sx, sy, sz, dd);
              for (int a2 = 0; a2 < 3; ++a2) {
                Kokkos::atomic_add(&ext((8 + a2) * ntl + slot), w0 * dd[a2]);
                Kokkos::atomic_add(&ext((11 + a2) * ntl + slot), wun * dd[a2]);
              }
              int c2 = 14;
              for (int a2 = 0; a2 < 3; ++a2)
                for (int b2 = a2; b2 < 3; ++b2)
                  Kokkos::atomic_add(&ext((c2++) * ntl + slot), w0 * dd[a2] * dd[b2]);
              Kokkos::atomic_max(&rins(slot),
                                 0.5 * (double(sdf(g.cell(lx, ly, lz))) + double(sdf(nb))));
            }
          }
        }
      });
  space.fence();
}

/// Number of per-pore volume sums of poreVolume (layout [c*np + k]): c = 0 fluid cell count;
/// 1 sum of p; 2 sum of ½|u_c|²; 3..5 sum of u_c x,y,z; 6..8 sum of the integer cell offset
/// x,y,z from the pore's peak voxel (the moment frame).
constexpr int kPoreVol = 9;

/// Number of per-pore integer second-moment sums of poreVolume (`gyr`): xx, xy, xz, yy, yz, zz.
constexpr int kPoreGyr = 6;

/// Per-pore volume sums over the owned FLUID cells (sdf > 0) of each watershed segment (`seg`,
/// labels 1..np). u_c is the cell-centred velocity, the mean of the cell's two MAC faces per
/// component (reaches field offset +1, g=1 suffices). The centroid offset is the integer offset
/// from the pore's peak voxel (global coords) in the moment frame (`poff` after
/// poreFrameFinish: unwrapped by connectivity, else the integer min-image to [-n/2, n/2)), so it —
/// like the count — is an exact integer sum, independent of the accumulation order. `acc`
/// (kPoreVol*np) must be zeroed. `gyr` (kPoreGyr*np, int64, zeroed) takes the exact integer second
/// moments Σ off_i·off_j of the same offsets, layout [c*np + k] with c = xx, xy, xz, yy, yz, zz.
template <class Geo, class SegView, class SdfView, class FieldView, class OffView, class AccView,
          class GyrView>
inline void poreVolume(const Exec& space, const Geo& geo, const SegView& seg, const SdfView& sdf,
                       const MacField<FieldView>& mac, const OffView& poff, int np,
                       const AccView& acc, const GyrView& gyr) {
  const Geo g = geo;
  const auto u = mac.u, v = mac.v, w = mac.w, p = mac.p;
  const std::int64_t npl = np;
  Kokkos::parallel_for(
      "pnm::pore_volume", ownedRange(space, g), KOKKOS_LAMBDA(int ix, int iy, int iz) {
        const int lx = ix + g.g, ly = iy + g.g, lz = iz + g.g;
        const Index ce = g.cell(lx, ly, lz);
        const int k = seg(ce) - 1;
        if (!(sdf(ce) > 0.0f) || k < 0)
          return;
        const double uc[3] = {0.5 * (u(ce) + u(g.cell(lx + 1, ly, lz))),
                              0.5 * (v(ce) + v(g.cell(lx, ly + 1, lz))),
                              0.5 * (w(ce) + w(g.cell(lx, ly, lz + 1)))};
        int off[3];  // the moment frame (poreFrameFinish has filled the old-frame cells)
        unpackOff(poff(ce), off);
        Kokkos::atomic_add(&acc(k), 1.0);
        Kokkos::atomic_add(&acc(npl + k), double(p(ce)));
        Kokkos::atomic_add(&acc(2 * npl + k),
                           0.5 * (uc[0] * uc[0] + uc[1] * uc[1] + uc[2] * uc[2]));
        for (int a = 0; a < 3; ++a) {
          Kokkos::atomic_add(&acc((3 + a) * npl + k), uc[a]);
          Kokkos::atomic_add(&acc((6 + a) * npl + k), double(off[a]));
        }
        int c = 0;
        for (int a = 0; a < 3; ++a)
          for (int b = a; b < 3; ++b)
            Kokkos::atomic_add(&gyr((c++) * npl + k), std::int64_t(off[a]) * std::int64_t(off[b]));
      });
  space.fence();
}

/// Three host coordinate columns x, y, z held by reference (no copy): the throat centroid sums
/// (Σw0·offset), the pore peak-voxel anchors, or the pore positions.
struct CoordColumns {
  const std::vector<double>& x;
  const std::vector<double>& y;
  const std::vector<double>& z;
};

/// Host finish of the per-throat extras (both pipelines), every vector triple in z-y-x order
/// (3*nt, row t = (z, y, x)) as the binding hands it over: the momentum flux and the
/// open-area-weighted mean oriented normal Σw0·n / Σw0 (NOT normalised: |n| < 1 on a curved
/// patch), and the area-weighted centroid in the image frame of the LOWER pore's peak voxel
/// (anchor + Σw0·offset / Σw0; not wrapped into the box — no float image decision).
/// Junction-law moments, central about the integer-anchored area centroid d̄ = Σw0·d / Σw0
/// (ext 8..10): the flux moment Σw0·(x_f − c_t)(u·n) = Σw0·d·(u·n) − d̄·Q (oriented as Q) and the
/// area moment Σw0·(x_f − c_t)(x_f − c_t)ᵀ = Σw0·d·dᵀ − A·d̄·d̄ᵀ, 6 components zz, zy, zx, yy, yx,
/// xx per throat.
struct ThroatExtras {
  std::vector<double> momentum_flux_zyx, kinetic_energy_flux, normal_zyx, centroid_zyx,
      pressure_work_flux, flux_moment_zyx, area_moment_zyx;
};
/// The xyz-pair storage index (xx, xy, xz, yy, yz, zz) of each zyx output component (zz, zy, zx,
/// yy, yx, xx) of a symmetric tensor.
constexpr int kSymZyxFromXyz[6] = {5, 4, 2, 3, 1, 0};
inline ThroatExtras throatExtras(const std::vector<std::pair<int, int>>& throats,
                                 const std::vector<double>& ext,
                                 const std::vector<double>& throatArea,
                                 const std::vector<double>& throatFlow, const CoordColumns& cen,
                                 const CoordColumns& anchor) {
  const std::vector<double>& Cx = cen.x;
  const std::vector<double>& Cy = cen.y;
  const std::vector<double>& Cz = cen.z;
  const std::vector<double>& ancX = anchor.x;
  const std::vector<double>& ancY = anchor.y;
  const std::vector<double>& ancZ = anchor.z;
  const std::size_t nt = throats.size();
  ThroatExtras te;
  te.momentum_flux_zyx.resize(3 * nt);
  te.kinetic_energy_flux.resize(nt);
  te.normal_zyx.resize(3 * nt);
  te.centroid_zyx.resize(3 * nt);
  te.pressure_work_flux.resize(nt);
  te.flux_moment_zyx.resize(3 * nt);
  te.area_moment_zyx.resize(6 * nt);
  for (std::size_t t = 0; t < nt; ++t) {
    {  // junction-law moments
      const double aw = throatArea[t];
      double db[3];
      for (int a = 0; a < 3; ++a) {
        db[a] = ext[(8 + a) * nt + t] / aw;
        te.flux_moment_zyx[3 * t + 2 - a] = ext[(11 + a) * nt + t] - db[a] * throatFlow[t];
      }
      double sm[6];
      int c = 0;
      for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b, ++c)
          sm[c] = ext[(14 + c) * nt + t] - aw * db[a] * db[b];
      for (int c6 = 0; c6 < 6; ++c6)
        te.area_moment_zyx[6 * t + c6] = sm[kSymZyxFromXyz[c6]];
    }
    const int lo = throats[t].first - 1;
    const double aw = throatArea[t];
    const double c[3] = {ancX[lo] + Cx[t] / aw, ancY[lo] + Cy[t] / aw, ancZ[lo] + Cz[t] / aw};
    for (int a = 0; a < 3; ++a) {  // xyz -> zyx column 2-a
      te.momentum_flux_zyx[3 * t + 2 - a] = ext[a * nt + t];
      te.normal_zyx[3 * t + 2 - a] = ext[(4 + a) * nt + t] / aw;
      te.centroid_zyx[3 * t + 2 - a] = c[a];
    }
    te.kinetic_energy_flux[t] = ext[3 * nt + t];
    te.pressure_work_flux[t] = ext[7 * nt + t];
  }
  return te;
}

/// Host finish of the per-pore volume sums (both pipelines): fluid volume (count * cell volume),
/// volume means of p, ½|u_c|² and u_c (z-y-x), and the volume centroid (peak-voxel anchor + mean
/// integer offset * spacing, i.e. in the pore's own image frame; z-y-x, plus the x/y/z vectors
/// the volume-mean pressure drop takes).
/// `gyration_zyx` (6 per pore: zz, zy, zx, yy, yx, xx) is the second moment of the same cells
/// about the volume centroid, Σ h³ (x_c − X_p)(x_c − X_p)ᵀ = h³·h_i·h_j·(Σ off_i·off_j − n·d̄_i·d̄_j)
/// from the exact integer sums (`gyr`, kPoreGyr*np) — bitwise across decompositions.
struct PoreVolumeStats {
  std::vector<double> volume, mean_pressure, mean_kinetic_energy, mean_velocity_zyx, centroid_zyx,
      gyration_zyx;
  std::vector<double> cx, cy, cz;  // the centroid as separate x/y/z vectors
};
inline PoreVolumeStats poreVolumeStats(const std::vector<double>& acc,
                                       const std::vector<std::int64_t>& gyr, int np,
                                       std::array<float, 3> spacing, const CoordColumns& anchor) {
  const std::vector<double>& ancX = anchor.x;
  const std::vector<double>& ancY = anchor.y;
  const std::vector<double>& ancZ = anchor.z;
  const std::size_t n = std::size_t(np);
  PoreVolumeStats ps;
  ps.volume.resize(n);
  ps.mean_pressure.resize(n);
  ps.mean_kinetic_energy.resize(n);
  ps.mean_velocity_zyx.resize(3 * n);
  ps.centroid_zyx.resize(3 * n);
  ps.gyration_zyx.resize(6 * n);
  ps.cx.resize(n);
  ps.cy.resize(n);
  ps.cz.resize(n);
  const double cellVol = double(spacing[0]) * double(spacing[1]) * double(spacing[2]);
  for (std::size_t k = 0; k < n; ++k) {
    const double cnt = acc[k];  // >= 1: the peak voxel itself is fluid
    ps.volume[k] = cnt * cellVol;
    ps.mean_pressure[k] = acc[n + k] / cnt;
    ps.mean_kinetic_energy[k] = acc[2 * n + k] / cnt;
    const double anc[3] = {ancX[k], ancY[k], ancZ[k]};
    double c[3];
    for (int a = 0; a < 3; ++a) {
      ps.mean_velocity_zyx[3 * k + 2 - a] = acc[(3 + a) * n + k] / cnt;
      c[a] = anc[a] + (acc[(6 + a) * n + k] / cnt) * double(spacing[a]);
      ps.centroid_zyx[3 * k + 2 - a] = c[a];
    }
    ps.cx[k] = c[0];
    ps.cy[k] = c[1];
    ps.cz[k] = c[2];
    double db[3], sm[6];
    for (int a = 0; a < 3; ++a)
      db[a] = acc[(6 + a) * n + k] / cnt;
    int ci = 0;
    for (int a = 0; a < 3; ++a)
      for (int b = a; b < 3; ++b, ++ci)
        sm[ci] = cellVol * (double(spacing[a]) * double(spacing[b])) *
                 (double(gyr[ci * n + k]) - cnt * db[a] * db[b]);
    for (int c6 = 0; c6 < 6; ++c6)
      ps.gyration_zyx[6 * k + c6] = sm[kSymZyxFromXyz[c6]];
  }
  return ps;
}

/// Total-pressure drop per throat: periodic parts + the macroscopic gradient along the throat-
/// anchored two-leg min-image path i -> throat centroid -> j. Every position term cancels except
/// the integer periodic image count k, decided in SNAPPED integer-cell arithmetic (peak-voxel
/// anchors + the bias-rounded throat centroid) so float wobble can never flip the image branch.
/// (A single min-image between the pore centers is ambiguous at exactly half the period.)
/// Position form: pore k sits at (posX, posY, posZ)[k] — any point in the image frame of its
/// peak-voxel anchor (the refined pore centre, or the pore's volume centroid).
/// The integer periodic image count of throat t along axis a, the image decision of
/// throatPressureDrops (shared by throatLegs): snapped-integer cell arithmetic on the peak-voxel
/// anchors of the two pores and the bias-rounded throat centroid offset `ct` (relative to the
/// lower pore's anchor).
inline long long throatImage(double ancI, double ancJ, double ct, double h, int n) {
  const long long Dc = llround((ancJ - ancI) / h) - llround(ct / h + 1e-6);
  return llround(double(Dc) / n);
}

inline std::vector<double> throatPressureDrops(
    const std::vector<std::pair<int, int>>& throats, const CoordColumns& pos,
    const std::vector<double>& porePressure, const std::vector<double>& throatArea,
    const CoordColumns& cen, const CoordColumns& anchor, std::array<float, 3> spacing,
    std::array<int, 3> gdims, std::array<double, 3> grad_p) {
  const std::vector<double>& posX = pos.x;
  const std::vector<double>& posY = pos.y;
  const std::vector<double>& posZ = pos.z;
  const std::vector<double>& Cx = cen.x;
  const std::vector<double>& Cy = cen.y;
  const std::vector<double>& Cz = cen.z;
  const std::vector<double>& ancX = anchor.x;
  const std::vector<double>& ancY = anchor.y;
  const std::vector<double>& ancZ = anchor.z;
  const std::size_t nt = throats.size();
  std::vector<double> dp(nt);
  const double L[3] = {double(gdims[0]) * spacing[0], double(gdims[1]) * spacing[1],
                       double(gdims[2]) * spacing[2]};
  for (std::size_t t = 0; t < nt; ++t) {
    const int li = throats[t].first, lj = throats[t].second;
    const double aw = throatArea[t];
    const double anc[3] = {ancX[li - 1], ancY[li - 1], ancZ[li - 1]};
    const double ancj[3] = {ancX[lj - 1], ancY[lj - 1], ancZ[lj - 1]};
    double macro = 0.0;
    const double pip[3] = {posX[li - 1], posY[li - 1], posZ[li - 1]};
    const double pjp[3] = {posX[lj - 1], posY[lj - 1], posZ[lj - 1]};
    for (int a = 0; a < 3; ++a) {
      const double ct = (Cx[t] * (a == 0) + Cy[t] * (a == 1) + Cz[t] * (a == 2)) / aw;
      const long long k = throatImage(anc[a], ancj[a], ct, double(spacing[a]), gdims[a]);
      macro += grad_p[a] * ((pjp[a] - pip[a]) - L[a] * double(k));
    }
    dp[t] = (porePressure[li - 1] - porePressure[lj - 1]) - macro;
  }
  return dp;
}

/// The junction-law legs (6 per throat, [t][end][z, y, x]): end 0 = c_t − X_a in the image frame
/// of the lower pore a, end 1 = c_t − X_b in the frame of b, with c_t the integer-anchored area
/// centroid (anchor_a + Σw0·d / Σw0, ext 8..10) and X the pore positions `pos` (the volume
/// centroids). The image of b is decided exactly as in throatPressureDrops (throatImage), so
/// leg0 − leg1 = (X_b − X_a) − L·k is that function's drive leg with the same positions.
inline std::vector<double> throatLegs(const std::vector<std::pair<int, int>>& throats,
                                      const CoordColumns& pos, const std::vector<double>& ext,
                                      const std::vector<double>& throatArea,
                                      const CoordColumns& cen, const CoordColumns& anchor,
                                      std::array<float, 3> spacing, std::array<int, 3> gdims) {
  const std::vector<double>& posX = pos.x;
  const std::vector<double>& posY = pos.y;
  const std::vector<double>& posZ = pos.z;
  const std::vector<double>& Cx = cen.x;
  const std::vector<double>& Cy = cen.y;
  const std::vector<double>& Cz = cen.z;
  const std::vector<double>& ancX = anchor.x;
  const std::vector<double>& ancY = anchor.y;
  const std::vector<double>& ancZ = anchor.z;
  const std::size_t nt = throats.size();
  std::vector<double> legs(6 * nt);
  const double L[3] = {double(gdims[0]) * spacing[0], double(gdims[1]) * spacing[1],
                       double(gdims[2]) * spacing[2]};
  for (std::size_t t = 0; t < nt; ++t) {
    const int li = throats[t].first, lj = throats[t].second;
    const double aw = throatArea[t];
    const double anc[3] = {ancX[li - 1], ancY[li - 1], ancZ[li - 1]};
    const double ancj[3] = {ancX[lj - 1], ancY[lj - 1], ancZ[lj - 1]};
    const double pip[3] = {posX[li - 1], posY[li - 1], posZ[li - 1]};
    const double pjp[3] = {posX[lj - 1], posY[lj - 1], posZ[lj - 1]};
    for (int a = 0; a < 3; ++a) {
      const double ct = (Cx[t] * (a == 0) + Cy[t] * (a == 1) + Cz[t] * (a == 2)) / aw;
      const long long k = throatImage(anc[a], ancj[a], ct, double(spacing[a]), gdims[a]);
      const double c = anc[a] + ext[(8 + a) * nt + t] / aw;
      legs[6 * t + 2 - a] = c - pip[a];
      legs[6 * t + 3 + 2 - a] = (c + L[a] * double(k)) - pjp[a];
    }
  }
  return legs;
}

/// Pore-centre form (the `throat_dp` output): positions = the refined pore centres.
inline std::vector<double> throatPressureDrops(
    const std::vector<std::pair<int, int>>& throats, const std::vector<Pore>& pores,
    const std::vector<double>& porePressure, const std::vector<double>& throatArea,
    const CoordColumns& cen, const CoordColumns& anchor, std::array<float, 3> spacing,
    std::array<int, 3> gdims, std::array<double, 3> grad_p) {
  std::vector<double> px(pores.size()), py(pores.size()), pz(pores.size());
  for (std::size_t k = 0; k < pores.size(); ++k) {
    px[k] = double(pores[k].x);
    py[k] = double(pores[k].y);
    pz[k] = double(pores[k].z);
  }
  return throatPressureDrops(throats, CoordColumns{px, py, pz}, porePressure, throatArea, cen,
                             anchor, spacing, gdims, grad_p);
}

}  // namespace kernels
}  // namespace pnm

#endif  // PECLET_PNM_PORE_KERNELS_HPP
