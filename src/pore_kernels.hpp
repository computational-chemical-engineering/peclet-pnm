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
#ifndef PECLET_PNM_PORE_KERNELS_HPP
#define PECLET_PNM_PORE_KERNELS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pnm {

struct Pore {
  float x, y, z, radius;
};
struct I3 {
  int x, y, z;
};

using Exec = Kokkos::DefaultExecutionSpace;
using Mem = Exec::memory_space;
/// Global voxel / face id (== peclet::core::Index; asserted where core is included).
using Index = std::int64_t;

/// Bulk host->device upload of a whole std::vector via one deep_copy over an unmanaged host view.
/// `d` must already be sized to `h`.
template <class T>
inline void uploadVec(const std::vector<T>& h, const Kokkos::View<T*, Mem>& d) {
  if (h.empty())
    return;
  Kokkos::deep_copy(
      d, Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
             h.data(), h.size()));
}

/// Download the first `count` elements of a device view into a fresh std::vector via one
/// deep_copy — only moves what is used.
template <class V>
inline std::vector<typename V::value_type> downloadN(const V& d, std::size_t count) {
  std::vector<typename V::value_type> out(count);
  if (count)
    Kokkos::deep_copy(Kokkos::View<typename V::value_type*, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(out.data(), count),
                      Kokkos::subview(d, Kokkos::make_pair(std::size_t(0), count)));
  return out;
}

/// Read a device scalar (the `changed` / counter flags) back to the host.
template <class V>
inline typename V::value_type readScalar(const V& d) {
  auto h = Kokkos::create_mirror_view(d);
  Kokkos::deep_copy(h, d);
  return h();
}

KOKKOS_INLINE_FUNCTION int get_idx(int x, int y, int z, I3 res) {
  x = (x % res.x + res.x) % res.x;
  y = (y % res.y + res.y) % res.y;
  z = (z % res.z + res.z) % res.z;
  return z * res.y * res.x + y * res.x + x;
}

KOKKOS_INLINE_FUNCTION int wrapc(int a, int n) {
  const int r = a % n;
  return r < 0 ? r + n : r;
}

/// Single-rank geometry policy: the field IS the whole periodic grid, owned == field coords,
/// gid == index. All members plain ints so the POD captures by value into lambdas.
struct GridGeo {
  int nx, ny, nz;
  int g;  // 0

  static GridGeo of(I3 res) { return GridGeo{res.x, res.y, res.z, 0}; }
  KOKKOS_INLINE_FUNCTION Index cell(int lx, int ly, int lz) const {
    return (Index(wrapc(lz, nz)) * ny + wrapc(ly, ny)) * nx + wrapc(lx, nx);
  }
  KOKKOS_INLINE_FUNCTION Index gid(int lx, int ly, int lz) const { return cell(lx, ly, lz); }
  KOKKOS_INLINE_FUNCTION void gcoord(int lx, int ly, int lz, int& gx, int& gy, int& gz) const {
    gx = wrapc(lx, nx);
    gy = wrapc(ly, ny);
    gz = wrapc(lz, nz);
  }
  KOKKOS_INLINE_FUNCTION bool inOwned(int, int, int) const { return true; }
  KOKKOS_INLINE_FUNCTION Index owned(int ix, int iy, int iz) const { return cell(ix, iy, iz); }
  KOKKOS_INLINE_FUNCTION void ownedCoords(Index o, int& ix, int& iy, int& iz) const {
    ix = int(o % nx);
    iy = int((o / nx) % ny);
    iz = int(o / (Index(nx) * ny));
  }
  KOKKOS_INLINE_FUNCTION Index localOf(Index gid) const { return gid; }
  KOKKOS_INLINE_FUNCTION Index cellAtGlobal(int gx, int gy, int gz) const {
    return cell(gx, gy, gz);
  }
  std::size_t numOwned() const { return std::size_t(nx) * ny * nz; }
};

/// Extended-block geometry policy (the MPI pipeline): ghost-inclusive local box <-> global
/// periodic grid.
struct BlockGeo {
  int ex, ey, ez;     // extended sizes (inner + 2g)
  int ox, oy, oz;     // global origin of the extended box (originInclGhost; may be negative)
  int nx, ny, nz;     // inner (owned) sizes
  int gnx, gny, gnz;  // global dims
  int g;              // ghost width

  static KOKKOS_INLINE_FUNCTION int wrapc(int a, int n) { return pnm::wrapc(a, n); }
  KOKKOS_INLINE_FUNCTION Index lidx(int lx, int ly, int lz) const {
    return (Index(lz) * ey + ly) * ex + lx;
  }
  KOKKOS_INLINE_FUNCTION Index cell(int lx, int ly, int lz) const { return lidx(lx, ly, lz); }
  /// gid of the (periodically wrapped) global cell under extended-local coords.
  KOKKOS_INLINE_FUNCTION Index gidAt(int lx, int ly, int lz) const {
    const int gx = wrapc(ox + lx, gnx), gy = wrapc(oy + ly, gny), gz = wrapc(oz + lz, gnz);
    return (Index(gz) * gny + gy) * gnx + gx;
  }
  KOKKOS_INLINE_FUNCTION Index gid(int lx, int ly, int lz) const { return gidAt(lx, ly, lz); }
  KOKKOS_INLINE_FUNCTION void gcoord(int lx, int ly, int lz, int& gx, int& gy, int& gz) const {
    gx = wrapc(ox + lx, gnx);
    gy = wrapc(oy + ly, gny);
    gz = wrapc(oz + lz, gnz);
  }
  KOKKOS_INLINE_FUNCTION bool inOwned(int ix, int iy, int iz) const {
    return ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz;
  }
  KOKKOS_INLINE_FUNCTION Index owned(int ix, int iy, int iz) const {
    return (Index(iz) * ny + iy) * nx + ix;
  }
  KOKKOS_INLINE_FUNCTION void ownedCoords(Index o, int& ix, int& iy, int& iz) const {
    ix = int(o % nx);
    iy = int((o / nx) % ny);
    iz = int(o / (Index(nx) * ny));
  }
  /// gid -> extended-local linear index if the cell has an image in this extended box, else -1.
  /// (All images of a cell carry identical values after an exchange — selfCopy covers periodic
  /// self-images — so any image is good for reading.)
  KOKKOS_INLINE_FUNCTION Index localOf(Index gid) const {
    const int gx = int(gid % gnx);
    const Index t = gid / gnx;
    const int gy = int(t % gny), gz = int(t / gny);
    const int lx = wrapc(gx - ox, gnx);
    if (lx >= ex)
      return Index(-1);
    const int ly = wrapc(gy - oy, gny);
    if (ly >= ey)
      return Index(-1);
    const int lz = wrapc(gz - oz, gnz);
    if (lz >= ez)
      return Index(-1);
    return lidx(lx, ly, lz);
  }
  KOKKOS_INLINE_FUNCTION Index cellAtGlobal(int gx, int gy, int gz) const {
    return localOf((Index(wrapc(gz, gnz)) * gny + wrapc(gy, gny)) * gnx + wrapc(gx, gnx));
  }
  /// Is the owned cell within one cell of a block face (the only cells that can see a ghost)?
  KOKKOS_INLINE_FUNCTION bool onSurface(int ix, int iy, int iz) const {
    return !(ix > 0 && ix < nx - 1 && iy > 0 && iy < ny - 1 && iz > 0 && iz < nz - 1);
  }
  std::size_t numOwned() const { return std::size_t(nx) * ny * nz; }
  std::size_t numExt() const { return std::size_t(ex) * ey * ez; }
};

namespace kernels {

using MD3 = Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>;
using R1 = Kokkos::RangePolicy<Exec>;

/// The owned box of a geometry as an MDRange policy.
template <class Geo>
inline MD3 ownedRange(const Exec& space, const Geo& geo) {
  return MD3(space, {0, 0, 0}, {geo.nx, geo.ny, geo.nz});
}

/// Film-face sentinel of the per-patch throat labelling: "interface face awaiting attachment".
constexpr Index kSent = 0x7ffffffffffffffeLL;

// ---------------------------------------------------------------------------------------------
// device stencil primitives
// ---------------------------------------------------------------------------------------------

/// Local SDF maximum under the global (sdf, gid) lexicographic order (26-neighbourhood).
template <class Geo, class SdfView>
KOKKOS_INLINE_FUNCTION bool isPeak(const Geo& g, const SdfView& sdf, I3 l, float cv, Index cgid) {
  const int lx = l.x, ly = l.y, lz = l.z;
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0 && dz == 0)
          continue;
        const float nv = sdf(g.cell(lx + dx, ly + dy, lz + dz));
        const Index ngid = g.gid(lx + dx, ly + dy, lz + dz);
        if (nv > cv || (nv == cv && ngid > cgid))
          return false;
      }
  return true;
}

/// The pore record at a peak: sub-voxel position by the SDF^2-weighted centroid of the 3^3
/// neighbourhood (positive part only), in global (wrapped) integer coords, radius = sdf there.
template <class Geo, class SdfView>
KOKKOS_INLINE_FUNCTION Pore poreAt(const Geo& g, const SdfView& sdf, I3 l, float ox, float oy,
                                   float oz, float sx, float sy, float sz) {
  const int lx = l.x, ly = l.y, lz = l.z;
  float sw = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        const float v = sdf(g.cell(lx + dx, ly + dy, lz + dz));
        float w = v > 0.0f ? v : 0.0f;
        w = w * w;
        sw += w;
        px += dx * w;
        py += dy * w;
        pz += dz * w;
      }
  float fx = 0, fy = 0, fz = 0;
  if (sw > 1e-6f) {
    fx = px / sw;
    fy = py / sw;
    fz = pz / sw;
  }
  int gx, gy, gz;
  g.gcoord(lx, ly, lz, gx, gy, gz);
  return Pore{ox + (gx + fx) * sx, oy + (gy + fy) * sy, oz + (gz + fz) * sz,
              sdf(g.cell(lx, ly, lz))};
}

/// Steepest 26-neighbour under the (sdf, gid) lexicographic order: ascent (pores) or descent
/// (solids); returns the neighbour's gid, or `cgid` itself at a peak. Ties on value go to the
/// larger gid.
template <class Geo, class SdfView>
KOKKOS_INLINE_FUNCTION Index steepest(const Geo& g, const SdfView& sdf, I3 l, Index cgid,
                                      bool ascent) {
  const int lx = l.x, ly = l.y, lz = l.z;
  Index best = cgid;
  float bv = sdf(g.cell(lx, ly, lz));
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0 && dz == 0)
          continue;
        const Index ni = g.gid(lx + dx, ly + dy, lz + dz);
        const float nv = sdf(g.cell(lx + dx, ly + dy, lz + dz));
        if (ascent) {
          if (nv > bv) {
            bv = nv;
            best = ni;
          } else if (nv == bv && ni > best)
            best = ni;
        } else {
          if (nv < bv) {
            bv = nv;
            best = ni;
          } else if (nv == bv && ni > best)
            best = ni;
        }
      }
  return best;
}

/// Trilinear interpolation of a cell-centered periodic field at grid position gp (in cells).
template <class Geo, class FieldView>
KOKKOS_INLINE_FUNCTION double trilinear(const Geo& g, const FieldView& p, const double gp[3]) {
  int b[3];
  double f[3];
  for (int a = 0; a < 3; ++a) {
    const double fl = Kokkos::floor(gp[a]);
    b[a] = static_cast<int>(fl);
    f[a] = gp[a] - fl;
  }
  double acc = 0.0;
  for (int dz = 0; dz < 2; ++dz)
    for (int dy = 0; dy < 2; ++dy)
      for (int dx = 0; dx < 2; ++dx) {
        const double wt =
            (dx ? f[0] : 1.0 - f[0]) * (dy ? f[1] : 1.0 - f[1]) * (dz ? f[2] : 1.0 - f[2]);
        acc += wt * p(g.cellAtGlobal(b[0] + dx, b[1] + dy, b[2] + dz));
      }
  return acc;
}

/// Face adjacency of the per-patch throat CCL: two faces (cell offset (dx,dy,dz), directions
/// d and d2) connect when their doubled center offset satisfies |2*dc + e_d2 - e_d|^2 <= 8 — a
/// generous edge/corner adjacency in pure integer arithmetic (periodic-safe, decomposition-
/// independent).
KOKKOS_INLINE_FUNCTION bool facesAdjacent(int dx, int dy, int dz, int d, int d2) {
  const int Dx = 2 * dx + (d2 == 0) - (d == 0);
  const int Dy = 2 * dy + (d2 == 1) - (d == 1);
  const int Dz = 2 * dz + (d2 == 2) - (d == 2);
  return Dx * Dx + Dy * Dy + Dz * Dz <= 8;
}

/// Device binary search over a sorted key view; returns the position or -1.
template <class KeyView>
KOKKOS_INLINE_FUNCTION Index bsearchKey(const KeyView& keys, Index nkeys,
                                        typename KeyView::non_const_value_type key) {
  Index lo = 0, hi = nkeys - 1;
  while (lo <= hi) {
    const Index mid = lo + (hi - lo) / 2;
    const auto k = keys(mid);
    if (k == key)
      return mid;
    if (k < key)
      lo = mid + 1;
    else
      hi = mid - 1;
  }
  return Index(-1);
}

/// Per-face field accessors for the film-attachment sweep: label / pair key of face (cell e, d).
/// Flat: one 3*n array indexed 3*e+d (single-rank); Split: one field per direction (the MPI
/// pipeline exchanges each direction as its own extended field).
template <class V>
struct FlatFaces {
  V v;
  KOKKOS_INLINE_FUNCTION Index operator()(Index e, int d) const { return v(3 * e + d); }
};
template <class V>
struct SplitFaces {
  V v0, v1, v2;
  KOKKOS_INLINE_FUNCTION Index operator()(Index e, int d) const {
    return d == 0 ? v0(e) : (d == 1 ? v1(e) : v2(e));
  }
};

/// Film ties: a film face at equal hop distance from several core patches
/// of its pair belongs to all of them, each with weight 1/m. Its label set S_f (ascending, at most
/// kTieCap labels) is stored as the primary label faceLab (= the smallest, the G.6.3 label) plus
/// kTieExtra further labels per face in `ftie` (kTieExtra*f + j, ascending, -1 = unused).
constexpr int kTieCap = 4;
constexpr int kTieExtra = kTieCap - 1;

/// Tie-label accessors of face (cell e, d), extra label j: Flat = one kTieExtra*3*n array
/// (single-rank); Split = one field per (direction, j) (exchanged as extended fields on a block).
template <class V>
struct FlatTies {
  V v;
  KOKKOS_INLINE_FUNCTION Index operator()(Index e, int d, int j) const {
    return v(kTieExtra * (3 * e + d) + j);
  }
};
template <class V>
struct SplitTies {
  V v[3 * kTieExtra];
  KOKKOS_INLINE_FUNCTION Index operator()(Index e, int d, int j) const {
    return v[kTieExtra * d + j](e);
  }
};

/// Insert label l into the ascending set s[0..m) (no duplicates). A new label beyond kTieCap sets
/// `over` (capacity overflow: the caller fails the run, never truncates).
KOKKOS_INLINE_FUNCTION void tieInsert(Index s[kTieCap], int& m, Index l, bool& over) {
  int i = 0;
  while (i < m && s[i] < l)
    ++i;
  if (i < m && s[i] == l)
    return;
  if (m == kTieCap) {
    over = true;
    return;
  }
  for (int j = m; j > i; --j)
    s[j] = s[j - 1];
  s[i] = l;
  ++m;
}

/// Capacity overflow (H.8.3: |S_f| > kTieCap fails the run with the face list, never truncates):
/// at most kTieOverList global fids are listed.
constexpr int kTieOverList = 64;
inline std::string tieOverflowMessage(long long n, const std::vector<Index>& fids) {
  std::string m = "network flow: " + std::to_string(n) +
                  " film face(s) at equal hop distance from more than " + std::to_string(kTieCap) +
                  " core patches of their pair (film-tie capacity); face ids "
                  "3*cell+d:";
  for (Index f : fids)
    m += " " + std::to_string(f);
  if (n > (long long)fids.size())
    m += " ...";
  return m;
}

/// The label set of owned face f: s[0] = faceLab(f), then its tie labels; returns |S_f| (0 for a
/// face without a label).
template <class LabView, class TieView>
KOKKOS_INLINE_FUNCTION int faceLabels(const LabView& faceLab, const TieView& ftie, Index f,
                                      Index s[kTieCap]) {
  s[0] = faceLab(f);
  if (s[0] < 0)
    return 0;
  int m = 1;
  for (int j = 0; j < kTieExtra; ++j) {
    const Index l = ftie(kTieExtra * f + j);
    if (l < 0)
      break;
    s[m++] = l;
  }
  return m;
}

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
                  L rm = L(f);
                  while (rm != parent(rm))
                    rm = parent(rm);
                  L rn = L(f2);
                  while (rn != parent(rn))
                    rn = parent(rn);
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
              }
          markSlotsWrapping(tstat, slot, bad, m);
        }
      });
  space.fence();
}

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
