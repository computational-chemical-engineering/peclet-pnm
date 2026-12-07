/// @file
/// @brief peclet.pnm stage kernels — shared types, the geometry policies (`GridGeo`, `BlockGeo`)
/// and the device stencil primitives of the stage kernels.
///
/// One part of the stage-kernel set; include `pore_kernels.hpp` (the whole set and its contract).

#ifndef PECLET_PNM_PORE_KERNELS_BASE_HPP
#define PECLET_PNM_PORE_KERNELS_BASE_HPP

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

}  // namespace kernels
}  // namespace pnm

#endif  // PECLET_PNM_PORE_KERNELS_BASE_HPP
