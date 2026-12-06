#ifndef PECLET_PNM_MORSE_PARTITION_HPP
#define PECLET_PNM_MORSE_PARTITION_HPP
/// Morse route: the device pieces of the
/// partition -- IDENT pass 2 and its fallback rungs (the S set at a rung, sort-unique of S by a
/// 64-bit hash then exact compare, the per-start key match within rho_id) -- and the completion
/// (P4, flood_seg.flood transcribed: band-ordered Jacobi sweeps under the (f, gid) order).
/// Included only by src/morse/stages.cpp (no contraction); the host bookkeeping (4-subsets, the
/// memo, key tables, representatives) lives there.

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "ascent.hpp"
#include "leaf.hpp"

namespace pnm::morse {

/// morse_asc.RUNGS = (1e-6, 1e-5, 1e-4, 1e-3): rung 0 is pass 2 on the pass-1 S, rungs 1..3 the
/// fallback passes of Ident.full; after rung 3 a start is UNRESOLVED (notmax), rung index 4.
inline constexpr int kRungs = 4;
KOKKOS_INLINE_FUNCTION Real rungDelta(int r) {
  return r == 0 ? 1e-6 : (r == 1 ? 1e-5 : (r == 2 ? 1e-4 : 1e-3));
}

/// Ident.S_at(y, delta_rel): f = phi over the coarse list at y (eval_point), the leaf images with
/// d <= f + delta_rel max(f, h_min), the kSCap smallest d if more (stable on (d, canonical)),
/// returned in canonical order (ids order canonically). nS = the count before the keep-10 rule.
template <class SD>
KOKKOS_INLINE_FUNCTION int sAt(const SD& s, const Real* y, Real deltaRel, std::uint64_t* S,
                               int& nS) {
  const Real f = phiCoarse(s, y);
  const Real dl = deltaRel * pyMax(f, s.h_min);
  const Real thrS = f + dl;
  int kept = 0;
  nS = 0;
  Real tD[kSCap];
  std::uint64_t tI[kSCap];
  forEachCoarse(s, y, [&](std::uint64_t id, Real d, const Real*) {
    if (!(d <= thrS))
      return;
    nS += 1;
    keepSmallest(tD, tI, kept, id, d);
  });
  canonicalS(tI, kept, S);
  return kept;
}

/// 64-bit hash of an S set (kept ids, canonical order). Only an accelerator of the sort-unique:
/// groups are decided by exact compare (SOrder), so a collision cannot merge two S.
KOKKOS_INLINE_FUNCTION std::uint64_t sHash(const std::uint64_t* S, int kept) {
  std::uint64_t h = 0x9E3779B97F4A7C15ull ^ std::uint64_t(kept);
  for (int a = 0; a < kept; ++a)
    h ^= S[a] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 27;
  h *= 0x94D049BB133111EBull;
  h ^= h >> 31;
  return h;
}

/// Strict order on start indices: (hash, |S|, S lexicographic, index). Equal S are adjacent after
/// the sort whatever the hash does; the index makes the order total (deterministic).
template <class MemSpace>
struct SOrder {
  Kokkos::View<const std::uint64_t*, MemSpace> H;
  Kokkos::View<const std::uint64_t* [kSCap], MemSpace> S;
  Kokkos::View<const int*, MemSpace> K;
  KOKKOS_INLINE_FUNCTION bool sameS(long a, long b) const {
    if (K(a) != K(b))
      return false;
    for (int e = 0; e < K(a); ++e)
      if (S(a, e) != S(b, e))
        return false;
    return true;
  }
  KOKKOS_INLINE_FUNCTION bool operator()(long a, long b) const {
    if (H(a) != H(b))
      return H(a) < H(b);
    if (K(a) != K(b))
      return K(a) < K(b);
    for (int e = 0; e < K(a); ++e)
      if (S(a, e) != S(b, e))
        return S(a, e) < S(b, e);
    return a < b;
  }
};

// ------------------------------------------------------------------ completion (P4, M.1.4)

/// flood_seg.order_keys: the (f, gid) lexicographic order of float32 f as one uint64,
/// orderable_bits(f + 0.0f) << 32 | gid (-0.0 == +0.0, as a float compare).
KOKKOS_INLINE_FUNCTION std::uint64_t orderKey(float f, std::uint64_t gid) {
  const float g = f + 0.0f;
  std::uint32_t b;
  static_assert(sizeof(b) == sizeof(g));
  b = Kokkos::bit_cast<std::uint32_t>(g);
  const std::uint32_t k32 = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (std::uint64_t(k32) << 32) | gid;
}

/// Extended-block geometry of the completion (g = 1 ghost ring, x fastest), the layout of core's
/// GridHalo and pnm's BlockGeo: ext index (lz ey + ly) ex + lx, owned cell (ix, iy, iz) at
/// (ix + 1, iy + 1, iz + 1); o* = the global index of ext cell 0 (block origin - 1).
struct CompletionGeo {
  int ex = 0, ey = 0, ez = 0;
  int ox = 0, oy = 0, oz = 0;
  int nx = 0, ny = 0, nz = 0;
  int gnx = 0, gny = 0, gnz = 0;
  KOKKOS_INLINE_FUNCTION long ext(int lx, int ly, int lz) const {
    return (long(lz) * ey + ly) * ex + lx;
  }
  KOKKOS_INLINE_FUNCTION static int wrap(int a, int n) {
    const int r = a % n;
    return r < 0 ? r + n : r;
  }
  KOKKOS_INLINE_FUNCTION std::uint64_t gid(int lx, int ly, int lz) const {
    const int gx = wrap(ox + lx, gnx), gy = wrap(oy + ly, gny), gz = wrap(oz + lz, gnz);
    return (std::uint64_t(gz) * std::uint64_t(gny) + std::uint64_t(gy)) * std::uint64_t(gnx) +
           std::uint64_t(gx);
  }
};

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_PARTITION_HPP
