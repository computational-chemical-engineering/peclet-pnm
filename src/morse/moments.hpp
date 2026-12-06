#ifndef PECLET_PNM_MORSE_MOMENTS_HPP
#define PECLET_PNM_MORSE_MOMENTS_HPP
/// Morse route P11:
/// the device pieces of the sub-voxel pore moments, transcribed from the frozen oracle
/// (raw/snap_x3 morse_net3.moments, nsub = 2). A cell is whole iff |phi(centre)| >= (sqrt(3)/2)
/// h_max and no 26-neighbour (periodic) carries another merged label; a whole fluid cell is a
/// point mass h_x h_y h_z at its centre. A non-whole cell has 2^3 sub-points centre + g h, g in
/// {-1/4, 1/4}^3 in numpy's order (x fastest), fluid iff phi > 0, mass h_x h_y h_z / 8; in a
/// label-boundary cell each fluid sub-point is labelled by IDENT(ASC(.)) (the caller), else by the
/// cell's label. Label 0 is never accumulated. Per merged pore p the volume is exact:
/// integer counts n_w (whole fluid cells) and n_s (fluid sub-points) by integer
/// atomics, V = hv n_w + (hv / 8) n_s after the Allreduce; S1 = sum v r and S2_ij = sum (v r_i) r_j
/// (i >= j) with r = mi(x - X_p), mi(v) = v - L rint(v / L) (round half to even), by float
/// atomics. Included only by src/morse/stages.cpp (no contraction).

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "leaf.hpp"
#include "partition.hpp"
#include "stages.hpp"  // kMomSums

namespace pnm::morse {

inline constexpr int kMomSub = 8;  ///< nsub^3, nsub = 2 (ruling X1)

/// The grid of P11 on this rank's block: geometry with the g = 1 halo, cell size, the whole-cell
/// threshold, the masses and the sub-point offsets (x fastest).
struct MomentsGeo {
  CompletionGeo g;
  Real corner[3] = {0, 0, 0}, h[3] = {0, 0, 0}, L[3] = {0, 0, 0};
  Real thr = 0;  ///< np.sqrt(3) / 2 * h.max()
  Real hv = 0;   ///< np.prod(h): (h_x h_y) h_z
  Real hv8 = 0;  ///< hv / len(off)
  Real off[kMomSub][3] = {};

  /// morse_route.grid_centres: corner + (i + 0.5) h, global indices.
  KOKKOS_INLINE_FUNCTION void centre(long gx, long gy, long gz, Real* c) const {
    c[0] = corner[0] + (Real(gx) + 0.5) * h[0];
    c[1] = corner[1] + (Real(gy) + 0.5) * h[1];
    c[2] = corner[2] + (Real(gz) + 0.5) * h[2];
  }
};

/// Host setup of the offsets as morse_net3.moments builds them: g = (arange(2) + 0.5) / 2 - 0.5,
/// off = [(a, b, c) for c in g for b in g for a in g] * h.
inline void momentsOffsets(MomentsGeo& m) {
  const Real g[2] = {(0.0 + 0.5) / 2.0 - 0.5, (1.0 + 0.5) / 2.0 - 0.5};
  int k = 0;
  for (int c = 0; c < 2; ++c)
    for (int b = 0; b < 2; ++b)
      for (int a = 0; a < 2; ++a, ++k) {
        m.off[k][0] = g[a] * m.h[0];
        m.off[k][1] = g[b] * m.h[1];
        m.off[k][2] = g[c] * m.h[2];
      }
}

/// morse_net3.mi per axis (np.round: half to even; nearbyint in the default rounding mode).
KOKKOS_INLINE_FUNCTION Real momMi(Real v, Real L) {
  return v - L * Kokkos::nearbyint(v / L);
}

/// Count columns of the per-pore integer record N (n, kMomCounts): whole fluid cells, sub-points.
inline constexpr int kMomWhole = 0, kMomSubpt = 1, kMomCounts = 2;

/// One point of mass v at x in merged pore p >= 1 (Xp x-y-z, (n, 3)): N(p - 1, kind) += 1 by an
/// integer atomic (kind kMomWhole with v = hv, kMomSubpt with v = hv / 8), and
/// S (n, kMomSums) columns 1-9 by float atomics in the oracle's operation order: r = mi(x - X_p),
/// v r_a, (v r_i) r_j. Column 0 (S0) is not accumulated; the caller sets it to V after the
/// reduction.
template <class SV, class NV, class XV>
KOKKOS_INLINE_FUNCTION void momAccumulate(const SV& S, const NV& N, const XV& Xp,
                                          const MomentsGeo& m, const Real* x, int p, Real v,
                                          int kind) {
  const long q = long(p) - 1;
  Real r[3];
  for (int a = 0; a < 3; ++a)
    r[a] = momMi(x[a] - Xp(3 * q + a), m.L[a]);
  const Real vr[3] = {v * r[0], v * r[1], v * r[2]};
  Kokkos::atomic_add(&N(q, kind), static_cast<long long>(1));
  for (int a = 0; a < 3; ++a)
    Kokkos::atomic_add(&S(q, 1 + a), vr[a]);
  Kokkos::atomic_add(&S(q, 4), vr[0] * r[0]);
  Kokkos::atomic_add(&S(q, 5), vr[1] * r[0]);
  Kokkos::atomic_add(&S(q, 6), vr[1] * r[1]);
  Kokkos::atomic_add(&S(q, 7), vr[2] * r[0]);
  Kokkos::atomic_add(&S(q, 8), vr[2] * r[1]);
  Kokkos::atomic_add(&S(q, 9), vr[2] * r[2]);
}

/// morse_net3.boundary26 at owned cell (ix, iy, iz) of the extended label block: some
/// 26-neighbour carries another label.
template <class LV>
KOKKOS_INLINE_FUNCTION bool momBoundary(const LV& LE, const CompletionGeo& g, int ix, int iy,
                                        int iz) {
  const std::int32_t own = LE(g.ext(ix + 1, iy + 1, iz + 1));
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
        if ((dx | dy | dz) != 0 && LE(g.ext(ix + 1 + dx, iy + 1 + dy, iz + 1 + dz)) != own)
          return true;
  return false;
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_MOMENTS_HPP
