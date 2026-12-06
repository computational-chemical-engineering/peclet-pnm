#ifndef PECLET_PNM_MORSE_LEAF_HPP
#define PECLET_PNM_MORSE_LEAF_HPP
/// Morse route: convex leaves, the leaf kernel, coarse candidate
/// bins and the per-thread Verlet list.
///
/// INCLUDED ONLY BY src/morse/stages.cpp, which is compiled with floating-point contraction off
/// (-ffp-contract=off host, --fmad=false CUDA; ctest pnm_morse_nofma). Every per-point expression
/// here is a statement-by-statement transcription of the study's frozen numba kernels
/// (raw/snap_x3/morse_asc.py `_leaf`, `_eval`): the operation order is the definition, so do not
/// "simplify" an expression, and do not reorder a sum.
///
/// Conventions: points and vectors x-y-z; a rotation R is row-major (R[3 i + j] = R_ij), body ->
/// world (q = (x - c) R in body coordinates, n_world = R v); FP64 only (M-k).

#include <cmath>
#include <cstdint>
#include <Kokkos_Core.hpp>

#include "stages.hpp"  // kHypotCr, kHypotLibm

namespace pnm::morse {

using Real = double;

/// Leaf types, numbered as morse_asc (SPHERE, BOX, CYL = 0, 1, 2).
enum LeafType : int { kSphereLeaf = 0, kBoxLeaf = 1, kCylinderLeaf = 2 };

/// Verlet capacity (M.1.2, R-M6); overflow falls back to the coarse list, counted.
inline constexpr int kVerletCap = 64;

/// Python's two-argument max / min on floats as numba lowers them (builtins.do_minmax): the second
/// argument replaces the first only when strictly greater / smaller.
KOKKOS_INLINE_FUNCTION Real pyMax(Real a, Real b) {
  return (b > a) ? b : a;
}
KOKKOS_INLINE_FUNCTION Real pyMin(Real a, Real b) {
  return (b < a) ? b : a;
}

// ------------------------------------------------------------------ hypot_cr (M.10 E-M4)
namespace detail {

/// Knuth's TwoSum: s + e == a + b exactly (round to nearest, no overflow).
KOKKOS_INLINE_FUNCTION void twoSum(Real a, Real b, Real& s, Real& e) {
  s = a + b;
  const Real bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

/// Exact sign of a^2 + b^2 - m^2 for the midpoint m = c + w / 2 (w = +-gap, a power of two):
/// a^2 = p + pl, b^2 = q + ql, m^2 = c^2 + c w + w^2 / 4 with c^2 = cc + ccl (fma), c w and w^2 / 4
/// exact. The eight terms are summed exactly by Shewchuk's Grow-Expansion (a nonoverlapping
/// expansion in increasing magnitude); its largest nonzero component carries the sign.
KOKKOS_INLINE_FUNCTION int midpointSign(Real p, Real pl, Real q, Real ql, Real c, Real w) {
  const Real cc = c * c;
  const Real ccl = Kokkos::fma(c, c, -cc);
  const Real t[8] = {p, pl, q, ql, -cc, -ccl, -(c * w), -(0.25 * (w * w))};
  Real e[8];
  int m = 0;
  for (int j = 0; j < 8; ++j) {
    Real g = t[j];
    for (int i = 0; i < m; ++i) {
      Real s, h;
      twoSum(g, e[i], s, h);
      e[i] = h;
      g = s;
    }
    e[m++] = g;
  }
  for (int i = m - 1; i >= 0; --i)
    if (e[i] != 0.0)
      return e[i] > 0.0 ? 1 : -1;
  return 0;
}

/// hypotCr's midpoint guard on c = c0 + dl (a^2 = p + pl, b^2 = q + ql): when the true value lies
/// within 2^-93 c0 of a midpoint m beside c, the exact sign of a^2 + b^2 - m^2 picks the side, ties
/// to even; c is updated in place.
KOKKOS_INLINE_FUNCTION void midpointGuard(Real p, Real pl, Real q, Real ql, Real c0, Real dl,
                                          Real& c) {
  // midpoint guard: c > 0 is finite and normal here, so its neighbours are bits +- 1
  const Real thr = 0x1p-93 * c0;
  const std::uint64_t cb = Kokkos::bit_cast<std::uint64_t>(c);
  const Real up = Kokkos::bit_cast<Real>(cb + 1);
  const Real dn = Kokkos::bit_cast<Real>(cb - 1);
  const Real gu = up - c;  // gap above (exact)
  const Real gd = c - dn;  // gap below (exact)
  const bool odd = (cb & 1u) != 0;
  if (Kokkos::fabs(((c0 - c) - 0.5 * gu) + dl) <= thr) {  // m = c + gu / 2
    const int sgn = midpointSign(p, pl, q, ql, c, gu);
    if (sgn > 0 || (sgn == 0 && odd))
      c = up;
  } else if (Kokkos::fabs(((c0 - c) + 0.5 * gd) + dl) <= thr) {  // m = c - gd / 2
    const int sgn = midpointSign(p, pl, q, ql, c, -gd);
    if (sgn < 0 || (sgn == 0 && odd))
      c = dn;
  }
}

}  // namespace detail

/// Correctly rounded hypot (junction-law design M.10 E-M4; IEEE +, -, *, /, sqrt, fma and exact bit
/// operations only; this TU compiles without contraction). a = max(|x|, |y|), b = min: inf if
/// either is inf, else NaN if either is NaN; a if b = 0 or b < 2^-60 a; exact power-of-two scaling
/// (a > 2^500: both * 2^-600; a < 2^-400: both * 2^700; the result * the inverse). Then
/// c0 = sqrt(fl(a^2 + b^2)) and one double-double correction delta (error <= 2^-103 c0), c = c0 +
/// delta; when the true value lies within 2^-93 c0 of a midpoint m beside c, the exact sign of
/// a^2 + b^2 - m^2 picks the side, ties to even. Normal results are correctly rounded (gate .1d); a
/// subnormal result is rounded twice (the scaling back), which E-M4 does not require.
KOKKOS_INLINE_FUNCTION Real hypotCr(Real x, Real y) {
  Real a = Kokkos::fabs(x);
  Real b = Kokkos::fabs(y);
  if (Kokkos::isinf(a) || Kokkos::isinf(b))
    return Kokkos::Experimental::infinity_v<Real>;
  if (Kokkos::isnan(a) || Kokkos::isnan(b))
    return Kokkos::Experimental::quiet_NaN_v<Real>;
  if (b > a) {
    const Real t = a;
    a = b;
    b = t;
  }
  if (b == 0.0 || b < 0x1p-60 * a)
    return a;
  Real back = 1.0;
  if (a > 0x1p500) {
    a *= 0x1p-600;
    b *= 0x1p-600;
    back = 0x1p600;
  } else if (a < 0x1p-400) {
    a *= 0x1p700;
    b *= 0x1p700;
    back = 0x1p-700;
  }
  const Real p = a * a;
  const Real pl = Kokkos::fma(a, a, -p);
  const Real q = b * b;
  const Real ql = Kokkos::fma(b, b, -q);
  Real s, sg;
  detail::twoSum(p, q, s, sg);
  const Real c0 = Kokkos::sqrt(s);
  const Real dl = (Kokkos::fma(-c0, c0, s) + ((sg + pl) + ql)) / (2.0 * c0);
  Real c = c0 + dl;
  detail::midpointGuard(p, pl, q, ql, c0, dl, c);
  return c * back;
}

/// The leaf kernel's hypot under the table's E-M4 policy: hypotCr, or std::hypot when `hyp` is
/// kHypotLibm and the kernel runs on the host (SceneQueries refuses kHypotLibm on a device space;
/// the device branch compiles hypotCr only).
KOKKOS_INLINE_FUNCTION Real leafHypot(Real x, Real y, std::int8_t hyp) {
  KOKKOS_IF_ON_HOST((if (hyp == kHypotLibm) return std::hypot(x, y);))
  (void)hyp;
  return hypotCr(x, y);
}

/// Signed distance of one leaf with centre c = (cx, cy, cz) at x, unit normal written to n.
/// Transcribed from morse_asc._leaf (snap_x3) statement by statement; the cylinder's hypot follows
/// the table's E-M4 policy `hyp`.
KOKKOS_INLINE_FUNCTION Real leafDistance(int t, const Real* R, const Real* p, const Real (&c)[3],
                                         const Real* x, Real* n, std::int8_t hyp) {
  const Real cx = c[0], cy = c[1], cz = c[2];
  const Real x0 = x[0], x1 = x[1], x2 = x[2];
  const Real dx = x0 - cx;
  const Real dy = x1 - cy;
  const Real dz = x2 - cz;
  if (t == 0) {
    const Real rho = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    if (rho > 0.0) {
      n[0] = dx / rho;
      n[1] = dy / rho;
      n[2] = dz / rho;
    } else {
      n[0] = 1.0;
      n[1] = 0.0;
      n[2] = 0.0;
    }
    return rho - p[0];
  }
  const Real q0 = dx * R[0] + dy * R[3] + dz * R[6];  // q = (x - c) @ R (body coordinates)
  const Real q1 = dx * R[1] + dy * R[4] + dz * R[7];
  const Real q2 = dx * R[2] + dy * R[5] + dz * R[8];
  Real v0 = 0.0;
  Real v1 = 0.0;
  Real v2 = 0.0;
  Real d = 0.0;
  if (t == 1) {
    const bool out = Kokkos::fabs(q0) > p[0] || Kokkos::fabs(q1) > p[1] || Kokkos::fabs(q2) > p[2];
    if (out) {
      v0 = q0 - pyMin(pyMax(q0, -p[0]), p[0]);
      v1 = q1 - pyMin(pyMax(q1, -p[1]), p[1]);
      v2 = q2 - pyMin(pyMax(q2, -p[2]), p[2]);
      d = Kokkos::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
      v0 /= d;
      v1 /= d;
      v2 /= d;
    } else {
      const Real e0 = Kokkos::fabs(q0) - p[0];
      const Real e1 = Kokkos::fabs(q1) - p[1];
      const Real e2 = Kokkos::fabs(q2) - p[2];
      if (e0 >= e1 && e0 >= e2) {
        d = e0;
        v0 = q0 >= 0.0 ? 1.0 : -1.0;
      } else if (e1 >= e2) {
        d = e1;
        v1 = q1 >= 0.0 ? 1.0 : -1.0;
      } else {
        d = e2;
        v2 = q2 >= 0.0 ? 1.0 : -1.0;
      }
    }
  } else {
    const Real r = p[0];
    const Real hh = p[1];
    const Real rho = leafHypot(q0, q2, hyp);  // E-M4: hypotCr, or the host libm (numba's)
    if (rho > r || Kokkos::fabs(q1) > hh) {
      const Real s = rho > r ? r / pyMax(rho, 1e-300) : 1.0;
      v0 = q0 - q0 * s;
      v1 = q1 - pyMin(pyMax(q1, -hh), hh);
      v2 = q2 - q2 * s;
      d = Kokkos::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
      v0 /= d;
      v1 /= d;
      v2 /= d;
    } else {
      const Real dl = rho - r;
      const Real dc = Kokkos::fabs(q1) - hh;
      if (dl >= dc) {
        d = dl;
        if (rho > 0.0) {
          v0 = q0 / rho;
          v2 = q2 / rho;
        } else {
          v0 = 1.0;
        }
      } else {
        d = dc;
        v1 = q1 >= 0.0 ? 1.0 : -1.0;
      }
    }
  }
  n[0] = R[0] * v0 + R[1] * v1 + R[2] * v2;  // world normal = R v
  n[1] = R[3] * v0 + R[4] * v1 + R[5] * v2;
  n[2] = R[6] * v0 + R[7] * v1 + R[8] * v2;
  return d;
}

/// Leaf-image id (M.1.1): (l << 24) | (kx+128) << 16 | (ky+128) << 8 | (kz+128), |k| <= 100.
/// Unsigned order is the canonical order (l, then k lexicographically).
KOKKOS_INLINE_FUNCTION std::uint64_t leafImageId(long l, long kx, long ky, long kz) {
  return (std::uint64_t(l) << 24) | (std::uint64_t(kx + 128) << 16) |
         (std::uint64_t(ky + 128) << 8) | std::uint64_t(kz + 128);
}
KOKKOS_INLINE_FUNCTION long idLeaf(std::uint64_t id) {
  return long(id >> 24);
}
KOKKOS_INLINE_FUNCTION long idKx(std::uint64_t id) {
  return long((id >> 16) & 0xff) - 128;
}
KOKKOS_INLINE_FUNCTION long idKy(std::uint64_t id) {
  return long((id >> 8) & 0xff) - 128;
}
KOKKOS_INLINE_FUNCTION long idKz(std::uint64_t id) {
  return long(id & 0xff) - 128;
}

/// The replicated leaf scene on one memory space plus its coarse candidate bins (M.1.2).
/// POD of views + scalars, captured by value into kernels.
template <class Mem>
struct SceneData {
  Kokkos::View<int*, Mem> typ;
  Kokkos::View<Real* [3], Mem> cen;
  Kokkos::View<Real* [9], Mem> rot;
  Kokkos::View<Real* [3], Mem> par;
  Kokkos::View<Real*, Mem> rb;            ///< bounding radius R_l about c_l
  Kokkos::View<Real*, Mem> rho;           ///< inscribed radius rho_l about c_l
  Kokkos::View<int*, Mem> owner;          ///< instance (particle) of each leaf
  Kokkos::View<std::int8_t*, Mem> multi;  ///< 1 when the leaf's instance has >= 2 leaves (H.8.2)
  int nl = 0;
  Real L[3] = {0, 0, 0};
  Real corner[3] = {0, 0, 0};
  Real h_min = 0, h_max = 0;
  std::int8_t hypot = kHypotCr;  ///< E-M4 policy (kHypotLibm only on a host execution space)
  // coarse bins: n_c per axis, bin size bs = L / n_c, bin b = (i0 * nb1 + i1) * nb2 + i2
  int nb[3] = {1, 1, 1};
  Real bs[3] = {0, 0, 0};
  Kokkos::View<long*, Mem> bstart;         ///< CSR offsets, nbins + 1
  Kokkos::View<std::uint64_t*, Mem> bent;  ///< leaf-image ids, image relative to the box
  Real delta = 0;                          ///< Verlet radius Delta (M.1.2; default 2 h_min)
  Real mu = 0;                             ///< 1e-6 h_min
};

/// Bin of a point x and its image shift m (x wraps into the box as numba's `_eval` does).
template <class SD>
KOKKOS_INLINE_FUNCTION long binOf(const SD& s, const Real* x, long* m) {
  m[0] = (long)Kokkos::floor((x[0] - s.corner[0]) / s.L[0]);
  m[1] = (long)Kokkos::floor((x[1] - s.corner[1]) / s.L[1]);
  m[2] = (long)Kokkos::floor((x[2] - s.corner[2]) / s.L[2]);
  long i[3];
  for (int a = 0; a < 3; ++a) {
    const long v = (long)((x[a] - Real(m[a]) * s.L[a] - s.corner[a]) / s.bs[a]);
    i[a] = v < 0 ? 0 : (v > s.nb[a] - 1 ? long(s.nb[a] - 1) : v);
  }
  return (i[0] * s.nb[1] + i[1]) * s.nb[2] + i[2];
}

/// Distance and normal of leaf-image (l, k) at x: centre c_l + k L, as numba's `_eval` forms it.
template <class SD>
KOKKOS_INLINE_FUNCTION Real evalImage(const SD& s, long l, const long (&k)[3], const Real* x,
                                      Real* n) {
  const long k0 = k[0], k1 = k[1], k2 = k[2];
  Real R[9], p[3];
  for (int a = 0; a < 9; ++a)
    R[a] = s.rot(l, a);
  for (int a = 0; a < 3; ++a)
    p[a] = s.par(l, a);
  return leafDistance(s.typ(l), R, p,
                      {s.cen(l, 0) + Real(k0) * s.L[0], s.cen(l, 1) + Real(k1) * s.L[1],
                       s.cen(l, 2) + Real(k2) * s.L[2]},
                      x, n, s.hypot);
}

/// Visit every coarse-list entry at x in canonical order: visit(id_absolute, d, n).
template <class SD, class Visit>
KOKKOS_INLINE_FUNCTION void forEachCoarse(const SD& s, const Real* x, Visit&& visit) {
  long m[3];
  const long b = binOf(s, x, m);
  Real n[3];
  for (long e = s.bstart(b); e < s.bstart(b + 1); ++e) {
    const std::uint64_t id = s.bent(e);
    const long l = idLeaf(id);
    const long k0 = idKx(id) + m[0], k1 = idKy(id) + m[1], k2 = idKz(id) + m[2];
    const Real d = evalImage(s, l, {k0, k1, k2}, x, n);
    visit(leafImageId(l, k0, k1, k2), d, n);
  }
}

/// phi(x) = min over the coarse list (the first minimum in canonical order, as `_eval`).
template <class SD>
KOKKOS_INLINE_FUNCTION Real phiCoarse(const SD& s, const Real* x) {
  Real f = Kokkos::Experimental::infinity_v<Real>;
  forEachCoarse(s, x, [&](std::uint64_t, Real d, const Real*) {
    if (d < f)
      f = d;
  });
  return f;
}

/// Per-thread Verlet list (M.1.2): built at x_r from the coarse list as
/// {j : d_j(x_r) <= phi(x_r) + h_min + 2 Delta + mu}, absolute images, canonical order.
struct Verlet {
  Real xr[3] = {0, 0, 0};
  int n = 0;
  bool overflow = false;  ///< more than kVerletCap entries: queries scan the coarse list
  std::uint64_t id[kVerletCap];
};

template <class SD>
KOKKOS_INLINE_FUNCTION void verletBuild(const SD& s, const Real* xr, Verlet& v) {
  v.xr[0] = xr[0];
  v.xr[1] = xr[1];
  v.xr[2] = xr[2];
  const Real f = phiCoarse(s, xr);
  const Real thr = f + s.h_min + 2.0 * s.delta + s.mu;
  int c = 0;
  forEachCoarse(s, xr, [&](std::uint64_t id, Real d, const Real*) {
    if (d <= thr) {
      if (c < kVerletCap)
        v.id[c] = id;
      ++c;
    }
  });
  v.overflow = c > kVerletCap;
  v.n = v.overflow ? 0 : c;
}

/// True when x has left the Verlet ball |x - x_r| <= Delta (rebuild before the step).
template <class SD>
KOKKOS_INLINE_FUNCTION bool verletStale(const SD& s, const Verlet& v, const Real* x) {
  const Real e0 = x[0] - v.xr[0], e1 = x[1] - v.xr[1], e2 = x[2] - v.xr[2];
  return Kokkos::sqrt(e0 * e0 + e1 * e1 + e2 * e2) > s.delta;
}

/// Visit the Verlet entries at x (or the coarse list on overflow): visit(id_absolute, d, n).
template <class SD, class Visit>
KOKKOS_INLINE_FUNCTION void forEachVerlet(const SD& s, const Verlet& v, const Real* x,
                                          Visit&& visit) {
  if (v.overflow) {
    forEachCoarse(s, x, visit);
    return;
  }
  Real n[3];
  for (int e = 0; e < v.n; ++e) {
    const std::uint64_t id = v.id[e];
    const Real d = evalImage(s, idLeaf(id), {idKx(id), idKy(id), idKz(id)}, x, n);
    visit(id, d, n);
  }
}

template <class SD>
KOKKOS_INLINE_FUNCTION Real phiVerlet(const SD& s, const Verlet& v, const Real* x) {
  Real f = Kokkos::Experimental::infinity_v<Real>;
  forEachVerlet(s, v, x, [&](std::uint64_t, Real d, const Real*) {
    if (d < f)
      f = d;
  });
  return f;
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_LEAF_HPP
