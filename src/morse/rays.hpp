#ifndef PECLET_PNM_MORSE_RAYS_HPP
#define PECLET_PNM_MORSE_RAYS_HPP
/// Morse route P8: the
/// device pieces of the window rays, transcribed from the frozen oracle (raw/snap_x3):
/// scene_path_f.frame, the per-ray march of scene_path_f.window_rays (steps max(f/2, dmin),
/// 50-halving bisection at a wall, golden_min_vec at a ray minimum) and the per-ray dot of
/// morse_net3.self_overlap. Every ray is independent of the others (numpy vectorizes over rays
/// only), so a ray computed by any thread of any backend is the oracle's ray. Included only by
/// src/morse/stages.cpp (no contraction); the team kernel, the features and the image list live
/// there.

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "leaf.hpp"

namespace pnm::morse {

/// Per-ray flags of the march.
inline constexpr std::int8_t kRayWall = 1;  ///< terminated at phi <= 0 (bisection)
inline constexpr std::int8_t kRayCap = 2;   ///< still marching beyond the cap (no r_i)
inline constexpr std::int8_t kRayLong = 4;  ///< marched beyond r50 = 50 max(phi(x_w), h_min)
inline constexpr std::int8_t kRayGraz = 8;  ///< wall ray with |u . grad phi| < 0.05

/// scene_path_f.frame(n): a = the coordinate axis of the smallest |n_i| in (z, y, x) order (first
/// on ties), e1 = normalize(n x a), e2 = n x e1 (np.cross; |e1| as sqrt((x^2 + y^2) + z^2)).
KOKKOS_INLINE_FUNCTION void rayFrame(const Real* n, Real* e1, Real* e2) {
  const Real q0 = Kokkos::fabs(n[2]), q1 = Kokkos::fabs(n[1]), q2 = Kokkos::fabs(n[0]);
  int idx = 0;
  Real m = q0;
  if (q1 < m) {
    idx = 1;
    m = q1;
  }
  if (q2 < m)
    idx = 2;
  const int k = idx == 0 ? 2 : (idx == 1 ? 1 : 0);
  Real a[3] = {0, 0, 0};
  a[k] = 1.0;
  Real c[3];
  c[0] = n[1] * a[2] - n[2] * a[1];
  c[1] = n[2] * a[0] - n[0] * a[2];
  c[2] = n[0] * a[1] - n[1] * a[0];
  const Real nr = Kokkos::sqrt((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]);
  for (int j = 0; j < 3; ++j)
    e1[j] = c[j] / nr;
  e2[0] = n[1] * e1[2] - n[2] * e1[1];
  e2[1] = n[2] * e1[0] - n[0] * e1[2];
  e2[2] = n[0] * e1[1] - n[1] * e1[0];
}

/// th_i = (i + 0.5) 2 pi / NRAY (numpy's left-to-right order).
inline double rayAngle(int i) {
  const double pi = 3.141592653589793;  // np.pi
  return ((double(i) + 0.5) * 2.0) * pi / double(kNRay);
}

/// u_i = cos(th_i) e1 + sin(th_i) e2 with (cos th_i, sin th_i) = cs(i, 0..1), the embedded table
/// of ray_table.hpp uploaded: device libm sin/cos differ from the host's in the last bit, and the
/// golden-section ray end amplifies that to ~1e-7, so one table of fixed bits keeps the
/// rays bitwise across backends and hosts (REVIEW-D1p F2).
template <class CS>
KOKKOS_INLINE_FUNCTION void rayDir(int i, const CS& cs, const Real* e1, const Real* e2, Real* u) {
  const Real c = cs(i, 0), s = cs(i, 1);
  for (int j = 0; j < 3; ++j)
    u[j] = c * e1[j] + s * e2[j];
}

/// phi(x0 + t u), the point formed componentwise as numpy forms it.
template <class SD>
KOKKOS_INLINE_FUNCTION Real phiAlong(const SD& s, const Real* x0, Real t, const Real* u) {
  const Real p[3] = {x0[0] + t * u[0], x0[1] + t * u[1], x0[2] + t * u[2]};
  return phiCoarse(s, p);
}

/// scene_path_f.golden_min_vec for one (X, U, a), 90 iterations: the midpoint of the final bracket
/// of the golden-section search for the minimum of phi(X + t U) on [-a, a].
template <class SD>
KOKKOS_INLINE_FUNCTION Real goldenMin(const SD& s, const Real* X, const Real* U, Real a) {
  const Real gr = (Kokkos::sqrt(5.0) - 1.0) / 2.0;
  Real lo = -a, hi = a;
  Real c = hi - gr * (hi - lo), d = lo + gr * (hi - lo);
  Real fc = phiAlong(s, X, c, U), fd = phiAlong(s, X, d, U);
  for (int it = 0; it < 90; ++it) {
    if (fc < fd) {
      hi = d;
      d = c;
      fd = fc;
      c = hi - gr * (hi - lo);
      fc = phiAlong(s, X, c, U);
    } else {
      lo = c;
      c = d;
      fc = fd;
      d = lo + gr * (hi - lo);
      fd = phiAlong(s, X, d, U);
    }
  }
  return 0.5 * (lo + hi);
}

/// window_rays' wall bisection of one ray on [r, rn] (the last two radii of the march, phi(rn)
/// <= 0): 50 halvings, the final midpoint returned.
template <class SD>
KOKKOS_INLINE_FUNCTION Real wallBisect(const SD& s, const Real* x, const Real* U, Real r, Real rn) {
  Real lo = r, hi = rn;
  for (int it = 0; it < 50; ++it) {
    const Real mid = 0.5 * (lo + hi);
    if (phiAlong(s, x, mid, U) > 0)
      lo = mid;
    else
      hi = mid;
  }
  return 0.5 * (lo + hi);
}

/// The march limits of one ray: dmin the smallest step, r50 the kRayLong radius, cap the kRayCap
/// radius (window_rays' rcap).
struct RayLimits {
  Real dmin, r50, cap;
};

/// One ray of scene_path_f.window_rays(phi, x, n, h_min, rcap=cap), the Morse route: march by
/// max(f/2, dmin) until phi <= 0 (bisection on [r, r_n], 50 halvings, r_i = the final midpoint)
/// or phi rises (golden section on the last two steps, r_i = centre + t); a ray still active
/// beyond r50 sets kRayLong, beyond cap kRayCap (no r_i: NaN). Order of the tests as numpy's loop:
/// stop, then the r50 test, then the cap test, on the advanced r.
template <class SD>
KOKKOS_INLINE_FUNCTION std::int8_t rayMarch(const SD& s, const Real* x, const Real* U, Real f0,
                                            RayLimits lim, Real& rr) {
  const Real dmin = lim.dmin, r50 = lim.r50, cap = lim.cap;
  Real r_prev = 0, r = 0, f = f0;
  std::int8_t fl = 0;
  rr = Kokkos::Experimental::quiet_NaN_v<Real>;
  for (;;) {
    const Real rn = r + pyMax(0.5 * f, dmin);  // np.maximum (no NaN here)
    const Real fn = phiAlong(s, x, rn, U);
    const bool w = fn <= 0;
    const bool up = !w && fn > f;
    if (w) {
      rr = wallBisect(s, x, U, r, rn);
      fl |= kRayWall;
    }
    if (up) {
      const Real cen = 0.5 * (r_prev + rn);
      const Real half = 0.5 * (rn - r_prev);
      const Real X[3] = {x[0] + cen * U[0], x[1] + cen * U[1], x[2] + cen * U[2]};
      rr = cen + goldenMin(s, X, U, half);
    }
    r_prev = r;
    r = rn;
    f = fn;
    if (w || up)
      return fl;
    if (r > r50)
      fl |= kRayLong;
    if (r > cap)
      return std::int8_t(fl | kRayCap);
  }
}

/// window_rays' grazing test of a wall ray at P = x + r u: central differences of phi with
/// dl = 1e-6 h_min per axis, |u . G| < 0.05 ((U * G).sum(1): left to right).
template <class SD>
KOKKOS_INLINE_FUNCTION bool rayGrazing(const SD& s, const Real* x, const Real* U, Real r,
                                       Real h_min) {
  const Real P[3] = {x[0] + r * U[0], x[1] + r * U[1], x[2] + r * U[2]};
  const Real dl = 1e-6 * h_min;
  Real G[3];
  for (int e = 0; e < 3; ++e) {
    Real pp[3] = {P[0], P[1], P[2]}, pm[3] = {P[0], P[1], P[2]};
    pp[e] = P[e] + dl;
    pm[e] = P[e] - dl;
    G[e] = (phiCoarse(s, pp) - phiCoarse(s, pm)) / (2.0 * dl);
  }
  const Real dot = (U[0] * G[0] + U[1] * G[1]) + U[2] * G[2];
  return Kokkos::fabs(dot) < 0.05;
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_RAYS_HPP
