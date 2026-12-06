#pragma once
/// Closed forms of the junction law, family `junction-law/v2` (profile P1, pore term Phi^v,
/// variance term Phi^sigma, profile P2; see docs/network_solve.md), as
/// KOKKOS_INLINE_FUNCTION scalars shared by the network solve (network_solve.hpp) on every backend.
///
/// Values use the CANCELLATION-FREE forms:
///   q(s)      |s| < 1: the y-form q = 4y^2(1+3y-2y^2)/(1-y)^3 - 24y^3 S(y)/(1-y),  y = x^2,
///             x = s/(1+sqrt(1+s^2));  |s| >= 1: the closed form   (note: series below 0.1)
///   q_of_u(u) = q(sqrt(u)) for Phi^sigma, the y-form in y = u/(1+sqrt(1+u))^2 below u < 1 (no sqrt
///   of u) o(s)      |s| < 1: o = x^3 [4y^2(3-y)/(1-y)^3 + 12 y S(y)];  |s| >= 1: s^3 - q'(s)
///   (note: series below 0.1) q_curv(u) closed form 3(sqrt(1+u) - asinh(sigma)/sigma)/u for u >=
///   0.01   (note: (q'' - q'/sigma)/sigma^2)
/// S(y) = sum_{m=0}^{21} (m+2)/(2m+5) y^m (Horner). The derivatives q', q'', q'/s, o', o'' are the
/// note's. Every expression keeps the study's evaluation order, so the port differs from torch only
/// by libm and FMA contraction (G6.1 tolerance 1e-10 on the flows).
#include <Kokkos_Core.hpp>

namespace pnm::jl {

constexpr double kSSwitch = 0.1;  // series of q', q'/s, q_curv below |s| < 0.1 (note §4.2, §4.3)
constexpr double kSValue = 1.0;   // y-form of the values q, o, q_of_u below |s| < 1
constexpr int kYTerms = 22;       // terms of S(y)
constexpr double kAreaTiny = 1e-6;  // Phi^sigma: w_h = 0 for A_h < 1e-6 ell_p^2 (B.1.1)

enum Profile : int { P1 = 0, P2 = 1 };

KOKKOS_INLINE_FUNCTION double y_series(double y) {
  double acc = 0.0;
  for (int m = kYTerms - 1; m >= 0; --m)
    acc = acc * y + double(m + 2) / double(2 * m + 5);
  return acc;
}

KOKKOS_INLINE_FUNCTION double q_of_y(double y) {
  const double om = 1 - y;
  return 4 * y * y * (1 + 3 * y - 2 * y * y) / (om * om * om) - 24 * (y * y * y) * y_series(y) / om;
}

KOKKOS_INLINE_FUNCTION double q_closed(double s) {
  const double r = Kokkos::sqrt(1 + s * s);
  return r * r * r + 3 * (s * Kokkos::asinh(s) - r) - 3 * s * s + 2;
}

/// q(s): q(0) = q'(0) = q''(0) = 0, q ~ s^4/4, q -> |s|^3.
KOKKOS_INLINE_FUNCTION double q(double s) {
  if (Kokkos::fabs(s) < kSValue) {
    const double x = s / (1 + Kokkos::sqrt(1 + s * s));
    return q_of_y(x * x);
  }
  return q_closed(s);
}

KOKKOS_INLINE_FUNCTION double qp(double s) {
  if (Kokkos::fabs(s) < kSSwitch) {
    const double u = s * s;
    return s * u *
           (1 - 3 * u / 20 + 3 * u * u / 56 - 5 * (u * u * u) / 192 + 21 * (u * u * u * u) / 1408);
  }
  return 3 * s * Kokkos::sqrt(1 + s * s) + 3 * Kokkos::asinh(s) - 6 * s;
}

KOKKOS_INLINE_FUNCTION double qpp(double s) {
  return 6 * s * s / (1 + Kokkos::sqrt(1 + s * s));
}

/// q'(sigma)/sigma as a function of u = sigma^2 >= 0.
KOKKOS_INLINE_FUNCTION double qp_over_s(double u) {
  if (u < kSSwitch * kSSwitch)
    return u *
           (1 - 3 * u / 20 + 3 * u * u / 56 - 5 * (u * u * u) / 192 + 21 * (u * u * u * u) / 1408);
  const double sg = Kokkos::sqrt(u);
  return 3 * Kokkos::sqrt(1 + u) + 3 * Kokkos::asinh(sg) / sg - 6;
}

/// q(sqrt(u)), u >= 0 (Phi^sigma).
KOKKOS_INLINE_FUNCTION double q_of_u(double u) {
  if (u < kSValue * kSValue) {
    const double d = 1 + Kokkos::sqrt(1 + u);
    return q_of_y(u / (d * d));
  }
  return q_closed(Kokkos::sqrt(u));
}

/// (q''(sigma) - q'(sigma)/sigma)/sigma^2 as a function of u = sigma^2.
KOKKOS_INLINE_FUNCTION double q_curv(double u) {
  if (u < kSSwitch * kSSwitch)
    return 2 - 3 * u / 5 + 9 * u * u / 28 - 5 * (u * u * u) / 24 + 105 * (u * u * u * u) / 704;
  const double sg = Kokkos::sqrt(u);
  return 3 * (Kokkos::sqrt(1 + u) - Kokkos::asinh(sg) / sg) / u;
}

/// P2 odd profile o(s) = s^3 - q'(s) (B.4.2).
KOKKOS_INLINE_FUNCTION double o(double s) {
  if (Kokkos::fabs(s) < kSValue) {
    const double x = s / (1 + Kokkos::sqrt(1 + s * s));
    const double y = x * x;
    const double om = 1 - y;
    return (x * x * x) * (4 * y * y * (3 - y) / (om * om * om) + 12 * y * y_series(y));
  }
  return s * s * s - qp(s);
}

KOKKOS_INLINE_FUNCTION double op(double s) {
  const double d = 1 + Kokkos::sqrt(1 + s * s);
  return 3 * (s * s * s * s) / (d * d);
}

KOKKOS_INLINE_FUNCTION double opp(double s) {
  const double r = Kokkos::sqrt(1 + s * s);
  return 6 * (s * s * s) / (r * (1 + r));
}

/// Face profile psi_h and its first two derivatives at outflow x (note §4.2; P2: B.4.2).
/// a, c, beta, xc: the half-edge coefficients (a~, c~, beta~, x~_c); r: the throat radius r_t.
struct Face {
  double a, c, beta, xc, r;
  int profile;

  KOKKOS_INLINE_FUNCTION double psi(double x, double mu, double rho) const {
    const double xt = rho * x / (mu * r);
    const double s = xt / xc;
    const double xc3 = xc * xc * xc;
    const double pt = profile == P1 ? 0.5 * a * xt * xt + c * (xt * xt * xt) + beta * xc3 * q(s)
                                    : 0.5 * a * xt * xt + xc3 * (beta * q(s) + c * o(s));
    return mu * mu * mu / (rho * rho * r) * pt;
  }
  KOKKOS_INLINE_FUNCTION double dpsi(double x, double mu, double rho) const {
    const double xt = rho * x / (mu * r);
    const double s = xt / xc;
    const double pt = profile == P1 ? a * xt + 3 * c * xt * xt + beta * (xc * xc) * qp(s)
                                    : a * xt + (xc * xc) * (beta * qp(s) + c * op(s));
    return mu * mu / (rho * r * r) * pt;
  }
  KOKKOS_INLINE_FUNCTION double d2psi(double x, double mu, double rho) const {
    const double xt = rho * x / (mu * r);
    const double s = xt / xc;
    const double pt =
        profile == P1 ? a + 6 * c * xt + beta * xc * qpp(s) : a + xc * (beta * qpp(s) + c * opp(s));
    return mu / (r * r * r) * pt;
  }
};

}  // namespace pnm::jl
