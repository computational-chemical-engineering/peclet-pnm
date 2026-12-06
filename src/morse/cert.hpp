#ifndef PECLET_PNM_MORSE_CERT_HPP
#define PECLET_PNM_MORSE_CERT_HPP
/// Morse route: the device convex solver and CERT — the
/// tolerance class of M-a.
///
/// INCLUDED ONLY BY src/morse/stages.cpp (floating-point contraction off on both backends).
///
/// min_x F_T(x) = max_{i in T} d_i(x) over 2-4 convex leaf images (signed d, the leaf kernel):
///   Phase 1 (M.3.2)  epsilon-steepest descent on F_T, the ASC kernel mirrored;
///   Phase 1b (E-M5)  after N1 = 1 000 epsilon-steps without a stop: a variable-metric SQP for the
///                    minimax (simplex QP by support enumeration, Armijo on F, damped BFGS);
///   Phase 2 (M.3.3)  morse_cvx.kkt_newton transcribed (one-sided Jacobi SVD least squares);
///   H.8.2            morse_cvx2.band_classes / reduced_T transcribed (delta_s = 1e-3 h_min);
///   CERT (c1)-(c4)   morse_cvx2.cert, its order of operations included; key_of;
///   windows          morse_win.solve_subset's isolation (analyse, H_lambda_L), axis_of and
///                    plateau_extent, with the constants of M.3.4 (l_u = 40 h_min).
/// SLSQP, scipy's NNLS and LAPACK cannot be transcribed, so x* is a tolerance class (<= 1e-9
/// h_min, classes equal); the per-point leaf evaluations and the integer logic are exact.
///
/// Nearest points: P = x - d n from the leaf kernel's (d, n) (the projection of x onto the leaf,
/// as morse_cvx.dn's `proj` up to round-off). Points and vectors x-y-z; FP64 only (M-k).

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "ascent.hpp"
#include "leaf.hpp"
#include "stages.hpp"

namespace pnm::morse {

inline constexpr int kSetCap =
    32;  ///< leaves in one Phase-1 set (an instance's leaves: share flag)
inline constexpr int kTCap = kCertTCap;  ///< |T| of a CERT solve (2-4, M.3.1)
inline constexpr int kBandCap = 32;   ///< band entries at x* (A* within it; key capacity 32, R-M6)
inline constexpr int kGammaCap = 16;  ///< |Gamma| (R-M6)
inline constexpr int kKeyCap = kCertKeyCap;  ///< key entries (R-M6)
inline constexpr int kSvdRows = 16;          ///< rows of a Jacobi SVD (Gamma, the KKT Jacobian)
inline constexpr int kSvdCols = 7;           ///< columns (the KKT Jacobian: 3 + |T|)
inline constexpr long kDescentCap =
    20000;                                ///< Phase-1 cap of a set beyond kTCap leaves (share flag)
inline constexpr long kDescentN1 = 1000;  ///< epsilon-steps before Phase 1b (E-M5 N1)
inline constexpr int kP1bIt = 200;        ///< Phase-1b iteration cap (E-M5): desc_cap
inline constexpr int kNewtonIt = 30;      ///< Phase-2 iterations (M.3.3)
inline constexpr int kJacobiSweeps = 30;  ///< Jacobi sweeps (M.3.3)
inline constexpr int kQpIt = 64;          ///< active-set QP iterations (counted when hit)

#include "cert_qp.hpp"

// ------------------------------------------------------------------ Phase 2 (M.3.3)

/// The KKT residual of kkt_newton on the leaves LR at (x, lam): [d_i - d_0 (i >= 1); N^T lam;
/// sum lam - 1] into res (k + 3), with the normals; returns |r_hat| (first block / tau).
template <class SD>
KOKKOS_INLINE_FUNCTION Real kktResidual(const SD& s, const std::uint64_t* LR, int k, const Real* x,
                                        const Real* lam, Real tau, Real* res, Real (*N)[3]) {
  Real d[kTCap];
  for (int i = 0; i < k; ++i)
    d[i] = evalId(s, LR[i], x, N[i]);
  for (int i = 1; i < k; ++i)
    res[i - 1] = d[i] - d[0];
  for (int a = 0; a < 3; ++a) {
    Real acc = 0.0;
    for (int i = 0; i < k; ++i)
      acc += N[i][a] * lam[i];
    res[k - 1 + a] = acc;
  }
  Real sl = 0.0;
  for (int i = 0; i < k; ++i)
    sl += lam[i];
  res[k + 2] = sl - 1.0;
  Real q = 0.0;
  for (int i = 0; i < k - 1; ++i) {
    const Real r = res[i] / tau;
    q += r * r;
  }
  for (int i = k - 1; i < k + 3; ++i)
    q += res[i] * res[i];
  return Kokkos::sqrt(q);
}

/// kkt_newton transcribed (M.3.3): unknowns (x, lam) on the distinct nearest points of T (merged
/// at 1e-7 l_u), lam seeded by Wolfe; the Jacobian takes central differences (step 1e-7 l_u) of
/// exact gradients; the step is the least-squares solve by Jacobi SVD with rcond 1e-12. Stops
/// after kNewtonIt steps, at |r_hat| <= 1e-15, or when |r_hat| has not decreased (against the
/// previous iterate) twice in a row. Updates x; returns |r_hat| at the returned point.
template <class SD>
KOKKOS_INLINE_FUNCTION Real polishKkt(const SD& s, const std::uint64_t* T, int k, Real* x, Real tau,
                                      Real lu, int& steps) {
  Real D[kTCap], N[kTCap][3], P[kTCap][3];
  evalSet(s, T, k, x, {D, N});
  for (int i = 0; i < k; ++i)
    for (int a = 0; a < 3; ++a)
      P[i][a] = x[a] - D[i] * N[i][a];
  int idx[kTCap], reps[kTCap];
  for (int i = 0; i < k; ++i)
    idx[i] = i;
  const int kr = distinctPts(P, idx, k, 1e-7 * lu, reps);
  std::uint64_t LR[kTCap];
  Real NR[kTCap][3];
  for (int i = 0; i < kr; ++i) {
    LR[i] = T[reps[i]];
    NR[i][0] = N[reps[i]][0];
    NR[i][1] = N[reps[i]][1];
    NR[i][2] = N[reps[i]][2];
  }
  Real lam[kTCap], g[3];
  (void)minNorm(NR, kr, g, lam);
  const Real hfd = 1e-7 * lu;
  const int n = kr + 3;
  Real res[kSvdCols], Nc[kTCap][3];
  Real prev = Kokkos::Experimental::infinity_v<Real>;
  int nodec = 0;
  steps = 0;
  for (int it = 0; it < kNewtonIt; ++it) {
    const Real nr = kktResidual(s, LR, kr, x, lam, tau, res, Nc);
    if (nr <= 1e-15)
      break;
    if (nr >= prev) {
      nodec += 1;
      if (nodec >= 2)
        break;
    } else {
      nodec = 0;
    }
    prev = nr;
    Real J[kSvdRows][kSvdCols];
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < n; ++c)
        J[r][c] = 0.0;
    for (int i = 1; i < kr; ++i)
      for (int a = 0; a < 3; ++a)
        J[i - 1][a] = Nc[i][a] - Nc[0][a];
    for (int i = 0; i < kr; ++i) {
      for (int a = 0; a < 3; ++a) {
        Real xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
        xp[a] = x[a] + hfd;
        xm[a] = x[a] - hfd;
        Real gp[3], gm[3];
        (void)evalId(s, LR[i], xp, gp);
        (void)evalId(s, LR[i], xm, gm);
        for (int b = 0; b < 3; ++b)
          J[kr - 1 + b][a] += lam[i] * (gp[b] - gm[b]) / (2.0 * hfd);
      }
    }
    for (int b = 0; b < 3; ++b)
      for (int i = 0; i < kr; ++i)
        J[kr - 1 + b][3 + i] = Nc[i][b];
    for (int i = 0; i < kr; ++i)
      J[kr + 2][3 + i] = 1.0;
    Real V[kSvdCols][kSvdCols], sig[kSvdCols], rhs[kSvdCols], dz[kSvdCols];
    for (int r = 0; r < n; ++r)
      rhs[r] = -res[r];
    jacobiSvd(J, n, n, V, sig);
    pinvApply({J, V, sig, n, n}, rhs, 1e-12, dz);
    x[0] = x[0] + dz[0];
    x[1] = x[1] + dz[1];
    x[2] = x[2] + dz[2];
    for (int i = 0; i < kr; ++i)
      lam[i] = lam[i] + dz[3 + i];
    steps += 1;
  }
  return kktResidual(s, LR, kr, x, lam, tau, res, Nc);
}

// ------------------------------------------------------------------ the band at a point (M.1.2)

/// Every leaf image with d <= thr at x from the coarse list, canonical order, with (d, n, P) and
/// phi(x) over the whole list. With phi(x) >= F - delta_s the band is exact (M.3.3 "band reach").
struct Band {
  int n = 0;
  bool overflow = false;
  Real phi = 0;
  Real sep = 0;
  std::uint64_t id[kBandCap];
  Real d[kBandCap];
  Real nrm[kBandCap][3];
  Real P[kBandCap][3];
  int root[kBandCap];
};

template <class SD>
KOKKOS_INLINE_FUNCTION void bandAt(const SD& s, const Real* x, Real thr, Band& b) {
  b.n = 0;
  b.overflow = false;
  b.sep = 0.0;
  b.phi = Kokkos::Experimental::infinity_v<Real>;
  forEachCoarse(s, x, [&](std::uint64_t id, Real d, const Real* n) {
    if (d < b.phi)
      b.phi = d;
    if (!(d <= thr))
      return;
    if (b.n == kBandCap) {
      b.overflow = true;
      return;
    }
    const int e = b.n++;
    b.id[e] = id;
    b.d[e] = d;
    for (int a = 0; a < 3; ++a) {
      b.nrm[e][a] = n[a];
      b.P[e][a] = x[a] - d * n[a];
    }
    b.root[e] = e;
  });
}

/// idx = the band entries that are multi-leaf instances. Returns their count.
template <class SD>
KOKKOS_INLINE_FUNCTION int multiLeafEntries(const SD& s, const Band& b, int* idx) {
  int ni = 0;
  for (int i = 0; i < b.n; ++i)
    if (s.multi(idLeaf(b.id[i])) != 0)
      idx[ni++] = i;
  return ni;
}

/// The root of band entry i in the class forest, halving the path on the way (union-find).
KOKKOS_INLINE_FUNCTION int classRoot(Band& b, int i) {
  while (b.root[i] != i) {
    b.root[i] = b.root[b.root[i]];
    i = b.root[i];
  }
  return i;
}

/// Joins the classes of roots ri and rj under the smaller root.
KOKKOS_INLINE_FUNCTION void joinClasses(Band& b, int ri, int rj) {
  if (ri != rj) {
    if (ri > rj)
      b.root[ri] = rj;
    else
      b.root[rj] = ri;
  }
}

/// morse_cvx2.classes: H.8.2 coincidence classes over the band. Leaves of one particle image
/// (owner, image) whose nearest points lie within ds; union-find, the representative the member
/// with the smallest canonical key (the smallest band index). Only multi-leaf particles take part.
template <class SD>
KOKKOS_INLINE_FUNCTION void bandClasses(const SD& s, Band& b, Real ds) {
  for (int i = 0; i < b.n; ++i)
    b.root[i] = i;
  b.sep = 0.0;
  int idx[kBandCap];
  const int ni = multiLeafEntries(s, b, idx);
  if (ni < 2)
    return;
  for (int a = 0; a < ni; ++a) {
    const int i = idx[a];
    const int oi = s.owner(idLeaf(b.id[i]));
    const std::uint64_t ki = b.id[i] & 0xffffffull;
    for (int c = a + 1; c < ni; ++c) {
      const int j = idx[c];
      if (s.owner(idLeaf(b.id[j])) != oi || (b.id[j] & 0xffffffull) != ki)
        continue;
      const Real dij = dist3(b.P[i], b.P[j]);
      if (dij <= ds) {
        b.sep = pyMax(b.sep, dij);
        const int ri = classRoot(b, i), rj = classRoot(b, j);
        joinClasses(b, ri, rj);
      }
    }
  }
  for (int i = 0; i < b.n; ++i)
    b.root[i] = classRoot(b, i);
}

/// morse_cvx2.reduced_T: the sorted representatives of the band classes holding a member of T (a
/// member outside the band keeps itself). Returns |TR|; TR == T when every class is a singleton.
KOKKOS_INLINE_FUNCTION int reducedT(const std::uint64_t* T, int k, const Band& b,
                                    std::uint64_t* TR) {
  int n = 0;
  for (int i = 0; i < k; ++i) {
    std::uint64_t r = T[i];
    for (int e = 0; e < b.n; ++e)
      if (b.id[e] == T[i]) {
        r = b.id[b.root[e]];
        break;
      }
    bool dup = false;
    for (int j = 0; j < n; ++j)
      if (TR[j] == r)
        dup = true;
    if (dup)
      continue;
    int p = n++;
    while (p > 0 && TR[p - 1] > r) {
      TR[p] = TR[p - 1];
      --p;
    }
    TR[p] = r;
  }
  return n;
}

/// key_of (G.2.3): the sorted A* as (l, k - k0) leaf-image ids, (l0, k0) its least member.
KOKKOS_INLINE_FUNCTION void keyOf(const std::uint64_t* A, int n, std::uint64_t* key) {
  const long k0 = idKx(A[0]), k1 = idKy(A[0]), k2 = idKz(A[0]);
  for (int i = 0; i < n; ++i)
    key[i] = leafImageId(idLeaf(A[i]), idKx(A[i]) - k0, idKy(A[i]) - k1, idKz(A[i]) - k2);
}

// ------------------------------------------------------------------ isolation and plateau

/// morse_cvx.analyse + H_lambda_L at x over the leaves LA (M.3.4 constants): the active set
/// (gap <= 1e-10 max(l_u, phi)), its distinct nearest points (merged at 1e-9 l_u), Wolfe's
/// multipliers, L = the right singular vectors of the centred normals beyond rank = daff, and the
/// smallest eigenvalue of sum lam_i Hess d_i on L (central differences of exact gradients, step
/// 1e-6 l_u). NaN when L is empty.
template <class SD>
KOKKOS_INLINE_FUNCTION Real hLambdaL(const SD& s, const std::uint64_t* LA, int nL, const Real* x,
                                     Real lu) {
  Real D[kBandCap], N[kBandCap][3], P[kBandCap][3];
  Real f = 0.0;
  for (int i = 0; i < nL; ++i) {
    D[i] = evalId(s, LA[i], x, N[i]);
    for (int a = 0; a < 3; ++a)
      P[i][a] = x[a] - D[i] * N[i][a];
    f = i == 0 ? D[i] : pyMin(f, D[i]);
  }
  const Real tol = 1e-10 * pyMax(lu, f);
  int A[kBandCap];
  int nA = 0;
  for (int i = 0; i < nL; ++i)
    if (D[i] - f <= tol)
      A[nA++] = i;
  int reps[kBandCap];
  const int nr = distinctPts(P, A, nA, 1e-9 * lu, reps);
  if (nr > kGammaCap)
    return Kokkos::Experimental::quiet_NaN_v<Real>;
  Real Ns[kGammaCap][3], Ps[kGammaCap][3], lam[kGammaCap], g[3];
  for (int r = 0; r < nr; ++r)
    for (int a = 0; a < 3; ++a) {
      Ns[r][a] = N[A[reps[r]]][a];
      Ps[r][a] = P[A[reps[r]]][a];
    }
  (void)minNorm(Ns, nr, g, lam);
  Real M[kSvdRows][kSvdCols], V[kSvdCols][kSvdCols], sig[kSvdCols];
  Real mean[3] = {0, 0, 0};
  if (nr > 1) {
    for (int a = 0; a < 3; ++a) {
      Real acc = Ns[0][a];
      for (int r = 1; r < nr; ++r)
        acc += Ns[r][a];
      mean[a] = acc / Real(nr);
    }
  }
  for (int r = 0; r < nr; ++r)
    for (int a = 0; a < 3; ++a)
      M[r][a] = Ns[r][a] - mean[a];
  jacobiSvd(M, nr, 3, V, sig);
  int ord[kSvdCols];
  svdOrder(sig, 3, ord);
  const int rank = daff(Ps, nr, lu);
  const int q = 3 - rank;
  if (q <= 0)
    return Kokkos::Experimental::quiet_NaN_v<Real>;
  const Real hfd = 1e-6 * lu;
  Real H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  for (int r = 0; r < nr; ++r) {
    const std::uint64_t id = LA[A[reps[r]]];
    for (int a = 0; a < 3; ++a) {
      Real xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[a] = x[a] + hfd;
      xm[a] = x[a] - hfd;
      Real gp[3], gm[3];
      (void)evalId(s, id, xp, gp);
      (void)evalId(s, id, xm, gm);
      for (int b = 0; b < 3; ++b)
        H[b][a] += lam[r] * (gp[b] - gm[b]) / (2.0 * hfd);
    }
  }
  Real Hs[3][3];
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      Hs[a][b] = 0.5 * (H[a][b] + H[b][a]);
  Real S[3][3];
  for (int i = 0; i < q; ++i) {  // Lb H Lb^T, Lb rows = V columns ord[rank..2]
    for (int j = 0; j < q; ++j) {
      const int ci = ord[rank + i], cj = ord[rank + j];
      Real acc = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          acc += V[a][ci] * Hs[a][b] * V[b][cj];
      S[i][j] = acc;
    }
  }
  return symMinEig(S, q);
}

/// status2_test.plateau_extent (M.3.4 constants): per side, steps of 0.01 h_min along +-b while
/// F_A stays m (ptp and |max - m| <= 1e-10 l_u) and phi >= m - 1e-10 l_u (Verlet queries),
/// up to 20 h_min.
template <class SD>
KOKKOS_INLINE_FUNCTION void plateauExtent(const SD& s, const std::uint64_t* LA, int nL,
                                          const Real* x, const Real* b, Real m, Real lu,
                                          Real* ext) {
  const Real h = s.h_min;
  const Real step = 0.01, smax = 20.0;
  const Real tol = 1e-10 * lu;
  Verlet v;
  verletBuild(s, x, v);
  for (int side = 0; side < 2; ++side) {
    const Real sgn = side == 0 ? 1.0 : -1.0;
    Real st = 0.0;
    while (st < smax) {
      const Real c = sgn * (st + step) * h;
      const Real y[3] = {x[0] + c * b[0], x[1] + c * b[1], x[2] + c * b[2]};
      Real dmax = 0.0, dmin = 0.0, nn[3];
      for (int i = 0; i < nL; ++i) {
        const Real d = evalId(s, LA[i], y, nn);
        dmax = i == 0 ? d : pyMax(dmax, d);
        dmin = i == 0 ? d : pyMin(dmin, d);
      }
      if (verletStale(s, v, y))
        verletBuild(s, y, v);
      const Real ph = phiVerlet(s, v, y);
      if (dmax - dmin > tol || Kokkos::fabs(dmax - m) > tol || ph < m - tol)
        break;
      st += step;
    }
    ext[side] = st;
  }
}

// ------------------------------------------------------------------ CERT (morse_cvx2.cert)

struct CertConsts {
  int index = 3;
  bool window = false;
};

/// A* and the window key at a point: the plain band (no classes) d <= F + 1e-6 tau.
template <class SD>
KOKKOS_INLINE_FUNCTION int plainActive(const SD& s, const Real* x, Real F, Real tau, Band& b,
                                       std::uint64_t* A, int* pos) {
  bandAt(s, x, F + 1e-6 * tau + s.mu, b);
  int n = 0;
  for (int e = 0; e < b.n; ++e)
    if (b.d[e] <= F + 1e-6 * tau) {
      A[n] = b.id[e];
      pos[n] = e;
      ++n;
    }
  return n;
}

/// Phase-1b counters of a record (E-M5): solves that entered it, the largest iteration count, the
/// halvings summed, QPs without a surviving support, and fixed-point stops (E-M6).
KOKKOS_INLINE_FUNCTION void p1bCount(const Descent& d, CertRecord& o) {
  o.p1b = std::int8_t(o.p1b + d.p1b);
  o.p1bIt = d.p1bIt > o.p1bIt ? d.p1bIt : o.p1bIt;
  o.p1bLs += d.p1bLs;
  o.noQp = std::int8_t(o.noQp + d.noQp);
  o.p1bFixed = std::int8_t(o.p1bFixed + d.p1bFixed);
}

/// T = the k ids of Tin in canonical order (insertion sort); the record's T and TR start as T.
KOKKOS_INLINE_FUNCTION void certCanonicalT(const std::uint64_t* Tin, int k, std::uint64_t* T,
                                           CertRecord& o) {
  for (int i = 0; i < k; ++i) {  // canonical order
    const std::uint64_t v = Tin[i];
    int p = i;
    while (p > 0 && T[p - 1] > v) {
      T[p] = T[p - 1];
      --p;
    }
    T[p] = v;
  }
  o.nT = std::int8_t(k);
  for (int i = 0; i < k; ++i) {
    o.T[i] = T[i];
    o.TR[i] = T[i];
  }
  o.nTR = std::int8_t(k);
}

/// The record of a descent that hit its cap at xs (value F): uncertified, cause kCauseDescCap.
KOKKOS_INLINE_FUNCTION void recordDescCap(CertRecord& o, const Real* xs, Real F) {
  for (int a = 0; a < 3; ++a)
    o.x[a] = xs[a];
  o.F = F;
  o.raw = kRawUncertified;
  o.cause = kCauseDescCap;
  o.cls = kRawUncertified;
}

/// Some leaf of T is a multi-leaf instance (H.8.2's reduction applies).
template <class SD>
KOKKOS_INLINE_FUNCTION bool anyMultiLeaf(const SD& s, const std::uint64_t* T, int k) {
  bool multiT = false;
  for (int i = 0; i < k; ++i)
    if (s.multi(idLeaf(T[i])) != 0)
      multiT = true;
  return multiT;
}

/// TR (kR ids) equals T (k ids), entry by entry.
KOKKOS_INLINE_FUNCTION bool sameIds(const std::uint64_t* T, int k, const std::uint64_t* TR,
                                    int kR) {
  bool same = kR == k;
  for (int i = 0; same && i < k; ++i)
    same = TR[i] == T[i];
  return same;
}

/// The record of a reduction T -> TR: TR, the leaves dropped, and whether TR left T (repOut).
KOKKOS_INLINE_FUNCTION void recordReduction(const std::uint64_t* T, int k, const std::uint64_t* TR,
                                            int kR, CertRecord& o) {
  o.nTR = std::int8_t(kR);
  for (int i = 0; i < kR; ++i)
    o.TR[i] = TR[i];
  o.nred = k - kR;
  bool out = false;
  for (int i = 0; i < kR; ++i) {
    bool inT = false;
    for (int j = 0; j < k; ++j)
      inT = inT || TR[i] == T[j];
    out = out || !inT;
  }
  o.repOut = out ? 1 : 0;
}

/// (c2) on the band: A* = the representatives within 1e-6 tau of F and the other class members
/// within delta_s (ids and band positions); intr is raised by any entry below F by the same
/// margins. Returns |A*|.
KOKKOS_INLINE_FUNCTION int activeBand(const Band& b, Real F, Real tau, Real ds,
                                      std::uint64_t* Astar, int* am, bool& intr) {
  int nA = 0;
  for (int e = 0; e < b.n; ++e) {
    const bool rep = b.root[e] == e;
    const bool act = rep ? b.d[e] <= F + 1e-6 * tau : b.d[e] <= F + ds;
    if (act) {
      Astar[nA] = b.id[e];
      am[nA] = e;
      ++nA;
    }
    if (rep ? b.d[e] < F - 1e-6 * tau : b.d[e] < F - ds)
      intr = true;
  }
  return nA;
}

/// ncls += the active classes (a member in A*) with more than one member.
KOKKOS_INLINE_FUNCTION void activeClasses(const Band& b, const int* am, int nA, int& ncls) {
  for (int e = 0; e < b.n; ++e) {  // active classes with more than one member
    if (b.root[e] != e)
      continue;
    bool active = false;
    int members = 0;
    for (int j = 0; j < b.n; ++j)
      if (b.root[j] == e)
        ++members;
    for (int j = 0; j < nA; ++j)
      if (b.root[am[j]] == e)
        active = true;
    if (active && members > 1)
      ++ncls;
  }
}

/// Every id of T is in A*.
KOKKOS_INLINE_FUNCTION bool idsInA(const std::uint64_t* T, int k, const std::uint64_t* Astar,
                                   int nA) {
  bool inA = true;
  for (int i = 0; i < k; ++i) {
    bool f = false;
    for (int j = 0; j < nA; ++j)
      f = f || Astar[j] == T[i];
    inA = inA && f;
  }
  return inA;
}

/// gi = the band roots of the active classes, in order of first appearance in A*. Returns their
/// count.
KOKKOS_INLINE_FUNCTION int gammaClasses(const Band& b, const int* am, int nA, int* gi) {
  int ng = 0;
  for (int j = 0; j < nA; ++j) {
    const int r = b.root[am[j]];
    bool seen = false;
    for (int q = 0; q < ng; ++q)
      seen = seen || gi[q] == r;
    if (!seen)
      gi[ng++] = r;
  }
  return ng;
}

/// p = sum_r lam_r GN_r, per axis in r order.
KOKKOS_INLINE_FUNCTION void weightedNormal(const Real (*GN)[3], const Real* lam, int nG, Real* p) {
  for (int a = 0; a < 3; ++a) {
    Real acc = 0.0;
    for (int r = 0; r < nG; ++r)
      acc += GN[r][a] * lam[r];
    p[a] = acc;
  }
}

/// AP = the n distinct contact points b.P[pos[rp[r]]] of the band.
KOKKOS_INLINE_FUNCTION void bandPoints(const Band& b, const int* pos, const int* rp, int n,
                                       Real (*AP)[3]) {
  for (int r = 0; r < n; ++r)
    for (int a = 0; a < 3; ++a)
      AP[r][a] = b.P[pos[rp[r]]][a];
}

/// The window key frame: the periodic image of the key's least member id.
KOKKOS_INLINE_FUNCTION void setKeyFrame(CertRecord& o, std::uint64_t id) {
  o.wk0[0] = std::int16_t(idKx(id));
  o.wk0[1] = std::int16_t(idKy(id));
  o.wk0[2] = std::int16_t(idKz(id));
}

/// An isolated window point (status 0): xw = xp = xm = x, n = nh.
KOKKOS_INLINE_FUNCTION void recordIsolated(CertRecord& o, const Real* x, const Real* nh) {
  o.status = 0;
  for (int a = 0; a < 3; ++a) {
    o.xw[a] = x[a];
    o.xp[a] = x[a];
    o.xm[a] = x[a];
    o.n[a] = nh[a];
  }
}

/// A plateau window (status 1): its extent ext (in h) along nh, ends xp, xm and midpoint xw.
KOKKOS_INLINE_FUNCTION void recordPlateau(CertRecord& o, const Real* x, const Real* ext, Real h,
                                          const Real* nh) {
  o.status = 1;
  o.ext[0] = ext[0];
  o.ext[1] = ext[1];
  for (int a = 0; a < 3; ++a) {
    o.xp[a] = x[a] + ext[0] * h * nh[a];
    o.xm[a] = x[a] - ext[1] * h * nh[a];
    o.xw[a] = 0.5 * (o.xp[a] + o.xm[a]);
    o.n[a] = nh[a];
  }
}

/// CERT(T, index) with the H.8.2 reduction, and for windows the isolation / plateau geometry.
template <class SD>
KOKKOS_INLINE_FUNCTION void certOne(const SD& s, const std::uint64_t* Tin, int k,
                                    const CertConsts& c, Band& b, CertRecord& o) {
  const Real h = s.h_min;
  const Real lu = 40.0 * h;  // M.3.4
  const Real ds = 1e-3 * h;  // H.8.2 delta_s
  std::uint64_t T[kTCap];
  certCanonicalT(Tin, k, T, o);
  // Phase 1 + 2 on T
  Real x0[3];
  tStart(s, T, k, x0);
  Descent d1;
  descend(s, T, k, x0, d1);
  o.it1 = d1.it;
  p1bCount(d1, o);
  Real xs[3] = {d1.x[0], d1.x[1], d1.x[2]};
  if (d1.cap) {
    recordDescCap(o, xs, d1.F);
    return;
  }
  bool polished = polishTrigger(s, T, k, xs);
  Real res = -1.0;
  int steps = 0;
  if (polished)
    res = polishKkt(s, T, k, xs, pyMax(d1.F, h), lu, steps);
  std::uint64_t TR[kTCap];
  int kR = k;
  for (int i = 0; i < k; ++i)
    TR[i] = T[i];
  bool haveBand = false;
  const bool multiT = anyMultiLeaf(s, T, k);
  Real Dt[kTCap], Nt[kTCap][3];
  if (multiT) {  // H.8.2's reduction
    const Real Fs = evalSet(s, T, k, xs, {Dt, Nt});
    bandAt(s, xs, Fs + pyMax(1e-6 * pyMax(Fs, h), ds) + s.mu, b);
    if (b.overflow) {
      o.overflow |= 1;
      return;
    }
    bandClasses(s, b, ds);
    haveBand = true;
    kR = reducedT(T, k, b, TR);
    const bool same = sameIds(T, k, TR, kR);
    if (!same) {
      recordReduction(T, k, TR, kR, o);
      Real x0r[3];
      tStart(s, TR, kR, x0r);
      Descent dr;
      descend(s, TR, kR, x0r, dr);
      o.it1 = dr.it;
      p1bCount(dr, o);
      const Real xold[3] = {xs[0], xs[1], xs[2]};
      for (int a = 0; a < 3; ++a)
        xs[a] = dr.x[a];
      if (dr.cap) {
        recordDescCap(o, xs, dr.F);
        return;
      }
      polished = polishTrigger(s, TR, kR, xs);
      res = -1.0;
      steps = 0;
      if (polished)
        res = polishKkt(s, TR, kR, xs, pyMax(dr.F, h), lu, steps);
      o.dxH = dist3(xs, xold) / h;
      haveBand = false;
      if (polished) {
        const Real Fr = evalSet(s, TR, kR, xs, {Dt, Nt});
        bandAt(s, xs, Fr + pyMax(1e-6 * pyMax(Fr, h), ds) + s.mu, b);
        if (b.overflow) {
          o.overflow |= 1;
          return;
        }
        bandClasses(s, b, ds);
        haveBand = true;
      }
    }
  }
  Real x[3] = {xs[0], xs[1], xs[2]};
  const Real F = evalSet(s, TR, kR, x, {Dt, Nt});
  for (int a = 0; a < 3; ++a)
    o.x[a] = x[a];
  o.F = F;
  o.itN = steps;
  o.kkt = res;
  if (F <= 0.0) {
    o.raw = kRawNopoint;
    o.cause = kCauseNopoint;
    o.cls = kRawAbsent;
    return;
  }
  const Real tau = pyMax(F, h);
  if (!polished) {
    o.raw = kRawInactive;
    o.cause = kCauseInactive;
    o.cls = kRawAbsent;
    return;
  }
  const bool c1 = res <= 1e-10;
  if (!haveBand) {
    bandAt(s, x, F + pyMax(1e-6 * tau, ds) + s.mu, b);
    if (b.overflow) {
      o.overflow |= 1;
      return;
    }
    bandClasses(s, b, ds);
  }
  // (c2) on the band: representatives at 1e-6 tau, other class members at delta_s
  std::uint64_t Astar[kBandCap];
  int am[kBandCap];
  bool intr = b.phi < F - ds;  // band reach (M.3.3): an intruder whatever its class
  int ncls = 0;
  const int nA = activeBand(b, F, tau, ds, Astar, am, intr);
  activeClasses(b, am, nA, ncls);
  o.nA = nA;
  o.intruder = intr ? 1 : 0;
  o.ncls = ncls;
  o.sepH = b.sep / h;
  const bool inA = idsInA(T, k, Astar, nA);
  if (!(inA && !intr)) {
    o.raw = c1 ? kRawAbsent : kRawUncertified;
    o.cause = c1 ? kCauseC2 : kCauseC1C2;
    o.cls = o.raw;
    return;
  }
  // (c3), (c4): one Gamma point per active class (first appearance in A*), merged at 1e-9 tau
  int gi[kBandCap];
  const int ng = gammaClasses(b, am, nA, gi);
  int greps[kBandCap];
  const int nG = distinctPts(b.P, gi, ng, 1e-9 * tau, greps);
  if (nG > kGammaCap) {
    o.overflow |= 2;
    return;
  }
  Real GN[kGammaCap][3], GP[kGammaCap][3], lam[kGammaCap], lamL[kGammaCap], g[3];
  for (int r = 0; r < nG; ++r)
    for (int a = 0; a < 3; ++a) {
      GN[r][a] = b.nrm[gi[greps[r]]][a];
      GP[r][a] = b.P[gi[greps[r]]][a];
    }
  const Real mn = minNorm(GN, nG, g, lam);
  Real p[3];
  weightedNormal(GN, lam, nG, p);
  bool qpCap = false;
  const bool qp = leastNormLambda({GN, nG}, p, lam, lamL, qpCap);
  Real lmin = lamL[0];
  for (int r = 1; r < nG; ++r)
    lmin = pyMin(lmin, lamL[r]);
  const int ind = daff(GP, nG, lu);
  const bool c3 = mn <= 1e-9 && lmin > 1e-8;
  o.nG = nG;
  o.index = ind;
  o.lmin = lmin;
  o.mn = mn;
  o.qp = qp ? 1 : 0;
  o.qpCap = qpCap ? 1 : 0;
  if (nA > kKeyCap) {
    o.overflow |= 4;
    return;
  }
  keyOf(Astar, nA, o.key);
  o.nKey = std::int8_t(nA);
  if (!c1) {
    o.raw = kRawUncertified;
    o.cause = kCauseC1;
  } else if (c3 && ind == c.index) {
    o.raw = kRawCertified;
    o.cause = kCauseCertified;
  } else {
    o.raw = kRawAbsent;
    o.cause = c3 ? kCauseIndex : kCauseC3;
  }
  o.cls = o.raw;
  if (!(c.window && o.raw == kRawCertified))
    return;
  // ---- window geometry (morse_win.solve_subset)
  std::uint64_t LA[kBandCap];
  int pos[kBandCap];
  const int nL = plainActive(s, x, F, tau, b, LA, pos);
  if (b.overflow) {
    o.overflow |= 1;
    return;
  }
  int rp[kBandCap];
  const int nP = distinctPts(b.P, pos, nL, 1e-9 * tau, rp);
  if (nP > kSvdRows) {
    o.overflow |= 2;
    return;
  }
  Real AP[kSvdRows][3];
  bandPoints(b, pos, rp, nP, AP);
  Real nh[3];
  axisOf(AP, nP, nh);
  const Real HL = hLambdaL(s, LA, nL, x, lu);
  o.HL = HL;
  for (int i = 0; i < o.nKey; ++i)
    o.wkey[i] = o.key[i];
  o.nWKey = o.nKey;
  setKeyFrame(o, Astar[0]);  // key frame: the image of A*'s least member (M.1.5 P5d)
  if (Kokkos::isfinite(HL) && HL * F >= 1e-4) {
    recordIsolated(o, x, nh);
    return;
  }
  Real ext[2];
  plateauExtent(s, LA, nL, x, nh, F, lu, ext);
  recordPlateau(o, x, ext, h, nh);
  if (pyMax(ext[0], ext[1]) >= 20.0 - 1e-12) {
    o.cls = kRawUncertified;
    o.cause = kCausePlateauCap;
    return;
  }
  const int nW = plainActive(s, o.xw, F, tau, b, LA, pos);
  if (b.overflow || nW > kKeyCap) {
    o.overflow |= b.overflow ? 1 : 4;
    return;
  }
  keyOf(LA, nW, o.wkey);
  o.nWKey = std::int8_t(nW);
  setKeyFrame(o, LA[0]);
  const int nPw = distinctPts(b.P, pos, nW, 1e-9 * tau, rp);
  if (nPw > kSvdRows) {
    o.overflow |= 2;
    return;
  }
  bandPoints(b, pos, rp, nPw, AP);
  axisOf(AP, nPw, o.n);
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_CERT_HPP
