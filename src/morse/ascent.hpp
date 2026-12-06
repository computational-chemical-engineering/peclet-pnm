#ifndef PECLET_PNM_MORSE_ASCENT_HPP
#define PECLET_PNM_MORSE_ASCENT_HPP
/// Morse route P2: ASC pass 1 — Wolfe's minimum-norm
/// point, the ascent kernel, the S set with the keep-10 rule.
///
/// INCLUDED ONLY BY src/morse/stages.cpp (floating-point contraction off on both backends). Every
/// expression is a statement-by-statement transcription of the study's frozen numba kernels
/// (raw/snap_x3/morse_asc.py `_solve_small`, `minnorm`, `_asc`): the operation order is the
/// definition, so do not "simplify" an expression and do not reorder a sum. Python's two-argument
/// min / max are pyMin / pyMax (leaf.hpp).
///
/// Candidate sets (M.1.2): numba scans its bucket list at every point; here the leaf images come
/// from the per-thread Verlet list (or the coarse list on Verlet overflow). Every quantity read is
/// a min or an order-preserving filter over a superset of C(x), visited in canonical (l, k) order,
/// so it equals numba's value. The list is rebuilt when |x - x_r| > Delta before a step and before
/// the S set is read.

#include <cstdint>

#include "leaf.hpp"

namespace pnm::morse {

/// Active-normal capacity per ascent (M.1.3, R-M6); overflow throws (collectively, by the caller).
inline constexpr int kActiveCap = 32;
/// |S| kept (morse_asc.SMAX_CAP): the 10 smallest d, stable on canonical order.
inline constexpr int kSCap = 10;
/// Fill of the unused S rows (asc_batch: -(1 << 40)).
inline constexpr std::int64_t kSFill = -(std::int64_t(1) << 40);

/// morse_asc._solve_small: Gaussian elimination with partial pivoting on the leading m x m block
/// (in place); false when singular.
KOKKOS_INLINE_FUNCTION bool solveSmall(Real (*A)[6], Real* b, int m) {
  for (int c = 0; c < m; ++c) {
    int p = c;
    for (int r = c + 1; r < m; ++r)
      if (Kokkos::fabs(A[r][c]) > Kokkos::fabs(A[p][c]))
        p = r;
    if (Kokkos::fabs(A[p][c]) < 1e-300)
      return false;
    if (p != c) {
      for (int j = 0; j < m; ++j) {
        const Real t = A[c][j];
        A[c][j] = A[p][j];
        A[p][j] = t;
      }
      const Real t = b[c];
      b[c] = b[p];
      b[p] = t;
    }
    for (int r = c + 1; r < m; ++r) {
      const Real fct = A[r][c] / A[c][c];
      for (int j = c; j < m; ++j)
        A[r][j] -= fct * A[c][j];
      b[r] -= fct * b[c];
    }
  }
  for (int c = m - 1; c >= 0; --c) {
    Real s = b[c];
    for (int j = c + 1; j < m; ++j)
      s -= A[c][j] * b[j];
    b[c] = s / A[c][c];
  }
  return true;
}

/// morse_asc.minnorm: Wolfe's minimum-norm point of conv{V[0..k-1]} (canonical order), tolerance
/// 1e-14. Writes g, returns |g|. (numba indexes V through idx; here V holds the k points in that
/// order, which is the same arithmetic.) lam (optional, k entries) receives the barycentric
/// weights of g (the corral's weights, 0 off the corral; M.3.3 seeds the KKT polish with them);
/// writing them changes no arithmetic.
KOKKOS_INLINE_FUNCTION Real minNorm(const Real (*V)[3], int k, Real* g, Real* lam = nullptr) {
  const Real tol = 1e-14;
  int S[5];
  Real w[5];
  Real v[5];
  Real A[6][6];
  Real rhs[6];
  Real x[3];
  // step 0: the point of least norm (first on ties)
  int best = 0;
  Real bn = 1e300;
  Real vmax = 0.0;
  for (int i = 0; i < k; ++i) {
    const Real q = V[i][0] * V[i][0] + V[i][1] * V[i][1] + V[i][2] * V[i][2];
    vmax = pyMax(vmax, q);
    if (q < bn) {
      bn = q;
      best = i;
    }
  }
  int ns = 1;
  S[0] = best;
  w[0] = 1.0;
  for (int a = 0; a < 3; ++a)
    x[a] = V[best][a];
  for (int major = 0; major < 200; ++major) {
    const Real xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    if (xx <= tol * tol * vmax)
      break;
    int j = -1;
    Real jd = 1e300;
    for (int i = 0; i < k; ++i) {
      const Real dd = x[0] * V[i][0] + x[1] * V[i][1] + x[2] * V[i][2];
      if (dd < jd) {
        jd = dd;
        j = i;
      }
    }
    if (jd >= xx - tol * vmax)
      break;
    bool inS = false;
    for (int s = 0; s < ns; ++s)
      if (S[s] == j)
        inS = true;
    if (inS || ns == 5)
      break;
    S[ns] = j;
    w[ns] = 0.0;
    ns += 1;
    while (true) {  // minor cycle
      const int m = ns + 1;
      for (int r = 0; r < ns; ++r) {
        for (int c = 0; c < ns; ++c)
          A[r][c] = V[S[r]][0] * V[S[c]][0] + V[S[r]][1] * V[S[c]][1] + V[S[r]][2] * V[S[c]][2];
        A[r][ns] = 1.0;
        A[ns][r] = 1.0;
        rhs[r] = 0.0;
      }
      A[ns][ns] = 0.0;
      rhs[ns] = 1.0;
      const bool ok = solveSmall(A, rhs, m);
      if (!ok) {  // affinely dependent corral: drop the newest point
        ns -= 1;
        break;
      }
      bool allpos = true;
      for (int s = 0; s < ns; ++s) {
        v[s] = rhs[s];
        if (v[s] <= tol)
          allpos = false;
      }
      if (allpos) {
        for (int s = 0; s < ns; ++s)
          w[s] = v[s];
        break;
      }
      Real th = 1.0;
      for (int s = 0; s < ns; ++s)
        if (v[s] <= tol && w[s] - v[s] > 0.0)
          th = pyMin(th, w[s] / (w[s] - v[s]));
      int nn = 0;
      for (int s = 0; s < ns; ++s) {
        const Real ws = th * v[s] + (1.0 - th) * w[s];
        if (ws > tol) {
          S[nn] = S[s];
          w[nn] = ws;
          nn += 1;
        }
      }
      if (nn == ns) {  // numerical guard: drop the smallest weight
        int sm = 0;
        for (int s = 1; s < ns; ++s)
          if (w[s] < w[sm])
            sm = s;
        nn = 0;
        for (int s = 0; s < ns; ++s) {
          if (s != sm) {
            S[nn] = S[s];
            w[nn] = w[s];
            nn += 1;
          }
        }
      }
      ns = nn;
      Real sw = 0.0;
      for (int s = 0; s < ns; ++s)
        sw += w[s];
      for (int s = 0; s < ns; ++s)
        w[s] /= sw;
    }
    for (int a = 0; a < 3; ++a) {
      x[a] = 0.0;
      for (int s = 0; s < ns; ++s)
        x[a] += w[s] * V[S[s]][a];
    }
  }
  for (int a = 0; a < 3; ++a)
    g[a] = x[a];
  if (lam != nullptr) {
    for (int i = 0; i < k; ++i)
      lam[i] = 0.0;
    for (int s = 0; s < ns; ++s)
      lam[S[s]] = w[s];
  }
  return Kokkos::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}

/// Constants of one ASC run (M.1.3; morse_asc.ascend): s0 = h_min/20 (cells), s_max, s_min =
/// 1e-7 h_min, the iteration cap round(20000 max(1, (h_min/8)/s_max)).
struct AscentConsts {
  Real s0 = 0, smax = 0, smin = 0, h_min = 0;
  long maxit = 0;
};

/// Offer the leaf image (id, d) to the kSCap smallest d held in tD (d order; stable: an earlier
/// offer wins a tie), their ids beside them in tI; kept counts the entries held (at most kSCap).
/// Shared by ascendOne (pass 1) and partition.hpp:sAt (the fallback rungs).
KOKKOS_INLINE_FUNCTION void keepSmallest(Real* tD, std::uint64_t* tI, int& kept, std::uint64_t id,
                                         Real d) {
  int p;
  if (kept < kSCap) {
    p = kept;
    kept += 1;
  } else if (d < tD[kSCap - 1]) {
    p = kSCap - 1;
  } else {
    return;
  }
  while (p > 0 && d < tD[p - 1]) {
    tD[p] = tD[p - 1];
    tI[p] = tI[p - 1];
    --p;
  }
  tD[p] = d;
  tI[p] = id;
}

/// The kept ids of keepSmallest back to canonical order (ids order canonically), copied out to S.
KOKKOS_INLINE_FUNCTION void canonicalS(std::uint64_t* tI, int kept, std::uint64_t* S) {
  for (int a = 1; a < kept; ++a) {
    const std::uint64_t v = tI[a];
    int c = a - 1;
    while (c >= 0 && tI[c] > v) {
      tI[c + 1] = tI[c];
      --c;
    }
    tI[c + 1] = v;
  }
  for (int a = 0; a < kept; ++a)
    S[a] = tI[a];
}

/// The per-start outputs of pass 1 (asc_batch's Y, F, FL, IT, NS, SS) plus counters.
struct AscentResultPoint {
  Real y[3] = {0, 0, 0};
  Real f = 0;
  int flag = 1;  ///< 0 stop, 1 cap
  long it = 0;
  int nS = 0;              ///< |S| before the keep-10 rule
  std::uint64_t S[kSCap];  ///< min(nS, 10) leaf-image ids, canonical order
  int maxActive = 0;       ///< largest active set met
  int rebuilds = 0;        ///< Verlet (re)builds, the first included
  int fallbacks = 0;       ///< builds that overflowed to the coarse list
  bool activeOverflow = false;
};

/// Per-thread ASC state: the Verlet list and the (d, n) of its entries at x (double-buffered with
/// the trial point y). On Verlet overflow the caches are unused and every pass scans the coarse
/// list.
struct AscentScratch {
  Verlet v;
  Real D[2][kVerletCap];
  Real N[2][kVerletCap][3];
};

/// f over the list at x; fills buffer b with (d, n) unless the list overflowed.
template <class SD>
KOKKOS_INLINE_FUNCTION Real ascEval(const SD& s, AscentScratch& w, int b, const Real* x) {
  if (w.v.overflow)
    return phiCoarse(s, x);
  Real f = Kokkos::Experimental::infinity_v<Real>;
  for (int e = 0; e < w.v.n; ++e) {
    const std::uint64_t id = w.v.id[e];
    const Real d = evalImage(s, idLeaf(id), {idKx(id), idKy(id), idKz(id)}, x, w.N[b][e]);
    w.D[b][e] = d;
    if (d < f)
      f = d;
  }
  return f;
}

/// Visit (id, d, n) of the list entries at x in canonical order: buffer b, or the coarse list.
template <class SD, class Visit>
KOKKOS_INLINE_FUNCTION void ascVisit(const SD& s, const AscentScratch& w, int b, const Real* x,
                                     Visit&& visit) {
  if (w.v.overflow) {
    forEachCoarse(s, x, visit);
    return;
  }
  for (int e = 0; e < w.v.n; ++e)
    visit(w.v.id[e], w.D[b][e], w.N[b][e]);
}

/// (Re)build the Verlet list at x and refill buffer b there.
template <class SD>
KOKKOS_INLINE_FUNCTION void ascRebuild(const SD& s, AscentScratch& w, int b, const Real* x,
                                       AscentResultPoint& o) {
  verletBuild(s, x, w.v);
  o.rebuilds += 1;
  if (w.v.overflow)
    o.fallbacks += 1;
  (void)ascEval(s, w, b, x);
}

/// morse_asc._asc: ASC of G.2.2 from x0. Writes y, f, flag, iterations, nS and S (at delta =
/// 1e-6 max(f, h_min), the 10 smallest d if more, canonical order).
template <class SD>
KOKKOS_INLINE_FUNCTION void ascendOne(const SD& sd, const Real* x0, const AscentConsts& k,
                                      AscentScratch& w, AscentResultPoint& o) {
  const Real h_min = k.h_min;
  Real x[3] = {x0[0], x0[1], x0[2]};
  int cur = 0;
  verletBuild(sd, x, w.v);
  o.rebuilds = 1;
  o.fallbacks = w.v.overflow ? 1 : 0;
  Real f = ascEval(sd, w, cur, x);
  Real s = k.s0;
  Real g[3];
  Real y[3];
  Real An[kActiveCap][3];
  int flag = 1;
  long it = 0;
  while (it < k.maxit) {
    it += 1;
    if (verletStale(sd, w.v, x))
      ascRebuild(sd, w, cur, x, o);
    int nA = 0;
    Real gap = Kokkos::Experimental::infinity_v<Real>;
    const Real thrA = f + s;
    const Real thrG = f + h_min;
    // active set {d <= f + s} in canonical order; gap over the others with d <= f + h_min (used
    // only when |A| = 1, where "the others" is numba's j != j0)
    ascVisit(sd, w, cur, x, [&](std::uint64_t, Real d, const Real* n) {
      if (d <= thrA) {
        if (nA < kActiveCap) {
          An[nA][0] = n[0];
          An[nA][1] = n[1];
          An[nA][2] = n[2];
        }
        nA += 1;
      } else if (d <= thrG) {
        gap = pyMin(gap, d - f);
      }
    });
    if (nA > o.maxActive)
      o.maxActive = nA;
    if (nA > kActiveCap) {
      o.activeOverflow = true;
      break;
    }
    Real gn, step;
    if (nA == 1) {
      g[0] = An[0][0];
      g[1] = An[0][1];
      g[2] = An[0][2];
      if (gap == Kokkos::Experimental::infinity_v<Real>)
        gap = h_min;
      step = pyMax(s, 0.5 * gap);
      gn = Kokkos::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    } else {
      gn = minNorm(An, nA, g);
      step = s;
    }
    if (gn <= 1e-12) {
      s = 0.5 * s;
    } else {
      y[0] = x[0] + step * g[0] / gn;
      y[1] = x[1] + step * g[1] / gn;
      y[2] = x[2] + step * g[2] / gn;
      const Real fy = ascEval(sd, w, 1 - cur, y);
      if (fy > f) {
        x[0] = y[0];
        x[1] = y[1];
        x[2] = y[2];
        f = fy;
        cur = 1 - cur;
        s = pyMin(1.5 * s, k.smax);
      } else {
        s = 0.5 * s;
      }
    }
    if (s < k.smin) {
      flag = 0;
      break;
    }
  }
  if (verletStale(sd, w.v, x))
    ascRebuild(sd, w, cur, x, o);
  // S at the first rung; keep the kSCap smallest d (stable: canonical on ties), canonical order
  const Real dl = 1e-6 * pyMax(f, h_min);
  const Real thrS = f + dl;
  int nS = 0, kept = 0;
  Real tD[kSCap];
  std::uint64_t tI[kSCap];
  ascVisit(sd, w, cur, x, [&](std::uint64_t id, Real d, const Real*) {
    if (!(d <= thrS))
      return;
    nS += 1;
    keepSmallest(tD, tI, kept, id, d);
  });
  canonicalS(tI, kept, o.S);  // back to canonical order (ids order canonically)
  o.y[0] = x[0];
  o.y[1] = x[1];
  o.y[2] = x[2];
  o.f = f;
  o.flag = flag;
  o.it = it;
  o.nS = nS;
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_ASCENT_HPP
