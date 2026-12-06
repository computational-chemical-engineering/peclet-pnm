#ifndef PECLET_PNM_MORSE_CERT_QP_HPP
#define PECLET_PNM_MORSE_CERT_QP_HPP
/// Morse CERT, part 1: small linear algebra, leaf sets and Phase 1 / 1b (the epsilon-descent
/// and the simplex-QP SQP) of the device convex solver.
/// Included in place by cert.hpp inside namespace pnm::morse.

// ------------------------------------------------------------------ small linear algebra

/// One-sided Jacobi SVD (Hestenes), cyclic order (p < q), at most kJacobiSweeps sweeps. A (m x n)
/// is overwritten by A V = U Sigma; V (n x n) orthogonal; sig[j] = |column j of A V|. A rotation
/// is skipped when |a_p . a_q| <= eps sqrt(|a_p|^2 |a_q|^2) (eps = DBL_EPSILON); a sweep without
/// a rotation ends the iteration.
KOKKOS_INLINE_FUNCTION void jacobiSvd(Real (*A)[kSvdCols], int m, int n, Real (*V)[kSvdCols],
                                      Real* sig) {
  const Real eps = Kokkos::Experimental::epsilon_v<Real>;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      V[i][j] = i == j ? 1.0 : 0.0;
  for (int sweep = 0; sweep < kJacobiSweeps; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        Real al = 0.0, be = 0.0, ga = 0.0;
        for (int r = 0; r < m; ++r) {
          al += A[r][p] * A[r][p];
          be += A[r][q] * A[r][q];
          ga += A[r][p] * A[r][q];
        }
        if (ga == 0.0 || Kokkos::fabs(ga) <= eps * Kokkos::sqrt(al * be))
          continue;
        const Real zeta = (be - al) / (2.0 * ga);
        const Real t =
            (zeta >= 0.0 ? 1.0 : -1.0) / (Kokkos::fabs(zeta) + Kokkos::sqrt(1.0 + zeta * zeta));
        const Real c = 1.0 / Kokkos::sqrt(1.0 + t * t);
        const Real s = c * t;
        for (int r = 0; r < m; ++r) {
          const Real ap = A[r][p], aq = A[r][q];
          A[r][p] = c * ap - s * aq;
          A[r][q] = s * ap + c * aq;
        }
        for (int r = 0; r < n; ++r) {
          const Real vp = V[r][p], vq = V[r][q];
          V[r][p] = c * vp - s * vq;
          V[r][q] = s * vp + c * vq;
        }
        rotated = true;
      }
    }
    if (!rotated)
      break;
  }
  for (int j = 0; j < n; ++j) {
    Real q = 0.0;
    for (int r = 0; r < m; ++r)
      q += A[r][j] * A[r][j];
    sig[j] = Kokkos::sqrt(q);
  }
}

/// Column order by descending singular value (stable on ties).
KOKKOS_INLINE_FUNCTION void svdOrder(const Real* sig, int n, int* ord) {
  for (int j = 0; j < n; ++j)
    ord[j] = j;
  for (int a = 1; a < n; ++a) {
    const int v = ord[a];
    int c = a - 1;
    while (c >= 0 && sig[ord[c]] < sig[v]) {
      ord[c + 1] = ord[c];
      --c;
    }
    ord[c + 1] = v;
  }
}

KOKKOS_INLINE_FUNCTION Real sigMax(const Real* sig, int n) {
  Real s = 0.0;
  for (int j = 0; j < n; ++j)
    s = pyMax(s, sig[j]);
  return s;
}

/// The Jacobi SVD of an m x n matrix A as the pseudo-inverse applications read it: av = A V (the
/// matrix jacobiSvd left in place of A), v = V and the singular values sig.
struct SvdFactors {
  const Real (*av)[kSvdCols];
  const Real (*v)[kSvdCols];
  const Real* sig;
  int m, n;
};

/// Least squares x = A^+ b (numpy lstsq semantics: singular values <= rcond sigma_max are zero)
/// from the Jacobi SVD of A (m x n): x = sum_j V_j (a_j . b) / sigma_j^2, a_j = column j of A V.
KOKKOS_INLINE_FUNCTION void pinvApply(const SvdFactors& f, const Real* b, Real rcond, Real* x) {
  const Real(*AV)[kSvdCols] = f.av;
  const Real(*V)[kSvdCols] = f.v;
  const Real* sig = f.sig;
  const int m = f.m, n = f.n;
  const Real cut = rcond * sigMax(sig, n);
  for (int i = 0; i < n; ++i)
    x[i] = 0.0;
  for (int j = 0; j < n; ++j) {
    if (!(sig[j] > cut))
      continue;
    Real ab = 0.0;
    for (int r = 0; r < m; ++r)
      ab += AV[r][j] * b[r];
    const Real c = ab / (sig[j] * sig[j]);
    for (int i = 0; i < n; ++i)
      x[i] += V[i][j] * c;
  }
}

/// x = (A^T)^+ b from the Jacobi SVD of A (m x n): x = sum_j a_j (v_j . b) / sigma_j^2 (m entries).
KOKKOS_INLINE_FUNCTION void pinvTApply(const SvdFactors& f, const Real* b, Real rcond, Real* x) {
  const Real(*AV)[kSvdCols] = f.av;
  const Real(*V)[kSvdCols] = f.v;
  const Real* sig = f.sig;
  const int m = f.m, n = f.n;
  const Real cut = rcond * sigMax(sig, n);
  for (int r = 0; r < m; ++r)
    x[r] = 0.0;
  for (int j = 0; j < n; ++j) {
    if (!(sig[j] > cut))
      continue;
    Real vb = 0.0;
    for (int i = 0; i < n; ++i)
      vb += V[i][j] * b[i];
    const Real c = vb / (sig[j] * sig[j]);
    for (int r = 0; r < m; ++r)
      x[r] += AV[r][j] * c;
  }
}

/// Smallest eigenvalue of a symmetric q x q matrix (q <= 3): cyclic Jacobi, at most
/// kJacobiSweeps sweeps, an element |a_pq| <= eps (|a_pp| + |a_qq|) / 2 is skipped.
KOKKOS_INLINE_FUNCTION Real symMinEig(Real (*S)[3], int q) {
  const Real eps = Kokkos::Experimental::epsilon_v<Real>;
  for (int sweep = 0; sweep < kJacobiSweeps; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < q - 1; ++p) {
      for (int r = p + 1; r < q; ++r) {
        const Real apr = S[p][r];
        if (apr == 0.0 ||
            Kokkos::fabs(apr) <= eps * 0.5 * (Kokkos::fabs(S[p][p]) + Kokkos::fabs(S[r][r])))
          continue;
        const Real th = (S[r][r] - S[p][p]) / (2.0 * apr);
        const Real t = (th >= 0.0 ? 1.0 : -1.0) / (Kokkos::fabs(th) + Kokkos::sqrt(th * th + 1.0));
        const Real c = 1.0 / Kokkos::sqrt(t * t + 1.0);
        const Real s = t * c;
        for (int k = 0; k < q; ++k) {  // S <- S G
          const Real a = S[k][p], b = S[k][r];
          S[k][p] = c * a - s * b;
          S[k][r] = s * a + c * b;
        }
        for (int k = 0; k < q; ++k) {  // S <- G^T S
          const Real a = S[p][k], b = S[r][k];
          S[p][k] = c * a - s * b;
          S[r][k] = s * a + c * b;
        }
        rotated = true;
      }
    }
    if (!rotated)
      break;
  }
  Real m = S[0][0];
  for (int k = 1; k < q; ++k)
    m = pyMin(m, S[k][k]);
  return m;
}

KOKKOS_INLINE_FUNCTION Real norm3(const Real* v) {
  return Kokkos::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

KOKKOS_INLINE_FUNCTION Real dist3(const Real* a, const Real* b) {
  const Real d0 = a[0] - b[0], d1 = a[1] - b[1], d2 = a[2] - b[2];
  return Kokkos::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
}

/// morse_cvx.distinct: greedy representatives (first appearance) at mutual distance > tol of the
/// points P[idx[0..n-1]]; writes positions into idx (a sub-list of it), returns their count.
template <class PT>
KOKKOS_INLINE_FUNCTION int distinctPts(const PT& P, const int* idx, int n, Real tol, int* reps) {
  int nr = 0;
  for (int i = 0; i < n; ++i) {
    bool far = true;
    for (int j = 0; j < nr; ++j)
      if (!(dist3(P[idx[i]], P[idx[reps[j]]]) > tol)) {
        far = false;
        break;
      }
    if (far)
      reps[nr++] = i;
  }
  return nr;
}

/// morse_cvx.daff with the M.3.4 tolerance: the singular values of P[1:] - P[0] above
/// 1e-7 max(l_u, s0). Pts are n points (n <= kSvdRows + 1).
KOKKOS_INLINE_FUNCTION int daff(const Real (*Pts)[3], int n, Real lu) {
  if (n < 2)
    return 0;
  Real A[kSvdRows][kSvdCols], V[kSvdCols][kSvdCols], sig[kSvdCols];
  for (int r = 1; r < n; ++r)
    for (int a = 0; a < 3; ++a)
      A[r - 1][a] = Pts[r][a] - Pts[0][a];
  jacobiSvd(A, n - 1, 3, V, sig);
  const Real s0 = sigMax(sig, 3);
  const Real thr = 1e-7 * pyMax(lu, s0);
  int c = 0;
  for (int j = 0; j < 3; ++j)
    if (sig[j] > thr)
      ++c;
  return c;
}

/// morse_win.axis_of: |P| = 3: the normalised cross product; else the right singular vector of the
/// smallest singular value of the centred P (sign as the Jacobi SVD leaves it; R-M9).
KOKKOS_INLINE_FUNCTION void axisOf(const Real (*Pts)[3], int n, Real* out) {
  if (n == 3) {
    const Real u0 = Pts[1][0] - Pts[0][0], u1 = Pts[1][1] - Pts[0][1], u2 = Pts[1][2] - Pts[0][2];
    const Real v0 = Pts[2][0] - Pts[0][0], v1 = Pts[2][1] - Pts[0][1], v2 = Pts[2][2] - Pts[0][2];
    const Real c0 = u1 * v2 - u2 * v1, c1 = u2 * v0 - u0 * v2, c2 = u0 * v1 - u1 * v0;
    const Real nn = Kokkos::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
    out[0] = c0 / nn;
    out[1] = c1 / nn;
    out[2] = c2 / nn;
    return;
  }
  Real mean[3];
  for (int a = 0; a < 3; ++a) {
    Real s = Pts[0][a];
    for (int r = 1; r < n; ++r)
      s += Pts[r][a];
    mean[a] = s / Real(n);
  }
  Real A[kSvdRows][kSvdCols], V[kSvdCols][kSvdCols], sig[kSvdCols];
  for (int r = 0; r < n; ++r)
    for (int a = 0; a < 3; ++a)
      A[r][a] = Pts[r][a] - mean[a];
  jacobiSvd(A, n, 3, V, sig);
  int ord[kSvdCols];
  svdOrder(sig, 3, ord);
  for (int a = 0; a < 3; ++a)
    out[a] = V[a][ord[2]];
}

/// The k outward unit normals of a set (the rows of N, e.g. the normals of Gamma).
struct NormalSet {
  const Real (*n)[3];
  int k;
};

/// The equality-constrained least-norm solve on the free set F of Gamma: lam_F = M_F^+ rhs with
/// M = [N^T; 1^T] (lam = 0 off F), and mu = (M_F^T)^+ lam_F (the equality multipliers).
/// rcond = eps max(4, |F|) (numpy lstsq's default).
KOKKOS_INLINE_FUNCTION void leastNormOn(NormalSet ns, const bool* fixed, const Real* rhs, Real* lam,
                                        Real* mu) {
  const Real(*N)[3] = ns.n;
  const int k = ns.k;
  int fi[kGammaCap];
  int nf = 0;
  for (int i = 0; i < k; ++i)
    if (!fixed[i])
      fi[nf++] = i;
  for (int i = 0; i < k; ++i)
    lam[i] = 0.0;
  for (int a = 0; a < 4; ++a)
    mu[a] = 0.0;
  if (nf == 0)
    return;
  Real A[kSvdRows][kSvdCols], V[kSvdCols][kSvdCols], sig[kSvdCols];
  for (int r = 0; r < nf; ++r) {  // A = M_F^T: rows [n_i, 1]
    A[r][0] = N[fi[r]][0];
    A[r][1] = N[fi[r]][1];
    A[r][2] = N[fi[r]][2];
    A[r][3] = 1.0;
  }
  jacobiSvd(A, nf, 4, V, sig);
  const Real rcond = Kokkos::Experimental::epsilon_v<Real> * Real(nf > 4 ? nf : 4);
  Real lf[kGammaCap];
  pinvTApply({A, V, sig, nf, 4}, rhs, rcond, lf);
  for (int r = 0; r < nf; ++r)
    lam[fi[r]] = lf[r];
  pinvApply({A, V, sig, nf, 4}, lf, rcond, mu);
}

/// The QP's feasible start from Wolfe's weights lam0: indices with lam0_i <= 0 fixed at 0.
KOKKOS_INLINE_FUNCTION void wolfeStart(const Real* lam0, int k, bool* fixed, Real* cur) {
  for (int i = 0; i < k; ++i) {
    fixed[i] = !(lam0[i] > 0.0);
    cur[i] = fixed[i] ? 0.0 : lam0[i];
  }
}

/// The fixed index with the largest multiplier w_i = n_i . mu + mu_3 > 0 (first on ties). Returns
/// -1 when none is positive.
KOKKOS_INLINE_FUNCTION int releaseIndex(const Real (*N)[3], const Real* mu, const bool* fixed,
                                        int k) {
  int best = -1;
  Real bw = 0.0;
  for (int i = 0; i < k; ++i) {
    if (!fixed[i])
      continue;
    const Real w = N[i][0] * mu[0] + N[i][1] * mu[1] + N[i][2] * mu[2] + mu[3];
    if (w > bw) {
      bw = w;
      best = i;
    }
  }
  return best;
}

/// morse_cvx.least_norm_lambda: lam >= 0, sum lam = 1, N^T lam = p of least |lam|_2. The affine
/// least-norm solution when it is nonnegative; otherwise the QP min |lam|^2/2 s.t. M lam = rhs,
/// lam >= 0 by a primal active-set method (Lawson-Hanson form) from the feasible Wolfe weights
/// lam0: the free-set least-norm point, a ratio test that fixes the first blocking index, and on a
/// full step the release of the fixed index with the largest multiplier (M^T mu)_i > 0 (first on
/// ties). Returns true when the QP ran; qpCap is set when it hit kQpIt.
KOKKOS_INLINE_FUNCTION bool leastNormLambda(NormalSet ns, const Real* p, const Real* lam0,
                                            Real* lam, bool& qpCap) {
  const Real(*N)[3] = ns.n;
  const int k = ns.k;
  qpCap = false;
  const Real rhs[4] = {p[0], p[1], p[2], 1.0};
  bool fixed[kGammaCap];
  Real mu[4];
  for (int i = 0; i < k; ++i)
    fixed[i] = false;
  leastNormOn({N, k}, fixed, rhs, lam, mu);
  Real lmin = lam[0];
  for (int i = 1; i < k; ++i)
    lmin = pyMin(lmin, lam[i]);
  if (lmin >= 0.0)
    return false;
  Real cur[kGammaCap], st[kGammaCap];
  wolfeStart(lam0, k, fixed, cur);
  int it = 0;
  for (; it < kQpIt; ++it) {
    leastNormOn({N, k}, fixed, rhs, st, mu);
    Real alpha = 1.0;
    int blk = -1;
    for (int i = 0; i < k; ++i) {
      if (fixed[i])
        continue;
      const Real d = st[i] - cur[i];
      if (d < 0.0) {
        const Real a = cur[i] / (-d);
        if (a < alpha) {
          alpha = a;
          blk = i;
        }
      }
    }
    if (blk < 0) {
      for (int i = 0; i < k; ++i)
        cur[i] = st[i];
      const int best = releaseIndex(N, mu, fixed, k);
      if (best < 0)
        break;
      fixed[best] = false;
    } else {
      for (int i = 0; i < k; ++i)
        if (!fixed[i])
          cur[i] = cur[i] + alpha * (st[i] - cur[i]);
      cur[blk] = 0.0;
      fixed[blk] = true;
    }
  }
  if (it == kQpIt)
    qpCap = true;
  for (int i = 0; i < k; ++i)
    lam[i] = pyMax(cur[i], 0.0);  // np.maximum(r.x, 0)
  return true;
}

// ------------------------------------------------------------------ leaf sets

template <class SD>
KOKKOS_INLINE_FUNCTION Real evalId(const SD& s, std::uint64_t id, const Real* x, Real* n) {
  return evalImage(s, idLeaf(id), {idKx(id), idKy(id), idKz(id)}, x, n);
}

/// Where evalSet writes each leaf's value d and outward normal n (one row per leaf of the set).
struct SetEval {
  Real* d;
  Real (*n)[3];
};

/// F_T = max_{i in T} d_i at x (Python's max: the first maximum), with each (d, n).
template <class SD>
KOKKOS_INLINE_FUNCTION Real evalSet(const SD& s, const std::uint64_t* T, int k, const Real* x,
                                    SetEval e) {
  Real* D = e.d;
  Real(*N)[3] = e.n;
  Real F = 0.0;
  for (int i = 0; i < k; ++i) {
    D[i] = evalId(s, T[i], x, N[i]);
    F = i == 0 ? D[i] : pyMax(F, D[i]);
  }
  return F;
}

/// t_start(T) (G.3.1): the mean of the reference centres c_l + k L (numpy mean over axis 0).
template <class SD>
KOKKOS_INLINE_FUNCTION void tStart(const SD& s, const std::uint64_t* T, int k, Real* x) {
  for (int a = 0; a < 3; ++a) {
    Real acc = 0.0;
    for (int i = 0; i < k; ++i) {
      const long l = idLeaf(T[i]);
      const long kk = a == 0 ? idKx(T[i]) : (a == 1 ? idKy(T[i]) : idKz(T[i]));
      const Real c = s.cen(l, a) + Real(kk) * s.L[a];
      acc = i == 0 ? c : acc + c;
    }
    x[a] = acc / Real(k);
  }
}

// ------------------------------------------------------------------ Phase 1 (M.3.2)

struct Descent {
  Real x[3] = {0, 0, 0};
  Real F = 0;
  bool cap = true;
  int it = 0;        ///< epsilon-steps
  int p1b = 0;       ///< Phase 1b ran (E-M5)
  int p1bIt = 0;     ///< its iterations (the stop's; kP1bIt at the cap)
  int p1bLs = 0;     ///< its Armijo halvings
  int noQp = 0;      ///< no support of its simplex QP survived (counted; uncertified, see phase1b)
  int p1bFixed = 0;  ///< Phase 1b ended on an accepted step with x unchanged bitwise (E-M6)
};

/// Phase 1b's simplex QP (E-M5): lam = argmin over the unit simplex of q = 1/2 lam^T G lam - c^T
/// lam (k <= kTCap), by support enumeration: for each support S (bitmask ascending) the system
/// [G_SS -1; 1^T 0][lam_S; nu] = [c_S; 1] by Gauss with partial pivoting; S is skipped if a pivot
/// is
/// <= 1e-14 max|K|, an entry of the solution is not finite, or min lam_S < -1e-13; the smallest q
/// wins (strict <). No dual test. Returns false if no support survives.
KOKKOS_INLINE_FUNCTION bool simplexQp(const Real (*G)[kTCap], const Real* c, int k, Real* lam) {
  bool found = false;
  Real best = 0.0;
  for (int i = 0; i < k; ++i)
    lam[i] = 0.0;
  for (int m = 1; m < (1 << k); ++m) {
    int S[kTCap];
    int ns = 0;
    for (int i = 0; i < k; ++i)
      if ((m >> i) & 1)
        S[ns++] = i;
    const int n = ns + 1;
    Real K[kTCap + 1][kTCap + 1], r[kTCap + 1], z[kTCap + 1];
    for (int a = 0; a < ns; ++a) {
      for (int b = 0; b < ns; ++b)
        K[a][b] = G[S[a]][S[b]];
      K[a][ns] = -1.0;
      K[ns][a] = 1.0;
      r[a] = c[S[a]];
    }
    K[ns][ns] = 0.0;
    r[ns] = 1.0;
    Real kmax = 0.0;
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b)
        kmax = pyMax(kmax, Kokkos::fabs(K[a][b]));
    bool ok = true;
    for (int j = 0; j < n; ++j) {
      int p = j;
      Real pv = Kokkos::fabs(K[j][j]);
      for (int i = j + 1; i < n; ++i)
        if (Kokkos::fabs(K[i][j]) > pv) {
          p = i;
          pv = Kokkos::fabs(K[i][j]);
        }
      if (!(pv > 1e-14 * kmax)) {
        ok = false;
        break;
      }
      if (p != j) {
        for (int l = j; l < n; ++l) {
          const Real t = K[j][l];
          K[j][l] = K[p][l];
          K[p][l] = t;
        }
        const Real t = r[j];
        r[j] = r[p];
        r[p] = t;
      }
      for (int i = j + 1; i < n; ++i) {
        const Real f = K[i][j] / K[j][j];
        for (int l = j + 1; l < n; ++l)
          K[i][l] = K[i][l] - f * K[j][l];
        r[i] = r[i] - f * r[j];
      }
    }
    if (!ok)
      continue;
    for (int i = n - 1; i >= 0; --i) {
      Real acc = r[i];
      for (int l = i + 1; l < n; ++l)
        acc = acc - K[i][l] * z[l];
      z[i] = acc / K[i][i];
    }
    Real lmin = z[0];
    for (int i = 0; i < n; ++i)
      ok = ok && Kokkos::isfinite(z[i]);
    for (int a = 1; a < ns; ++a)
      lmin = pyMin(lmin, z[a]);
    if (!ok || lmin < -1e-13)
      continue;
    Real lt[kTCap];
    for (int i = 0; i < k; ++i)
      lt[i] = 0.0;
    for (int a = 0; a < ns; ++a)
      lt[S[a]] = z[a];
    Real quad = 0.0, lin = 0.0;
    for (int a = 0; a < k; ++a) {
      Real ga = 0.0;
      for (int b = 0; b < k; ++b)
        ga = ga + G[a][b] * lt[b];
      quad = quad + lt[a] * ga;
      lin = lin + c[a] * lt[a];
    }
    const Real q = 0.5 * quad - lin;
    if (!found || q < best) {
      best = q;
      for (int i = 0; i < k; ++i)
        lam[i] = lt[i];
      found = true;
    }
  }
  return found;
}

/// Phase 1b's starting metric: B = I / h_min and its inverse Bi = h_min I.
KOKKOS_INLINE_FUNCTION void metricInit(Real h, Real (*B)[3], Real (*Bi)[3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      B[a][b] = a == b ? 1.0 / h : 0.0;
      Bi[a][b] = a == b ? h : 0.0;
    }
}

/// The simplex-QP data of a Phase-1b iteration: c = D - F and G = N Bi N^T.
KOKKOS_INLINE_FUNCTION void qpData(SetEval e, int k, Real F, const Real (*Bi)[3], Real* c,
                                   Real (*G)[kTCap]) {
  const Real* D = e.d;
  const Real(*N)[3] = e.n;
  for (int i = 0; i < k; ++i) {
    c[i] = D[i] - F;
    Real w[3];
    for (int a = 0; a < 3; ++a)
      w[a] = Bi[a][0] * N[i][0] + Bi[a][1] * N[i][1] + Bi[a][2] * N[i][2];
    for (int j = 0; j < k; ++j)
      G[j][i] = N[j][0] * w[0] + N[j][1] * w[1] + N[j][2] * w[2];
  }
}

/// v = N^T lam and the search direction p = -Bi v.
KOKKOS_INLINE_FUNCTION void searchDirection(const Real* lam, NormalSet ns, const Real (*Bi)[3],
                                            Real* v, Real* p) {
  const Real(*N)[3] = ns.n;
  const int k = ns.k;
  for (int a = 0; a < 3; ++a) {
    Real acc = 0.0;
    for (int i = 0; i < k; ++i)
      acc = acc + lam[i] * N[i][a];
    v[a] = acc;
  }
  for (int a = 0; a < 3; ++a)
    p[a] = -(Bi[a][0] * v[0] + Bi[a][1] * v[1] + Bi[a][2] * v[2]);
}

/// delta = max_i (c_i + n_i . p) (the first maximum).
KOKKOS_INLINE_FUNCTION Real predictedDecrease(const Real* c, NormalSet ns, const Real* p) {
  const Real(*N)[3] = ns.n;
  const int k = ns.k;
  Real dl = 0.0;
  for (int i = 0; i < k; ++i) {
    const Real e = c[i] + (N[i][0] * p[0] + N[i][1] * p[1] + N[i][2] * p[2]);
    dl = i == 0 ? e : pyMax(dl, e);
  }
  return dl;
}

/// y == x bitwise in every coordinate (E-M6's fixed-point test).
KOKKOS_INLINE_FUNCTION bool sameBits3(const Real* y, const Real* x) {
  return Kokkos::bit_cast<std::uint64_t>(y[0]) == Kokkos::bit_cast<std::uint64_t>(x[0]) &&
         Kokkos::bit_cast<std::uint64_t>(y[1]) == Kokkos::bit_cast<std::uint64_t>(x[1]) &&
         Kokkos::bit_cast<std::uint64_t>(y[2]) == Kokkos::bit_cast<std::uint64_t>(x[2]);
}

/// Powell's damped BFGS update of B from the step sv and the normal change yv (0.2 / 0.8; yv is
/// damped in place) and Bi = B^-1 by the 3 x 3 adjugate; skipped when s.Bs <= 0.
KOKKOS_INLINE_FUNCTION void dampedBfgs(Real (*B)[3], Real (*Bi)[3], const Real* sv, Real* yv,
                                       Real* Bs) {
  for (int a = 0; a < 3; ++a)
    Bs[a] = B[a][0] * sv[0] + B[a][1] * sv[1] + B[a][2] * sv[2];
  const Real sBs = sv[0] * Bs[0] + sv[1] * Bs[1] + sv[2] * Bs[2];
  Real sy = sv[0] * yv[0] + sv[1] * yv[1] + sv[2] * yv[2];
  if (sBs > 0.0) {
    if (sy < 0.2 * sBs) {
      const Real th = 0.8 * sBs / (sBs - sy);
      for (int a = 0; a < 3; ++a)
        yv[a] = th * yv[a] + (1.0 - th) * Bs[a];
      sy = sv[0] * yv[0] + sv[1] * yv[1] + sv[2] * yv[2];
    }
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        B[a][b] = B[a][b] + yv[a] * yv[b] / sy - Bs[a] * Bs[b] / sBs;
    Real C[3][3];
    C[0][0] = B[1][1] * B[2][2] - B[1][2] * B[2][1];
    C[0][1] = -(B[1][0] * B[2][2] - B[1][2] * B[2][0]);
    C[0][2] = B[1][0] * B[2][1] - B[1][1] * B[2][0];
    C[1][0] = -(B[0][1] * B[2][2] - B[0][2] * B[2][1]);
    C[1][1] = B[0][0] * B[2][2] - B[0][2] * B[2][0];
    C[1][2] = -(B[0][0] * B[2][1] - B[0][1] * B[2][0]);
    C[2][0] = B[0][1] * B[1][2] - B[0][2] * B[1][1];
    C[2][1] = -(B[0][0] * B[1][2] - B[0][2] * B[1][0]);
    C[2][2] = B[0][0] * B[1][1] - B[0][1] * B[1][0];
    const Real det = B[0][0] * C[0][0] + B[0][1] * C[0][1] + B[0][2] * C[0][2];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        Bi[a][b] = C[b][a] / det;
  }
}

/// Phase 1b (E-M5, Han-Powell): a variable-metric SQP for min_x max_{i in T} d_i from the current
/// (x, D, N, F), k <= kTCap. B = I/h_min, B^-1 = h_min I; per iteration, tau = max(F, h_min),
/// c = D - F, G = N B^-1 N^T, lam the simplex QP, p = -B^-1 N^T lam, delta = max_i (c_i + n_i.p):
/// -delta <= 1e-15 tau stops; Armijo on F from alpha = 1 (F(x + alpha p) <= F + 1e-4 alpha delta),
/// halving, alpha |p| < 1e-9 h_min stops (x kept); damped BFGS (Powell, 0.2 / 0.8) on
/// y = sum_i lam_i (n_i(x + s) - n_i(x)), B^-1 by the 3 x 3 adjugate. Returns true at the kP1bIt
/// cap (desc_cap). A QP without a surviving support (G_ii >= 1e7 for every i; unreached on the
/// beds) is not covered by E-M5: it ends as the cap does, counted in noQp. E-M6: an accepted step
/// with x + alpha p == x bitwise is a fixed point (no BFGS update follows, so every later iteration
/// repeats it): it ends 1b as a stop, counted in p1bFixed.
template <class SD>
KOKKOS_INLINE_FUNCTION bool phase1b(const SD& s, const std::uint64_t* T, int k, Real* x, SetEval e,
                                    Real& F, Descent& o) {
  Real* D = e.d;
  Real(*N)[3] = e.n;
  const Real h = s.h_min;
  Real B[3][3], Bi[3][3];
  metricInit(h, B, Bi);
  Real Dy[kTCap], Ny[kTCap][3], G[kTCap][kTCap], c[kTCap], lam[kTCap];
  Real v[3], p[3], y[3], sv[3], yv[3], Bs[3], ap[3];
  o.p1b = 1;
  for (int it = 1; it <= kP1bIt; ++it) {
    o.p1bIt = it;
    const Real tau = pyMax(F, h);
    qpData({D, N}, k, F, Bi, c, G);
    if (!simplexQp(G, c, k, lam)) {
      o.noQp = 1;
      return true;
    }
    searchDirection(lam, {N, k}, Bi, v, p);
    const Real dl = predictedDecrease(c, {N, k}, p);
    if (-dl <= 1e-15 * tau)
      return false;
    Real al = 1.0, Fy;
    while (true) {
      for (int a = 0; a < 3; ++a)
        y[a] = x[a] + al * p[a];
      Fy = evalSet(s, T, k, y, {Dy, Ny});
      if (Fy <= F + 1e-4 * al * dl)
        break;
      al = 0.5 * al;
      o.p1bLs += 1;
      for (int a = 0; a < 3; ++a)
        ap[a] = al * p[a];
      if (norm3(ap) < 1e-9 * h)
        return false;
    }
    if (sameBits3(y, x)) {
      o.p1bFixed = 1;  // E-M6: x_{k+1} == x_k bitwise, a stop (x, D, N, F are those of x)
      return false;
    }
    for (int a = 0; a < 3; ++a) {
      sv[a] = y[a] - x[a];
      Real acc = 0.0;
      for (int i = 0; i < k; ++i)
        acc = acc + (Ny[i][a] - N[i][a]) * lam[i];
      yv[a] = acc;
    }
    dampedBfgs(B, Bi, sv, yv, Bs);
    for (int a = 0; a < 3; ++a)
      x[a] = y[a];
    F = Fy;
    for (int i = 0; i < k; ++i) {
      D[i] = Dy[i];
      N[i][0] = Ny[i][0];
      N[i][1] = Ny[i][1];
      N[i][2] = Ny[i][2];
    }
  }
  return true;
}

/// epsilon-steepest descent on F_T from x0 (the ASC kernel mirrored): A = {i : d_i >= F - s};
/// |A| = 1: g = n_i, step = max(s, gap/2) with gap = F - max_{j != i} d_j; else g = Wolfe's
/// min-norm point of the active normals, step = s. |g| <= 1e-12 halves s; an accepted trial
/// (F(y) < F) grows s to min(1.5 s, 4 h_min), a rejected one halves it; s < 1e-9 h_min stops.
/// After N1 = kDescentN1 epsilon-steps without a stop, Phase 1b (E-M5) continues from there; a
/// solve that stops within N1 steps is unchanged. A set of more than kTCap leaves (only the share
/// flag's instance sets) keeps the kDescentCap epsilon-steps and no Phase 1b: E-M5's state is |T|
/// <= 4.
template <class SD>
KOKKOS_INLINE_FUNCTION void descend(const SD& s, const std::uint64_t* T, int k, const Real* x0,
                                    Descent& o) {
  const Real h = s.h_min;
  const bool sqp = k <= kTCap;
  const long n1 = sqp ? kDescentN1 : kDescentCap;
  Real x[3] = {x0[0], x0[1], x0[2]};
  Real D[kSetCap], N[kSetCap][3], Dy[kSetCap], Ny[kSetCap][3], An[kSetCap][3];
  Real F = evalSet(s, T, k, x, {D, N});
  Real st = h;
  Real g[3], y[3];
  bool cap = true;
  int it = 0;
  while (it < n1) {
    it += 1;
    int nA = 0, i0 = 0;
    const Real thr = F - st;
    for (int i = 0; i < k; ++i) {
      if (D[i] >= thr) {
        An[nA][0] = N[i][0];
        An[nA][1] = N[i][1];
        An[nA][2] = N[i][2];
        i0 = i;
        nA += 1;
      }
    }
    Real gn, step;
    if (nA == 1) {
      g[0] = N[i0][0];
      g[1] = N[i0][1];
      g[2] = N[i0][2];
      Real mo = 0.0;
      bool first = true;
      for (int j = 0; j < k; ++j) {
        if (j == i0)
          continue;
        mo = first ? D[j] : pyMax(mo, D[j]);
        first = false;
      }
      const Real gap = F - mo;
      step = pyMax(st, 0.5 * gap);
      gn = Kokkos::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    } else {
      gn = minNorm(An, nA, g);
      step = st;
    }
    if (gn <= 1e-12) {
      st = 0.5 * st;
    } else {
      y[0] = x[0] - step * g[0] / gn;
      y[1] = x[1] - step * g[1] / gn;
      y[2] = x[2] - step * g[2] / gn;
      const Real Fy = evalSet(s, T, k, y, {Dy, Ny});
      if (Fy < F) {
        x[0] = y[0];
        x[1] = y[1];
        x[2] = y[2];
        F = Fy;
        for (int i = 0; i < k; ++i) {
          D[i] = Dy[i];
          N[i][0] = Ny[i][0];
          N[i][1] = Ny[i][1];
          N[i][2] = Ny[i][2];
        }
        st = pyMin(1.5 * st, 4.0 * h);
      } else {
        st = 0.5 * st;
      }
    }
    if (st < 1e-9 * h) {
      cap = false;
      break;
    }
  }
  if (cap && sqp)
    cap = phase1b(s, T, k, x, {D, N}, F, o);
  o.x[0] = x[0];
  o.x[1] = x[1];
  o.x[2] = x[2];
  o.F = F;
  o.cap = cap;
  o.it = it;
}

/// The M.3.2 trigger (the polish test): F > 0 and every i in T has d_i >= F - 1e-6 tau.
template <class SD>
KOKKOS_INLINE_FUNCTION bool polishTrigger(const SD& s, const std::uint64_t* T, int k,
                                          const Real* x) {
  Real D[kTCap], N[kTCap][3];
  const Real F = evalSet(s, T, k, x, {D, N});
  if (!(F > 0.0))
    return false;
  const Real tau = pyMax(F, s.h_min);
  for (int i = 0; i < k; ++i)
    if (D[i] < F - 1e-6 * tau)
      return false;
  return true;
}

#endif  // PECLET_PNM_MORSE_CERT_QP_HPP
