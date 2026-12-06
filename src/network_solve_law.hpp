#pragma once
/// Network solve: the device data (topology, law coefficients), the per-pore law evaluation
/// PoreEval and the per-pore linearisation Linearise (B.1.4-B.1.7).
/// Included in place by network_solve.hpp inside namespace pnm::netsolve.

// ------------------------------------------------------------------------------------------------
// Device data
// ------------------------------------------------------------------------------------------------
/// Topology on the device (CSR of half-edges per pore, dense-block offsets, components).
struct Graph {
  int N = 0, M = 0, n_comp = 0;
  int N_own = 0, M_own = 0, J_own = 0;  // owned pores / throats / CSR positions (single rank: all)
  int M_global = 0;
  IV ptr;              // (N+1) CSR offsets into he
  IV he;               // (2M) half-edges, ascending within a pore
  IV pos_pore;         // (2M) pore of CSR position j
  IV hpore;            // (2M) pore of half-edge h
  IV hloc;             // (2M) local index of half-edge h within its pore
  I64V yoff;           // (N+1) dense-block offsets, sum k^2
  IV tcomp;            // (M) component of throat t
  IV cptr_t, clist_t;  // component -> throats (ascending)
  IV cptr_p, clist_p;  // component -> live pores (ascending)
  std::int64_t nblock = 0;
};

/// The law on one network: coefficients + the half-edge/pore geometry derived from the network
/// dict.
struct Law {
  int profile = jl::P1;
  bool sigma = false;
  double mu = 1, rho = 1;
  DV ea, ec, eb, exc, r;  // (2M) half-edge coefficients and r_t(h)
  DV ell;                 // (6M) leg l_h, h-major zyx
  DV nh, w, wA, invA;     // Phi^sigma: n^_h (zeroed where w = 0), cone weights, w/A, 1/A (2M / 6M)
  DV fl;                  // (2M) f.l_h
  DV fdx;                 // (M) f.dx_t, dx_t = l_2t - l_2t+1
  DV dx;                  // (3M)
  DV A6, K6;              // (6N) A~ and K~ = 3A~/tr A~
  DV betav, xcv, ellp;    // (N)
  DV sa, sb, sxc;         // (N)
  DV V;                   // (N)
};

KOKKOS_INLINE_FUNCTION void sym3(const DV& s6, int p, double m[3][3]) {
  const double* v = &s6(6 * p);
  m[0][0] = v[0];
  m[0][1] = v[1];
  m[0][2] = v[2];
  m[1][0] = v[1];
  m[1][1] = v[3];
  m[1][2] = v[4];
  m[2][0] = v[2];
  m[2][1] = v[4];
  m[2][2] = v[5];
}

/// Cone weight w_h of one half-edge (B.1.1): A_h |l_h . n^_h| / 3 / sc for a live face when the
/// pore's sum sc > 0, else 1/nl over the nl live faces; 0 for a dead (tiny-area) face.
KOKKOS_INLINE_FUNCTION double coneWeight(const DV& ell, const DV& nhat, const DV& Ah, int h,
                                         bool live, double sc, double nl) {
  double w = 0.0;
  if (sc > 0) {
    if (live) {
      const double ln = ell(3 * h) * nhat(3 * h) + ell(3 * h + 1) * nhat(3 * h + 1) +
                        ell(3 * h + 2) * nhat(3 * h + 2);
      w = Ah(h) * Kokkos::fabs(ln) / 3 / sc;
    }
  } else if (nl > 0 && live) {
    w = 1 / nl;
  }
  return w;
}

// ------------------------------------------------------------------------------------------------
// Per-pore law evaluation (one thread per pore; every sum in ∂p order)
// ------------------------------------------------------------------------------------------------
enum EvalMode : int { kPot = 1, kGrad = 2, kHess = 4 };

/// Phi^v flow vector (note §4.3): v += sum_h x_h l_h over the half-edges j0..j1 of one pore.
KOKKOS_INLINE_FUNCTION void flowVector(const Graph& g, const Law& L, const DV& x, int j0, int j1,
                                       double v[3]) {
  for (int j = j0; j < j1; ++j) {
    const int h = g.he(j);
    for (int c = 0; c < 3; ++c)
      v[c] += x(h) * L.ell(3 * h + c);
  }
}

/// Phi^sigma spread (B.1.1) over the half-edges j0..j1 of one pore: ub += the cone-weighted mean
/// of (x_h/A_h) n^_h, and the return value s = sum_h w_h |(x_h/A_h) n^_h - ub|^2.
KOKKOS_INLINE_FUNCTION double coneSpread(const Graph& g, const Law& L, const DV& x, int j0, int j1,
                                         double ub[3]) {
  for (int j = j0; j < j1; ++j) {
    const int h = g.he(j);
    const double xa = x(h) * L.invA(h);
    for (int c = 0; c < 3; ++c)
      ub[c] += L.w(h) * (xa * L.nh(3 * h + c));
  }
  double s = 0.0;
  for (int j = j0; j < j1; ++j) {
    const int h = g.he(j);
    const double xa = x(h) * L.invA(h);
    double d2s = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double dv = xa * L.nh(3 * h + c) - ub[c];
      d2s += dv * dv;
    }
    s += L.w(h) * d2s;
  }
  return s;
}

/// Phi^v gradient: G_h += l_h . gv over the half-edges j0..j1 of one pore.
KOKKOS_INLINE_FUNCTION void addLegProjection(const Graph& g, const Law& L, int j0, int j1,
                                             const double gv[3], const DV& G) {
  for (int j = j0; j < j1; ++j) {
    const int h = g.he(j);
    G(h) += L.ell(3 * h) * gv[0] + L.ell(3 * h + 1) * gv[1] + L.ell(3 * h + 2) * gv[2];
  }
}

/// Residuals R_h = G_h - f.l_h over the half-edges j0..j1 of one pore.
KOKKOS_INLINE_FUNCTION void halfEdgeResiduals(const Graph& g, const Law& L, int j0, int j1,
                                              const DV& G, const DV& R) {
  for (int j = j0; j < j1; ++j) {
    const int h = g.he(j);
    R(h) = G(h) - L.fl(h);
  }
}

/// Phi_p (kPot), the half-edge gradient G_h and residual R_h = G_h - f.l_h (kGrad), and the Hessian
/// ingredients d2_h = psi_h'', Sx_h = (S_p x)_h, Hv_p (6), c1_p, c2_p (kHess) at half-edge outflows
/// x.
struct PoreEval {
  Graph g;
  Law L;
  DV x;
  DV Phi, G, R, d2, Sx, Hv6, c1, c2;
  int mode;

  KOKKOS_INLINE_FUNCTION void operator()(const int p) const {
    const int j0 = g.ptr(p), j1 = g.ptr(p + 1);
    if (j0 == j1)
      return;
    const double mu = L.mu, rho = L.rho;
    const bool pot = mode & kPot, grad = mode & kGrad, hess = mode & kHess;
    const double lp = L.ellp(p);
    // faces
    double Pf = 0.0;
    for (int j = j0; j < j1; ++j) {
      const int h = g.he(j);
      const jl::Face F{L.ea(h), L.ec(h), L.eb(h), L.exc(h), L.r(h), L.profile};
      const double xh = x(h);
      if (pot)
        Pf += F.psi(xh, mu, rho);
      if (grad)
        G(h) = F.dpsi(xh, mu, rho);
      if (hess)
        d2(h) = F.d2psi(xh, mu, rho);
    }
    // Phi^v (note §4.3): v = sum_h x_h l_h
    double v[3] = {0.0, 0.0, 0.0};
    flowVector(g, L, x, j0, j1, v);
    double A[3][3], K[3][3];
    sym3(L.A6, p, A);
    sym3(L.K6, p, K);
    const double sc = mu * lp * lp;
    double vt[3], Kv[3], Av[3];
    for (int c = 0; c < 3; ++c)
      vt[c] = rho * v[c] / sc;
    for (int i = 0; i < 3; ++i) {
      Kv[i] = K[i][0] * vt[0] + K[i][1] * vt[1] + K[i][2] * vt[2];
      Av[i] = A[i][0] * vt[0] + A[i][1] * vt[1] + A[i][2] * vt[2];
    }
    const double xcv = L.xcv(p), bv = L.betav(p);
    const double u = (vt[0] * Kv[0] + vt[1] * Kv[1] + vt[2] * Kv[2]) / (xcv * xcv);
    double Pv = 0.0;
    if (pot) {
      const double vAv = vt[0] * Av[0] + vt[1] * Av[1] + vt[2] * Av[2];
      Pv = mu * mu * mu / (rho * rho * lp) *
           (0.5 * vAv + bv * (xcv * xcv * xcv) * jl::q(Kokkos::sqrt(u)));
    }
    const double qps = (grad || hess) ? jl::qp_over_s(u) : 0.0;
    if (grad) {
      const double pre = mu * mu / (rho * (lp * lp * lp));
      const double cf = bv * xcv * qps;
      double gv[3];
      for (int c = 0; c < 3; ++c)
        gv[c] = pre * (Av[c] + cf * Kv[c]);
      addLegProjection(g, L, j0, j1, gv, G);
    }
    if (hess) {
      const double pre = mu / (lp * lp * lp * lp * lp);
      const double cK = bv * xcv * qps;
      const double cKK = bv * jl::q_curv(u) / xcv;
      const int ix[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
      for (int e = 0; e < 6; ++e) {
        const int i = ix[e][0], k = ix[e][1];
        Hv6(6 * p + e) = pre * (A[i][k] + cK * K[i][k] + cKK * Kv[i] * Kv[k]);
      }
    }
    // Phi^sigma (B.1.1)
    double Ps = 0.0;
    if (L.sigma) {
      double ub[3] = {0.0, 0.0, 0.0};
      const double s = coneSpread(g, L, x, j0, j1, ub);
      const double kappa = rho * lp / mu;
      const double sxc = L.sxc(p), sa = L.sa(p), sb = L.sb(p);
      const double tt = kappa * kappa * s / (sxc * sxc);
      if (pot)
        Ps = mu * mu * mu / (rho * rho * lp) *
             (0.5 * sa * kappa * kappa * s + sb * (sxc * sxc * sxc) * jl::q_of_u(tt));
      if (grad || hess) {
        const double cc1 = mu * lp * (sa + sb * sxc * jl::qp_over_s(tt));
        for (int j = j0; j < j1; ++j) {
          const int h = g.he(j);
          const double nub =
              L.nh(3 * h) * ub[0] + L.nh(3 * h + 1) * ub[1] + L.nh(3 * h + 2) * ub[2];
          const double sxh = L.wA(h) * (x(h) * L.invA(h) - nub);
          if (grad)
            G(h) += cc1 * sxh;
          if (hess)
            Sx(h) = sxh;
        }
        if (hess) {
          c1(p) = cc1;
          c2(p) = mu * lp * kappa * kappa * sb / sxc * jl::q_curv(tt);
        }
      }
    }
    if (pot)
      Phi(p) = (Pf + Pv) + Ps;
    if (grad)
      halfEdgeResiduals(g, L, j0, j1, G, R);
  }
};

// ------------------------------------------------------------------------------------------------
// B.1.7 step 1: per pore H_p (B.1.4), Cholesky, W = H^-1, w = W1, sigma = 1'w, Y = W - ww'/sigma, z
// = w/sigma (one team per pore; dense blocks in global memory at o_p; every entry computed by one
// thread with a sequential inner loop, so the result does not depend on the team size)
// ------------------------------------------------------------------------------------------------
struct Linearise {
  Graph g;
  Law L;
  DV d2, Sx, Hv6, c1, c2;  // from PoreEval(kHess)
  DV Lst, Y;               // (nblock) Cholesky factor (lower), condensed block
  DV wv, z;                // (2M)
  DV sig;                  // (N)
  IV status;               // (N) 1 = Cholesky failed

  KOKKOS_INLINE_FUNCTION double hentry(int p, int hi, int hj, bool diag) const {
    double Hv[3][3];
    sym3(Hv6, p, Hv);
    double lh[3];
    for (int c = 0; c < 3; ++c)
      lh[c] =
          L.ell(3 * hi) * Hv[0][c] + L.ell(3 * hi + 1) * Hv[1][c] + L.ell(3 * hi + 2) * Hv[2][c];
    const double lHl =
        lh[0] * L.ell(3 * hj) + lh[1] * L.ell(3 * hj + 1) + lh[2] * L.ell(3 * hj + 2);
    double H = (diag ? d2(hi) : 0.0) + lHl;
    if (L.sigma) {
      double nn = 0.0;
      for (int c = 0; c < 3; ++c)
        nn += (L.wA(hi) * L.nh(3 * hi + c)) * (L.wA(hj) * L.nh(3 * hj + c));
      const double S = (diag ? L.wA(hi) * L.invA(hi) : 0.0) - nn;
      H += c1(p) * S + c2(p) * Sx(hi) * Sx(hj);
    }
    return H;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const Member& tm) const {
    const int p = tm.league_rank();
    const int j0 = g.ptr(p);
    const int k = g.ptr(p + 1) - j0;
    if (k == 0)
      return;
    double* Lp = &Lst(g.yoff(p));
    double* Yp = &Y(g.yoff(p));
    // H_p, lower triangle
    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, k), [&](const int i) {
      const int hi = g.he(j0 + i);
      for (int j = 0; j <= i; ++j)
        Lp[i * k + j] = hentry(p, hi, g.he(j0 + j), i == j);
    });
    tm.team_barrier();
    // Cholesky (left-looking, in place)
    for (int j = 0; j < k; ++j) {
      Kokkos::single(Kokkos::PerTeam(tm), [&]() {
        double d = Lp[j * k + j];
        for (int m = 0; m < j; ++m)
          d -= Lp[j * k + m] * Lp[j * k + m];
        if (!(d > 0.0))
          status(p) = 1;
        Lp[j * k + j] = Kokkos::sqrt(d);
      });
      tm.team_barrier();
      Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, j + 1, k), [&](const int i) {
        double v = Lp[i * k + j];
        for (int m = 0; m < j; ++m)
          v -= Lp[i * k + m] * Lp[j * k + m];
        Lp[i * k + j] = v / Lp[j * k + j];
      });
      tm.team_barrier();
    }
    // W = H^-1 column by column (forward then backward substitution in place, column j of Yp)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, k), [&](const int j) {
      for (int i = 0; i < j; ++i)
        Yp[i * k + j] = 0.0;
      Yp[j * k + j] = 1.0 / Lp[j * k + j];
      for (int i = j + 1; i < k; ++i) {
        double acc = 0.0;
        for (int m = j; m < i; ++m)
          acc += Lp[i * k + m] * Yp[m * k + j];
        Yp[i * k + j] = -acc / Lp[i * k + i];
      }
      for (int i = k - 1; i >= 0; --i) {
        double acc = Yp[i * k + j];
        for (int m = i + 1; m < k; ++m)
          acc -= Lp[m * k + i] * Yp[m * k + j];
        Yp[i * k + j] = acc / Lp[i * k + i];
      }
    });
    tm.team_barrier();
    // exact symmetry: mirror the lower triangle (column j's solve gives W_ij, i >= j)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, k), [&](const int i) {
      for (int j = 0; j < i; ++j)
        Yp[j * k + i] = Yp[i * k + j];
    });
    tm.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, k), [&](const int i) {
      double acc = 0.0;
      for (int j = 0; j < k; ++j)
        acc += Yp[i * k + j];
      wv(g.he(j0 + i)) = acc;
    });
    tm.team_barrier();
    double s = 0.0;
    for (int i = 0; i < k; ++i)
      s += wv(g.he(j0 + i));
    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, k), [&](const int i) {
      const double wi = wv(g.he(j0 + i));
      for (int j = 0; j < k; ++j)
        Yp[i * k + j] = Yp[i * k + j] - wi * wv(g.he(j0 + j)) / s;
      z(g.he(j0 + i)) = wi / s;
    });
    Kokkos::single(Kokkos::PerTeam(tm), [&]() { sig(p) = s; });
  }
};
