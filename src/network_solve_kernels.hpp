#pragma once
/// Network solve: the out-of-class definitions of the NetworkSolver kernels (declared in the
/// class's kernels section; B.1.7 SpMV, PCG, recovery, line search, reductions, output gauge).
/// Included by network_solve.hpp after the class, inside namespace pnm::netsolve.

inline void NetworkSolver::setX(const DV& q, double alpha, const DV& dq) {
  auto x = x_;
  Kokkos::parallel_for(
      "ns.x", Kokkos::RangePolicy<Exec>(0, 2 * g_.M), KOKKOS_LAMBDA(const int h) {
        const int t = h >> 1;
        const double qt = alpha == 0.0 ? q(t) : q(t) + alpha * dq(t);
        x(h) = (h & 1) ? -qt : qt;
      });
}

inline void NetworkSolver::eval(int mode) {
  PoreEval e{g_, L_, x_, Phi_, G_, R_, d2_, Sx_, Hv6_, c1_, c2_, mode};
  Kokkos::parallel_for("ns.eval", Kokkos::RangePolicy<Exec>(0, g_.N_own), e);
}

inline void NetworkSolver::poreMass(const DV& m) {
  auto g = g_;
  auto x = x_;
  Kokkos::parallel_for(
      "ns.mass", Kokkos::RangePolicy<Exec>(0, g_.N_own), KOKKOS_LAMBDA(const int p) {
        double s = 0.0;
        for (int j = g.ptr(p); j < g.ptr(p + 1); ++j)
          s += x(g.he(j));
        m(p) = s;
      });
}

inline void NetworkSolver::linearise() {
  const auto tp = clock::now();
  Kokkos::deep_copy(status_, 0);
  Linearise lin{g_, L_, d2_, Sx_, Hv6_, c1_, c2_, Lst_, Y_, wv_, z_, sig_, status_};
  if (g_.N_own > 0)
    Kokkos::parallel_for("ns.linearise", Team(g_.N_own, denseTeamSize()), lin);
  int bad = 0;
  auto st = status_;
  Kokkos::parallel_reduce(
      "ns.status", Kokkos::RangePolicy<Exec>(0, g_.N_own),
      KOKKOS_LAMBDA(const int p, int& acc) { acc += st(p); }, bad);
  bad = int(gsum1(double(bad)));  // collective throw
  if (bad) {
    std::ostringstream os;
    os << "solve_network_flow: Cholesky of H_p failed for " << bad
       << " pores (invalid coefficients)";
    throw std::runtime_error(os.str());
  }
  // z_2t+1 of owned throats whose b_t is remote (the right-hand side b)
  haloH(z_);
  // K_tt = (Y_a)_{2t,2t} + (Y_b)_{2t+1,2t+1}: the diagonal of Y_p per half-edge of the owned
  // pores (a copy), its reverse halo, then the sum per owned throat in the order a, b
  auto g = g_;
  auto Y = Y_;
  auto Kd = Kdiag_;
  auto yd = yh_;  // reuse: yh_ is the SpMV's scratch
  Kokkos::parallel_for(
      "ns.ydiag", Kokkos::RangePolicy<Exec>(0, g_.J_own), KOKKOS_LAMBDA(const int j) {
        const int p = g.pos_pore(j), i = j - g.ptr(p);
        const int k = g.ptr(p + 1) - g.ptr(p);
        yd(g.he(j)) = Y(g.yoff(p) + std::int64_t(i) * k + i);
      });
  haloH(yh_);
  Kokkos::parallel_for(
      "ns.kdiag", Kokkos::RangePolicy<Exec>(0, g_.M_own), KOKKOS_LAMBDA(const int t) {
        double s = 0.0;
        for (int e = 0; e < 2; ++e)
          s += yd(2 * t + e);
        Kd(t) = s;
      });
  double kmax = 0.0;
  Kokkos::parallel_reduce(
      "ns.kmax", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& acc) {
        const double v = Kokkos::isnan(Kd(t)) ? Kokkos::Experimental::infinity_v<double> : Kd(t);
        acc = v > acc ? v : acc;
      },
      Kokkos::Max<double>(kmax));
  kmax = gmax1(kmax);
  requireFinite(kmax, "max K_tt", curIt_);
  const double thr = kFreezeRel * kmax;
  auto fr = frozen_;
  auto di = dinv_;
  Kokkos::parallel_for(
      "ns.freeze", Kokkos::RangePolicy<Exec>(0, g_.M_own), KOKKOS_LAMBDA(const int t) {
        const bool f = Kd(t) <= thr;
        fr(t) = f ? 1 : 0;
        di(t) = f ? 0.0 : 1.0 / Kd(t);
      });
  Kokkos::fence();
  lin_seconds_ = seconds(tp);
}

inline void NetworkSolver::blockApply(const DV& v, bool throatGather, const DV& out, int j0,
                                      int j1) {
  auto g = g_;
  auto Y = Y_;
  Kokkos::parallel_for(
      "ns.blockApply", Kokkos::RangePolicy<Exec>(j0, j1), KOKKOS_LAMBDA(const int j) {
        const int p = g.pos_pore(j), b0 = g.ptr(p), k = g.ptr(p + 1) - b0, i = j - b0;
        const double* row = &Y(g.yoff(p) + std::int64_t(i) * k);
        double s = 0.0;
        for (int jj = 0; jj < k; ++jj) {
          const int h2 = g.he(b0 + jj);
          s += row[jj] * v(throatGather ? (h2 >> 1) : h2);
        }
        out(g.he(j)) = s;
      });
}

inline double NetworkSolver::throatSum(const DV& out, const DV& wdot, int t0, int t1) {
  auto y = yh_;
  auto fr = frozen_;
  double acc = 0.0;
  Kokkos::parallel_reduce(
      "ns.throatSum", Kokkos::RangePolicy<Exec>(t0, t1),
      KOKKOS_LAMBDA(const int t, double& s) {
        const double v = fr(t) ? 0.0 : y(2 * t) + y(2 * t + 1);
        out(t) = v;
        s += wdot(t) * v;
      },
      acc);
  return acc;
}

inline double NetworkSolver::spmv(const DV& v, const DV& out, const DV& wdot) {
  haloT(v);
  blockApply(v, true, yh_, 0, g_.J_own);
  haloH(yh_);
  return gsum1(throatSum(out, wdot, 0, g_.M_own));
}

inline int NetworkSolver::condensedSolve(const DV& r, const DV& m, bool warm, double qscale,
                                         SolveResult& res) {
  const int M = g_.M_own;  // every throat kernel below runs on the owned throats
  auto tp = clock::now();
  blockApply(r, false, ah_, 0, g_.J_own);
  haloH(ah_);  // a_2t+1 of owned throats whose b_t is remote
  haloP(m);    // m_b of a remote b_t
  auto g = g_;
  auto ah = ah_;
  auto z = z_;
  auto b = b_;
  Kokkos::parallel_for(
      "ns.rhs", Kokkos::RangePolicy<Exec>(0, M), KOKKOS_LAMBDA(const int t) {
        const int h0 = 2 * t, h1 = 2 * t + 1;
        b(t) = -(ah(h0) + ah(h1)) - z(h0) * m(g.hpore(h0)) - z(h1) * m(g.hpore(h1));
      });
  // per-component mean of b over the non-frozen rows (team per component)
  auto fr = frozen_;
  auto cs = compSum_;
  auto cc = compCnt_;
  if (g_.n_comp > 0)
    Kokkos::parallel_for(
        "ns.compMean", Team(g_.n_comp, Kokkos::AUTO), KOKKOS_LAMBDA(const Member& tm) {
          const int c = tm.league_rank();
          const int k0 = g.cptr_t(c), k1 = g.cptr_t(c + 1);
          double s = 0.0, n = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(tm, k0, k1),
              [&](const int kk, double& acc) {
                const int t = g.clist_t(kk);
                acc += fr(t) ? 0.0 : b(t);
              },
              s);
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(tm, k0, k1),
              [&](const int kk, double& acc) { acc += fr(g.clist_t(kk)) ? 0.0 : 1.0; }, n);
          Kokkos::single(Kokkos::PerTeam(tm), [&]() {
            cs(c) = s;
            cc(c) = n;
          });
        });
  compAllreduce();
  Kokkos::parallel_for(
      "ns.rhsMean", Kokkos::RangePolicy<Exec>(0, M), KOKKOS_LAMBDA(const int t) {
        const int c = g.tcomp(t);
        b(t) = fr(t) ? 0.0 : b(t) - cs(c) / (cc(c) > 1.0 ? cc(c) : 1.0);
      });
  // PCG (Jacobi), initial guess Pi of the previous iteration (frozen rows 0) or 0
  auto Pi = Pi_;
  if (!warm)
    Kokkos::deep_copy(Pi_, 0.0);
  Kokkos::parallel_for(
      "ns.piInit", Kokkos::RangePolicy<Exec>(0, M), KOKKOS_LAMBDA(const int t) {
        if (fr(t))
          Pi(t) = 0.0;
      });
  const double bnorm = std::sqrt(gsum1(dot(b_, b_)));
  requireFinite(bnorm, "||b|| of the throat system", curIt_);
  int its = 0;
  if (bnorm == 0.0) {
    Kokkos::deep_copy(Pi_, 0.0);
  } else {
    auto pr = pr_;
    auto pz = pz_;
    auto pp = pp_;
    auto pAp = pAp_;
    auto di = dinv_;
    // C.9 stop: flux units when a scale exists (max_t |res_t| <= 1e-12 Q_ref,k, confirmed on the
    // true residual), else the relative 2-norm test on the recurrence residual
    const bool flux = qscale > 0.0;
    const double tolAbs = kPcgFlux * qscale;
    const double tolRel = kPcgRtol * bnorm;
    const int cap =
        std::max(kPcgMinCap, int(std::ceil(kPcgCapSqrt * std::sqrt(double(g_.M_global)))));
    double rr = 0.0, rz = 0.0, rmax = 0.0;
    pcgRestart(rr, rz, rmax);
    bool trueRes = true;  // rr/rz/rmax belong to a freshly computed b - K Pi
    int restarts = 0;
    while (true) {
      if (flux ? rmax <= tolAbs : std::sqrt(rr) <= tolRel) {
        if (!flux || trueRes)
          break;
        pcgRestart(rr, rz, rmax);  // C.9: confirm on the true residual
        trueRes = true;
        if (rmax <= tolAbs)
          break;
        if (++restarts > kPcgRestarts) {
          std::ostringstream os;
          os << "solve_network_flow: PCG true residual max|b - K Pi| " << rmax << " > " << tolAbs
             << " (1e-12 Q_ref) after " << kPcgRestarts << " restarts, " << its
             << " iterations, Newton iteration " << curIt_;
          throw std::runtime_error(os.str());
        }
        continue;
      }
      if (its >= cap) {
        std::ostringstream os;
        os << "solve_network_flow: PCG on the throat system hit the cap of " << cap
           << " iterations at Newton iteration " << curIt_ << " (max|res| " << rmax
           << (flux ? ", target " : ", ||res||/||b|| ") << (flux ? tolAbs : std::sqrt(rr) / bnorm)
           << ")";
        throw std::runtime_error(os.str());
      }
      const double pAp_dot = spmv(pp_, pAp_, pp_);
      if (!(pAp_dot > 0.0) || !std::isfinite(pAp_dot)) {
        std::ostringstream os;
        os << "solve_network_flow: PCG p'Kp = " << pAp_dot << " (not positive and finite) at "
           << "iteration " << its << ", Newton iteration " << curIt_;
        throw std::runtime_error(os.str());
      }
      const double alpha = rz / pAp_dot;
      double rr2 = 0.0, rz2 = 0.0, rmax2 = 0.0;
      Kokkos::parallel_reduce(
          "ns.pcgUpdate", Kokkos::RangePolicy<Exec>(0, M),
          KOKKOS_LAMBDA(const int t, double& a1, double& a2, double& a3) {
            Pi(t) += alpha * pp(t);
            const double rv = pr(t) - alpha * pAp(t);
            pr(t) = rv;
            const double zv = di(t) * rv;
            pz(t) = zv;
            a1 += rv * rv;
            a2 += rv * zv;
            const double av = absOrInf(rv);
            a3 = av > a3 ? av : a3;
          },
          rr2, rz2, Kokkos::Max<double>(rmax2));
      pcgReduce(rr2, rz2, rmax2);
      requireFinite(rr2, "PCG r.r", curIt_);
      requireFinite(rz2, "PCG r.z", curIt_);
      requireFinite(rmax2, "PCG max|r|", curIt_);
      const double beta = rz2 / rz;
      rr = rr2;
      rz = rz2;
      rmax = rmax2;
      trueRes = false;
      Kokkos::parallel_for(
          "ns.pcgDir", Kokkos::RangePolicy<Exec>(0, M),
          KOKKOS_LAMBDA(const int t) { pp(t) = pz(t) + beta * pp(t); });
      ++its;
    }
  }
  haloT(Pi_);  // recover reads Pi on the ghost throats
  Kokkos::fence();
  res.t_pcg += seconds(tp);
  tp = clock::now();
  recover(r, m);
  Kokkos::fence();
  res.t_step += seconds(tp);
  return its;
}

inline void NetworkSolver::pcgRestart(double& rr, double& rz, double& rmax) {
  const int M = g_.M_own;
  spmv(Pi_, pAp_, pAp_);
  auto b = b_;
  auto pr = pr_;
  auto pz = pz_;
  auto pp = pp_;
  auto pAp = pAp_;
  auto di = dinv_;
  rr = rz = rmax = 0.0;
  Kokkos::parallel_reduce(
      "ns.pcgInit", Kokkos::RangePolicy<Exec>(0, M),
      KOKKOS_LAMBDA(const int t, double& a1, double& a2, double& a3) {
        const double rv = b(t) - pAp(t);
        pr(t) = rv;
        const double zv = di(t) * rv;
        pz(t) = zv;
        pp(t) = zv;
        a1 += rv * rv;
        a2 += rv * zv;
        const double av = absOrInf(rv);
        a3 = av > a3 ? av : a3;
      },
      rr, rz, Kokkos::Max<double>(rmax));
  pcgReduce(rr, rz, rmax);
  requireFinite(rr, "PCG r.r", curIt_);
  requireFinite(rz, "PCG r.z", curIt_);
  requireFinite(rmax, "PCG max|r|", curIt_);
}

inline void NetworkSolver::pcgReduce(double& rr, double& rz, double& rmax) const {
  if (!comm_.sumAll)
    return;
  double s2[2] = {rr, rz};
  gsum(s2, 2);
  rr = s2[0];
  rz = s2[1];
  rmax = gmax1(rmax);
}

inline void NetworkSolver::compAllreduce() {
  if (!comm_.sumAll || g_.n_comp == 0)
    return;
  const int nc = g_.n_comp;
  auto hs = downloadN(compSum_, nc);
  auto hc = downloadN(compCnt_, nc);
  std::vector<double> buf(2 * nc);
  std::copy(hs.begin(), hs.end(), buf.begin());
  std::copy(hc.begin(), hc.end(), buf.begin() + nc);
  gsum(buf.data(), 2 * nc);
  std::copy(buf.begin(), buf.begin() + nc, hs.begin());
  std::copy(buf.begin() + nc, buf.end(), hc.begin());
  uploadVec(hs, compSum_);
  uploadVec(hc, compCnt_);
}

inline void NetworkSolver::recover(const DV& r, const DV& m) {
  auto g = g_;
  auto Y = Y_;
  auto Pi = Pi_;
  auto wv = wv_;
  auto z = z_;
  auto sig = sig_;
  auto pi = pi_;
  auto dxh = ah_;  // reuse: a_h is consumed
  Kokkos::parallel_for(
      "ns.recover", Kokkos::RangePolicy<Exec>(0, g_.N_own), KOKKOS_LAMBDA(const int p) {
        const int j0 = g.ptr(p), k = g.ptr(p + 1) - j0;
        if (k == 0) {
          pi(p) = 0.0;
          return;
        }
        double s = 0.0;
        for (int j = 0; j < k; ++j) {
          const int h = g.he(j0 + j);
          s += wv(h) * (r(h) + Pi(h >> 1));
        }
        pi(p) = (s - m(p)) / sig(p);
        const double* Yp = &Y(g.yoff(p));
        for (int i = 0; i < k; ++i) {
          double acc = 0.0;
          for (int j = 0; j < k; ++j) {
            const int h = g.he(j0 + j);
            acc += Yp[i * k + j] * (r(h) + Pi(h >> 1));
          }
          const int hi = g.he(j0 + i);
          dxh(hi) = -acc - z(hi) * m(p);
        }
      });
  auto dq = dq_;
  Kokkos::parallel_for(
      "ns.dq", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t) { dq(t) = dxh(2 * t); });
  haloT(dq_);  // decrement, trial points and the next step read dq on the ghost throats
  haloP(pi_);  // slope and head residual read pi_b of a remote b_t
}

inline double NetworkSolver::dot(const DV& a, const DV& b) const {
  double s = 0.0;
  Kokkos::parallel_reduce(
      "ns.dot", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& acc) { acc += a(t) * b(t); }, s);
  return s;
}

inline double NetworkSolver::maxAbs(const DV& v, int n) {
  double mx = 0.0;
  Kokkos::parallel_reduce(
      "ns.maxAbs", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(const int i, double& acc) {
        const double a = absOrInf(v(i));
        acc = a > acc ? a : acc;
      },
      Kokkos::Max<double>(mx));
  return mx;
}

inline void NetworkSolver::axpy(const DV& y, double a, const DV& x) {
  Kokkos::parallel_for(
      "ns.axpy", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t) { y(t) = y(t) + a * x(t); });
}

inline double NetworkSolver::decrement() {
  auto g = g_;
  auto Lst = Lst_;
  auto dq = dq_;
  auto per = perPore_;
  Kokkos::parallel_for(
      "ns.decrement", Kokkos::RangePolicy<Exec>(0, g_.N_own), KOKKOS_LAMBDA(const int p) {
        const int j0 = g.ptr(p), k = g.ptr(p + 1) - j0;
        const double* Lp = &Lst(g.yoff(p));
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
          double y = 0.0;
          for (int j = i; j < k; ++j) {
            const int h = g.he(j0 + j);
            y += Lp[j * k + i] * ((h & 1) ? -dq(h >> 1) : dq(h >> 1));
          }
          s += y * y;
        }
        per(p) = s;
      });
  double lam2 = 0.0;
  Kokkos::parallel_reduce(
      "ns.decSum", Kokkos::RangePolicy<Exec>(0, g_.N_own),
      KOKKOS_LAMBDA(const int p, double& acc) { acc += per(p); }, lam2);
  return gsum1(lam2);
}

inline void NetworkSolver::Jvalue(const DV& q, double alpha, double& J, double& Jhat) {
  setX(q, alpha, dq_);
  eval(kPot);
  auto g = g_;
  auto Phi = Phi_;
  double sP = 0.0, aP = 0.0, sW = 0.0, aW = 0.0;
  Kokkos::parallel_reduce(
      "ns.Jpore", Kokkos::RangePolicy<Exec>(0, g_.N_own),
      KOKKOS_LAMBDA(const int p, double& s1, double& s2) {
        if (g.ptr(p + 1) > g.ptr(p)) {
          s1 += Phi(p);
          s2 += Kokkos::fabs(Phi(p));
        }
      },
      sP, aP);
  auto fdx = L_.fdx;
  auto dq = dq_;
  Kokkos::parallel_reduce(
      "ns.Jthroat", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& s1, double& s2) {
        const double qt = alpha == 0.0 ? q(t) : q(t) + alpha * dq(t);
        const double w = qt * fdx(t);
        s1 += w;
        s2 += Kokkos::fabs(w);
      },
      sW, aW);
  if (comm_.sumAll) {
    double s4[4] = {sP, aP, sW, aW};
    gsum(s4, 4);
    sP = s4[0];
    aP = s4[1];
    sW = s4[2];
    aW = s4[3];
  }
  J = sP - sW;
  Jhat = aP + aW;
}

inline double NetworkSolver::slope(double alpha) {
  setX(q_, alpha, dq_);
  eval(kGrad);
  haloH(R_);
  auto g = g_;
  auto R = R_;
  auto pi = pi_;
  auto dq = dq_;
  double s = 0.0;
  Kokkos::parallel_reduce(
      "ns.slope", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& acc) {
        const double rq = R(2 * t) - R(2 * t + 1) - (pi(g.hpore(2 * t)) - pi(g.hpore(2 * t + 1)));
        acc += rq * dq(t);
      },
      s);
  return gsum1(s);
}

inline void NetworkSolver::headResidualReport(const DV& pi, double& rq_max, double& rq_flow) {
  auto g = g_;
  auto R = R_;
  auto Kd = Kdiag_;
  double m1 = 0.0, m2 = 0.0;
  Kokkos::parallel_reduce(
      "ns.headRes", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& a1, double& a2) {
        const double rq =
            absOrInf(R(2 * t) - R(2 * t + 1) - (pi(g.hpore(2 * t)) - pi(g.hpore(2 * t + 1))));
        a1 = rq > a1 ? rq : a1;
        const double kr = absOrInf(Kd(t) * rq);
        a2 = kr > a2 ? kr : a2;
      },
      Kokkos::Max<double>(m1), Kokkos::Max<double>(m2));
  double mx[2] = {m1, m2};
  gmax(mx, 2);
  rq_max = mx[0];
  rq_flow = mx[1];
}

inline std::array<double, 3> NetworkSolver::flowMoment() {
  auto q = q_;
  auto dx = L_.dx;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  Kokkos::parallel_reduce(
      "ns.moment", Kokkos::RangePolicy<Exec>(0, g_.M_own),
      KOKKOS_LAMBDA(const int t, double& a0, double& a1, double& a2) {
        a0 += q(t) * dx(3 * t);
        a1 += q(t) * dx(3 * t + 1);
        a2 += q(t) * dx(3 * t + 2);
      },
      s0, s1, s2);
  double s3[3] = {s0, s1, s2};
  gsum(s3, 3);
  return {s3[0], s3[1], s3[2]};
}

inline int NetworkSolver::reduce(int nr, int it, const NewtonRecord& row, SolveResult& res) {
  if (++nr > kMaxReductions) {
    std::ostringstream os;
    os << "solve_network_flow: line search regime " << row.regime << ": " << kMaxReductions
       << " reductions at Newton iteration " << it << " (max|dq|/Q_ref " << row.dq_rel
       << ", lam2/Jhat " << row.lam2_Jhat << ")";
    throw std::runtime_error(os.str());
  }
  (void)res;
  return nr;
}

inline void NetworkSolver::finish(SolveResult& res) {
  const int N = g_.N, M = g_.M;
  // final residuals at the returned q with this solve's (ungauged) pi
  setX(q_, 0.0, q_);
  eval(kGrad);
  haloH(R_);
  double rq_max, rq_flow;
  headResidualReport(pi_, rq_max, rq_flow);
  poreMass(m_);
  double mx3[3] = {maxAbs(q_, g_.M_own), maxAbs(L_.fdx, g_.M_own), maxAbsLive(m_)};
  gmax(mx3, 3);
  const double Q_out = std::max(mx3[0], kQFloor);
  const double P_ref = mx3[1];
  const double m_out = mx3[2];
  requireFinite(rq_max, "final head residual", curIt_);
  requireFinite(rq_flow, "final flow-scaled head residual", curIt_);
  requireFinite(Q_out, "final max|q|", curIt_);
  requireFinite(m_out, "final max|m|", curIt_);
  res.final_rq = rq_max / P_ref;
  res.final_rq_flow = rq_flow / Q_out;
  res.final_m_rel = m_out / Q_out;
  // dissipation D_p = sum_h x_h G_h
  auto g = g_;
  auto x = x_;
  auto G = G_;
  auto per = perPore_;
  Kokkos::parallel_for(
      "ns.dissipation", Kokkos::RangePolicy<Exec>(0, g_.N_own), KOKKOS_LAMBDA(const int p) {
        double s = 0.0;
        for (int j = g.ptr(p); j < g.ptr(p + 1); ++j)
          s += x(g.he(j)) * G(g.he(j));
        per(p) = s;
      });
  // gauge constants per component (team per component over its live pores)
  auto pi = pi_;
  auto V = L_.V;
  auto cs = compSum_;
  auto cc = compCnt_;
  if (g_.n_comp > 0)
    Kokkos::parallel_for(
        "ns.gauge", Team(g_.n_comp, Kokkos::AUTO), KOKKOS_LAMBDA(const Member& tm) {
          const int c = tm.league_rank();
          const int k0 = g.cptr_p(c), k1 = g.cptr_p(c + 1);
          double num = 0.0, den = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(tm, k0, k1),
              [&](const int kk, double& acc) {
                const int p = g.clist_p(kk);
                acc += V(p) * pi(p);
              },
              num);
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(tm, k0, k1),
              [&](const int kk, double& acc) { acc += V(g.clist_p(kk)); }, den);
          Kokkos::single(Kokkos::PerTeam(tm), [&]() {
            cs(c) = num;
            cc(c) = den;
          });
        });
  compAllreduce();  // the partial sums of a distributed solve
  if (g_.n_comp > 0)
    Kokkos::parallel_for(
        "ns.gaugeDiv", Kokkos::RangePolicy<Exec>(0, g_.n_comp),
        KOKKOS_LAMBDA(const int c) { cs(c) = cs(c) / cc(c); });
  Kokkos::fence();
  auto hq = downloadN(q_, M);
  auto hPi = downloadN(Pi_, M);
  auto hpi = downloadN(pi_, N);
  auto hD = downloadN(perPore_, N);
  auto hc = downloadN(compSum_, g_.n_comp);
  std::vector<int> htc = downloadN(g_.tcomp, M);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int p = 0; p < N; ++p) {
    if (hostComp_[p] < 0) {
      hpi[p] = nan;
      hD[p] = nan;
    } else {
      hpi[p] -= hc[hostComp_[p]];
    }
  }
  for (int t = 0; t < M; ++t)
    hPi[t] -= hc[htc[t]];
  res.flow_moment = flowMoment();
  res.drive_power =
      f_[0] * res.flow_moment[0] + f_[1] * res.flow_moment[1] + f_[2] * res.flow_moment[2];
  res.throat_flow = std::move(hq);
  res.throat_potential = std::move(hPi);
  res.pore_potential = std::move(hpi);
  res.pore_dissipation = std::move(hD);
}
