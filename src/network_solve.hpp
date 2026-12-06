#pragma once
/// Junction-law network solve, single rank (docs/network_solve.md): element-condensed
/// Newton, stop rule, line search, no sliver treatment.
///
///   min_q J(q) = sum_p Phi_p(x_(p)) - sum_t q_t f.dx_t   s.t.  B q = 0,   x_h = qhat_h = s_h
///   q_t(h)
///
/// Layout (note §1.2): half-edge h = 2t at pore a_t (s_h = +1), h = 2t+1 at b_t (s_h = -1).
/// Per-pore half-edge lists in CSR (`ptr`, `he`), ascending h within a pore (the `∂p` order of
/// every per-pore sum). Per-pore dense blocks (Cholesky factor L_p, condensed Y_p) at offsets o_p =
/// sum_{p'<p} k_p'^2, row-major.
///
/// Reference implementation: the study oracle `analysis/junction/oracle.py` (eeb7498); this file
/// ports it. The direct solve of the condensed throat system K Pi = b is replaced by Jacobi PCG
/// (B.1.7 step 3 as amended by C.9): rows with K_tt <= 1e-14 max K_tt frozen (Pi_t = 0),
/// per-component mean of b removed, initial guess the Pi of the previous Newton iteration (0
/// first). Stop (C.9) on the flux-unit continuity defect res = b - K Pi: max_t |res_t| <= 1e-12
/// Q_ref,k with Q_ref,k = max(max|q_k|, max|dq_{k-1}|); met by the recurrence residual, it is
/// confirmed on the true residual (recomputed; CG continues from it on failure, <= 3 restarts).
/// Without a scale (Q_ref,k = 0: the cold k = 0 step; the adjoint solve) the old relative test
/// ||res||_2 <= 1e-12 ||b||_2 on the recurrence residual is kept. Iteration cap max(1000,
/// ceil(10 sqrt(M))) per solve.
///
/// Robustness (C.9): a non-finite value in any reduction (a trial energy or slope of the line
/// search included: it is never accepted), or p'Kp <= 0 in PCG, throws (collectively under MPI:
/// every rank sees the same reduced value). Max reductions map NaN to +inf, so a NaN cannot hide
/// in a maximum.
///
/// Determinism (C.9 contract): no atomics. Every per-pore sum runs in ∂p order inside one thread;
/// the global reductions are Kokkos parallel_reduce / team reductions of fixed shape. Results are
/// bitwise run-to-run for a fixed backend, device model, host thread count / team size and rank
/// count; different thread counts agree to <= 1e-13 in max|dq|/max|q| (the summation trees of the
/// Sum reductions differ). Index ranges: every pore kernel runs on the owned pores [0, N_own),
/// every throat kernel on the owned throats [0, M_own), the SpMV kernel 1 on the owned pores' CSR
/// positions [0, J_own); setX covers every local half-edge. One rank: everything is owned and the
/// NetworkComm is empty (proved bit-identical to the pre-refactor solve). A distributed
/// solve (network_solve_mpi.hpp) passes a LocalLayout and a NetworkComm whose halos
/// move raw values into exactly the slots the unchanged kernels read.
///
/// The library never prints; every failure throws std::runtime_error with the iteration and
/// residual data.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <Kokkos_Core.hpp>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "junction_law.hpp"
#include "pore_kernels.hpp"  // Exec, Mem, uploadVec, downloadN

namespace pnm::netsolve {

using DV = Kokkos::View<double*, Mem>;
using IV = Kokkos::View<int*, Mem>;
using I64V = Kokkos::View<std::int64_t*, Mem>;
using Team = Kokkos::TeamPolicy<Exec>;
using Member = Team::member_type;

// D.2.2 / D.2.3 / B.1.7 constants (the oracle's, verbatim).
constexpr double kStepTol = 1e-11;    // max|dq| <= 1e-11 Q_ref (D.2.2 as amended by C.11)
constexpr double kMassTol = 1e-10;    // max|m| <= 1e-10 Q_ref
constexpr double kQFloor = 1e-300;    // Q_ref floor
constexpr double kArmijoC = 1e-4;     // regime A
constexpr double kRegimeBRel = 1e-9;  // regime B iff lam2 <= 1e-9 Jhat
constexpr double kSecantMin = 0.1;    // regime B: alpha *= max(0.1, lam2/(lam2 + g))
constexpr int kMaxReductions = 40;    // both regimes
constexpr double kFreezeRel = 1e-14;  // frozen rows: K_tt <= 1e-14 max K_tt
constexpr double kPcgRtol = 1e-12;    // no scale (C.9): ||res||_2 <= 1e-12 ||b||_2
constexpr double kPcgFlux = 1e-12;    // C.9: max_t |res_t| <= 1e-12 Q_ref,k
constexpr int kPcgRestarts = 3;       // C.9: true-residual restarts, then throw
constexpr int kPcgMinCap = 1000;      // C.9: cap max(1000, ceil(10 sqrt(M))) iterations
constexpr double kPcgCapSqrt = 10.0;

/// |v|, with NaN mapped to +inf: a max reduction over it propagates a non-finite value (C.9).
KOKKOS_INLINE_FUNCTION double absOrInf(double v) {
  return Kokkos::isnan(v) ? Kokkos::Experimental::infinity_v<double> : Kokkos::fabs(v);
}

/// C.9 guard: a non-finite reduced value throws (all ranks see the same value).
inline void requireFinite(double v, const char* what, int it) {
  if (!std::isfinite(v)) {
    std::ostringstream os;
    os << "solve_network_flow: non-finite " << what << " (" << v << ") at Newton iteration " << it;
    throw std::runtime_error(os.str());
  }
}

/// Team size of the per-pore dense kernels: one warp on a GPU, one thread on a host backend.
inline int denseTeamSize() {
  return Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible ? 1 : 32;
}

// ------------------------------------------------------------------------------------------------
// Inputs (host)
// ------------------------------------------------------------------------------------------------
/// The network: the arrays of `extract_network_flow` the solve needs (0-based throat ends).
struct NetworkInput {
  int N = 0, M = 0;
  std::vector<int> a, b;       // (M) throat ends, 0-based, a != b
  std::vector<double> volume;  // (N) pore_volume
  std::vector<double> area;    // (M) throat_area (staircase)
  std::vector<double> normal;  // (3M) throat_normal_zyx
  std::vector<double> leg;     // (6M) throat_leg_zyx, [t][end][zyx] == half-edge h = 2t + end
  double box_volume = 0.0;     // > 0: superficial velocity reported
};

/// Family-v2 coefficients (after the §4.4 / B.1.1 output transforms), per half-edge and per pore.
struct LawInput {
  int profile = jl::P1;
  bool sigma = false;                  // Phi^sigma present (family v2); false = family v1.1
  std::vector<double> a, c, beta, xc;  // (2M) half-edge a~, c~, beta~, x~_c
  std::vector<double> A6;              // (6N) A~_p, sym storage zz, zy, zx, yy, yx, xx
  std::vector<double> betav, xcv;      // (N)
  std::vector<double> sa, sb, sxc;     // (N) a~_sigma, beta~_sigma, x~_csigma (sigma only)
};

struct NewtonRecord {
  int it = 0;
  double dq_rel = 0, m_rel = 0, lam2_P = 0, rq_old = 0, rq_flow = 0, lam2_Jhat = 0, alpha = 1;
  char regime = 'A';  // 'A', 'B', 'S' (stop)
  int reductions = 0, pcg_iterations = 0;
};

struct SolveResult {
  std::vector<double> throat_flow, throat_potential;     // (M)
  std::vector<double> pore_potential, pore_dissipation;  // (N), NaN for k_p = 0
  std::array<double, 3> flow_moment{0, 0, 0};            // sum_t q_t dx_t
  double drive_power = 0;
  bool converged = false;
  int newton_iterations = 0;
  std::vector<NewtonRecord> history;
  double final_rq = 0, final_rq_flow = 0, final_m_rel = 0;
  double t_setup = 0, t_eval = 0, t_linearise = 0, t_pcg = 0, t_step = 0, t_line_search = 0,
         t_total = 0;
};

/// The communication of a distributed solve (design §6.6 as amended by B.1.7 "MPI"), as callables
/// (the pattern of core's AndersonComm). Every member empty = one rank: no halo, every reduction is
/// the local value, and the solve is the single-rank one (no extra kernel, copy or division).
/// network_solve_mpi.hpp builds one from an MPI_Comm. Index space [owned | ghost] (LocalLayout).
struct NetworkComm {
  /// data[0..n) <- the global sum on every rank, reduced in rank order (bitwise run-to-run).
  std::function<void(double* data, int n)> sumAll;
  /// data[0..n) <- the global maximum on every rank.
  std::function<void(double* data, int n)> maxAll;
  /// Throat vector: the ghost-throat entries <- the owner's values (forward halo: Pi, dq, q).
  std::function<void(const Kokkos::View<double*, Mem>& v)> throatForward;
  /// Half-edge vector: v(2t+1) of every ghost throat t is sent to the owner of t, which stores it
  /// in v(2t+1) of its owned t (reverse halo: y of the SpMV, a, z, R, the diagonal of Y).
  std::function<void(const Kokkos::View<double*, Mem>& v)> halfEdgeReverse;
  /// Pore vector: the ghost-pore entries <- the owner's values (m, pi).
  std::function<void(const Kokkos::View<double*, Mem>& v)> poreForward;
};

/// The local index space of a distributed solve: pores [owned | ghost], throats [owned | ghost]
/// (§6.6: pore -> peak-voxel owner, throat -> owner of a_t; ghost throats = non-owned throats
/// incident to an owned pore; ghost pores = the non-owned ends of local throats). nullptr = one
/// rank: everything owned, components found locally.
struct LocalLayout {
  int N_own = 0, M_own = 0;           // owned pores / throats come first
  int M_global = 0;                   // the PCG cap max(1000, ceil(10 sqrt(M))) uses the global M
  std::vector<std::int64_t> gthroat;  // (M) global throat id: the ∂p order is ascending global h
  std::vector<int> pcomp;             // (N) global component of each local pore (-1: k_p = 0)
  int n_comp = 0;                     // global component count
};

/// Connected components over the throats (§6.5), numbered by their smallest live pore; -1 for
/// k_p = 0. Returns the count.
inline int networkComponents(int N, const std::vector<int>& a, const std::vector<int>& b,
                             const std::vector<int>& kp, std::vector<int>& comp) {
  std::vector<int> par(N);
  std::iota(par.begin(), par.end(), 0);
  auto find = [&](int u) {
    while (par[u] != u) {
      par[u] = par[par[u]];
      u = par[u];
    }
    return u;
  };
  for (std::size_t t = 0; t < a.size(); ++t) {
    const int ra = find(a[t]), rb = find(b[t]);
    if (ra != rb)
      par[std::max(ra, rb)] = std::min(ra, rb);
  }
  comp.assign(N, -1);
  std::vector<int> rootId(N, -1);
  int nc = 0;
  for (int p = 0; p < N; ++p) {
    if (kp[p] == 0)
      continue;
    const int r = find(p);
    if (rootId[r] < 0)
      rootId[r] = nc++;
    comp[p] = rootId[r];
  }
  return nc;
}

#include "network_solve_law.hpp"

// ------------------------------------------------------------------------------------------------
// The solver
// ------------------------------------------------------------------------------------------------
class NetworkSolver {
 public:
  NetworkSolver(const NetworkInput& net, const LawInput& law, double mu, double rho,
                const std::array<double, 3>& f, const LocalLayout* layout = nullptr,
                NetworkComm comm = {})
      : f_(f), box_volume_(net.box_volume), comm_(std::move(comm)) {
    const auto t0 = clock::now();
    setupGraph(net, layout);
    setupLaw(net, law, mu, rho);
    allocateWork();
    Kokkos::fence();
    t_setup_ = seconds(t0);
  }

  int N() const { return g_.N; }
  int M() const { return g_.M; }

  /// Damped Newton (B.1.7 + D.2) from q0 (feasible; nullptr = 0). pi0 (nullptr = 0) only enters the
  /// reported old head residual, as in the oracle.
  SolveResult solve(const double* q0, const double* pi0, int max_newton) {
    const auto tstart = clock::now();
    SolveResult res;
    res.t_setup = t_setup_;
    const int N = g_.N, M = g_.M;
    if (q0) {
      std::vector<double> hq(q0, q0 + M);
      uploadVec(hq, q_);
    } else {
      Kokkos::deep_copy(q_, 0.0);
    }
    if (pi0) {
      std::vector<double> hp(pi0, pi0 + N);
      for (auto& v : hp)
        if (!std::isfinite(v))
          v = 0.0;
      uploadVec(hp, piPrev_);
    } else {
      Kokkos::deep_copy(piPrev_, 0.0);
    }
    Kokkos::deep_copy(Pi_, 0.0);
    const double P_ref = gmax1(maxAbs(L_.fdx, g_.M_own));
    bool converged = false;
    double dq_prev = 0.0;  // max|dq_{k-1}| (C.9 PCG scale)
    int it = 0;
    for (it = 0; it < max_newton; ++it) {
      NewtonRecord row;
      row.it = it;
      curIt_ = it;
      auto tp = clock::now();
      setX(q_, 0.0, q_);
      eval(kGrad | kHess);
      haloH(R_);  // R_2t+1 of owned throats whose b_t is remote (head residual report)
      poreMass(m_);
      Kokkos::fence();
      res.t_eval += seconds(tp);
      tp = clock::now();
      linearise();
      res.t_linearise += seconds(tp);
      // C.9: Q_ref,k = max(max|q_k|, max|dq_{k-1}|) (no dq_{-1}); 0 = no scale -> relative test
      const double q_max = gmax1(maxAbs(q_, g_.M_own));  // q_k: the solve does not change q_
      requireFinite(q_max, "max|q|", it);
      const double q_scale = std::max(q_max, dq_prev);
      row.pcg_iterations = condensedSolve(R_, m_, /*warm=*/true, q_scale, res);
      tp = clock::now();
      double mx2[2] = {maxAbs(dq_, g_.M_own), maxAbsLive(m_)};
      gmax(mx2, 2);
      const double dq_max = mx2[0];
      const double Q_ref = std::max({q_max, dq_max, kQFloor});
      const double m_max = mx2[1];
      const double lam2 = decrement();
      double J0, Jhat;
      Jvalue(q_, 0.0, J0, Jhat);
      const auto mom = flowMoment();
      const double Pw = std::fabs(f_[0] * mom[0] + f_[1] * mom[1] + f_[2] * mom[2]);
      double rq_max, rq_flow;
      headResidualReport(piPrev_, rq_max, rq_flow);
      requireFinite(dq_max, "max|dq|", it);
      requireFinite(m_max, "max|m|", it);
      requireFinite(lam2, "Newton decrement lam2", it);
      requireFinite(J0, "J(q)", it);
      requireFinite(Jhat, "Jhat(q)", it);
      requireFinite(Pw, "flow moment", it);
      requireFinite(rq_max, "head residual (reported)", it);
      requireFinite(rq_flow, "flow-scaled head residual (reported)", it);
      dq_prev = dq_max;
      row.dq_rel = dq_max / Q_ref;
      row.m_rel = m_max / Q_ref;
      row.lam2_P = Pw > 0 ? lam2 / Pw : std::numeric_limits<double>::infinity();
      row.rq_old = rq_max / P_ref;
      row.rq_flow = rq_flow / Q_ref;
      row.lam2_Jhat = Jhat > 0 ? lam2 / Jhat : std::numeric_limits<double>::infinity();
      res.t_step += seconds(tp);
      if (dq_max <= kStepTol * Q_ref && m_max <= kMassTol * Q_ref) {
        row.regime = 'S';
        row.alpha = 1.0;
        axpy(q_, 1.0, dq_);
        haloT(q_);
        res.history.push_back(row);
        converged = true;
        break;
      }
      tp = clock::now();
      double alpha = 1.0;
      int nr = 0;
      if (lam2 > kRegimeBRel * Jhat) {
        row.regime = 'A';
        while (true) {
          double Jt, Jht;
          Jvalue(q_, alpha, Jt, Jht);
          // C.9: a non-finite trial energy is never accepted (it throws)
          requireFinite(Jt, "trial energy J(q + alpha dq) in the line search", it);
          requireFinite(Jht, "trial Jhat in the line search", it);
          if (Jt <= J0 - kArmijoC * alpha * lam2)
            break;
          nr = reduce(nr, it, row, res);
          alpha *= 0.5;
        }
      } else {
        row.regime = 'B';
        while (true) {
          const double gs = slope(alpha);
          requireFinite(gs, "regime-B slope g(alpha) in the line search", it);
          if (gs <= 0.5 * lam2)
            break;
          nr = reduce(nr, it, row, res);
          alpha *= std::max(kSecantMin, lam2 / (lam2 + gs));
        }
      }
      row.alpha = alpha;
      row.reductions = nr;
      axpy(q_, alpha, dq_);
      haloT(q_);  // the q halo after each accepted step (trial points: setX from q and the dq halo)
      Kokkos::deep_copy(piPrev_, pi_);
      Kokkos::fence();
      res.t_line_search += seconds(tp);
      res.history.push_back(row);
    }
    if (!converged) {
      std::ostringstream os;
      const auto& last = res.history.back();
      os << "solve_network_flow: no convergence in " << max_newton
         << " Newton iterations (max|dq|/Q_ref " << last.dq_rel << ", max|m|/Q_ref " << last.m_rel
         << ")";
      throw std::runtime_error(os.str());
    }
    res.converged = true;
    res.newton_iterations = it + 1;
    finish(res);
    res.t_total = seconds(tstart);
    return res;
  }

  /// Adjoint at q* (B.1.7 "Adjoint"): the condensed system re-linearised at x*, load r_p := -l_p
  /// (l_2t = g_q,t at a_t, l_2t+1 = 0), m := 0; z_q,t = dx_2t.
  std::vector<double> adjoint(const std::vector<double>& qstar, const std::vector<double>& gq) {
    const int M = g_.M;
    uploadVec(qstar, q_);
    setX(q_, 0.0, q_);
    eval(kGrad | kHess);
    linearise();
    std::vector<double> hl(2 * M, 0.0);
    for (int t = 0; t < M; ++t) {
      hl[2 * t] = -gq[t];
      hl[2 * t + 1] = -0.0;
    }
    uploadVec(hl, load_);
    Kokkos::deep_copy(mzero_, 0.0);
    SolveResult dummy;
    curIt_ = -1;  // error messages: -1 = the adjoint solve
    condensedSolve(load_, mzero_, /*warm=*/false, /*qscale=*/0.0, dummy);
    return downloadN(dq_, M);
  }

 public:  // kernels stay public: nvcc forbids extended lambdas in private members, and the
          // distributed solve calls them on owned ranges
  using clock = std::chrono::steady_clock;
  static double seconds(clock::time_point t0) {
    return std::chrono::duration<double>(clock::now() - t0).count();
  }

  std::array<double, 3> f_;
  double box_volume_;
  NetworkComm comm_;  // empty = one rank
  double t_setup_ = 0;
  int curIt_ = 0;  // Newton iteration of the current solve (-1: adjoint), for error messages
  Graph g_;
  Law L_;
  std::vector<int> hostComp_;  // (N) component, -1 for k = 0
  std::vector<int> hostKp_;
  // work
  DV q_, dq_, Pi_, b_, Kdiag_, dinv_, pr_, pz_, pp_, pAp_, tmpT_;  // (M)
  IV frozen_;                                                      // (M)
  DV x_, G_, R_, d2_, Sx_, wv_, z_, ah_, yh_, load_;               // (2M)
  DV Phi_, m_, mzero_, sig_, pi_, piPrev_, c1_, c2_, perPore_;     // (N)
  DV Hv6_;                                                         // (6N)
  IV status_;                                                      // (N)
  DV Lst_, Y_;                                                     // (nblock)
  DV compSum_, compCnt_;                                           // (n_comp)

  // ---------------------------------------------------------------- setup
  void setupGraph(const NetworkInput& net, const LocalLayout* lay) {
    const int N = net.N, M = net.M;
    g_.N = N;
    g_.M = M;
    g_.N_own = lay ? lay->N_own : N;
    g_.M_own = lay ? lay->M_own : M;
    g_.M_global = lay ? lay->M_global : M;
    std::vector<int> kp(N, 0);
    for (int t = 0; t < M; ++t) {
      const int a = net.a[t], b = net.b[t];
      if (a < 0 || a >= N || b < 0 || b >= N || a == b) {
        std::ostringstream os;
        os << "solve_network_flow: throat " << t << " joins pores (" << a + 1 << ", " << b + 1
           << ") of " << N << " (ids 1..N, distinct)";
        throw std::runtime_error(os.str());
      }
      ++kp[a];
      ++kp[b];
    }
    std::vector<int> ptr(N + 1, 0), he(2 * M), pos_pore(2 * M), hpore(2 * M), hloc(2 * M);
    std::vector<std::int64_t> yoff(N + 1, 0);
    for (int p = 0; p < N; ++p) {
      ptr[p + 1] = ptr[p] + kp[p];
      yoff[p + 1] = yoff[p] + std::int64_t(kp[p]) * kp[p];
    }
    g_.J_own = ptr[g_.N_own];
    // the ∂p order: ascending h (one rank), ascending GLOBAL h (local throats are [owned | ghost],
    // so a local id does not order a pore's half-edges as the single-rank solve does)
    std::vector<int> horder(2 * M);
    std::iota(horder.begin(), horder.end(), 0);
    if (lay)
      std::stable_sort(horder.begin(), horder.end(), [&](int h1, int h2) {
        return 2 * lay->gthroat[h1 >> 1] + (h1 & 1) < 2 * lay->gthroat[h2 >> 1] + (h2 & 1);
      });
    std::vector<int> fill(ptr.begin(), ptr.end() - 1);
    for (const int h : horder) {
      const int p = (h & 1) ? net.b[h >> 1] : net.a[h >> 1];
      hpore[h] = p;
      hloc[h] = fill[p] - ptr[p];
      he[fill[p]++] = h;
    }
    for (int p = 0; p < N; ++p)
      for (int j = ptr[p]; j < ptr[p + 1]; ++j)
        pos_pore[j] = p;
    // components: union-find over throats (§6.5), numbered by their smallest live pore; a
    // distributed solve passes the global components (the network is replicated on every rank)
    std::vector<int> comp;
    int nc = 0;
    if (lay) {
      comp = lay->pcomp;
      nc = lay->n_comp;
    } else {
      nc = networkComponents(N, net.a, net.b, kp, comp);
    }
    std::vector<int> tcomp(M);
    for (int t = 0; t < M; ++t)
      tcomp[t] = comp[net.a[t]];
    // the component lists hold the OWNED throats and live pores (ascending: the global order)
    const int Mo = g_.M_own, No = g_.N_own;
    std::vector<int> cptr_t(nc + 1, 0), cptr_p(nc + 1, 0), clist_t(Mo), clist_p;
    for (int t = 0; t < Mo; ++t)
      ++cptr_t[tcomp[t] + 1];
    for (int p = 0; p < No; ++p)
      if (comp[p] >= 0)
        ++cptr_p[comp[p] + 1];
    for (int c = 0; c < nc; ++c) {
      cptr_t[c + 1] += cptr_t[c];
      cptr_p[c + 1] += cptr_p[c];
    }
    clist_p.resize(cptr_p[nc]);
    {
      std::vector<int> ft(cptr_t.begin(), cptr_t.end() - 1), fp(cptr_p.begin(), cptr_p.end() - 1);
      for (int t = 0; t < Mo; ++t)
        clist_t[ft[tcomp[t]]++] = t;
      for (int p = 0; p < No; ++p)
        if (comp[p] >= 0)
          clist_p[fp[comp[p]]++] = p;
    }
    g_.n_comp = nc;
    g_.nblock = yoff[N];
    hostComp_ = comp;
    hostKp_ = kp;
    auto up = [](const std::vector<int>& h, const char* name) {
      IV d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)),
           std::max<std::size_t>(h.size(), 1));
      uploadVec(h, d);
      return d;
    };
    g_.ptr = up(ptr, "ns.ptr");
    g_.he = up(he, "ns.he");
    g_.pos_pore = up(pos_pore, "ns.pos_pore");
    g_.hpore = up(hpore, "ns.hpore");
    g_.hloc = up(hloc, "ns.hloc");
    g_.tcomp = up(tcomp, "ns.tcomp");
    g_.cptr_t = up(cptr_t, "ns.cptr_t");
    g_.clist_t = up(clist_t, "ns.clist_t");
    g_.cptr_p = up(cptr_p, "ns.cptr_p");
    g_.clist_p = up(clist_p, "ns.clist_p");
    g_.yoff = I64V(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("ns.yoff")), N + 1);
    uploadVec(yoff, g_.yoff);
  }

  static DV upD(const std::vector<double>& h, std::size_t n, const char* name) {
    DV d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)),
         std::max<std::size_t>(n, 1));
    if (n) {
      if (h.size() != n) {
        std::ostringstream os;
        os << "solve_network_flow: " << name << " has " << h.size() << " values, expected " << n;
        throw std::runtime_error(os.str());
      }
      uploadVec(h, d);
    }
    return d;
  }

  /// Half-edge and pore geometry from the network arrays (oracle `features.geometry`), on the
  /// device: A_vec = n * area, A_t = |A_vec|, n_t = A_vec/A_t, r_t = sqrt(A_t/pi),
  /// n^_h = s_h n_t, ell_p = cbrt(V_p), cone weights w_h, K~ = 3A~/tr A~, f.l_h, f.dx_t.
  void setupLaw(const NetworkInput& net, const LawInput& law, double mu, double rho) {
    const int N = net.N, M = net.M;
    L_.profile = law.profile;
    L_.sigma = law.sigma;
    L_.mu = mu;
    L_.rho = rho;
    L_.ea = upD(law.a, 2 * M, "a");
    L_.ec = upD(law.c, 2 * M, "c");
    L_.eb = upD(law.beta, 2 * M, "beta");
    L_.exc = upD(law.xc, 2 * M, "xc");
    L_.A6 = upD(law.A6, 6 * N, "A");
    L_.betav = upD(law.betav, N, "beta_v");
    L_.xcv = upD(law.xcv, N, "xc_v");
    if (law.sigma) {
      L_.sa = upD(law.sa, N, "a_sigma");
      L_.sb = upD(law.sb, N, "beta_sigma");
      L_.sxc = upD(law.sxc, N, "xc_sigma");
    } else {
      L_.sa = L_.sb = L_.sxc = DV("ns.nosigma", 1);
    }
    L_.V = upD(net.volume, N, "pore_volume");
    DV area = upD(net.area, M, "throat_area");
    DV normal = upD(net.normal, 3 * M, "throat_normal_zyx");
    L_.ell = upD(net.leg, 6 * M, "throat_leg_zyx");
    const std::size_t m2 = std::max(2 * M, 1), m1 = std::max(M, 1), n1 = std::max(N, 1);
    L_.r = DV("ns.r", m2);
    L_.nh = DV("ns.nh", 3 * m2);
    L_.w = DV("ns.w", m2);
    L_.wA = DV("ns.wA", m2);
    L_.invA = DV("ns.invA", m2);
    L_.fl = DV("ns.fl", m2);
    L_.fdx = DV("ns.fdx", m1);
    L_.dx = DV("ns.dx", 3 * m1);
    L_.K6 = DV("ns.K6", 6 * n1);
    L_.ellp = DV("ns.ellp", n1);
    DV Ah("ns.Ah", m2), nhat("ns.nhat", 3 * m2);
    const double f0 = f_[0], f1 = f_[1], f2 = f_[2];
    auto Lw = L_;
    const auto ell = L_.ell;
    Kokkos::parallel_for(
        "ns.geo_throat", Kokkos::RangePolicy<Exec>(0, M), KOKKOS_LAMBDA(const int t) {
          double av[3];
          for (int c = 0; c < 3; ++c)
            av[c] = normal(3 * t + c) * area(t);
          const double At = Kokkos::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]);
          const double rt = Kokkos::sqrt(At / Kokkos::numbers::pi);
          for (int e = 0; e < 2; ++e) {
            const int h = 2 * t + e;
            const double s = e == 0 ? 1.0 : -1.0;
            Lw.r(h) = rt;
            Ah(h) = At;
            for (int c = 0; c < 3; ++c)
              nhat(3 * h + c) = s * (av[c] / At);
            Lw.fl(h) = ell(3 * h) * f0 + ell(3 * h + 1) * f1 + ell(3 * h + 2) * f2;
          }
          double d[3];
          for (int c = 0; c < 3; ++c) {
            d[c] = ell(6 * t + c) - ell(6 * t + 3 + c);
            Lw.dx(3 * t + c) = d[c];
          }
          Lw.fdx(t) = d[0] * f0 + d[1] * f1 + d[2] * f2;
        });
    auto g = g_;
    Kokkos::parallel_for(
        "ns.geo_pore", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int p) {
          const double lp = Kokkos::cbrt(Lw.V(p));
          Lw.ellp(p) = lp;
          const double* a6 = &Lw.A6(6 * p);
          const double tr = a6[0] + a6[3] + a6[5];
          for (int e = 0; e < 6; ++e)
            Lw.K6(6 * p + e) = 3 * a6[e] / tr;
          const int j0 = g.ptr(p), j1 = g.ptr(p + 1);
          double sc = 0.0, nl = 0.0;
          for (int j = j0; j < j1; ++j) {
            const int h = g.he(j);
            if (Ah(h) >= jl::kAreaTiny * (lp * lp)) {
              const double ln = ell(3 * h) * nhat(3 * h) + ell(3 * h + 1) * nhat(3 * h + 1) +
                                ell(3 * h + 2) * nhat(3 * h + 2);
              sc += Ah(h) * Kokkos::fabs(ln) / 3;
              nl += 1.0;
            }
          }
          for (int j = j0; j < j1; ++j) {
            const int h = g.he(j);
            const bool live = Ah(h) >= jl::kAreaTiny * (lp * lp);
            const double w = coneWeight(ell, nhat, Ah, h, live, sc, nl);
            Lw.w(h) = w;
            Lw.wA(h) = w > 0 ? w / Ah(h) : 0.0;
            Lw.invA(h) = w > 0 ? 1 / Ah(h) : 0.0;
            for (int c = 0; c < 3; ++c)
              Lw.nh(3 * h + c) = w > 0 ? nhat(3 * h + c) : 0.0;
          }
        });
  }

  void allocateWork() {
    const std::size_t m1 = std::max(g_.M, 1), m2 = std::max(2 * g_.M, 1), n1 = std::max(g_.N, 1);
    for (DV* v : {&q_, &dq_, &Pi_, &b_, &Kdiag_, &dinv_, &pr_, &pz_, &pp_, &pAp_, &tmpT_})
      *v = DV("ns.workT", m1);
    frozen_ = IV("ns.frozen", m1);
    for (DV* v : {&x_, &G_, &R_, &d2_, &Sx_, &wv_, &z_, &ah_, &yh_, &load_})
      *v = DV("ns.workH", m2);
    for (DV* v : {&Phi_, &m_, &mzero_, &sig_, &pi_, &piPrev_, &c1_, &c2_, &perPore_})
      *v = DV("ns.workP", n1);
    Hv6_ = DV("ns.Hv6", 6 * n1);
    status_ = IV("ns.status", n1);
    Lst_ = DV(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("ns.L")),
              std::max<std::int64_t>(g_.nblock, 1));
    Y_ = DV(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("ns.Y")),
            std::max<std::int64_t>(g_.nblock, 1));
    compSum_ = DV("ns.compSum", std::max(g_.n_comp, 1));
    compCnt_ = DV("ns.compCnt", std::max(g_.n_comp, 1));
  }

  // ---------------------------------------------------------------- communication (no-ops on one
  // rank)
  void gsum(double* v, int n) const {
    if (comm_.sumAll)
      comm_.sumAll(v, n);
  }
  void gmax(double* v, int n) const {
    if (comm_.maxAll)
      comm_.maxAll(v, n);
  }
  double gsum1(double v) const {
    gsum(&v, 1);
    return v;
  }
  double gmax1(double v) const {
    gmax(&v, 1);
    return v;
  }
  void haloT(const DV& v) const {
    if (comm_.throatForward)
      comm_.throatForward(v);
  }
  void haloH(const DV& v) const {
    if (comm_.halfEdgeReverse)
      comm_.halfEdgeReverse(v);
  }
  void haloP(const DV& v) const {
    if (comm_.poreForward)
      comm_.poreForward(v);
  }

  // ---------------------------------------------------------------- kernels
  /// x_h = s_h (q_t + alpha dq_t)  (alpha = 0: x of q)
  void setX(const DV& q, double alpha, const DV& dq);

  void eval(int mode);

  /// m_p = sum_{h in ∂p} x_h
  void poreMass(const DV& m);

  void linearise();
  double lin_seconds_ = 0;

  /// out_h = sum_{h' in ∂p} (Y_p)_{hh'} v(h'), over CSR positions [j0, j1) (B.1.7 SpMV kernel 1,
  /// and a_p = Y_p r_p). throatGather: v indexed by the throat of h' (Pi), else by h' itself (a
  /// half-edge load).
  void blockApply(const DV& v, bool throatGather, const DV& out, int j0, int j1);

  /// (K v)_t = y_2t + y_2t+1 (B.1.7 SpMV kernel 2), frozen rows 0; returns sum_t w_t (K v)_t.
  double throatSum(const DV& out, const DV& wdot, int t0, int t1);

  /// B.1.7 "MPI": forward halo of v on the ghost throats, kernel 1 on the owned pores, reverse
  /// halo of y_2t+1, kernel 2 on the owned throats; the dot is global.
  double spmv(const DV& v, const DV& out, const DV& wdot);

  /// B.1.7 steps 3-4 for a half-edge load r and pore mass residual m: b, PCG on K Pi = b, then per
  /// pore pi_p = (w'(r_p + Pi_(p)) - m_p)/sigma, dx_p = -Y_p (r_p + Pi_(p)) - z_p m_p; dq_t = dx_2t
  /// (in dq_).
  int condensedSolve(const DV& r, const DV& m, bool warm, double qscale, SolveResult& res);

  /// PCG (re)start from the true residual res = b - K Pi: r, z = D^-1 r, p = z; returns r.r, r.z
  /// and max|r| (NaN -> inf).
  void pcgRestart(double& rr, double& rz, double& rmax);

  /// The PCG reductions r.r, r.z (rank-order sums) and max|r| over the ranks.
  void pcgReduce(double& rr, double& rz, double& rmax) const;

  /// The per-component partial sums compSum_ / compCnt_ over the ranks.
  void compAllreduce();

  /// Step 4 (per pore): pi, dx; dq_t = dx_2t.
  void recover(const DV& r, const DV& m);

  double dot(const DV& a, const DV& b) const;

  static double maxAbs(const DV& v, int n);

  double maxAbsLive(const DV& v) const { return maxAbs(v, g_.N_own); }  // k_p = 0 pores carry m = 0

  void axpy(const DV& y, double a, const DV& x);

  /// lam2 = sum_p |L_p' x_p(dq)|^2, x_p(dq) = (s_h dq_t(h))_h (D.2.3)
  double decrement();

  /// (J, Jhat) at q + alpha dq: J = sum_p Phi_p - sum_t q_t f.dx_t, Jhat = sum_p |Phi_p| + sum_t
  /// |q_t f.dx_t|
  void Jvalue(const DV& q, double alpha, double& J, double& Jhat);

  /// Regime B slope g(alpha) = sum_t r_q,t(q + alpha dq; pi) dq_t, pi of this solve.
  double slope(double alpha);

  /// Reported (D.2.2): max|r_q,t| and max K_tt |r_q,t|, r_q,t = R_2t - R_2t+1 - (pi_a - pi_b), R of
  /// the current eval.
  void headResidualReport(const DV& pi, double& rq_max, double& rq_flow);

  std::array<double, 3> flowMoment();

  int reduce(int nr, int it, const NewtonRecord& row, SolveResult& res);

  /// Output gauge (sum_{p in comp} V_p pi_p = 0, pi and Pi shifted together), dissipation, final
  /// residuals.
  void finish(SolveResult& res);
};

#include "network_solve_kernels.hpp"

}  // namespace pnm::netsolve
