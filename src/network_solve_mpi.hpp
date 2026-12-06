#pragma once
/// The distributed junction-law network solve (docs/network_solve.md: ownership, input
/// and code placement, communication). Gated by
/// PECLET_PNM_MPI. The kernels are network_solve.hpp's, unchanged: this file selects the local
/// graph, builds the exchange lists once (core's NBX) and supplies the NetworkComm callables.
///
/// - Ownership: pore p -> the rank whose block of the extraction's ORB decomposition (mpi_block_of,
///   allgathered once) holds its peak voxel (`poreOwners`); throat t -> the owner of a_t.
/// - Input: the global network and coefficients, identical on every rank (as
/// extract_network_flow_mpi
///   returns them). Local index space [owned | ghost]: ghost throats = non-owned throats incident
///   to an owned pore; ghost pores = the non-owned ends of local throats. Coefficients replicated
///   for every local item.
/// - Communication (B.1.7): forward throat halo (Pi before every SpMV and after PCG, dq after the
///   recovery, q after each accepted step), reverse half-edge halo (y_2t+1 of every ghost throat to
///   the owner of t; the same transport carries a_2t+1, z_2t+1, R_2t+1 and diag(Y_b)), and a
///   forward pore halo (m_b, pi_b of a remote b_t: the rhs, the regime-B slope and the
///   head-residual report read them). Every halo moves raw values into the slots the single-rank
///   kernels read, so every per-item value is the single-rank one; only the global reductions
///   change order. Sums are reduced in rank order (Allgather, then summed rank 0, 1, ...: bitwise
///   run-to-run and identical on every rank), maxima by MPI_Allreduce MAX.
/// - Output: the global arrays on every rank (Allgatherv of the owned items), as the extraction's
/// MPI
///   entry. Every throw is collective (it follows a reduced value or replicated input).
/// Host-staged exchanges (device pack -> host -> MPI -> host -> device unpack).
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "network_solve.hpp"
#include "peclet/core/halo/nbx.hpp"
#include "pore_extraction_mpi.hpp"  // mpi_block_of

namespace pnm::netsolve {

/// §6.6 owner rule: the rank whose ORB block of the global grid (x-y-z dims `gdims`, as
/// mpi_block_of) contains each pore's peak voxel (`peak_xyz`, global integer voxel coordinates).
inline std::vector<int> poreOwners(const std::vector<std::array<int, 3>>& peak_xyz,
                                   std::array<int, 3> gdims, MPI_Comm comm) {
  int nr = 1;
  MPI_Comm_size(comm, &nr);
  std::array<int, 3> o{}, s{};
  mpi_block_of(gdims, comm, o, s);
  int mine[6] = {o[0], o[1], o[2], s[0], s[1], s[2]};
  std::vector<int> all(6 * std::size_t(nr));
  MPI_Allgather(mine, 6, MPI_INT, all.data(), 6, MPI_INT, comm);
  std::vector<int> owner(peak_xyz.size(), -1);
  int bad = 0;
  for (std::size_t p = 0; p < peak_xyz.size(); ++p) {
    for (int r = 0; r < nr && owner[p] < 0; ++r) {
      bool in = true;
      for (int d = 0; d < 3; ++d) {
        const int v = peak_xyz[p][d], lo = all[6 * r + d], n = all[6 * r + 3 + d];
        in = in && v >= lo && v < lo + n;
      }
      if (in)
        owner[p] = r;
    }
    bad += owner[p] < 0;
  }
  if (bad) {  // replicated input: every rank throws
    std::ostringstream os;
    os << "solve_network_flow_mpi: " << bad << " pore peak voxels lie outside the global grid "
       << gdims[2] << " x " << gdims[1] << " x " << gdims[0] << " (z, y, x)";
    throw std::runtime_error(os.str());
  }
  return owner;
}

namespace detail_mpi_ns {

constexpr int kTagThroat = 21001, kTagHalfEdge = 21002, kTagPore = 21003;  // below NBX's range
constexpr int kNbxBaseTag = 7601;  // block 49 of core's NBX families (distinct from the suite's)

/// One halo direction: concatenated send / recv local indices, per-neighbour counts.
struct HaloPlan {
  std::vector<int> sendRank, sendCount, recvRank, recvCount;
  IV sidx, ridx;
  DV sbuf, rbuf;
  int ns = 0, nrv = 0, tag = 0;

  void build(const std::vector<int>& sRank, const std::vector<std::vector<int>>& sIdx,
             const std::vector<int>& rRank, const std::vector<std::vector<int>>& rIdx, int t) {
    tag = t;
    std::vector<int> hs, hr;
    for (std::size_t i = 0; i < sRank.size(); ++i)
      if (!sIdx[i].empty()) {
        sendRank.push_back(sRank[i]);
        sendCount.push_back(int(sIdx[i].size()));
        hs.insert(hs.end(), sIdx[i].begin(), sIdx[i].end());
      }
    for (std::size_t i = 0; i < rRank.size(); ++i)
      if (!rIdx[i].empty()) {
        recvRank.push_back(rRank[i]);
        recvCount.push_back(int(rIdx[i].size()));
        hr.insert(hr.end(), rIdx[i].begin(), rIdx[i].end());
      }
    ns = int(hs.size());
    nrv = int(hr.size());
    sidx = IV("nsm.sidx", std::max(ns, 1));
    ridx = IV("nsm.ridx", std::max(nrv, 1));
    if (ns)
      uploadVec(hs, sidx);
    if (nrv)
      uploadVec(hr, ridx);
    sbuf = DV("nsm.sbuf", std::max(ns, 1));
    rbuf = DV("nsm.rbuf", std::max(nrv, 1));
  }

  /// v(ridx) <- the neighbours' v(sidx).
  void run(const DV& v, MPI_Comm comm) const {
    if (ns == 0 && nrv == 0)
      return;
    auto si = sidx;
    auto sb = sbuf;
    if (ns)
      Kokkos::parallel_for(
          "nsm.pack", Kokkos::RangePolicy<Exec>(0, ns),
          KOKKOS_LAMBDA(const int i) { sb(i) = v(si(i)); });
    std::vector<double> hs = ns ? downloadN(sbuf, ns) : std::vector<double>{};
    std::vector<double> hr(std::max(nrv, 0));
    std::vector<MPI_Request> req;
    req.reserve(recvRank.size() + sendRank.size());
    int off = 0;
    for (std::size_t i = 0; i < recvRank.size(); ++i) {
      req.emplace_back();
      MPI_Irecv(hr.data() + off, recvCount[i], MPI_DOUBLE, recvRank[i], tag, comm, &req.back());
      off += recvCount[i];
    }
    off = 0;
    for (std::size_t i = 0; i < sendRank.size(); ++i) {
      req.emplace_back();
      MPI_Isend(hs.data() + off, sendCount[i], MPI_DOUBLE, sendRank[i], tag, comm, &req.back());
      off += sendCount[i];
    }
    MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
    if (nrv) {
      uploadVec(hr, rbuf);
      auto ri = ridx;
      auto rb = rbuf;
      Kokkos::parallel_for(
          "nsm.unpack", Kokkos::RangePolicy<Exec>(0, nrv),
          KOKKOS_LAMBDA(const int i) { v(ri(i)) = rb(i); });
    }
  }
};

}  // namespace detail_mpi_ns

/// The distributed solve on one communicator. Inputs and outputs are GLOBAL (identical on every
/// rank); `owner` (N) is the §6.6 pore owner (poreOwners).
class DistributedNetworkSolver {
 public:
  DistributedNetworkSolver(const NetworkInput& net, const LawInput& law, double mu, double rho,
                           const std::array<double, 3>& f, const std::vector<int>& owner,
                           MPI_Comm comm)
      : comm_(comm), N_(net.N), M_(net.M) {
    MPI_Comm_rank(comm, &rank_);
    MPI_Comm_size(comm, &nranks_);
    validate(net, law, owner);
    selectLocal(net, owner);
    NetworkInput ln = localNetwork(net);
    LawInput ll = localLaw(law);
    LocalLayout lay = layout(net);
    buildPlans(net, owner);
    solver_ = std::make_unique<NetworkSolver>(ln, ll, mu, rho, f, &lay, makeComm());
    buildGather(net, owner);
  }

  DistributedNetworkSolver(const DistributedNetworkSolver&) = delete;  // the comm captures this
  DistributedNetworkSolver& operator=(const DistributedNetworkSolver&) = delete;

  int N() const { return N_; }
  int M() const { return M_; }

  /// Damped Newton from q0 / pi0 (global; nullptr = 0). Returns global arrays on every rank.
  SolveResult solve(const double* q0, const double* pi0, int max_newton) {
    std::vector<double> lq, lp;
    if (q0)
      lq = toLocal(q0, lthroat_);
    if (pi0)
      lp = toLocal(pi0, lpore_);
    SolveResult r = solver_->solve(q0 ? lq.data() : nullptr, pi0 ? lp.data() : nullptr, max_newton);
    r.throat_flow = gatherT(r.throat_flow);
    r.throat_potential = gatherT(r.throat_potential);
    r.pore_potential = gatherP(r.pore_potential);
    r.pore_dissipation = gatherP(r.pore_dissipation);
    return r;
  }

  /// B.1.7 adjoint at q* (global q*, global dl/dq) -> global z_q on every rank (collective).
  std::vector<double> adjoint(const std::vector<double>& qstar, const std::vector<double>& gq) {
    auto z = solver_->adjoint(toLocal(qstar.data(), lthroat_), toLocal(gq.data(), lthroat_));
    return gatherT(z);
  }

  int ownedPores() const { return N_own_; }
  int ownedThroats() const { return M_own_; }
  int ghostThroats() const { return int(lthroat_.size()) - M_own_; }

 private:
  MPI_Comm comm_;
  int rank_ = 0, nranks_ = 1, N_ = 0, M_ = 0, N_own_ = 0, M_own_ = 0;
  std::vector<int> lpore_, lthroat_;  // local -> global, [owned | ghost], each part ascending
  std::vector<int> gpore_, gthroat_;  // global -> local (-1: not local)
  detail_mpi_ns::HaloPlan haloT_, haloH_, haloP_;
  std::vector<int> gatherCountT_, gatherDisplT_, gatherCountP_, gatherDisplP_;
  std::vector<int> gatherOrderT_, gatherOrderP_;  // global id of each gathered entry
  std::unique_ptr<NetworkSolver> solver_;

  static void need(std::size_t have, std::size_t want, const char* name) {
    if (have != want) {
      std::ostringstream os;
      os << "solve_network_flow_mpi: " << name << " has " << have << " values, expected " << want;
      throw std::runtime_error(os.str());
    }
  }

  /// Replicated input, checked before any subset is taken (every rank throws together).
  void validate(const NetworkInput& net, const LawInput& law, const std::vector<int>& owner) const {
    const std::size_t N = std::size_t(net.N), M = std::size_t(net.M);
    need(net.a.size(), M, "throat ends a");
    need(net.b.size(), M, "throat ends b");
    for (std::size_t t = 0; t < M; ++t) {
      const int a = net.a[t], b = net.b[t];
      if (a < 0 || a >= net.N || b < 0 || b >= net.N || a == b) {
        std::ostringstream os;
        os << "solve_network_flow_mpi: throat " << t << " joins pores (" << a + 1 << ", " << b + 1
           << ") of " << net.N << " (ids 1..N, distinct)";
        throw std::runtime_error(os.str());
      }
    }
    need(owner.size(), N, "pore owner");
    for (const int o : owner)
      if (o < 0 || o >= nranks_)
        throw std::runtime_error("solve_network_flow_mpi: a pore owner is not a rank");
    need(net.volume.size(), N, "pore_volume");
    need(net.area.size(), M, "throat_area");
    need(net.normal.size(), 3 * M, "throat_normal_zyx");
    need(net.leg.size(), 6 * M, "throat_leg_zyx");
    need(law.a.size(), 2 * M, "a");
    need(law.c.size(), 2 * M, "c");
    need(law.beta.size(), 2 * M, "beta");
    need(law.xc.size(), 2 * M, "xc");
    need(law.A6.size(), 6 * N, "A");
    need(law.betav.size(), N, "beta_v");
    need(law.xcv.size(), N, "xc_v");
    if (law.sigma) {
      need(law.sa.size(), N, "a_sigma");
      need(law.sb.size(), N, "beta_sigma");
      need(law.sxc.size(), N, "xc_sigma");
    }
  }

  void selectLocal(const NetworkInput& net, const std::vector<int>& owner) {
    for (int p = 0; p < N_; ++p)
      if (owner[p] == rank_)
        lpore_.push_back(p);
    N_own_ = int(lpore_.size());
    for (int t = 0; t < M_; ++t)
      if (owner[net.a[t]] == rank_)
        lthroat_.push_back(t);
    M_own_ = int(lthroat_.size());
    for (int t = 0; t < M_; ++t)
      if (owner[net.a[t]] != rank_ && owner[net.b[t]] == rank_)
        lthroat_.push_back(t);
    std::vector<char> ghost(N_, 0);
    for (const int t : lthroat_)
      for (const int p : {net.a[t], net.b[t]})
        if (owner[p] != rank_)
          ghost[p] = 1;
    for (int p = 0; p < N_; ++p)
      if (ghost[p])
        lpore_.push_back(p);
    gpore_.assign(N_, -1);
    gthroat_.assign(M_, -1);
    for (std::size_t i = 0; i < lpore_.size(); ++i)
      gpore_[lpore_[i]] = int(i);
    for (std::size_t i = 0; i < lthroat_.size(); ++i)
      gthroat_[lthroat_[i]] = int(i);
  }

  NetworkInput localNetwork(const NetworkInput& net) const {
    NetworkInput l;
    l.N = int(lpore_.size());
    l.M = int(lthroat_.size());
    l.box_volume = net.box_volume;
    for (const int p : lpore_)
      l.volume.push_back(net.volume[p]);
    for (const int t : lthroat_) {
      l.a.push_back(gpore_[net.a[t]]);
      l.b.push_back(gpore_[net.b[t]]);
      l.area.push_back(net.area[t]);
      l.normal.insert(l.normal.end(), net.normal.begin() + 3 * t, net.normal.begin() + 3 * t + 3);
      l.leg.insert(l.leg.end(), net.leg.begin() + 6 * t, net.leg.begin() + 6 * t + 6);
    }
    return l;
  }

  LawInput localLaw(const LawInput& law) const {
    LawInput l;
    l.profile = law.profile;
    l.sigma = law.sigma;
    for (const int t : lthroat_)
      for (int e = 0; e < 2; ++e) {
        l.a.push_back(law.a[2 * t + e]);
        l.c.push_back(law.c[2 * t + e]);
        l.beta.push_back(law.beta[2 * t + e]);
        l.xc.push_back(law.xc[2 * t + e]);
      }
    for (const int p : lpore_) {
      l.A6.insert(l.A6.end(), law.A6.begin() + 6 * p, law.A6.begin() + 6 * p + 6);
      l.betav.push_back(law.betav[p]);
      l.xcv.push_back(law.xcv[p]);
      if (law.sigma) {
        l.sa.push_back(law.sa[p]);
        l.sb.push_back(law.sb[p]);
        l.sxc.push_back(law.sxc[p]);
      }
    }
    return l;
  }

  LocalLayout layout(const NetworkInput& net) const {
    LocalLayout lay;
    lay.N_own = N_own_;
    lay.M_own = M_own_;
    lay.M_global = M_;
    std::vector<int> kp(N_, 0), comp;
    for (int t = 0; t < M_; ++t) {
      ++kp[net.a[t]];
      ++kp[net.b[t]];
    }
    lay.n_comp = networkComponents(N_, net.a, net.b, kp, comp);
    for (const int t : lthroat_)
      lay.gthroat.push_back(t);
    for (const int p : lpore_)
      lay.pcomp.push_back(comp[p]);
    return lay;
  }

  /// The exchange lists, built once: each rank asks the owners of its ghost throats / pores for
  /// them by NBX (core); the owner's send list is the request, in the requester's order.
  void buildPlans(const NetworkInput& net, const std::vector<int>& owner) {
    // requests: rank -> (ghost throat gids, ghost pore gids), each ascending
    std::vector<std::vector<int>> reqT(nranks_), reqP(nranks_);
    for (std::size_t i = M_own_; i < lthroat_.size(); ++i)
      reqT[owner[net.a[lthroat_[i]]]].push_back(lthroat_[i]);
    for (std::size_t i = N_own_; i < lpore_.size(); ++i)
      reqP[owner[lpore_[i]]].push_back(lpore_[i]);
    std::vector<std::vector<int>> gotT(nranks_), gotP(nranks_);
    int next = 0;
    peclet::core::halo::NbxEngine nbx(comm_);
    nbx.exchange(
        [&](std::vector<char>& buf) -> int {
          while (next < nranks_ && reqT[next].empty() && reqP[next].empty())
            ++next;
          if (next >= nranks_)
            return -1;
          const int r = next++;
          const int nt = int(reqT[r].size()), np = int(reqP[r].size());
          buf.resize(sizeof(int) * (2 + nt + np));
          int* w = reinterpret_cast<int*>(buf.data());
          w[0] = nt;
          w[1] = np;
          std::copy(reqT[r].begin(), reqT[r].end(), w + 2);
          std::copy(reqP[r].begin(), reqP[r].end(), w + 2 + nt);
          return r;
        },
        [&](int src, const std::vector<char>& buf) {
          const int* w = reinterpret_cast<const int*>(buf.data());
          gotT[src].assign(w + 2, w + 2 + w[0]);
          gotP[src].assign(w + 2 + w[0], w + 2 + w[0] + w[1]);
        },
        detail_mpi_ns::kNbxBaseTag);
    // local indices
    std::vector<int> ranks(nranks_);
    std::iota(ranks.begin(), ranks.end(), 0);
    std::vector<std::vector<int>> sT(nranks_), rT(nranks_), sH(nranks_), rH(nranks_), sP(nranks_),
        rP(nranks_);
    for (int r = 0; r < nranks_; ++r) {
      for (const int t : gotT[r]) {  // owned throats rank r ghosts
        sT[r].push_back(gthroat_[t]);
        rH[r].push_back(2 * gthroat_[t] + 1);
      }
      for (const int t : reqT[r]) {  // my ghost throats owned by r
        rT[r].push_back(gthroat_[t]);
        sH[r].push_back(2 * gthroat_[t] + 1);
      }
      for (const int p : gotP[r])
        sP[r].push_back(gpore_[p]);
      for (const int p : reqP[r])
        rP[r].push_back(gpore_[p]);
    }
    for (int r = 0; r < nranks_; ++r)  // an owned item asked for must be owned here
      for (const auto* v : {&sT[r], &sP[r]})
        for (const int i : *v)
          if (i < 0)
            throw std::runtime_error("solve_network_flow_mpi: inconsistent halo request");
    haloT_.build(ranks, sT, ranks, rT, detail_mpi_ns::kTagThroat);
    haloH_.build(ranks, sH, ranks, rH, detail_mpi_ns::kTagHalfEdge);
    haloP_.build(ranks, sP, ranks, rP, detail_mpi_ns::kTagPore);
  }

  NetworkComm makeComm() {
    NetworkComm c;
    MPI_Comm comm = comm_;
    const int nr = nranks_;
    c.sumAll = [comm, nr](double* data, int n) {  // rank order: Allgather, then 0, 1, ..., nr-1
      std::vector<double> all(std::size_t(n) * nr);
      MPI_Allgather(data, n, MPI_DOUBLE, all.data(), n, MPI_DOUBLE, comm);
      for (int i = 0; i < n; ++i) {
        double s = all[i];
        for (int r = 1; r < nr; ++r)
          s += all[std::size_t(r) * n + i];
        data[i] = s;
      }
    };
    c.maxAll = [comm](double* data, int n) {
      MPI_Allreduce(MPI_IN_PLACE, data, n, MPI_DOUBLE, MPI_MAX, comm);
    };
    c.throatForward = [this](const DV& v) { haloT_.run(v, comm_); };
    c.halfEdgeReverse = [this](const DV& v) { haloH_.run(v, comm_); };
    c.poreForward = [this](const DV& v) { haloP_.run(v, comm_); };
    return c;
  }

  void buildGather(const NetworkInput& net, const std::vector<int>& owner) {
    gatherCountT_.assign(nranks_, 0);
    gatherCountP_.assign(nranks_, 0);
    std::vector<std::vector<int>> bt(nranks_), bp(nranks_);
    for (int t = 0; t < M_; ++t)
      bt[owner[net.a[t]]].push_back(t);
    for (int p = 0; p < N_; ++p)
      bp[owner[p]].push_back(p);
    gatherDisplT_.assign(nranks_, 0);
    gatherDisplP_.assign(nranks_, 0);
    for (int r = 0; r < nranks_; ++r) {
      gatherCountT_[r] = int(bt[r].size());
      gatherCountP_[r] = int(bp[r].size());
      if (r) {
        gatherDisplT_[r] = gatherDisplT_[r - 1] + gatherCountT_[r - 1];
        gatherDisplP_[r] = gatherDisplP_[r - 1] + gatherCountP_[r - 1];
      }
      gatherOrderT_.insert(gatherOrderT_.end(), bt[r].begin(), bt[r].end());
      gatherOrderP_.insert(gatherOrderP_.end(), bp[r].begin(), bp[r].end());
    }
  }

  static std::vector<double> toLocal(const double* g, const std::vector<int>& l2g) {
    std::vector<double> v(l2g.size());
    for (std::size_t i = 0; i < l2g.size(); ++i)
      v[i] = g[l2g[i]];
    return v;
  }

  std::vector<double> gather(const std::vector<double>& local, int nown, int nglob,
                             const std::vector<int>& cnt, const std::vector<int>& dsp,
                             const std::vector<int>& order) const {
    std::vector<double> all(std::max(nglob, 1)), out(nglob);
    MPI_Allgatherv(local.data(), nown, MPI_DOUBLE, all.data(), cnt.data(), dsp.data(), MPI_DOUBLE,
                   comm_);
    for (int i = 0; i < nglob; ++i)
      out[order[i]] = all[i];
    return out;
  }
  std::vector<double> gatherT(const std::vector<double>& l) const {
    return gather(l, M_own_, M_, gatherCountT_, gatherDisplT_, gatherOrderT_);
  }
  std::vector<double> gatherP(const std::vector<double>& l) const {
    return gather(l, N_own_, N_, gatherCountP_, gatherDisplP_, gatherOrderP_);
  }
};

}  // namespace pnm::netsolve
