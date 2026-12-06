// Included in place by pnm_bindings.cpp; not a standalone header.
// The solve_network_flow(_mpi) glue (namespace ns_bind).
#pragma once

// ---------------------------------------------------------------------------------------------
// solve_network_flow (docs/network_solve.md): single-rank junction-law solve
// ---------------------------------------------------------------------------------------------
namespace ns_bind {

using pnm::netsolve::NetworkSolver;

// An array of dict `d` under `key` as a flat float64 / int64 host vector of exactly n values
// (numpy.ascontiguousarray does the dtype/order conversion; torch tensors must be .numpy()'d
// first).
static std::vector<double> dvec(const nb::dict& d, const char* key, std::size_t n,
                                const char* dict_name) {
  if (!d.contains(key))
    throw std::runtime_error(std::string("solve_network_flow: ") + dict_name + " has no key '" +
                             key + "'");
  nb::object np = nb::module_::import_("numpy");
  nb::object a = np.attr("ascontiguousarray")(d[key], nb::arg("dtype") = "float64");
  auto arr = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(a);
  if (arr.size() != n)
    throw std::runtime_error(std::string("solve_network_flow: ") + dict_name + "['" + key +
                             "'] has " + std::to_string(arr.size()) + " values, expected " +
                             std::to_string(n));
  return std::vector<double>(arr.data(), arr.data() + n);
}

static std::vector<std::int64_t> ivec(const nb::dict& d, const char* key, const char* dict_name) {
  if (!d.contains(key))
    throw std::runtime_error(std::string("solve_network_flow: ") + dict_name + " has no key '" +
                             key + "'");
  nb::object np = nb::module_::import_("numpy");
  nb::object a = np.attr("ascontiguousarray")(d[key], nb::arg("dtype") = "int64");
  auto arr = nb::cast<nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>>(a);
  return std::vector<std::int64_t>(arr.data(), arr.data() + arr.size());
}

static std::size_t len_of(const nb::dict& d, const char* key, const char* dict_name) {
  if (!d.contains(key))
    throw std::runtime_error(std::string("solve_network_flow: ") + dict_name + " has no key '" +
                             key + "'");
  return nb::len(nb::object(d[key]));
}

/// The solver state behind result["state"]: holds the device network/law; adjoint() re-linearises
/// at q*.
class NetworkFlowState : public peclet::core::python::Releasable {
 public:
  NetworkFlowState(std::unique_ptr<NetworkSolver> s, std::vector<double> q)
      : s_(std::move(s)), q_(std::move(q)) {}
  void release() noexcept override { s_.reset(); }
  nb::ndarray<nb::numpy, double> adjoint(nb::object dl_dq) {
    if (!s_)
      throw std::runtime_error("NetworkFlowState.adjoint: the state was released (pnm.finalize())");
    nb::dict tmp;
    tmp["g"] = dl_dq;
    auto g = dvec(tmp, "g", q_.size(), "dl_dq");
    auto z = s_->adjoint(q_, g);
    const std::size_t m = z.size();
    return peclet::core::python::vector_to_ndarray<double>(std::move(z), {m}, {1});
  }

 private:
  std::unique_ptr<NetworkSolver> s_;
  std::vector<double> q_;
};

/// The parsed inputs of one solve (global network and coefficients).
struct SolveInputs {
  pnm::netsolve::NetworkInput net;
  pnm::netsolve::LawInput law;
  std::vector<double> q0, pi0;
  std::array<double, 3> f{0, 0, 0};
};

static SolveInputs parse(nb::dict network, nb::dict coefficients, double rho, double mu,
                         std::vector<double> grad_p_zyx, double tol,
                         std::optional<nb::dict> initial, std::optional<double> box_volume) {
  SolveInputs in;
  auto& net = in.net;
  auto& law = in.law;
  if (tol != 1e-10)
    throw std::runtime_error(
        "solve_network_flow: tol is fixed at its default 1e-10 for now: the stop rule "
        "(max|dq| <= 1e-12 Q_ref, max|m| <= 1e-10 Q_ref) replaced the single tolerance, and the "
        "meaning of tol under it is not yet decided");
  if (grad_p_zyx.size() != 3)
    throw std::runtime_error("solve_network_flow: grad_p_zyx must have 3 entries (z, y, x)");
  if (!(rho > 0) || !(mu > 0))
    throw std::runtime_error("solve_network_flow: rho and mu must be positive");
  chk::networkSolveArgs(rho, mu, grad_p_zyx, box_volume);
  const std::size_t N = len_of(network, "pore_volume", "network");
  const auto th = ivec(network, "throats", "network");
  if (th.size() % 2)
    throw std::runtime_error("solve_network_flow: network['throats'] must be (M, 2)");
  chk::throatLabels(th, N);
  const std::size_t M = th.size() / 2;
  net.N = int(N);
  net.M = int(M);
  net.a.resize(M);
  net.b.resize(M);
  for (std::size_t t = 0; t < M; ++t) {  // 1-based pore labels -> 0-based
    net.a[t] = int(th[2 * t] - 1);
    net.b[t] = int(th[2 * t + 1] - 1);
  }
  net.volume = dvec(network, "pore_volume", N, "network");
  net.area = dvec(network, "throat_area", M, "network");
  net.normal = dvec(network, "throat_normal_zyx", 3 * M, "network");
  net.leg = dvec(network, "throat_leg_zyx", 6 * M, "network");
  net.box_volume = box_volume ? *box_volume : 0.0;

  if (!coefficients.contains("profile"))
    throw std::runtime_error(
        "solve_network_flow: coefficients has no key 'profile' ('P1' or 'P2')");
  const std::string prof = nb::cast<std::string>(coefficients["profile"]);
  if (prof == "P1")
    law.profile = pnm::jl::P1;
  else if (prof == "P2")
    law.profile = pnm::jl::P2;
  else
    throw std::runtime_error(
        "solve_network_flow: coefficients['profile'] must be 'P1' or 'P2', got '" + prof + "'");
  law.a = dvec(coefficients, "a", 2 * M, "coefficients");
  law.c = dvec(coefficients, "c", 2 * M, "coefficients");
  law.beta = dvec(coefficients, "beta", 2 * M, "coefficients");
  law.xc = dvec(coefficients, "xc", 2 * M, "coefficients");
  {
    const std::size_t nA = len_of(coefficients, "A", "coefficients") ? N : 0;
    nb::object np = nb::module_::import_("numpy");
    nb::object A = np.attr("asarray")(coefficients["A"], nb::arg("dtype") = "float64");
    const std::size_t sz = nb::cast<std::size_t>(A.attr("size"));
    if (sz == 9 * nA) {  // (N,3,3) -> sym storage zz, zy, zx, yy, yx, xx
      nb::dict tmp;
      tmp["A"] = A;
      auto full = dvec(tmp, "A", 9 * N, "coefficients");
      law.A6.resize(6 * N);
      const int ii[6] = {0, 1, 2, 4, 5, 8};
      for (std::size_t p = 0; p < N; ++p)
        for (int e = 0; e < 6; ++e)
          law.A6[6 * p + e] = full[9 * p + ii[e]];
    } else {
      law.A6 = dvec(coefficients, "A", 6 * N, "coefficients");
    }
  }
  law.betav = dvec(coefficients, "beta_v", N, "coefficients");
  law.xcv = dvec(coefficients, "xc_v", N, "coefficients");
  const int nsig = int(coefficients.contains("a_sigma")) +
                   int(coefficients.contains("beta_sigma")) +
                   int(coefficients.contains("xc_sigma"));
  if (nsig != 0 && nsig != 3)
    throw std::runtime_error(
        "solve_network_flow: pass all three of a_sigma, beta_sigma, xc_sigma or none");
  law.sigma = nsig == 3;
  if (law.sigma) {
    law.sa = dvec(coefficients, "a_sigma", N, "coefficients");
    law.sb = dvec(coefficients, "beta_sigma", N, "coefficients");
    law.sxc = dvec(coefficients, "xc_sigma", N, "coefficients");
  }
  if (initial) {
    in.q0 = dvec(*initial, "throat_flow", M, "initial");
    if (initial->contains("pore_potential"))
      in.pi0 = dvec(*initial, "pore_potential", N, "initial");
  }
  in.f = {-grad_p_zyx[0], -grad_p_zyx[1], -grad_p_zyx[2]};
  return in;
}

/// The result dict of a solve, without "state".
static nb::dict resultDict(pnm::netsolve::SolveResult& res, double box_volume) {
  nb::dict out;
  const std::size_t nit = res.history.size();
  std::vector<std::int64_t> pcg(nit);
  std::vector<double> c_dq(nit), c_m(nit), c_l2P(nit), c_rq(nit), c_rqf(nit), c_l2J(nit), c_al(nit),
      c_red(nit);
  std::string regimes;
  for (std::size_t i = 0; i < nit; ++i) {
    const auto& r = res.history[i];
    pcg[i] = r.pcg_iterations;
    c_dq[i] = r.dq_rel;
    c_m[i] = r.m_rel;
    c_l2P[i] = r.lam2_P;
    c_rq[i] = r.rq_old;
    c_rqf[i] = r.rq_flow;
    c_l2J[i] = r.lam2_Jhat;
    c_al[i] = r.alpha;
    c_red[i] = r.reductions;
    regimes.push_back(r.regime);
  }
  auto d1 = [](std::vector<double>&& v) {
    const std::size_t n = v.size();
    return peclet::core::python::vector_to_ndarray<double>(std::move(v), {n}, {1});
  };
  out["throat_flow"] = d1(std::vector<double>(res.throat_flow));
  out["throat_potential"] = d1(std::move(res.throat_potential));
  out["pore_potential"] = d1(std::move(res.pore_potential));
  out["pore_dissipation"] = d1(std::move(res.pore_dissipation));
  if (box_volume > 0) {
    std::vector<double> U{res.flow_moment[0] / box_volume, res.flow_moment[1] / box_volume,
                          res.flow_moment[2] / box_volume};
    out["superficial_velocity_zyx"] = d1(std::move(U));
  }
  out["drive_power"] = res.drive_power;
  out["newton_iterations"] = res.newton_iterations;
  out["pcg_iterations"] =
      peclet::core::python::vector_to_ndarray<std::int64_t>(std::move(pcg), {nit}, {1});
  nb::dict resid;
  resid["dq_rel"] = d1(std::move(c_dq));
  resid["m_rel"] = d1(std::move(c_m));
  resid["lam2_P"] = d1(std::move(c_l2P));
  resid["rq_old"] = d1(std::move(c_rq));
  resid["rq_flow"] = d1(std::move(c_rqf));
  resid["lam2_Jhat"] = d1(std::move(c_l2J));
  resid["alpha"] = d1(std::move(c_al));
  resid["reductions"] = d1(std::move(c_red));
  resid["regime"] = regimes;
  resid["final_rq"] = res.final_rq;
  resid["final_rq_flow"] = res.final_rq_flow;
  resid["final_m_rel"] = res.final_m_rel;
  out["residuals"] = resid;
  out["converged"] = res.converged;
  nb::dict timing;
  timing["setup"] = res.t_setup;
  timing["eval"] = res.t_eval;
  timing["linearise"] = res.t_linearise;
  timing["pcg"] = res.t_pcg;
  timing["step"] = res.t_step;
  timing["line_search"] = res.t_line_search;
  timing["solve"] = res.t_total;
  out["timing"] = timing;
  return out;
}

static nb::dict solve(nb::dict network, nb::dict coefficients, double rho, double mu,
                      std::vector<double> grad_p_zyx, double tol, int max_newton,
                      std::optional<nb::dict> initial, std::optional<double> box_volume) {
  auto in = parse(network, coefficients, rho, mu, std::move(grad_p_zyx), tol, initial, box_volume);
  auto solver = std::make_unique<NetworkSolver>(in.net, in.law, mu, rho, in.f);
  auto res = solver->solve(in.q0.empty() ? nullptr : in.q0.data(),
                           in.pi0.empty() ? nullptr : in.pi0.data(), max_newton);
  nb::dict out = resultDict(res, in.net.box_volume);
  out["state"] = nb::cast(new NetworkFlowState(std::move(solver), std::move(res.throat_flow)),
                          nb::rv_policy::take_ownership);
  return out;
}

#ifdef PECLET_PNM_MPI
using pnm::netsolve::DistributedNetworkSolver;

/// The state of a distributed solve: adjoint() is collective (global dl_dq in, global z_q out).
class DistributedNetworkFlowState : public peclet::core::python::Releasable {
 public:
  DistributedNetworkFlowState(std::unique_ptr<DistributedNetworkSolver> s, std::vector<double> q)
      : s_(std::move(s)), q_(std::move(q)) {}
  void release() noexcept override { s_.reset(); }
  nb::ndarray<nb::numpy, double> adjoint(nb::object dl_dq) {
    if (!s_)
      throw std::runtime_error("NetworkFlowState.adjoint: the state was released (pnm.finalize())");
    nb::dict tmp;
    tmp["g"] = dl_dq;
    auto g = dvec(tmp, "g", q_.size(), "dl_dq");
    auto z = s_->adjoint(q_, g);
    const std::size_t m = z.size();
    return peclet::core::python::vector_to_ndarray<double>(std::move(z), {m}, {1});
  }

 private:
  std::unique_ptr<DistributedNetworkSolver> s_;
  std::vector<double> q_;
};

/// Provisional entry: the distributed solve with the pore owners passed explicitly (the
/// owner rule needs each pore's integer peak voxel, which the network dict does not carry yet).
static nb::dict solveMpiOwned(nb::dict network, nb::dict coefficients, double rho, double mu,
                              std::vector<double> grad_p_zyx, std::vector<int> pore_owner,
                              double tol, int max_newton, std::optional<nb::dict> initial,
                              std::optional<double> box_volume) {
  ensure_mpi_init();
  auto in = parse(network, coefficients, rho, mu, std::move(grad_p_zyx), tol, initial, box_volume);
  auto solver = std::make_unique<DistributedNetworkSolver>(in.net, in.law, mu, rho, in.f,
                                                           pore_owner, MPI_COMM_WORLD);
  auto res = solver->solve(in.q0.empty() ? nullptr : in.q0.data(),
                           in.pi0.empty() ? nullptr : in.pi0.data(), max_newton);
  nb::dict out = resultDict(res, in.net.box_volume);
  out["owned_pores"] = solver->ownedPores();
  out["owned_throats"] = solver->ownedThroats();
  out["ghost_throats"] = solver->ghostThroats();
  out["state"] =
      nb::cast(new DistributedNetworkFlowState(std::move(solver), std::move(res.throat_flow)),
               nb::rv_policy::take_ownership);
  return out;
}
#endif

}  // namespace ns_bind
