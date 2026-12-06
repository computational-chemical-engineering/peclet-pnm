// Included in place by pnm_bindings.cpp; not a standalone header.
// The _morse stage entries (P0-P9) and helpers the public route shares (in namespace morse_bind).
#pragma once

static nb::object np_mod() {
  return nb::module_::import_("numpy");
}

template <class T>
static std::vector<T> flat(nb::handle obj, const char* dtype) {
  nb::object a = np_mod().attr("ascontiguousarray")(obj, nb::arg("dtype") = dtype).attr("ravel")();
  auto arr = nb::cast<nb::ndarray<const T, nb::c_contig, nb::device::cpu>>(a);
  return std::vector<T>(arr.data(), arr.data() + arr.size());
}

static std::array<double, 3> triple(nb::handle obj, const char* what, bool reverse) {
  const auto v = flat<double>(obj, "float64");
  if (v.size() != 3)
    throw std::runtime_error(std::string(what) + " must have 3 entries");
  return reverse ? std::array<double, 3>{v[2], v[1], v[0]}
                 : std::array<double, 3>{v[0], v[1], v[2]};
}

// E-M4 (M.10): "cr" (hypot_cr, the default) or "libm" (std::hypot, host execution spaces only).
static std::int8_t hypot_of(const std::string& h) {
  if (h == "cr")
    return pm::kHypotCr;
  if (h == "libm")
    return pm::kHypotLibm;
  throw nb::value_error("_morse: hypot must be \"cr\" or \"libm\"");
}

static pm::LeafTable table_of(nb::handle scene, nb::handle shape_zyx, nb::handle spacing_zyx,
                              nb::handle corner_zyx, const std::string& hypot) {
  const std::int8_t hyp = hypot_of(hypot);
  if (nb::isinstance<nb::dict>(scene)) {
    nb::dict d = nb::borrow<nb::dict>(scene);
    pm::LeafTable t;
    t.hypot = hyp;
    t.typ = flat<int>(d["typ"], "int32");
    t.cen = flat<double>(d["cen"], "float64");
    t.rot = flat<double>(d["rot"], "float64");
    t.par = flat<double>(d["par"], "float64");
    t.owner = flat<int>(d.contains("owner") ? d["owner"] : d["part"], "int32");
    if (d.contains("share")) {
      const auto sh = flat<std::int8_t>(d["share"], "int8");
      t.share.assign(sh.begin(), sh.end());
    }
    t.L = triple(d["L"], "L", false);
    t.corner = triple(d["corner"], "corner", false);
    t.h_min = nb::cast<double>(d["h_min"]);
    t.h_max = d.contains("h_max") ? nb::cast<double>(d["h_max"]) : t.h_min;
    pm::completeRadii(t);
    pm::completeShare(t);  // without `share`: M.1.1's flag from M.3 Phase 1
    return t;
  }
  if (shape_zyx.is_none() || spacing_zyx.is_none() || corner_zyx.is_none())
    throw std::runtime_error(
        "_morse: a scene 4-tuple needs shape_zyx, spacing_zyx and corner_zyx (the box)");
  nb::sequence sq = nb::borrow<nb::sequence>(scene);
  if (nb::len(sq) != 4)
    throw std::runtime_error(
        "_morse: scene must be (node_ints, node_reals, instance_ints, instance_reals) or a leaf "
        "table dict");
  const auto sh = triple(shape_zyx, "shape_zyx", true);
  const std::array<int, 3> cells{int(sh[0]), int(sh[1]), int(sh[2])};
  return pm::ingestScene(flat<int>(sq[0], "int32"), flat<double>(sq[1], "float64"),
                         flat<int>(sq[2], "int32"), flat<double>(sq[3], "float64"), cells,
                         triple(spacing_zyx, "spacing_zyx", true),
                         triple(corner_zyx, "corner_zyx", true), hyp);
}

static pm::QueryParams params_of(int bins_per_axis, double verlet_delta) {
  pm::QueryParams q;
  q.bins_per_axis = bins_per_axis;
  q.verlet_delta = verlet_delta;
  return q;
}

template <class T>
static nb::ndarray<nb::numpy, T> arr(std::vector<T>&& v, std::initializer_list<std::size_t> shape) {
  std::vector<std::int64_t> st(shape.size());
  std::int64_t acc = 1;
  auto it = shape.end();
  for (std::size_t i = shape.size(); i-- > 0;) {
    --it;
    st[i] = acc;
    acc *= std::int64_t(*it);
  }
  auto* held = new std::vector<T>(std::move(v));
  nb::capsule owner(held, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::ndarray<nb::numpy, T>(held->data(), shape.size(), shape.begin(), owner, st.data(),
                                   nb::dtype<T>(), nb::device::cpu::value, 0);
}

static nb::dict bins_dict(const pm::BinStats& b) {
  nb::dict d;
  d["bins_per_axis_xyz"] = nb::make_tuple(b.nb[0], b.nb[1], b.nb[2]);
  d["entries"] = b.entries;
  d["max_list"] = b.max_list;
  d["beta_c"] = b.beta_c;
  d["verlet_delta"] = b.delta;
  d["max_radius"] = b.max_radius;
  return d;
}

static nb::dict leaves(nb::handle scene, nb::handle shape_zyx, nb::handle spacing_zyx,
                       nb::handle corner_zyx, int bins_per_axis, double verlet_delta,
                       const std::string& hypot) {
  pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  const std::size_t n = t.typ.size();
  nb::dict d;
  d["typ"] = arr<int>(std::move(t.typ), {n});
  d["cen_xyz"] = arr<double>(std::move(t.cen), {n, 3});
  d["rot"] = arr<double>(std::move(t.rot), {n, 3, 3});
  d["par"] = arr<double>(std::move(t.par), {n, 3});
  d["rb"] = arr<double>(std::move(t.rb), {n});
  d["rho"] = arr<double>(std::move(t.rho), {n});
  d["owner"] = arr<int>(std::move(t.owner), {n});
  d["share"] = arr<std::int8_t>(std::move(t.share), {n});
  d["L_xyz"] = nb::make_tuple(t.L[0], t.L[1], t.L[2]);
  d["corner_xyz"] = nb::make_tuple(t.corner[0], t.corner[1], t.corner[2]);
  d["h_min"] = t.h_min;
  d["h_max"] = t.h_max;
  d["hypot"] = hypot;
  d["bins"] = bins_dict(q.bins());
  return d;
}

static nb::tuple leaf_eval(nb::handle scene, nb::handle x_xyz, nb::handle lk, nb::handle shape_zyx,
                           nb::handle spacing_zyx, nb::handle corner_zyx,
                           const std::string& hypot) {
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const auto x = flat<double>(x_xyz, "float64");
  const auto k = flat<std::int64_t>(lk, "int64");
  const std::size_t n = x.size() / 3;
  if (x.size() != 3 * n || k.size() != 4 * n)
    throw std::runtime_error("_morse.leaf_eval: x_xyz must be (n, 3) and lk (n, 4)");
  const pm::SceneQueries q(t);
  std::vector<double> d(n), nn(3 * n);
  q.leafEval(x.data(), k.data(), long(n), d.data(), nn.data());
  return nb::make_tuple(arr<double>(std::move(d), {n}), arr<double>(std::move(nn), {n, 3}));
}

static nb::dict phi(nb::handle scene, nb::handle x_xyz, nb::handle ref_xyz, nb::handle sdf,
                    nb::handle shape_zyx, nb::handle spacing_zyx, nb::handle corner_zyx,
                    int bins_per_axis, double verlet_delta, const std::string& hypot) {
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  nb::dict out;
  out["bins"] = bins_dict(q.bins());
  if (!x_xyz.is_none()) {
    const auto x = flat<double>(x_xyz, "float64");
    const std::size_t n = x.size() / 3;
    if (x.size() != 3 * n)
      throw std::runtime_error("_morse.phi: x_xyz must be (n, 3)");
    std::vector<double> f(n);
    if (ref_xyz.is_none()) {
      q.phi(x.data(), long(n), f.data());
    } else {
      const auto r = flat<double>(ref_xyz, "float64");
      if (r.size() != x.size())
        throw std::runtime_error("_morse.phi: ref_xyz must match x_xyz");
      out["verlet_fallbacks"] = q.phiVerlet(x.data(), r.data(), long(n), f.data());
    }
    out["phi"] = arr<double>(std::move(f), {n});
  }
  if (!sdf.is_none()) {
    if (spacing_zyx.is_none() || corner_zyx.is_none())
      throw std::runtime_error("_morse.phi: sdf= needs spacing_zyx and corner_zyx");
    auto a = nb::cast<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
        np_mod().attr("ascontiguousarray")(sdf, nb::arg("dtype") = "float32"));
    const std::size_t nz = a.shape(0), ny = a.shape(1), nx = a.shape(2);
    std::vector<double> f(nx * ny * nz);
    const auto m = q.sceneSdfMismatch(a.data(), {int(nx), int(ny), int(nz)}, {0, 0, 0},
                                      triple(spacing_zyx, "spacing_zyx", true),
                                      triple(corner_zyx, "corner_zyx", true), false, f.data());
    out["scene_sdf_mismatch"] = m.max;
    out["mismatch_band_cells"] = m.cells;
    out["phi_cells"] = arr<double>(std::move(f), {nz, ny, nx});
  }
  return out;
}

static nb::dict ascend(nb::handle scene, nb::handle x_xyz, nb::handle shape_zyx,
                       nb::handle spacing_zyx, nb::handle corner_zyx, nb::handle max_ascent_step,
                       nb::handle initial_step, int bins_per_axis, double verlet_delta,
                       const std::string& hypot) {
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  pm::AscentParams p;
  if (!max_ascent_step.is_none())
    p.max_step = nb::cast<double>(max_ascent_step);
  if (!initial_step.is_none())
    p.initial_step = nb::cast<double>(initial_step);
  nb::dict out;
  out["bins"] = bins_dict(q.bins());
  std::vector<double> x;
  if (x_xyz.is_none()) {
    if (shape_zyx.is_none() || spacing_zyx.is_none() || corner_zyx.is_none())
      throw std::runtime_error(
          "_morse.ascend: without x_xyz the start set needs shape_zyx, spacing_zyx, corner_zyx");
    const auto sh = triple(shape_zyx, "shape_zyx", true);
    auto flatv =
        q.startSet({int(sh[0]), int(sh[1]), int(sh[2])}, triple(spacing_zyx, "spacing_zyx", true),
                   triple(corner_zyx, "corner_zyx", true), &x);
    const std::size_t nf = flatv.size();
    out["flat"] = arr<std::int64_t>(std::move(flatv), {nf});
    out["x0_xyz"] = arr<double>(std::vector<double>(x), {nf, 3});
  } else {
    x = flat<double>(x_xyz, "float64");
    if (x.size() % 3)
      throw std::runtime_error("_morse.ascend: x_xyz must be (n, 3)");
  }
  const std::size_t n = x.size() / 3;
  pm::AscentOut r = q.ascend(x.data(), long(n), p);
  out["y_xyz"] = arr<double>(std::move(r.y), {n, 3});
  out["f"] = arr<double>(std::move(r.f), {n});
  out["flag"] = arr<std::int8_t>(std::move(r.flag), {n});
  out["iterations"] = arr<std::int32_t>(std::move(r.iterations), {n});
  out["nS"] = arr<std::int32_t>(std::move(r.nS), {n});
  out["S"] = arr<std::int64_t>(std::move(r.S), {n, 10, 4});
  out["s0"] = r.s0;
  out["s_max"] = r.smax;
  out["s_min"] = r.smin;
  out["cap"] = r.cap;
  out["verlet_builds"] = r.rebuilds;
  out["verlet_fallbacks"] = r.fallbacks;
  out["max_active"] = r.max_active;
  out["max_nS"] = r.max_nS;
  return out;
}

static nb::tuple minnorm(nb::handle V, nb::handle k) {
  auto a = nb::cast<nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(V, nb::arg("dtype") = "float64"));
  const std::size_t m = a.shape(0), kmax = a.shape(1);
  if (a.shape(2) != 3)
    throw std::runtime_error("_morse.minnorm: V must be (m, kmax, 3)");
  const auto kv = flat<std::int32_t>(k, "int32");
  if (kv.size() != m)
    throw std::runtime_error("_morse.minnorm: k must have m entries");
  std::vector<double> g(3 * m), gn(m);
  pm::minNormBatch(a.data(), kv.data(), long(m), int(kmax), g.data(), gn.data());
  return nb::make_tuple(arr<double>(std::move(g), {m, 3}), arr<double>(std::move(gn), {m}));
}

// One packed leaf-image id -> its 4-entry int64 key row (the inverse of the packing in packKeys).
static void put(std::int64_t* o, std::uint64_t id) {
  o[0] = std::int64_t(id >> 24);
  o[1] = std::int64_t((id >> 16) & 0xff) - 128;
  o[2] = std::int64_t((id >> 8) & 0xff) - 128;
  o[3] = std::int64_t(id & 0xff) - 128;
}

// The arrays of a CERT result (one entry per record), as _morse.cert returns them.
static nb::dict cert_dict(const std::vector<pm::CertRecord>& r) {
  const std::size_t m = r.size();
  std::vector<std::int8_t> raw(m), cause(m), cls(m), status(m), qp(m), qpcap(m), intr(m), rout(m),
      p1b(m), noqp(m), p1bfix(m);
  std::vector<std::int16_t> wk0(3 * m);
  std::vector<std::int32_t> ind(m), nG(m), nA(m), nred(m), ncls(m), it1(m), itN(m), nkey(m),
      nwkey(m), nTR(m), p1bit(m), p1bls(m);
  std::vector<double> x(3 * m), F(m), kkt(m), lmin(m), mn(m), sep(m), dxh(m), xw(3 * m), xp(3 * m),
      xm(3 * m), nn(3 * m), ext(2 * m), HL(m);
  std::vector<std::int64_t> key(m * pm::kCertKeyCap * 4, 0), wkey(m * pm::kCertKeyCap * 4, 0),
      TR(m * pm::kCertTCap * 4, 0);
  for (std::size_t i = 0; i < m; ++i) {
    const pm::CertRecord& c = r[i];
    raw[i] = c.raw;
    cause[i] = c.cause;
    cls[i] = c.cls;
    status[i] = c.status;
    qp[i] = c.qp;
    qpcap[i] = c.qpCap;
    intr[i] = c.intruder;
    rout[i] = c.repOut;
    ind[i] = c.index;
    nG[i] = c.nG;
    nA[i] = c.nA;
    nred[i] = c.nred;
    ncls[i] = c.ncls;
    it1[i] = c.it1;
    p1b[i] = c.p1b;
    noqp[i] = c.noQp;
    p1bfix[i] = c.p1bFixed;
    p1bit[i] = c.p1bIt;
    p1bls[i] = c.p1bLs;
    itN[i] = c.itN;
    nkey[i] = c.nKey;
    nwkey[i] = c.nWKey;
    nTR[i] = c.nTR;
    F[i] = c.F;
    kkt[i] = c.kkt;
    lmin[i] = c.lmin;
    mn[i] = c.mn;
    sep[i] = c.sepH;
    dxh[i] = c.dxH;
    HL[i] = c.HL;
    for (int a2 = 0; a2 < 3; ++a2) {
      x[3 * i + a2] = c.x[a2];
      xw[3 * i + a2] = c.xw[a2];
      xp[3 * i + a2] = c.xp[a2];
      xm[3 * i + a2] = c.xm[a2];
      nn[3 * i + a2] = c.n[a2];
    }
    for (int a2 = 0; a2 < 3; ++a2)
      wk0[3 * i + a2] = c.wk0[a2];
    ext[2 * i] = c.ext[0];
    ext[2 * i + 1] = c.ext[1];
    for (int e = 0; e < c.nKey; ++e)
      put(&key[(i * pm::kCertKeyCap + e) * 4], c.key[e]);
    for (int e = 0; e < c.nWKey; ++e)
      put(&wkey[(i * pm::kCertKeyCap + e) * 4], c.wkey[e]);
    for (int e = 0; e < c.nTR; ++e)
      put(&TR[(i * pm::kCertTCap + e) * 4], c.TR[e]);
  }
  const std::size_t KC = pm::kCertKeyCap, TC = pm::kCertTCap;
  nb::dict d;
  d["raw"] = arr<std::int8_t>(std::move(raw), {m});
  d["cause"] = arr<std::int8_t>(std::move(cause), {m});
  d["cls"] = arr<std::int8_t>(std::move(cls), {m});
  d["status"] = arr<std::int8_t>(std::move(status), {m});
  d["qp"] = arr<std::int8_t>(std::move(qp), {m});
  d["qp_cap"] = arr<std::int8_t>(std::move(qpcap), {m});
  d["intruder"] = arr<std::int8_t>(std::move(intr), {m});
  d["rep_out"] = arr<std::int8_t>(std::move(rout), {m});
  d["index"] = arr<std::int32_t>(std::move(ind), {m});
  d["nG"] = arr<std::int32_t>(std::move(nG), {m});
  d["nA"] = arr<std::int32_t>(std::move(nA), {m});
  d["nred"] = arr<std::int32_t>(std::move(nred), {m});
  d["ncls"] = arr<std::int32_t>(std::move(ncls), {m});
  d["phase1_iterations"] = arr<std::int32_t>(std::move(it1), {m});
  d["newton_steps"] = arr<std::int32_t>(std::move(itN), {m});
  d["p1b"] = arr<std::int8_t>(std::move(p1b), {m});
  d["p1b_noqp"] = arr<std::int8_t>(std::move(noqp), {m});
  d["p1b_fixed"] = arr<std::int8_t>(std::move(p1bfix), {m});
  d["p1b_iterations"] = arr<std::int32_t>(std::move(p1bit), {m});
  d["p1b_halvings"] = arr<std::int32_t>(std::move(p1bls), {m});
  d["nkey"] = arr<std::int32_t>(std::move(nkey), {m});
  d["nwkey"] = arr<std::int32_t>(std::move(nwkey), {m});
  d["nTR"] = arr<std::int32_t>(std::move(nTR), {m});
  d["x_xyz"] = arr<double>(std::move(x), {m, 3});
  d["F"] = arr<double>(std::move(F), {m});
  d["kkt"] = arr<double>(std::move(kkt), {m});
  d["lmin"] = arr<double>(std::move(lmin), {m});
  d["minnorm"] = arr<double>(std::move(mn), {m});
  d["sep_h"] = arr<double>(std::move(sep), {m});
  d["dx_h"] = arr<double>(std::move(dxh), {m});
  d["HL"] = arr<double>(std::move(HL), {m});
  d["xw_xyz"] = arr<double>(std::move(xw), {m, 3});
  d["xp_xyz"] = arr<double>(std::move(xp), {m, 3});
  d["xm_xyz"] = arr<double>(std::move(xm), {m, 3});
  d["n_xyz"] = arr<double>(std::move(nn), {m, 3});
  d["ext"] = arr<double>(std::move(ext), {m, 2});
  d["key"] = arr<std::int64_t>(std::move(key), {m, KC, 4});
  d["wkey"] = arr<std::int64_t>(std::move(wkey), {m, KC, 4});
  d["TR"] = arr<std::int64_t>(std::move(TR), {m, TC, 4});
  d["wk0"] = arr<std::int16_t>(std::move(wk0), {m, 3});
  return d;
}

static nb::dict cert(nb::handle scene, nb::handle T, nb::handle k, int index, bool window,
                     nb::handle shape_zyx, nb::handle spacing_zyx, nb::handle corner_zyx,
                     int bins_per_axis, double verlet_delta, const std::string& hypot) {
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  auto a = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(T, nb::arg("dtype") = "int64"));
  const std::size_t m = a.shape(0), kmax = a.shape(1);
  if (a.shape(2) != 4)
    throw std::runtime_error("_morse.cert: T must be (m, k, 4)");
  std::vector<std::int32_t> kv(m, std::int32_t(kmax));
  if (!k.is_none()) {
    kv = flat<std::int32_t>(k, "int32");
    if (kv.size() != m)
      throw std::runtime_error("_morse.cert: k must have m entries");
  }
  return cert_dict(q.cert(a.data(), kv.data(), long(m), int(kmax), index, window));
}

static void mpi_ready(bool mpi, const char* who) {
#ifdef PECLET_PNM_MPI
  if (mpi)
    ensure_mpi_init();
#else
  if (mpi)
    throw std::runtime_error(std::string(who) + ": mpi=True needs a PECLET_PNM_MPI build");
#endif
}

static nb::dict partition(nb::handle scene, nb::handle shape_zyx, nb::handle spacing_zyx,
                          nb::handle corner_zyx, nb::handle max_ascent_step,
                          nb::handle initial_step, int bins_per_axis, double verlet_delta,
                          const std::string& hypot, bool mpi) {
  mpi_ready(mpi, "_morse.partition");
  if (shape_zyx.is_none() || spacing_zyx.is_none() || corner_zyx.is_none())
    throw std::runtime_error("_morse.partition: needs shape_zyx, spacing_zyx and corner_zyx");
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  pm::AscentParams p;
  if (!max_ascent_step.is_none())
    p.max_step = nb::cast<double>(max_ascent_step);
  if (!initial_step.is_none())
    p.initial_step = nb::cast<double>(initial_step);
  const auto sh = triple(shape_zyx, "shape_zyx", true);
  pm::PartitionOut r =
      q.partition({int(sh[0]), int(sh[1]), int(sh[2])}, triple(spacing_zyx, "spacing_zyx", true),
                  triple(corner_zyx, "corner_zyx", true), p, mpi);
  const std::size_t n = std::size_t(r.n), K = std::size_t(r.n_keys), KC = pm::kCertKeyCap;
  std::vector<std::int64_t> keys(K * KC * 4, 0), repT(K * 16, 0);
  for (std::size_t j = 0; j < K; ++j) {
    for (int e = 0; e < r.key_n[j]; ++e)
      put(&keys[(j * KC + std::size_t(e)) * 4], r.keys[j * KC + std::size_t(e)]);
    for (int e = 0; e < 4; ++e)
      put(&repT[(j * 4 + std::size_t(e)) * 4], r.rep_T[j * 4 + std::size_t(e)]);
  }
  nb::dict d;
  d["block_offset_zyx"] = nb::make_tuple(r.block_origin[2], r.block_origin[1], r.block_origin[0]);
  d["block_shape_zyx"] = nb::make_tuple(r.block_size[2], r.block_size[1], r.block_size[0]);
  d["flat"] = arr<std::int64_t>(std::move(r.flat), {n});
  d["y_xyz"] = arr<double>(std::move(r.y), {n, 3});
  d["f"] = arr<double>(std::move(r.f), {n});
  d["flag"] = arr<std::int8_t>(std::move(r.flag), {n});
  d["iterations"] = arr<std::int32_t>(std::move(r.iterations), {n});
  d["nS"] = arr<std::int32_t>(std::move(r.nS), {n});
  d["lab"] = arr<std::int32_t>(std::move(r.lab), {n});
  d["cause"] = arr<std::int8_t>(std::move(r.cause), {n});
  d["rung"] = arr<std::int8_t>(std::move(r.rung), {n});
  d["keys"] = arr<std::int64_t>(std::move(keys), {K, KC, 4});
  d["nkey"] = arr<std::int32_t>(std::move(r.key_n), {K});
  d["rep_T"] = arr<std::int64_t>(std::move(repT), {K, 4, 4});
  d["rep_x_xyz"] = arr<double>(std::move(r.rep_x), {K, 3});
  d["rep_F"] = arr<double>(std::move(r.rep_F), {K});
  d["groups"] = r.groups;
  d["solves"] = r.solves;
  d["cls"] = nb::make_tuple(r.cls[0], r.cls[1], r.cls[2], r.cls[3], r.cls[4]);
  d["rung_groups"] =
      nb::make_tuple(r.rung_groups[0], r.rung_groups[1], r.rung_groups[2], r.rung_groups[3]);
  d["rung_starts"] =
      nb::make_tuple(r.rung_starts[0], r.rung_starts[1], r.rung_starts[2], r.rung_starts[3]);
  d["cap"] = r.cap;
  d["verlet_builds"] = r.verlet_builds;
  d["verlet_fallbacks"] = r.verlet_fallbacks;
  d["max_active"] = r.max_active;
  d["max_nS"] = r.max_nS;
  return d;
}

static nb::dict complete(nb::handle sdf, nb::handle labels, nb::handle spacing_zyx,
                         nb::handle shape_zyx, bool mpi) {
  mpi_ready(mpi, "_morse.complete");
  auto f = nb::cast<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(sdf, nb::arg("dtype") = "float32"));
  auto l = nb::cast<nb::ndarray<const std::int32_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(labels, nb::arg("dtype") = "int32"));
  const std::size_t nz = f.shape(0), ny = f.shape(1), nx = f.shape(2);
  if (l.shape(0) != nz || l.shape(1) != ny || l.shape(2) != nx)
    throw std::runtime_error("_morse.complete: labels must have the sdf's shape");
  std::array<int, 3> gd{int(nx), int(ny), int(nz)};
  if (!shape_zyx.is_none()) {
    const auto g = triple(shape_zyx, "shape_zyx", true);
    gd = {int(g[0]), int(g[1]), int(g[2])};
  } else if (mpi) {
    throw std::runtime_error("_morse.complete: mpi=True needs the global shape_zyx");
  }
  pm::CompleteStats st;
  std::vector<std::int32_t> out =
      pm::complete(f.data(), l.data(), gd, triple(spacing_zyx, "spacing_zyx", true), mpi, &st);
  if (out.size() != nz * ny * nx)
    throw std::runtime_error("_morse.complete: sdf block does not match this rank's ORB block");
  nb::dict d;
  d["labels"] = arr<std::int32_t>(std::move(out), {nz, ny, nx});
  d["delta"] = st.delta;
  d["f_low"] = st.f_low;
  d["k_low"] = st.k_low;
  d["k_max"] = st.k_max;
  d["bands"] = st.bands;
  d["sweeps"] = st.sweeps;
  d["pending"] = st.pending;
  d["unlabelled"] = st.unlabelled;
  return d;
}

#include "pnm_bindings_morse_windows.hpp"  // _morse window stages (P5, P6, P8)

// ---- The public segmentation="morse" route (M.4.1, M.4.4): the driver lives here, in the
// binding TU with its own flags; the stages run in stages.cpp, then P7 is the existing labels=
// body called by the entry with the merged labels.
static void collective(bool mpi, const std::string& err, const char* who) {
  int bad = err.empty() ? 0 : 1;
#ifdef PECLET_PNM_MPI
  if (mpi) {
    int g = 0;
    MPI_Allreduce(&bad, &g, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    bad = g;
  }
#else
  (void)mpi;
#endif
  if (bad)
    throw std::runtime_error(err.empty() ? std::string(who) + ": failed on another rank" : err);
}

static long allSum(long v, bool mpi) {
#ifdef PECLET_PNM_MPI
  if (mpi) {
    long g = 0;
    MPI_Allreduce(&v, &g, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    return g;
  }
#endif
  (void)mpi;
  return v;
}
static long allMax(long v, bool mpi) {
#ifdef PECLET_PNM_MPI
  if (mpi) {
    long g = 0;
    MPI_Allreduce(&v, &g, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    return g;
  }
#endif
  (void)mpi;
  return v;
}

/// M.4.1 argument rules; returns the message ("" = fine). h_min from the double spacing.
static std::string morseArgs(const std::string& seg, bool has_scene, bool has_labels,
                             const nb::handle& max_step, const std::vector<double>& spacing_zyx) {
  if (seg != "ascent" && seg != "morse")
    return "extract_network_flow: segmentation must be \"ascent\" or \"morse\" (got \"" + seg +
           "\")";
  if (seg == "ascent") {
    if (has_scene)
      return "extract_network_flow: scene= is only for segmentation=\"morse\"";
    if (!max_step.is_none())
      return "extract_network_flow: max_ascent_step= is only for segmentation=\"morse\"";
    return "";
  }
  if (!has_scene)
    return "extract_network_flow: segmentation=\"morse\" needs scene=(node_ints, node_reals, "
           "instance_ints, instance_reals)";
  if (has_labels)
    return "extract_network_flow: segmentation=\"morse\" takes no labels= (v1)";
  if (spacing_zyx.size() != 3)
    return "extract_network_flow: spacing_zyx must have 3 entries";
  if (!max_step.is_none()) {
    double s = 0;
    try {
      s = nb::cast<double>(max_step);
    } catch (const std::exception&) {
      return "extract_network_flow: max_ascent_step must be a number";
    }
    const double hmin = std::min(spacing_zyx[0], std::min(spacing_zyx[1], spacing_zyx[2]));
    if (!(s > 0.0) || !(s <= 0.5 * hmin))
      return "extract_network_flow: max_ascent_step must lie in (0, h_min/2] (got " +
             std::to_string(s) + ", h_min " + std::to_string(hmin) + ")";
  }
  return "";
}

template <class T>
static void putKeys(std::vector<T>& out, std::size_t row, const std::uint64_t* id, int n) {
  for (int e = 0; e < n; ++e) {
    T* o = &out[(row * pm::kCertKeyCap + std::size_t(e)) * 4];
    o[0] = T(id[e] >> 24);
    o[1] = T(std::int64_t((id[e] >> 16) & 0xff) - 128);
    o[2] = T(std::int64_t((id[e] >> 8) & 0xff) - 128);
    o[3] = T(std::int64_t(id[e] & 0xff) - 128);
  }
}

/// The (n, 32, 4) int64 key layout of the _morse entries -> packed leaf-image ids (as merge).
static std::vector<std::uint64_t> packKeys(const std::vector<std::int64_t>& kk,
                                           const std::vector<std::int32_t>& kn) {
  const std::size_t n = kn.size(), KC = pm::kCertKeyCap;
  std::vector<std::uint64_t> out(n * KC, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (int e = 0; e < kn[i]; ++e) {
      const std::int64_t* r = kk.data() + (i * KC + std::size_t(e)) * 4;
      out[i * KC + std::size_t(e)] = (std::uint64_t(r[0]) << 24) |
                                     (std::uint64_t(r[1] + 128) << 16) |
                                     (std::uint64_t(r[2] + 128) << 8) | std::uint64_t(r[3] + 128);
    }
  return out;
}

/// P9's per-patch records as a dict (x-y-z; the private _morse.patches layout).
static nb::dict patchesDict(pm::PatchesOut&& o) {
  const std::size_t P = o.patch.size();
  std::vector<std::int32_t> pair(2 * P), epre(2 * P), topd(P), ntie(P);
  std::vector<std::int64_t> tfid(P), root(P), tanc(3 * P), nf12(P), cnt(3 * P), img(3 * P),
      dl(6 * P);
  std::vector<double> vmax(P), area(P), avec(3 * P), cen(3 * P), n0(3 * P), mom(9 * P), c(3 * P),
      ell(6 * P), res(P), rx2(P), x0(6 * P), xm(6 * P);
  std::vector<std::int8_t> why(P);
  for (std::size_t i = 0; i < P; ++i) {
    const pm::PatchRec& r = o.patch[i];
    pair[2 * i] = r.a;
    pair[2 * i + 1] = r.b;
    tfid[i] = r.top_fid;
    root[i] = r.root;
    topd[i] = r.top_d;
    ntie[i] = r.ntie;
    nf12[i] = r.nfaces12;
    vmax[i] = r.vmax;
    area[i] = r.area;
    res[i] = r.res;
    rx2[i] = r.rx2;
    why[i] = r.why;
    for (int a = 0; a < 3; ++a) {
      tanc[3 * i + a] = r.top_anc[a];
      cnt[3 * i + a] = r.cnt12[a];
      avec[3 * i + a] = r.avec[a];
      cen[3 * i + a] = r.cen[a];
      n0[3 * i + a] = r.n0[a];
      c[3 * i + a] = r.c[a];
      img[3 * i + a] = r.k[a];
      for (int b = 0; b < 3; ++b)
        mom[9 * i + 3 * a + b] = r.mom[3 * a + b];
      for (int sd = 0; sd < 2; ++sd) {
        dl[6 * i + 3 * sd + a] = r.delta[sd][a];
        ell[6 * i + 3 * sd + a] = r.ell[sd][a];
        x0[6 * i + 3 * sd + a] = r.x0[sd][a];
        xm[6 * i + 3 * sd + a] = r.exM[sd][a];
      }
    }
    epre[2 * i] = r.epre[0];
    epre[2 * i + 1] = r.epre[1];
  }
  nb::dict d;
  d["pair"] = arr<std::int32_t>(std::move(pair), {P, 2});
  d["top_fid"] = arr<std::int64_t>(std::move(tfid), {P});
  d["root"] = arr<std::int64_t>(std::move(root), {P});
  d["top_anc_xyz"] = arr<std::int64_t>(std::move(tanc), {P, 3});
  d["top_d"] = arr<std::int32_t>(std::move(topd), {P});
  d["ntie"] = arr<std::int32_t>(std::move(ntie), {P});
  d["nfaces12"] = arr<std::int64_t>(std::move(nf12), {P});
  d["cnt12_xyz"] = arr<std::int64_t>(std::move(cnt), {P, 3});
  d["vmax"] = arr<double>(std::move(vmax), {P});
  d["area"] = arr<double>(std::move(area), {P});
  d["avec_xyz"] = arr<double>(std::move(avec), {P, 3});
  d["cen_xyz"] = arr<double>(std::move(cen), {P, 3});
  d["n0_xyz"] = arr<double>(std::move(n0), {P, 3});
  d["mom_xyz"] = arr<double>(std::move(mom), {P, 3, 3});
  d["c_xyz"] = arr<double>(std::move(c), {P, 3});
  d["image_xyz"] = arr<std::int64_t>(std::move(img), {P, 3});
  d["arm_shift_xyz"] = arr<std::int64_t>(std::move(dl), {P, 2, 3});
  d["ell_xyz"] = arr<double>(std::move(ell), {P, 2, 3});
  d["res"] = arr<double>(std::move(res), {P});
  d["rx2"] = arr<double>(std::move(rx2), {P});
  d["why"] = arr<std::int8_t>(std::move(why), {P});
  d["epre"] = arr<std::int32_t>(std::move(epre), {P, 2});
  d["x0_xyz"] = arr<double>(std::move(x0), {P, 2, 3});
  d["xM_xyz"] = arr<double>(std::move(xm), {P, 2, 3});
  nb::dict cn;
  cn["faces"] = o.faces;
  cn["ascents"] = o.ascents;
  cn["ident_solves"] = o.ident_solves;
  cn["verlet_fallbacks"] = o.verlet_fallbacks;
  cn["max_active"] = o.max_active;
  d["counters"] = cn;
  return d;
}
