// Included in place by pnm_bindings_morse.hpp; not a standalone header.
// The _morse window stage entries: P5 windows, P6 merge (E.1), P8 window rays (namespace
// morse_bind).
#pragma once

/// The replicated window table of a P5 result as d["windows"] (_morse.windows).
static void windowTable(const pm::WindowsOut& r, nb::dict& d) {
  const std::size_t KC = pm::kCertKeyCap;
  // windows (replicated, window index order)
  const std::size_t nw = r.windows.size();
  std::vector<std::int64_t> wk(nw * KC * 4, 0), wT(nw * 12, 0), ek(nw * 2 * KC * 4, 0);
  std::vector<std::int32_t> wnk(nw), wnT(nw), wnG(nw), wnA(nw), enk(nw * 2), eit(nw * 2);
  std::vector<std::int16_t> wk0(nw * 3);
  std::vector<std::int8_t> wst(nw), wat(nw), eca(nw * 2), eru(nw * 2), efl(nw * 2);
  std::vector<double> wF(nw), wHL(nw), wta(nw), wx(nw * 3), wxw(nw * 3), wxp(nw * 3), wxm(nw * 3),
      wn(nw * 3), wno(nw * 3), wext(nw * 2), ey(nw * 6), eM(nw * 6);
  for (std::size_t i = 0; i < nw; ++i) {
    const pm::WindowRec& w = r.windows[i];
    for (int e = 0; e < w.nkey; ++e)
      put(&wk[(i * KC + std::size_t(e)) * 4], w.key[e]);
    for (int e = 0; e < 3; ++e)
      put(&wT[(i * 3 + std::size_t(e)) * 4], w.T[e]);
    wnk[i] = w.nkey;
    wnT[i] = w.nT;
    wnG[i] = w.nG;
    wnA[i] = w.nA;
    wst[i] = w.status;
    wat[i] = w.attr;
    wF[i] = w.F;
    wHL[i] = w.HL;
    wta[i] = w.t_a;
    for (int a2 = 0; a2 < 3; ++a2) {
      wk0[3 * i + a2] = w.k0[a2];
      wx[3 * i + a2] = w.x[a2];
      wxw[3 * i + a2] = w.xw[a2];
      wxp[3 * i + a2] = w.xp[a2];
      wxm[3 * i + a2] = w.xm[a2];
      wn[3 * i + a2] = w.n[a2];
      wno[3 * i + a2] = w.n_or[a2];
    }
    wext[2 * i] = w.ext[0];
    wext[2 * i + 1] = w.ext[1];
    for (int sd = 0; sd < 2; ++sd) {
      enk[2 * i + sd] = w.enkey[sd];
      eit[2 * i + sd] = w.eit[sd];
      eca[2 * i + sd] = w.ecause[sd];
      eru[2 * i + sd] = w.erung[sd];
      efl[2 * i + sd] = w.eflag[sd];
      for (int e = 0; e < w.enkey[sd]; ++e)
        put(&ek[((i * 2 + std::size_t(sd)) * KC + std::size_t(e)) * 4], w.ekey[sd][e]);
      for (int a2 = 0; a2 < 3; ++a2) {
        ey[6 * i + 3 * sd + a2] = w.ey[sd][a2];
        eM[6 * i + 3 * sd + a2] = w.exM[sd][a2];
      }
    }
  }
  nb::dict wd;
  wd["key"] = arr<std::int64_t>(std::move(wk), {nw, KC, 4});
  wd["nkey"] = arr<std::int32_t>(std::move(wnk), {nw});
  wd["T"] = arr<std::int64_t>(std::move(wT), {nw, 3, 4});
  wd["nT"] = arr<std::int32_t>(std::move(wnT), {nw});
  wd["nG"] = arr<std::int32_t>(std::move(wnG), {nw});
  wd["nA"] = arr<std::int32_t>(std::move(wnA), {nw});
  wd["k0"] = arr<std::int16_t>(std::move(wk0), {nw, 3});
  wd["status"] = arr<std::int8_t>(std::move(wst), {nw});
  wd["attr"] = arr<std::int8_t>(std::move(wat), {nw});
  wd["F"] = arr<double>(std::move(wF), {nw});
  wd["HL"] = arr<double>(std::move(wHL), {nw});
  wd["t_a"] = arr<double>(std::move(wta), {nw});
  wd["x_xyz"] = arr<double>(std::move(wx), {nw, 3});
  wd["xw_xyz"] = arr<double>(std::move(wxw), {nw, 3});
  wd["xp_xyz"] = arr<double>(std::move(wxp), {nw, 3});
  wd["xm_xyz"] = arr<double>(std::move(wxm), {nw, 3});
  wd["n_xyz"] = arr<double>(std::move(wn), {nw, 3});
  wd["n_or_xyz"] = arr<double>(std::move(wno), {nw, 3});
  wd["ext"] = arr<double>(std::move(wext), {nw, 2});
  wd["end_key"] = arr<std::int64_t>(std::move(ek), {nw, 2, KC, 4});
  wd["end_nkey"] = arr<std::int32_t>(std::move(enk), {nw, 2});
  wd["end_iterations"] = arr<std::int32_t>(std::move(eit), {nw, 2});
  wd["end_cause"] = arr<std::int8_t>(std::move(eca), {nw, 2});
  wd["end_rung"] = arr<std::int8_t>(std::move(eru), {nw, 2});
  wd["end_flag"] = arr<std::int8_t>(std::move(efl), {nw, 2});
  wd["end_y_xyz"] = arr<double>(std::move(ey), {nw, 2, 3});
  wd["end_M_xyz"] = arr<double>(std::move(eM), {nw, 2, 3});
  d["windows"] = wd;
}

static nb::dict windows(nb::handle scene, nb::handle labels, nb::handle openness, nb::handle keys,
                        nb::handle nkey, nb::handle shape_zyx, nb::handle spacing_zyx,
                        nb::handle corner_zyx, nb::handle max_ascent_step, int bins_per_axis,
                        double verlet_delta, const std::string& hypot, bool mpi) {
  mpi_ready(mpi, "_morse.windows");
  if (shape_zyx.is_none() || spacing_zyx.is_none() || corner_zyx.is_none())
    throw std::runtime_error("_morse.windows: needs shape_zyx, spacing_zyx and corner_zyx");
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  pm::AscentParams p;
  if (!max_ascent_step.is_none())
    p.max_step = nb::cast<double>(max_ascent_step);
  auto l = nb::cast<nb::ndarray<const std::int32_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(labels, nb::arg("dtype") = "int32"));
  nb::sequence os = nb::borrow<nb::sequence>(openness);
  if (nb::len(os) != 3)
    throw std::runtime_error("_morse.windows: openness must be (ox, oy, oz)");
  std::vector<double> ov[3];
  for (int d = 0; d < 3; ++d) {
    ov[d] = flat<double>(os[d], "float64");
    if (ov[d].size() != l.size())
      throw std::runtime_error("_morse.windows: openness arrays must have the labels' shape");
  }
  auto ka = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(
      np_mod().attr("ascontiguousarray")(keys, nb::arg("dtype") = "int64"));
  const std::size_t K = ka.shape(0), KC = pm::kCertKeyCap;
  if (ka.shape(1) != KC || ka.shape(2) != 4)
    throw std::runtime_error("_morse.windows: keys must be (K, 32, 4)");
  const auto kn = flat<std::int32_t>(nkey, "int32");
  if (kn.size() != K)
    throw std::runtime_error("_morse.windows: nkey must have K entries");
  std::vector<std::uint64_t> kid(K * KC, 0);
  for (std::size_t j = 0; j < K; ++j)
    for (int e = 0; e < kn[j]; ++e) {
      const std::int64_t* r = ka.data() + (j * KC + std::size_t(e)) * 4;
      kid[j * KC + std::size_t(e)] = (std::uint64_t(r[0]) << 24) |
                                     (std::uint64_t(r[1] + 128) << 16) |
                                     (std::uint64_t(r[2] + 128) << 8) | std::uint64_t(r[3] + 128);
    }
  const auto sh = triple(shape_zyx, "shape_zyx", true);
  pm::WindowsOut r =
      q.windows(l.data(), ov[0].data(), ov[1].data(), ov[2].data(),
                {int(sh[0]), int(sh[1]), int(sh[2])}, triple(spacing_zyx, "spacing_zyx", true),
                triple(corner_zyx, "corner_zyx", true), kid.data(), kn.data(), long(K), p, mpi);
  if (std::size_t(r.block_size[0]) * std::size_t(r.block_size[1]) * std::size_t(r.block_size[2]) !=
      l.size())
    throw std::runtime_error("_morse.windows: labels do not match this rank's ORB block");
  const std::int64_t unused = -(std::int64_t(1) << 40);
  nb::dict d;
  d["block_offset_zyx"] = nb::make_tuple(r.block_origin[2], r.block_origin[1], r.block_origin[0]);
  d["block_shape_zyx"] = nb::make_tuple(r.block_size[2], r.block_size[1], r.block_size[0]);
  // P5a faces (this rank)
  const std::size_t nf = r.fid.size(), FC = pm::kKfCap;
  std::vector<std::int64_t> Kf(nf * FC * 4, unused);
  for (std::size_t j = 0; j < nf; ++j)
    for (int e = 0; e < std::min(r.nK[j], int(FC)); ++e)
      put(&Kf[(j * FC + std::size_t(e)) * 4], r.K[j * FC + std::size_t(e)]);
  nb::dict fd;
  fd["fid"] = arr<std::int64_t>(std::move(r.fid), {nf});
  fd["lo"] = arr<std::int32_t>(std::move(r.lo), {nf});
  fd["hi"] = arr<std::int32_t>(std::move(r.hi), {nf});
  fd["x_xyz"] = arr<double>(std::move(r.xf), {nf, 3});
  fd["phi"] = arr<double>(std::move(r.phif), {nf});
  fd["nK"] = arr<std::int32_t>(std::move(r.nK), {nf});
  fd["K"] = arr<std::int64_t>(std::move(Kf), {nf, FC, 4});
  d["faces"] = fd;
  // P5b/P5c triples (this rank) with their CERT(T, 2) records
  const std::size_t m = r.rec.size();
  std::vector<std::int64_t> Tt(m * 12, 0);
  for (std::size_t i = 0; i < m; ++i)
    for (int e = 0; e < 3; ++e)
      put(&Tt[(i * 3 + std::size_t(e)) * 4], r.T[i * 3 + std::size_t(e)]);
  nb::dict td = cert_dict(r.rec);
  td["T"] = arr<std::int64_t>(std::move(Tt), {m, 3, 4});
  d["triples"] = td;
  // contacts (replicated)
  const std::size_t nc = r.contacts.size();
  std::vector<std::int32_t> cP(nc), cQ(nc), cS(nc), cM(nc), cX(nc), cT(nc);
  std::vector<std::int64_t> cF(nc);
  std::vector<std::int8_t> cO(nc), cC(nc), cW(nc);
  for (std::size_t i = 0; i < nc; ++i) {
    const pm::ContactRec& c = r.contacts[i];
    cP[i] = c.P;
    cQ[i] = c.Q;
    cF[i] = c.nfaces;
    cS[i] = c.nsets;
    cM[i] = c.nmax;
    cX[i] = c.maxset;
    cT[i] = c.ntriples;
    cO[i] = c.over;
    cC[i] = c.complete;
    cW[i] = c.why;
  }
  nb::dict cd;
  cd["P"] = arr<std::int32_t>(std::move(cP), {nc});
  cd["Q"] = arr<std::int32_t>(std::move(cQ), {nc});
  cd["nfaces"] = arr<std::int64_t>(std::move(cF), {nc});
  cd["nsets"] = arr<std::int32_t>(std::move(cS), {nc});
  cd["nmax"] = arr<std::int32_t>(std::move(cM), {nc});
  cd["maxset"] = arr<std::int32_t>(std::move(cX), {nc});
  cd["ntriples"] = arr<std::int32_t>(std::move(cT), {nc});
  cd["over"] = arr<std::int8_t>(std::move(cO), {nc});
  cd["complete"] = arr<std::int8_t>(std::move(cC), {nc});
  cd["why"] = arr<std::int8_t>(std::move(cW), {nc});
  d["contacts"] = cd;
  windowTable(r, d);
  const std::size_t n1 = r.mor1.size(), nh = r.has_cell.size();
  d["mor1"] = arr<std::int32_t>(std::move(r.mor1), {n1});
  d["has_cell"] = arr<std::int8_t>(std::move(r.has_cell), {nh});
  d["faces_total"] = r.faces_total;
  d["records_local"] = r.records_local;
  d["records_owned"] = r.records_owned;
  d["triples_emitted"] = r.triples_emitted;
  d["attr_starts"] = r.attr_starts;
  d["ident_solves"] = r.ident_solves;
  d["verlet_builds"] = r.verlet_builds;
  d["verlet_fallbacks"] = r.verlet_fallbacks;
  d["max_active"] = r.max_active;
  return d;
}

// ---- P6 (M.1.6) staged: E.1 from a given window table (the oracle's) and pre-merge pores.
static nb::dict merge(long n_pre, nb::handle a, nb::handle b, nb::handle F, nb::handle keys,
                      nb::handle nkey, nb::handle R, nb::handle has_cell, nb::handle labels) {
  const auto va = flat<std::int64_t>(a, "int64"), vb = flat<std::int64_t>(b, "int64");
  const auto vF = flat<double>(F, "float64"), vR = flat<double>(R, "float64");
  const auto vh = flat<std::int8_t>(has_cell, "int8");
  const auto kn = flat<std::int32_t>(nkey, "int32");
  const auto kk = flat<std::int64_t>(keys, "int64");
  const std::size_t nw = va.size(), KC = pm::kCertKeyCap;
  if (vb.size() != nw || vF.size() != nw || kn.size() != nw || kk.size() != nw * KC * 4)
    throw std::runtime_error("_morse.merge: a, b, F, nkey and keys (nw, 32, 4) must agree");
  if (long(vR.size()) != n_pre || long(vh.size()) != n_pre)
    throw std::runtime_error("_morse.merge: R and has_cell must have n_pre entries");
  std::vector<pm::MergeWindow> w(nw);
  for (std::size_t i = 0; i < nw; ++i) {
    w[i].a = va[i];
    w[i].b = vb[i];
    w[i].F = vF[i];
    w[i].index = long(i);
    for (int e = 0; e < kn[i]; ++e) {
      const std::int64_t* r = kk.data() + (i * KC + std::size_t(e)) * 4;
      w[i].key.push_back((std::uint64_t(r[0]) << 24) | (std::uint64_t(r[1] + 128) << 16) |
                         (std::uint64_t(r[2] + 128) << 8) | std::uint64_t(r[3] + 128));
    }
  }
  pm::MergeOut m = pm::mergeElder(n_pre, std::move(w), vR.data(), vh.data());
  nb::dict d;
  if (!labels.is_none()) {  // merged ids = lab_map[pre-merge labels], by the device map
    auto l = nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
        np_mod().attr("ascontiguousarray")(labels, nb::arg("dtype") = "int32"));
    std::vector<std::int32_t> mp(m.lab_map.begin(), m.lab_map.end());
    std::vector<std::size_t> shp(l.ndim());
    for (std::size_t i = 0; i < l.ndim(); ++i)
      shp[i] = l.shape(i);
    auto out = pm::mapLabels(l.data(), long(l.size()), mp);
    d["labels"] = np_mod()
                      .attr("asarray")(arr<std::int32_t>(std::move(out), {l.size()}))
                      .attr("reshape")(nb::cast(shp));
  }
  const std::size_t nr = m.rows.size() / 5, nt = m.tie_window.size();
  d["lab_map"] = arr<std::int64_t>(std::move(m.lab_map), {std::size_t(n_pre) + 1});
  const std::size_t nm = m.reps.size(), nd = m.dropped.size();
  d["reps"] = arr<std::int64_t>(std::move(m.reps), {nm});
  d["dropped"] = arr<std::int64_t>(std::move(m.dropped), {nd});
  d["rows"] = arr<double>(std::move(m.rows), {nr, 5});
  std::vector<std::int64_t> tw(m.tie_window.begin(), m.tie_window.end());
  d["tie_window"] = arr<std::int64_t>(std::move(tw), {nt});
  d["tie_margin"] = arr<double>(std::move(m.tie_margin), {nt});
  return d;
}

// ---- P8: window rays. The ray normal is morse_net3.build's:
// the raw CERT axis n oriented from the lower MERGED id A to B (`n if sideA == 0 else -n`,
// Per window in the caller's window order.
struct RayInputs {
  std::vector<double> xw, n, F;  ///< (m, 3) x-y-z, oriented normal, R_ins
  std::vector<std::int8_t> test;
};

/// Orientation of window i from its ends' merged ids (side 0, side 1); a kept pair window has
/// both > 0 and distinct (morse_net3.build's WT), every other window is untested.
static void orientWindow(RayInputs& in, std::size_t i, const double* x, const double* nraw,
                         double F, std::int64_t a, std::int64_t b) {
  const bool t = a > 0 && b > 0 && a != b;
  in.test[i] = t ? 1 : 0;
  in.F[i] = F;
  for (int c = 0; c < 3; ++c) {
    in.xw[3 * i + std::size_t(c)] = x[c];
    in.n[3 * i + std::size_t(c)] = (t && b < a) ? -nraw[c] : nraw[c];
  }
}

/// The P8 outputs (names of design/M_keys.md, rows D1p.7) and their counters.
static nb::dict raysDict(pm::RaysOut&& r, const RayInputs& in, const std::vector<double>& xoff,
                         double h_max, bool rays64, nb::dict& cnt) {
  const std::size_t m = in.F.size(), NR = pm::kNRay;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  nb::dict d;
  std::vector<double> c(3 * m, nan), nz(3 * m), cz(3 * m), S(9 * m);
  for (std::size_t i = 0; i < m; ++i)
    for (int a = 0; a < 3; ++a) {
      const std::size_t za = std::size_t(2 - a);
      c[3 * i + std::size_t(a)] = xoff[3 * i + za] + r.c_off[3 * i + za];
      nz[3 * i + std::size_t(a)] = in.n[3 * i + za];
      cz[3 * i + std::size_t(a)] = r.c_off[3 * i + za];
      for (int b = 0; b < 3; ++b)
        S[9 * i + std::size_t(3 * a + b)] = r.S[9 * i + 3 * za + std::size_t(2 - b)];
    }
  std::vector<float> r32(r.rays.size());
  for (std::size_t k = 0; k < r.rays.size(); ++k)
    r32[k] = float(r.rays[k]);
  // v5_rays / windows_dropped as far as P8 decides them (morse_net3.build's records)
  long npass = 0, ncap = 0, novl = 0, nhalf = 0, nlong = 0, bw = 0, bi = 0, bf = 0, inr = 0;
  double mr50 = 0.0, mrcap = 0.0, mom = -std::numeric_limits<double>::infinity();
  nb::list lng, capl, ovl, drop;
  for (std::size_t i = 0; i < m; ++i) {
    const std::int8_t v = r.verdict[i];
    if (v == pm::kRayUntested)
      continue;
    npass += v == pm::kRayPass;
    ncap += v == pm::kRayCapHit;
    novl += v == pm::kRayOvl;
    nhalf += r.half[i];
    nlong += r.v5_long[i];
    if (v != pm::kRayCapHit) {
      mr50 = std::max(mr50, r.rmax[i] / r.r50[i]);
      mrcap = std::max(mrcap, r.rmax[i] / r.rcap);
      bw += r.band[2 * i] > 0;
      bi += r.band[2 * i];
      bf += r.band[2 * i + 1];
    }
    if (std::isfinite(r.margin[i])) {
      ++inr;
      mom = std::max(mom, r.margin[i]);
    }
    if (r.v5_long[i] || r.half[i]) {
      nb::dict e;
      e["window"] = long(i);
      e["r50"] = r.r50[i];
      e["rmax_ray"] = r.rmax[i];
      e["cap"] = v == pm::kRayCapHit;
      if (r.half[i]) {
        e["half"] = true;
        e["v5_long"] = bool(r.v5_long[i]);
        e["capw"] = r.capw[i];
        e["row"] = nb::none();  // filled by the network stage
      }
      lng.append(e);
    }
    if (v == pm::kRayCapHit || v == pm::kRayOvl) {
      (v == pm::kRayCapHit ? capl : ovl).append(long(i));
      nb::dict e;
      e["window"] = long(i);
      e["cause"] = v == pm::kRayCapHit ? "cap" : "ovl";
      drop.append(e);
    }
  }
  nb::dict v5;
  v5["rcap"] = r.rcap;
  v5["floor"] = r.floor;
  v5["long"] = lng;
  v5["cap"] = capl;
  v5["overlap"] = ovl;
  v5["max_r50"] = mr50;
  v5["max_rcap"] = mrcap;
  nb::dict band;
  band["windows"] = bw;
  band["images"] = bi;
  band["failures"] = bf;
  v5["ovl_band"] = band;
  v5["pending"] =
      "P8 part: cap / overlap list every ray-test failure by window index; the network stage "
      "splits them into status-2 rows (o2) and windows_dropped (o3) and fills `row`";
  nb::dict rc;
  rc["tested"] = npass + ncap + novl;
  rc["pass"] = npass;
  rc["cap"] = ncap;
  rc["ovl"] = novl;
  rc["half"] = nhalf;
  rc["long"] = nlong;
  rc["max_r50"] = mr50;
  rc["max_rcap"] = mrcap;
  rc["ovl_band"] = band;
  rc["ovl_in_range"] = inr;
  rc["max_ovl_margin_h"] = inr ? mom / h_max : nan;
  cnt["rays"] = rc;
  d["window_area"] = arr<double>(std::move(r.area), {m});
  d["window_r_t"] = arr<double>(std::move(r.r_t), {m});
  d["window_rins"] = arr<double>(std::vector<double>(in.F), {m});
  d["window_grazing"] = arr<double>(std::move(r.grazing), {m});
  d["window_ovl_margin"] = arr<double>(std::move(r.margin), {m});
  d["window_c_zyx"] = arr<double>(std::move(c), {m, 3});
  d["window_n_zyx"] = arr<double>(std::move(nz), {m, 3});
  d["window_S_zyx"] = arr<double>(std::move(S), {m, 3, 3});
  d["rays"] = arr<float>(std::move(r32), {m, NR});
  if (rays64)
    d["rays64"] = arr<double>(std::vector<double>(r.rays), {m, NR});
  d["ray_verdict"] = arr<std::int8_t>(std::move(r.verdict), {m});
  d["ray_v5_long"] = arr<std::int8_t>(std::move(r.v5_long), {m});
  d["ray_half"] = arr<std::int8_t>(std::move(r.half), {m});
  d["ray_r50"] = arr<double>(std::move(r.r50), {m});
  d["ray_rmax"] = arr<double>(std::move(r.rmax), {m});
  d["ray_capw"] = arr<double>(std::move(r.capw), {m});
  d["ray_c_off_zyx"] = arr<double>(std::move(cz), {m, 3});
  d["ray_images"] = arr<std::int32_t>(std::move(r.images), {m});
  d["ray_band"] = arr<std::int32_t>(std::move(r.band), {m, 2});
  d["v5_rays"] = v5;
  d["windows_dropped"] = drop;
  return d;
}

/// _morse.rays (staged, M-m): P8 on a given window table (the oracle's x_w, raw n, F and the
/// merged ids of its ends, side 0 then side 1).
static nb::dict rays(nb::handle scene, nb::handle xw_xyz, nb::handle n_xyz, nb::handle ends,
                     nb::handle F, nb::handle shape_zyx, nb::handle spacing_zyx,
                     nb::handle corner_zyx, int bins_per_axis, double verlet_delta,
                     const std::string& hypot, bool mpi) {
  mpi_ready(mpi, "_morse.rays");
  if (shape_zyx.is_none() || spacing_zyx.is_none() || corner_zyx.is_none())
    throw std::runtime_error("_morse.rays: needs shape_zyx, spacing_zyx and corner_zyx");
  const pm::LeafTable t = table_of(scene, shape_zyx, spacing_zyx, corner_zyx, hypot);
  const pm::SceneQueries q(t, params_of(bins_per_axis, verlet_delta));
  const auto vx = flat<double>(xw_xyz, "float64"), vn = flat<double>(n_xyz, "float64");
  const auto vF = flat<double>(F, "float64");
  const auto ve = flat<std::int64_t>(ends, "int64");
  const std::size_t m = vF.size();
  if (vx.size() != 3 * m || vn.size() != 3 * m || ve.size() != 2 * m)
    throw std::runtime_error(
        "_morse.rays: xw_xyz (m, 3), n_xyz (m, 3), ends (m, 2), F (m) must agree");
  RayInputs in;
  in.xw.resize(3 * m);
  in.n.resize(3 * m);
  in.F.resize(m);
  in.test.resize(m);
  for (std::size_t i = 0; i < m; ++i)
    orientWindow(in, i, &vx[3 * i], &vn[3 * i], vF[i], ve[2 * i], ve[2 * i + 1]);
  const auto sh = triple(shape_zyx, "shape_zyx", true);
  const std::array<int, 3> cells{int(sh[0]), int(sh[1]), int(sh[2])};
  std::vector<std::int64_t> anc(3 * m);
  std::vector<double> xoff(3 * m);
  pm::windowAnchor(in.xw.data(), long(m), cells, triple(spacing_zyx, "spacing_zyx", true),
                   triple(corner_zyx, "corner_zyx", true), t.L, anc.data(), xoff.data());
  pm::RaysOut r = q.rays(in.xw.data(), in.n.data(), in.F.data(), in.test.data(), long(m), mpi);
  nb::dict cnt;
  nb::dict d = raysDict(std::move(r), in, xoff, t.h_max, true, cnt);
  d["counters"] = cnt;
  return d;
}
