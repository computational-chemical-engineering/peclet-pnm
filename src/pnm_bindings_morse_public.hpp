// Included in place by pnm_bindings.cpp; not a standalone header.
// The public Morse network glue: P9-P11 rows, networkPublic, morsePublic (namespace morse_bind).
#pragma once

/// The public P9 outputs (M_keys D1p.8): patch_image_zyx (P,3), patch_arm_shift_zyx (P,2,3) int8.
static void patchesPublic(const pm::PatchesOut& o, nb::dict& d) {
  const std::size_t P = o.patch.size();
  std::vector<std::int8_t> img(3 * P), dl(6 * P);
  for (std::size_t i = 0; i < P; ++i)
    for (int a = 0; a < 3; ++a) {
      const pm::PatchRec& r = o.patch[i];
      const std::int64_t v[3] = {r.k[2 - a], r.delta[0][2 - a], r.delta[1][2 - a]};
      for (const std::int64_t x : v)
        if (x < -127 || x > 127)
          throw std::runtime_error("extract_network_flow: a patch image beyond int8");
      img[3 * i + std::size_t(a)] = std::int8_t(v[0]);
      dl[6 * i + std::size_t(a)] = std::int8_t(v[1]);
      dl[6 * i + 3 + std::size_t(a)] = std::int8_t(v[2]);
    }
  d["patch_image_zyx"] = arr<std::int8_t>(std::move(img), {P, 3});
  d["patch_arm_shift_zyx"] = arr<std::int8_t>(std::move(dl), {P, 2, 3});
}

/// _morse.patches: P7 (labels=, face table on) on the given merged labels, then P9.
/// P7 + P9 of the staged entries (_morse.patches, _morse.network) and what P10 reads after them.
struct PatchesRun {
  std::unique_ptr<pm::LeafTable> t;
  std::unique_ptr<pm::SceneQueries> q;
  std::vector<int> lab;
  pnm::NetworkFlow net;
  std::vector<std::int32_t> slot;
  pm::PatchesOut po;
  std::array<int, 3> gd{0, 0, 0};
  std::array<double, 3> h{0, 0, 0}, corner{0, 0, 0};
  std::vector<double> X, offset;
  std::vector<std::int64_t> anchor, lab_map, reps;
};

static void patchesRun(PatchesRun& R, nb::handle scene, nb::ndarray<float, nb::c_contig> sdf,
                       nb::ndarray<const int, nb::c_contig> labels,
                       const std::vector<double>& origin_zyx,
                       const std::vector<double>& spacing_zyx, nb::ndarray<double, nb::c_contig> u,
                       nb::ndarray<double, nb::c_contig> v, nb::ndarray<double, nb::c_contig> w,
                       nb::ndarray<double, nb::c_contig> p, nb::ndarray<double, nb::c_contig> ox,
                       nb::ndarray<double, nb::c_contig> oy, nb::ndarray<double, nb::c_contig> oz,
                       const std::vector<double>& grad_p_zyx, nb::handle keys, nb::handle nkey,
                       nb::handle X_xyz, nb::handle anchor_xyz, nb::handle offset_xyz,
                       nb::handle lab_map, nb::handle reps, nb::handle global_shape_zyx,
                       nb::handle max_ascent_step, int bins_per_axis, double verlet_delta,
                       const std::string& hypot, bool mpi) {
  if (origin_zyx.size() != 3 || spacing_zyx.size() != 3 || grad_p_zyx.size() != 3)
    throw std::runtime_error("_morse.patches: origin_zyx, spacing_zyx, grad_p_zyx need 3 entries");
  std::array<int, 3> res;
  const std::vector<float> sv = to_sdf(sdf, res);
  std::array<int, 3> gd = res;
  if (mpi) {
    if (global_shape_zyx.is_none())
      throw std::runtime_error("_morse.patches: mpi=True needs global_shape_zyx");
    const auto gs = nb::cast<std::vector<int>>(global_shape_zyx);
    gd = {gs[2], gs[1], gs[0]};
  }
  const std::array<double, 3> h{spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]};
  const std::array<double, 3> corner{origin_zyx[2] - h[0] / 2, origin_zyx[1] - h[1] / 2,
                                     origin_zyx[0] - h[2] / 2};
  nb::tuple shp = nb::make_tuple(gd[2], gd[1], gd[0]);
  nb::tuple spz = nb::make_tuple(h[2], h[1], h[0]);
  nb::tuple coz = nb::make_tuple(corner[2], corner[1], corner[0]);
  R.t = std::make_unique<pm::LeafTable>(table_of(scene, shp, spz, coz, hypot));
  R.q = std::make_unique<pm::SceneQueries>(*R.t, params_of(bins_per_axis, verlet_delta));
  const pm::SceneQueries& q = *R.q;
  R.gd = gd;
  R.h = h;
  R.corner = corner;
  if (!labels_shape_ok(labels, res))
    throw std::runtime_error("_morse.patches: labels must match the SDF");
  R.lab = peclet::core::python::ndarray_to_vector<int>(nb::ndarray<>(labels));
  const std::vector<int>& lab = R.lab;
  pnm::NetworkFlow& net = R.net;
  const std::vector<double> fx = to_field(ox, res, "ox"), fy = to_field(oy, res, "oy"),
                            fz = to_field(oz, res, "oz");
  std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
  std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1], (float)spacing_zyx[0]};
  std::array<double, 3> gp{grad_p_zyx[2], grad_p_zyx[1], grad_p_zyx[0]};
#ifdef PECLET_PNM_MPI
  if (mpi)
    net = pnm::extract_network_flow_mpi(
        sv, gd, org, spc, to_field(u, res, "u"), to_field(v, res, "v"), to_field(w, res, "w"),
        to_field(p, res, "p"), fx, fy, fz, gp, MPI_COMM_WORLD, &lab, true);
  else
#endif
    net = pnm::extract_network_flow_k(sv, res, org, spc, to_field(u, res, "u"),
                                      to_field(v, res, "v"), to_field(w, res, "w"),
                                      to_field(p, res, "p"), fx, fy, fz, gp, &lab, true);
  const auto kk = flat<std::int64_t>(keys, "int64");
  const auto kn = flat<std::int32_t>(nkey, "int32");
  const auto vX = flat<double>(X_xyz, "float64"), vo = flat<double>(offset_xyz, "float64");
  const auto va = flat<std::int64_t>(anchor_xyz, "int64");
  const auto vl = flat<std::int64_t>(lab_map, "int64"), vr = flat<std::int64_t>(reps, "int64");
  const std::size_t n_pre = kn.size();
  if (kk.size() != n_pre * pm::kCertKeyCap * 4 || vX.size() != 3 * n_pre ||
      vo.size() != 3 * n_pre || va.size() != 3 * n_pre || vl.size() != n_pre + 1)
    throw std::runtime_error(
        "_morse.patches: keys (n, 32, 4), nkey, X, anchor, offset (n, 3) and "
        "lab_map (n + 1) must agree");
  const std::vector<std::uint64_t> pk = packKeys(kk, kn);
  pm::PatchTables tb;
  tb.n_pre = long(n_pre);
  tb.n_merged = long(vr.size());
  tb.keys = pk.data();
  tb.key_n = kn.data();
  tb.X = vX.data();
  tb.anchor = va.data();
  tb.offset = vo.data();
  tb.lab_map = vl.data();
  tb.reps = vr.data();
  pm::AscentParams ap;
  if (!max_ascent_step.is_none())
    ap.max_step = nb::cast<double>(max_ascent_step);
  R.slot.assign(net.face_patch.begin(), net.face_patch.end());
  R.po = q.patches(sv.data(), lab.data(), fx.data(), fy.data(), fz.data(), gd, h, corner,
                   long(net.throats.size()), net.face_fid.data(), R.slot.data(),
                   net.face_mult.data(), long(net.face_fid.size()), tb, ap, mpi);
  R.X = vX;
  R.offset = vo;
  R.anchor = va;
  R.lab_map = vl;
  R.reps = vr;
}

static nb::dict patches(nb::handle scene, nb::ndarray<float, nb::c_contig> sdf,
                        nb::ndarray<const int, nb::c_contig> labels,
                        const std::vector<double>& origin_zyx,
                        const std::vector<double>& spacing_zyx, nb::ndarray<double, nb::c_contig> u,
                        nb::ndarray<double, nb::c_contig> v, nb::ndarray<double, nb::c_contig> w,
                        nb::ndarray<double, nb::c_contig> p, nb::ndarray<double, nb::c_contig> ox,
                        nb::ndarray<double, nb::c_contig> oy, nb::ndarray<double, nb::c_contig> oz,
                        const std::vector<double>& grad_p_zyx, nb::handle keys, nb::handle nkey,
                        nb::handle X_xyz, nb::handle anchor_xyz, nb::handle offset_xyz,
                        nb::handle lab_map, nb::handle reps, nb::handle global_shape_zyx,
                        nb::handle max_ascent_step, int bins_per_axis, double verlet_delta,
                        const std::string& hypot, bool mpi) {
  mpi_ready(mpi, "_morse.patches");
  PatchesRun R;
  patchesRun(R, scene, sdf, labels, origin_zyx, spacing_zyx, u, v, w, p, ox, oy, oz, grad_p_zyx,
             keys, nkey, X_xyz, anchor_xyz, offset_xyz, lab_map, reps, global_shape_zyx,
             max_ascent_step, bins_per_axis, verlet_delta, hypot, mpi);
  nb::dict d = patchesDict(std::move(R.po));
  const std::size_t r = R.net.face_fid.size();
  d["face_fid"] = arr<std::int64_t>(std::move(R.net.face_fid), {r});
  d["face_patch"] = arr<std::int32_t>(std::move(R.slot), {r});
  d["face_mult"] = arr<std::int8_t>(std::move(R.net.face_mult), {r});
  return d;
}

/// P10 on replicated tables (host): NetworkInputs from P5/P6 (ids, windows, contacts), P8 (rays and
/// the window table as P8 received it), P9 (patches) and P7's per-patch sums (slot order).
static pm::NetworkRowsOut runP10(
    const pm::PatchesOut& po, const pm::NetworkIds& ids, const std::vector<pm::WindowRec>& W,
    const std::vector<pm::ContactRec>& C, const pm::RaysOut& ro, const RayInputs& rin,
    const std::vector<double>& xoff, const std::vector<std::int64_t>& wanc,
    const pnm::NetworkFlow& net, std::array<int, 3> cells, std::array<double, 3> h,
    std::array<double, 3> corner, std::array<double, 3> L, double h_min, double h_max,
    const std::int32_t* labels,
    std::function<std::vector<long>(const std::vector<long>&)> lq = {}) {
  const std::vector<std::int64_t> porder = pm::patchOrder(po);  // T1: the port's own permutation
  pm::NetworkInputs in;
  in.cells = cells;
  in.h = h;
  in.corner = corner;
  in.L = L;
  in.h_min = h_min;
  in.h_max = h_max;
  in.ids = &ids;
  in.windows = &W;
  in.contacts = &C;
  in.rays = &ro;
  in.xw = rin.xw.data();
  in.n = rin.n.data();
  in.xoff = xoff.data();
  in.wanc = wanc.data();
  in.patches = &po;
  in.q = net.throat_flow.data();
  in.W = net.throat_pressure_work_flux.data();
  in.K = net.throat_kinetic_energy_flux.data();
  in.area = net.throat_area.data();
  in.M1_zyx = net.throat_flux_moment_zyx.data();
  in.cen_zyx = net.throat_centroid_zyx.data();
  in.labels = labels;
  in.porder = porder.data();
  in.labelQuery = std::move(lq);
  return pm::networkRows(in);
}

/// networkPublic's image report as d["image_report"].
static void imageReport(const pm::NetworkRowsOut& o, const pm::PatchesOut& po, std::size_t M,
                        nb::dict& d) {
  // image report (G-IMG.1/.2/.4/.5, G-WRAP (i)+(ii), X.4, G-TWIN); window / patch / row indices
  nb::dict ir;
  double wmax = 0, pmax = 0;
  for (std::size_t i = 0; i < o.window_out.size(); ++i)
    if (o.window_out[i] >= 0 || o.wkres[i] != 0)
      wmax = std::max(wmax, o.wkres[i]);
  nb::list img4, d3;
  for (const pm::PatchRec& r : po.patch) {
    pmax = std::max(pmax, r.res);
    if (r.why)
      img4.append(long(r.slot));
    bool sh = false;
    for (int s = 0; s < 2; ++s)
      for (int a = 0; a < 3; ++a)
        sh = sh || r.delta[s][a];
    if (sh)
      d3.append(long(r.slot));
  }
  nb::dict i1;
  i1["window"] = wmax;
  i1["patch"] = pmax;
  i1["throat"] = o.th_res;
  i1["throat_row"] = o.th_res_row;
  i1["rx2"] = o.rx2;
  ir["img1"] = i1;
  ir["img4"] = img4;
  ir["arm_shifted"] = d3;
  nb::list a5, m5, i2, x4, nw, tw, w2, ut;
  for (std::size_t r = 0; r < M; ++r) {
    if (o.row[r].fails)
      a5.append(nb::make_tuple(long(r), int(o.row[r].fails)));
    if (o.row[r].map_fails)
      m5.append(nb::make_tuple(long(r), int(o.row[r].map_fails)));
  }
  for (const long r : o.img2)
    i2.append(r);
  for (const auto& e : o.x4_ne)
    x4.append(nb::make_tuple(e[0], e[1]));
  for (const long r : o.nonwin_new)
    nw.append(r);
  for (const auto& e : o.twin)
    tw.append(nb::make_tuple(e.window, e.row, int(e.covered)));
  for (const auto& e : o.wrap2)
    w2.append(nb::make_tuple(e.window, int(e.kind), e.pore, e.k[2], e.k[1], e.k[0]));
  for (const auto& e : o.untracked)
    ut.append(nb::make_tuple(e.window, int(e.kind)));
  ir["img5"] = a5;
  ir["img5_map"] = m5;
  ir["img2"] = i2;
  ir["x4_ne"] = x4;
  ir["nonwin_new"] = nw;
  ir["twin"] = tw;
  ir["wrap2"] = w2;
  ir["untracked"] = ut;
  d["image_report"] = ir;
}

/// networkPublic's X.2 split of the P8 records in d["v5_rays"] by P10's window outcomes.
static void splitRays(const pm::NetworkRowsOut& o, nb::dict& d) {
  // X.2: P8's records split by P10's outcomes; `row` of the half records
  nb::dict v5 = nb::borrow<nb::dict>(d["v5_rays"]);
  for (nb::handle h : nb::borrow<nb::list>(v5["long"])) {
    nb::dict e = nb::borrow<nb::dict>(h);
    if (!e.contains("row"))
      continue;
    const long i = nb::cast<long>(e["window"]);
    e["row"] = o.window_out[std::size_t(i)] == 2
                   ? nb::object(nb::none())
                   : nb::object(nb::int_(o.window_row[std::size_t(i)]));
  }
  for (const char* key : {"cap", "overlap"}) {
    nb::list keep;
    for (nb::handle h : nb::borrow<nb::list>(v5[key]))
      if (o.window_out[std::size_t(nb::cast<long>(h))] == 1)
        keep.append(h);
    v5[key] = keep;
  }
  if (v5.contains("pending"))
    nb::del(v5["pending"]);
}

/// P10 (M.1.6, X.2) outputs under design/M_keys.md's names (rows D1p.8; x-y-z -> z-y-x), the X.2
/// split of P8's records (cap / overlap = (o2) rows, windows_dropped = (o3)), `row` filled.
static void networkPublic(pm::NetworkRowsOut&& o, const pm::PatchesOut& po,
                          const std::vector<pm::WindowRec>& Wt, std::array<double, 3> h,
                          nb::dict& d, nb::dict& cnt) {
  const std::size_t M = o.row.size(), P = o.patch_row.size(), N = o.kp_all.size();
  std::vector<std::int64_t> th(2 * M), win(M);
  std::vector<std::int8_t> st(M), img(3 * M), fails(M), mfails(M);
  std::vector<double> anc(3 * M), xs(3 * M), c(3 * M), n(3 * M), S(9 * M), legs(6 * M), M1(3 * M),
      cv(3 * M), area(M), rt(M), rins(M), graz(M), va(M), vr(M), lam2(M), om(M), np_(M), q(M), W(M),
      K(M), Av(M), res(M);
  nb::list why;
  const char* whys[] = {"ok", "oversize", "uncertified", "unattributed", "mor1"};
  for (std::size_t r = 0; r < M; ++r) {
    const pm::NetRow& R = o.row[r];
    th[2 * r] = R.A;
    th[2 * r + 1] = R.B;
    win[r] = R.window;
    st[r] = R.status;
    fails[r] = R.fails;
    mfails[r] = R.map_fails;
    for (int a = 0; a < 3; ++a) {
      const std::size_t z = 3 * r + std::size_t(a), x = std::size_t(2 - a);
      if (R.k[x] < -127 || R.k[x] > 127)
        throw std::runtime_error("extract_network_flow: a throat image beyond int8");
      img[z] = std::int8_t(R.k[x]);
      anc[z] = double(R.anc[x]);
      xs[z] = R.xstar[x];
      c[z] = R.c[x];
      n[z] = R.n[x];
      M1[z] = R.M1[x];
      cv[z] = R.cvox[x];
      legs[6 * r + std::size_t(a)] = R.legs[0][x];
      legs[6 * r + 3 + std::size_t(a)] = R.legs[1][x];
      for (int b = 0; b < 3; ++b)
        S[9 * r + 3 * std::size_t(a) + std::size_t(b)] = R.S[3 * x + std::size_t(2 - b)];
    }
    area[r] = R.area, rt[r] = R.r_t, rins[r] = R.rins, graz[r] = R.grazing, va[r] = R.vox_area;
    vr[r] = R.vox_rins, lam2[r] = R.lam2, om[r] = R.ovl_margin, np_[r] = double(R.npatch);
    q[r] = R.q, W[r] = R.Wf, K[r] = R.K, Av[r] = R.Avox, res[r] = R.res;
    nb::list wl;
    for (const std::int8_t e : R.why)
      wl.append(whys[std::size_t(e) < 5 ? std::size_t(e) : 0]);
    why.append(wl);
  }
  // v3_map2.geometry (C1_AREA "avec", h = max spacing): copies of the row geometry, and the area
  // moment with the voxel rows' h^2/12 self-term re-based from the voxel area to the area (C.1),
  // (M, 6) z-y-x
  {
    const double hm = std::max({h[0], h[1], h[2]});
    std::vector<double> m6(6 * M), Xz(3 * N);
    for (std::size_t r = 0; r < M; ++r) {
      const pm::NetRow& R = o.row[r];
      double S3[9];
      for (int e = 0; e < 9; ++e)
        S3[e] = R.S[e];
      if (!(R.status == 0 || R.status == 1 || R.status == 3)) {  // WINDOW = (0, 1, 3)
        // numpy: S -= t1 * eye(3); S += t2 * eye(3) (off the diagonal x - 0 + 0; no contraction)
        const double t1 = R.vox_area * hm * hm / 12, t2 = R.area * hm * hm / 12;
        for (int e = 0; e < 9; ++e) {
          if (e % 4 == 0) {
            S3[e] = S3[e] - t1;
            S3[e] = S3[e] + t2;
          } else {
            S3[e] = S3[e] + 0.0;
          }
        }
      }
      const int six[6] = {8, 5, 2, 4, 1, 0};  // to6: [zz, zy, zx, yy, yx, xx] of the x-y-z S
      for (int e = 0; e < 6; ++e)
        m6[6 * r + std::size_t(e)] = S3[six[e]];
    }
    for (std::size_t q = 0; q < N; ++q)
      for (int a = 0; a < 3; ++a)
        Xz[3 * q + std::size_t(a)] = o.X[3 * q + std::size_t(2 - a)];
    d["throat_area"] = arr<double>(std::vector<double>(area), {M});
    d["throat_r_t"] = arr<double>(std::vector<double>(rt), {M});
    d["throat_inscribed_radius"] = arr<double>(std::vector<double>(rins), {M});
    d["throat_leg_zyx"] = arr<double>(std::vector<double>(legs), {M, 2, 3});
    d["throat_normal_zyx"] = arr<double>(std::vector<double>(n), {M, 3});
    d["throat_area_moment_zyx"] = arr<double>(std::move(m6), {M, 6});
    d["pore_center_zyx"] = arr<double>(std::move(Xz), {N, 3});
  }
  d["throats"] = arr<std::int64_t>(std::move(th), {M, 2});
  d["throat_status"] = arr<std::int8_t>(std::vector<std::int8_t>(st), {M});
  d["throat_status_all"] = arr<std::int8_t>(std::move(st), {M});
  d["throat_window"] = arr<std::int64_t>(std::move(win), {M});
  d["throat_image_zyx"] = arr<std::int8_t>(std::move(img), {M, 3});
  d["window_anc_zyx"] = arr<double>(std::move(anc), {M, 3});
  d["window_xstar_zyx"] = arr<double>(std::move(xs), {M, 3});
  d["window_c_zyx"] = arr<double>(std::move(c), {M, 3});
  d["window_n_zyx"] = arr<double>(std::move(n), {M, 3});
  d["window_S_zyx"] = arr<double>(std::move(S), {M, 3, 3});
  d["legs_zyx"] = arr<double>(std::move(legs), {M, 2, 3});
  d["window_area"] = arr<double>(std::move(area), {M});
  d["window_r_t"] = arr<double>(std::move(rt), {M});
  d["window_rins"] = arr<double>(std::move(rins), {M});
  d["window_grazing"] = arr<double>(std::move(graz), {M});
  d["window_vox_area"] = arr<double>(std::move(va), {M});
  d["window_vox_rins"] = arr<double>(std::move(vr), {M});
  d["window_lam2"] = arr<double>(std::move(lam2), {M});
  d["window_ovl_margin"] = arr<double>(std::move(om), {M});
  d["window_patches"] = arr<double>(std::move(np_), {M});
  d["throat_flow"] = arr<double>(std::move(q), {M});
  d["throat_pressure_work_flux"] = arr<double>(std::move(W), {M});
  d["throat_kinetic_energy_flux"] = arr<double>(std::move(K), {M});
  d["throat_flux_moment_zyx"] = arr<double>(std::move(M1), {M, 3});
  d["throat_vox_area"] = arr<double>(std::move(Av), {M});
  d["throat_vox_centroid_zyx"] = arr<double>(std::move(cv), {M, 3});
  // window_key (+_key_len), window_ext, window_ftry (morse_net3.build's rows: voxel rows key "",
  // ext (0, 0))
  {
    const std::size_t KC = pm::kCertKeyCap;
    std::vector<std::int32_t> wk(M * KC * 4, -1);
    std::vector<std::int8_t> wkl(M, 0);
    std::vector<double> ext(2 * M, 0.0);
    for (std::size_t r = 0; r < M; ++r) {
      const std::int64_t i = o.row[r].window;
      if (i < 0)
        continue;
      const pm::WindowRec& w = Wt[std::size_t(i)];
      putKeys(wk, r, w.key, w.nkey);
      wkl[r] = std::int8_t(w.nkey);
      ext[2 * r] = w.ext[0];
      ext[2 * r + 1] = w.ext[1];
    }
    d["window_key"] = arr<std::int32_t>(std::move(wk), {M, KC, 4});
    d["window_key_key_len"] = arr<std::int8_t>(std::move(wkl), {M});
    d["window_ext"] = arr<double>(std::move(ext), {M, 2});
    d["window_ftry"] = nb::module_::import_("numpy").attr("zeros")(M, "bool");
  }
  // v3_map2.labels in the oracle patch order (T1): pnm_to_patch = match's P7 throat, patch_throat =
  // row
  {
    const std::vector<std::int64_t> porder = pm::patchOrder(po);
    std::vector<std::int64_t> p2p(P), pt(P);
    for (std::size_t j = 0; j < P; ++j) {
      p2p[j] = o.map_slot[std::size_t(porder[j])];
      pt[j] = o.patch_row[std::size_t(porder[j])];
    }
    d["pnm_to_patch"] = arr<std::int64_t>(std::move(p2p), {P});
    d["patch_throat"] = arr<std::int64_t>(std::move(pt), {P});
  }
  d["patch_row"] = arr<std::int64_t>(std::move(o.patch_row), {P});
  d["patch_order"] =
      arr<std::int64_t>(pm::patchOrder(po), {P});  // T1: j-th oracle patch -> P7 slot
  d["pore_kp_window"] = arr<std::int64_t>(std::move(o.kp_window), {N});
  d["pore_kp_all"] = arr<std::int64_t>(std::move(o.kp_all), {N});
  d["voxel_why"] = why;
  d["status_rule"] = "morse_G43";
  d["status_rule_h"] = "H.8.1";
  d["film_rule"] = "split";
  imageReport(o, po, M, d);
  splitRays(o, d);
  nb::list drop;
  for (nb::handle h : nb::borrow<nb::list>(d["windows_dropped"])) {
    nb::dict e = nb::borrow<nb::dict>(h);
    if (o.window_out[std::size_t(nb::cast<long>(e["window"]))] == 2)
      drop.append(e);
  }
  d["windows_dropped"] = drop;
  std::vector<std::int8_t> wo(o.window_out);
  d["window_out"] = arr<std::int8_t>(std::move(wo), {o.window_out.size()});
  nb::dict nc;
  nc["rows"] = long(M);
  nc["window_rows"] = long(
      std::count_if(o.row.begin(), o.row.end(), [](const pm::NetRow& r) { return r.window >= 0; }));
  nc["interior"] = o.interior;
  nc["selfloop"] = o.selfloop;
  nc["unresolved"] = o.unresolved;
  nc["nopatch"] = o.nopatch;
  nc["wt_resorted"] = o.wt_resorted;
  nc["map_moved"] = o.map_moved;
  nc["dropped"] = long(nb::len(drop));
  cnt["network"] = nc;
}

/// counters["margins"]: the smallest distance of each test that reads a float sum to its threshold
/// (NaN: no row or window takes it). lam2: |lambda_2 / h_min^2 - 1/3| over the status 4/5 rows;
/// map_half: |frac(d/L) - 1/2| over P10's image and map decisions on the P7 centroids; nv_wt: nv/Wt
/// of voxelForm's n test (threshold 1e-12) and nv_wt_log10: |log10(nv/Wt) + 12|; ovl_h: P8's G-OVL
/// verdict E <= nv - 2 h_max as |window_ovl_margin + 2 h_max| / h_max over the finite margins.
static void marginsPublic(const pm::NetworkRowsOut::Margins& m, const pm::RaysOut& ro,
                          double h_max, nb::dict& cnt) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto val = [&](double x) { return std::isinf(x) ? nan : x; };
  double ovl = std::numeric_limits<double>::infinity();
  for (const double mg : ro.margin)
    if (std::isfinite(mg))
      ovl = std::min(ovl, std::fabs(mg + 2.0 * h_max) / h_max);
  nb::dict d;
  d["lam2"] = val(m.lam2);
  d["map_half"] = val(m.half);
  d["nv_wt"] = val(m.nv_wt);
  d["nv_wt_log10"] = val(m.nv_wt_log);
  d["ovl_h"] = val(ovl);
  cnt["margins"] = d;
}

/// The staged P10's ids: P7's pores and merge (R), and the given windows' kinds and pre-merge ends.
static pm::NetworkIds stagedNetworkIds(const PatchesRun& R, const std::vector<std::int8_t>& wkind,
                                       const std::vector<std::int32_t>& wpre, std::size_t m) {
  pm::NetworkIds ids;
  ids.n_pre = long(R.X.size() / 3);
  ids.X = R.X;
  ids.anchor = R.anchor;
  ids.offset = R.offset;
  ids.merge.lab_map = R.lab_map;
  ids.merge.reps = R.reps;
  ids.cell_to_merged.assign(R.lab_map.begin(), R.lab_map.end());
  ids.win_kind = wkind;
  ids.win_pre = wpre;
  ids.win_merged.resize(2 * m);
  for (std::size_t i = 0; i < 2 * m; ++i)
    ids.win_merged[i] = std::int32_t(wpre[i] > 0 ? R.lab_map[std::size_t(wpre[i])] : 0);
  return ids;
}

/// Staged P10: P7 + P9 on the given merged labels (as _morse.patches), P8 on the
/// given window table, P10 on the given windows, contacts (pre-merge ids) and patch order.
static nb::dict network(nb::handle scene, nb::ndarray<float, nb::c_contig> sdf,
                        nb::ndarray<const int, nb::c_contig> labels,
                        const std::vector<double>& origin_zyx,
                        const std::vector<double>& spacing_zyx, nb::ndarray<double, nb::c_contig> u,
                        nb::ndarray<double, nb::c_contig> v, nb::ndarray<double, nb::c_contig> w,
                        nb::ndarray<double, nb::c_contig> p, nb::ndarray<double, nb::c_contig> ox,
                        nb::ndarray<double, nb::c_contig> oy, nb::ndarray<double, nb::c_contig> oz,
                        const std::vector<double>& grad_p_zyx, nb::handle keys, nb::handle nkey,
                        nb::handle X_xyz, nb::handle anchor_xyz, nb::handle offset_xyz,
                        nb::handle lab_map, nb::handle reps, nb::handle win_key,
                        nb::handle win_key_len, nb::handle win_kind, nb::handle win_pre,
                        nb::handle win_status, nb::handle xw_xyz, nb::handle n_xyz, nb::handle F,
                        nb::handle exM_xyz, nb::handle contacts, nb::handle contact_complete,
                        nb::handle contact_why, nb::handle max_ascent_step, int bins_per_axis,
                        double verlet_delta, const std::string& hypot, nb::handle ext) {
  PatchesRun R;
  patchesRun(R, scene, sdf, labels, origin_zyx, spacing_zyx, u, v, w, p, ox, oy, oz, grad_p_zyx,
             keys, nkey, X_xyz, anchor_xyz, offset_xyz, lab_map, reps, nb::none(), max_ascent_step,
             bins_per_axis, verlet_delta, hypot, false);
  const auto wk = flat<std::int64_t>(win_key, "int64");
  const auto wn = flat<std::int32_t>(win_key_len, "int32");
  const auto wkind = flat<std::int8_t>(win_kind, "int8"),
             wst = flat<std::int8_t>(win_status, "int8");
  const auto wpre = flat<std::int32_t>(win_pre, "int32");
  const auto vx = flat<double>(xw_xyz, "float64"), vn = flat<double>(n_xyz, "float64");
  const auto vF = flat<double>(F, "float64"), vM = flat<double>(exM_xyz, "float64");
  const auto ct = flat<std::int32_t>(contacts, "int32");
  const auto cc = flat<std::int8_t>(contact_complete, "int8"),
             cw = flat<std::int8_t>(contact_why, "int8");
  const std::size_t m = vF.size(), nc = cc.size();
  const auto vE = ext.is_none() ? std::vector<double>(2 * m, 0.0) : flat<double>(ext, "float64");
  if (vE.size() != 2 * m)
    throw std::runtime_error("_morse.network: ext must be (m, 2)");
  if (wn.size() != m || wkind.size() != m || wst.size() != m || wpre.size() != 2 * m ||
      vx.size() != 3 * m || vn.size() != 3 * m || vM.size() != 6 * m ||
      wk.size() != m * pm::kCertKeyCap * 4 || ct.size() != 2 * nc || cw.size() != nc)
    throw std::runtime_error(
        "_morse.network: the window table (m) and contact arrays (c) must agree");
  pm::NetworkIds ids = stagedNetworkIds(R, wkind, wpre, m);
  const std::vector<std::uint64_t> pk = packKeys(wk, wn);
  std::vector<pm::WindowRec> W(m);
  RayInputs in;
  in.xw.resize(3 * m);
  in.n.resize(3 * m);
  in.F.resize(m);
  in.test.resize(m);
  for (std::size_t i = 0; i < m; ++i) {
    pm::WindowRec& r = W[i];
    r.nkey = wn[i];
    for (int e = 0; e < wn[i]; ++e)
      r.key[e] = pk[i * pm::kCertKeyCap + std::size_t(e)];
    r.status = wst[i];
    r.attr = wkind[i] <= 1 ? 0 : (wkind[i] == 2 ? 1 : 2);
    r.F = vF[i];
    r.ext[0] = vE[2 * i];
    r.ext[1] = vE[2 * i + 1];
    for (int s = 0; s < 2; ++s) {
      const bool ok = std::isfinite(vM[6 * i + 3 * std::size_t(s)]);
      r.enkey[s] = ok ? 1 : -1;
      for (int a = 0; a < 3; ++a)
        r.exM[s][a] = vM[6 * i + 3 * std::size_t(s) + std::size_t(a)];
    }
    for (int a = 0; a < 3; ++a)
      r.xw[a] = vx[3 * i + std::size_t(a)], r.n[a] = vn[3 * i + std::size_t(a)];
    const bool kept = wkind[i] == 0;
    orientWindow(in, i, &vx[3 * i], &vn[3 * i], vF[i], kept ? ids.win_merged[2 * i] : 0,
                 kept ? ids.win_merged[2 * i + 1] : 0);
  }
  std::vector<pm::ContactRec> C(nc);
  for (std::size_t i = 0; i < nc; ++i) {
    C[i].P = ct[2 * i];
    C[i].Q = ct[2 * i + 1];
    C[i].complete = cc[i];
    C[i].why = cw[i];
  }
  std::vector<std::int64_t> anc(3 * m);
  std::vector<double> xoff(3 * m);
  pm::windowAnchor(in.xw.data(), long(m), R.gd, R.h, R.corner, R.t->L, anc.data(), xoff.data());
  const auto t8 = std::chrono::steady_clock::now();
  // P8 on a fresh query object, as _morse.rays (the query state left by P9's ascents moves features
  // by round-off: 1e-15 relative on A)
  const pm::SceneQueries q8(*R.t, params_of(bins_per_axis, verlet_delta));
  pm::RaysOut ro = q8.rays(in.xw.data(), in.n.data(), in.F.data(), in.test.data(), long(m), false);
  nb::dict cnt, secs;
  secs["rays"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t8).count();
  const auto t10 = std::chrono::steady_clock::now();
  pm::NetworkRowsOut o = runP10(R.po, ids, W, C, ro, in, xoff, anc, R.net, R.gd, R.h, R.corner,
                                R.t->L, R.t->h_min, R.t->h_max, R.lab.data());
  secs["p10"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t10).count();
  nb::dict d = raysDict(std::move(ro), in, xoff, R.t->h_max, false, cnt);
  networkPublic(std::move(o), R.po, W, R.h, d, cnt);
  patchesPublic(R.po, d);
  cnt["seconds"] = secs;
  d["counters"] = cnt;
  return d;
}

struct MorseResult {
  nb::dict d;
  std::vector<std::int32_t> merged;  ///< merged labels of the block (P7's labels=)
  // P8's inputs (run by the entry after P7): the scene, the window table oriented by merged ids
  std::unique_ptr<pm::SceneQueries> q;
  RayInputs rin;
  std::vector<double> xoff;  ///< (n_windows, 3) x_w - anchor cell centre
  std::vector<double> n_or;  ///< (n_windows, 3) D1p.5's orientation (R-M9 count)
  double h_max = 0;
  // P9's inputs: the P6 tables, the attribution parameters, the grid, the openness
  pm::NetworkIds ids;
  pm::AscentParams p;
  std::array<int, 3> gd{0, 0, 0};
  std::array<double, 3> h{0, 0, 0}, corner{0, 0, 0};
  std::vector<double> ox, oy, oz;
  // P10's inputs: P5's window table and contacts (replicated), the window anchors
  std::vector<pm::WindowRec> windows;
  std::vector<pm::ContactRec> contacts;
  std::vector<std::int64_t> wanc;
  std::array<double, 3> L{0, 0, 0};
  double h_min = 0;
};

/// P0-P6 on this rank's block (single rank: the whole grid). res_xyz the block's cells, gd_xyz the
/// global grid, bo_xyz the block offset; ox/oy/oz the block's openness (empty: every face open,
/// pnm's faceInit rule).
static MorseResult morseRun(const std::vector<float>& sdf, std::array<int, 3> res,
                            std::array<int, 3> gd, std::array<int, 3> bo,
                            const std::vector<double>& origin_zyx,
                            const std::vector<double>& spacing_zyx, std::vector<double> ox,
                            std::vector<double> oy, std::vector<double> oz, nb::handle scene,
                            nb::handle max_step, bool mpi) {
  using clk = std::chrono::steady_clock;
  auto sec = [](clk::time_point a) {
    return std::chrono::duration<double>(clk::now() - a).count();
  };
  const char* who = mpi ? "extract_network_flow_mpi" : "extract_network_flow";
  const std::array<double, 3> h{spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]};
  // E-M1: the box corner is origin_zyx (the centre of cell 0) minus half a cell
  const std::array<double, 3> corner{origin_zyx[2] - h[0] / 2, origin_zyx[1] - h[1] / 2,
                                     origin_zyx[0] - h[2] / 2};
  nb::dict cnt, secs;
  // P0 ingestion (M.1.1) and scene_sdf_mismatch (A1)
  auto t0 = clk::now();
  pm::LeafTable t;
  std::string err;
  try {
    nb::sequence sq = nb::borrow<nb::sequence>(scene);
    if (nb::len(sq) != 4)
      throw std::runtime_error(std::string(who) +
                               ": scene must be (node_ints, node_reals, instance_ints, "
                               "instance_reals)");
    t = pm::ingestScene(flat<int>(sq[0], "int32"), flat<double>(sq[1], "float64"),
                        flat<int>(sq[2], "int32"), flat<double>(sq[3], "float64"), gd, h, corner,
                        pm::kHypotCr);
  } catch (const std::exception& e) {
    err = e.what();
  }
  collective(mpi, err, who);
  auto qp = std::make_unique<pm::SceneQueries>(t);
  const pm::SceneQueries& q = *qp;
  pm::AscentParams p;
  bool spheres = true;
  for (int ty : t.typ)
    spheres = spheres && ty == 0;
  p.max_step =
      max_step.is_none() ? (spheres ? t.h_min / 8 : t.h_min / 32) : nb::cast<double>(max_step);
  const pm::Mismatch mm =
      q.sceneSdfMismatch(sdf.data(), res, {long(bo[0]), long(bo[1]), long(bo[2])}, h, corner, mpi);
  secs["scene"] = sec(t0);
  // P1-P3 partition, P4 completion
  t0 = clk::now();
  pm::PartitionOut part = q.partition(gd, h, corner, p, mpi);
  collective(mpi,
             part.block_origin != bo || part.block_size != res
                 ? std::string(who) + ": the partition's block is not this rank's mpi_block"
                 : std::string(),
             who);
  secs["partition"] = sec(t0);
  t0 = clk::now();
  const std::size_t nb_ = std::size_t(res[0]) * std::size_t(res[1]) * std::size_t(res[2]);
  std::vector<std::int32_t> pre(nb_, 0);
  for (long i = 0; i < part.n; ++i) {
    const std::int32_t v = part.lab[std::size_t(i)];
    if (v <= 0)
      continue;
    const std::int64_t f = part.flat[std::size_t(i)];
    const std::int64_t ix = f % gd[0], iy = (f / gd[0]) % gd[1],
                       iz = f / (std::int64_t(gd[0]) * gd[1]);
    pre[(std::size_t(iz - bo[2]) * std::size_t(res[1]) + std::size_t(iy - bo[1])) *
            std::size_t(res[0]) +
        std::size_t(ix - bo[0])] = v;
  }
  pm::CompleteStats cst;
  std::vector<std::int32_t> lab = pm::complete(sdf.data(), pre.data(), gd, h, mpi, &cst);
  secs["completion"] = sec(t0);
  // P5 windows
  t0 = clk::now();
  if (ox.empty())
    ox.assign(nb_, 1.0), oy.assign(nb_, 1.0), oz.assign(nb_, 1.0);
  pm::WindowsOut win = q.windows(lab.data(), ox.data(), oy.data(), oz.data(), gd, h, corner,
                                 part.keys.data(), part.key_n.data(), part.n_keys, p, mpi);
  secs["windows"] = sec(t0);
  // P6 final ids, E.1, merged labels by the device map
  t0 = clk::now();
  pm::NetworkIds ids = pm::networkIds(q, part, win, gd, h, corner);
  std::vector<std::int32_t> prel = pm::mapLabels(lab.data(), long(nb_), ids.cell_to_pre);
  std::vector<std::int32_t> merged = pm::mapLabels(lab.data(), long(nb_), ids.cell_to_merged);
  secs["merge"] = sec(t0);

  const std::size_t n = std::size_t(ids.n_pre), KC = pm::kCertKeyCap, nw = win.windows.size();
  const std::size_t nz = std::size_t(res[2]), ny = std::size_t(res[1]), nx = std::size_t(res[0]);
  nb::dict d;
  d["labels"] = arr<std::int32_t>(std::vector<std::int32_t>(merged), {nz, ny, nx});
  d["premerge_labels"] = arr<std::int32_t>(std::move(prel), {nz, ny, nx});
  d["scene_sdf_mismatch"] = mm.max;
  d["corner_zyx"] = arr<double>({corner[2], corner[1], corner[0]}, {3});
  d["spacing_zyx"] = arr<double>({h[2], h[1], h[0]}, {3});
  d["merge_rule"] = "elder";
  // pores (pre-merge tables; merged pore m is premerge id pore_rep[m-1])
  std::vector<std::int32_t> pk(n * KC * 4, -1);
  std::vector<std::int8_t> pkl(n);
  std::vector<double> X(3 * n), off(3 * n);
  std::vector<std::int64_t> anc(3 * n);
  for (std::size_t i = 0; i < n; ++i) {
    putKeys(pk, i, ids.keys.data() + i * KC, ids.key_n[i]);
    pkl[i] = std::int8_t(ids.key_n[i]);
    for (int a = 0; a < 3; ++a) {  // x-y-z -> z-y-x
      X[3 * i + std::size_t(a)] = ids.X[3 * i + std::size_t(2 - a)];
      off[3 * i + std::size_t(a)] = ids.offset[3 * i + std::size_t(2 - a)];
      anc[3 * i + std::size_t(a)] = ids.anchor[3 * i + std::size_t(2 - a)];
    }
  }
  d["premerge_keys"] = arr<std::int32_t>(std::move(pk), {n, KC, 4});
  d["premerge_keys_key_len"] = arr<std::int8_t>(std::move(pkl), {n});
  d["premerge_X_zyx"] = arr<double>(std::move(X), {n, 3});
  d["pore_R"] = arr<double>(std::vector<double>(ids.R), {n});
  d["pore_anchor_zyx"] = arr<std::int64_t>(std::move(anc), {n, 3});
  d["pore_offset_zyx"] = arr<double>(std::move(off), {n, 3});
  const std::size_t nm = ids.merge.reps.size(), nr = ids.merge.rows.size() / 5;
  d["lab_map"] = arr<std::int64_t>(std::vector<std::int64_t>(ids.merge.lab_map), {n + 1});
  d["pore_rep"] = arr<std::int64_t>(std::vector<std::int64_t>(ids.merge.reps), {nm});
  d["merge_rows"] = arr<double>(std::vector<double>(ids.merge.rows), {nr, 5});
  // windows (the P5 table with P6's ends and classes; positions in the key frame, z-y-x)
  {
    std::vector<std::int32_t> wk(nw * KC * 4, -1);
    std::vector<std::int8_t> wkl(nw), wst(nw), wat(nw);
    std::vector<double> wF(nw), wx(3 * nw), wn(3 * nw);
    for (std::size_t i = 0; i < nw; ++i) {
      const pm::WindowRec& w = win.windows[i];
      putKeys(wk, i, w.key, w.nkey);
      wkl[i] = std::int8_t(w.nkey);
      wst[i] = w.status;
      wat[i] = w.attr;
      wF[i] = w.F;
      for (int a = 0; a < 3; ++a) {
        wx[3 * i + std::size_t(a)] = w.xw[2 - a];
        wn[3 * i + std::size_t(a)] = w.n_or[2 - a];
      }
    }
    nb::dict wd;
    wd["key"] = arr<std::int32_t>(std::move(wk), {nw, KC, 4});
    wd["key_key_len"] = arr<std::int8_t>(std::move(wkl), {nw});
    wd["rins"] = arr<double>(std::move(wF), {nw});
    wd["xstar_zyx"] = arr<double>(std::move(wx), {nw, 3});
    wd["n_zyx"] = arr<double>(std::move(wn), {nw, 3});
    wd["status"] = arr<std::int8_t>(std::move(wst), {nw});
    wd["attr"] = arr<std::int8_t>(std::move(wat), {nw});
    wd["kind"] = arr<std::int8_t>(std::vector<std::int8_t>(ids.win_kind), {nw});
    wd["end_premerge"] = arr<std::int32_t>(std::vector<std::int32_t>(ids.win_pre), {nw, 2});
    wd["end_merged"] = arr<std::int32_t>(std::vector<std::int32_t>(ids.win_merged), {nw, 2});
    d["windows"] = wd;
  }
  // counters (global: per-rank values Allreduced)
  long inc = 0, over = 0, maxset = 0;
  for (const pm::ContactRec& c : win.contacts) {
    inc += c.complete ? 0 : 1;
    over += c.over;
    maxset = std::max(maxset, long(c.maxset));
  }
  nb::dict pc;
  pc["groups"] = allSum(part.groups, mpi);
  pc["solves"] = allSum(part.solves, mpi);
  pc["cap"] = allSum(part.cap, mpi);
  pc["verlet_builds"] = allSum(part.verlet_builds, mpi);
  pc["verlet_fallbacks"] = allSum(part.verlet_fallbacks, mpi);
  pc["max_active"] = allMax(part.max_active, mpi);
  pc["max_nS"] = allMax(part.max_nS, mpi);
  pc["keys"] = part.n_keys;
  cnt["partition"] = pc;
  nb::dict cc;
  cc["delta"] = cst.delta;
  cc["f_low"] = cst.f_low;
  cc["k_low"] = cst.k_low;
  cc["k_max"] = cst.k_max;
  cc["bands"] = cst.bands;
  cc["sweeps"] = cst.sweeps;
  cc["pending"] = cst.pending;
  cc["unlabelled"] = cst.unlabelled;
  cnt["completion"] = cc;
  cnt["faces"] = win.faces_total;
  cnt["contacts"] = long(win.contacts.size());
  cnt["contacts_incomplete"] = inc;
  cnt["oversize"] = over;
  cnt["maxset"] = maxset;
  cnt["windows"] = long(nw);
  nb::dict wa;
  wa["pair"] = long(nw) - ids.selfloop - ids.unattributed;
  wa["selfloop"] = ids.selfloop;
  wa["unresolved"] = ids.unattributed;
  cnt["window_attr"] = wa;
  cnt["windows_interior"] = ids.interior;
  cnt["window_max_active"] = allMax(win.max_active, mpi);
  cnt["window_verlet_fallbacks"] = allSum(win.verlet_fallbacks, mpi);
  cnt["premerge"] = ids.n_pre;
  cnt["premerge_window_only"] = ids.n_pre - ids.n_cell_keys;
  long wc = 0;
  for (const std::int8_t c : ids.has_cell)
    wc += c;
  cnt["premerge_with_cell"] = wc;
  cnt["mor1_miss"] = nb::cast(ids.mor1);
  cnt["merged"] = long(nm);
  cnt["dropped_cellless"] = nb::cast(ids.merge.dropped);
  nb::list ties;
  for (std::size_t i = 0; i < ids.merge.tie_window.size(); ++i) {
    nb::dict tdd;
    tdd["window"] = ids.merge.tie_window[i];
    tdd["margin"] = ids.merge.tie_margin[i];
    ties.append(tdd);
  }
  cnt["near_ties"] = ties;
  cnt["seconds"] = secs;
  d["counters"] = cnt;
  MorseResult mres{d, std::move(merged)};
  // P8 inputs: every window of the P5 table, tested iff a kept pair (P6 kind 0)
  mres.rin.xw.resize(3 * nw);
  mres.rin.n.resize(3 * nw);
  mres.rin.F.resize(nw);
  mres.rin.test.resize(nw);
  mres.n_or.resize(3 * nw);
  for (std::size_t i = 0; i < nw; ++i) {
    const pm::WindowRec& w = win.windows[i];
    const bool kept = ids.win_kind[i] == 0;
    orientWindow(mres.rin, i, w.xw, w.n, w.F, kept ? ids.win_merged[2 * i] : 0,
                 kept ? ids.win_merged[2 * i + 1] : 0);
    for (int a = 0; a < 3; ++a)
      mres.n_or[3 * i + std::size_t(a)] = w.n_or[a];
  }
  mres.xoff.resize(3 * nw);
  std::vector<std::int64_t> wanc(3 * nw);
  pm::windowAnchor(mres.rin.xw.data(), long(nw), gd, h, corner, t.L, wanc.data(), mres.xoff.data());
  mres.h_max = t.h_max;
  mres.h_min = t.h_min;
  mres.L = t.L;
  mres.wanc = std::move(wanc);
  mres.windows = win.windows;
  mres.contacts = win.contacts;
  mres.q = std::move(qp);
  mres.ids = std::move(ids);
  mres.p = p;
  mres.gd = gd;
  mres.h = h;
  mres.corner = corner;
  mres.ox = std::move(ox);
  mres.oy = std::move(oy);
  mres.oz = std::move(oz);
  return mres;
}

/// P11 (M.1.6) outputs under design/M_keys.md's names (D1p.9; x-y-z -> z-y-x) into d, and the
/// oracle's four counters (morse_net3 counters["moments"]) as a dict.
static nb::dict momentsPublic(pm::MomentsOut&& mo, nb::dict d) {
  const std::size_t n = mo.V.size();
  std::vector<double> cz(3 * n), xz(3 * n);
  for (std::size_t i = 0; i < n; ++i)
    for (int a = 0; a < 3; ++a) {
      cz[3 * i + std::size_t(a)] = mo.c[3 * i + std::size_t(2 - a)];
      xz[3 * i + std::size_t(a)] = mo.centroid[3 * i + std::size_t(2 - a)];
    }
  d["pore_fluid_volume"] = arr<double>(std::move(mo.V), {n});
  d["pore_fluid_centroid_offset_zyx"] = arr<double>(std::move(cz), {n, 3});
  d["pore_fluid_centroid_zyx"] = arr<double>(std::move(xz), {n, 3});
  d["pore_fluid_gyration_zyx"] = arr<double>(std::move(mo.G6), {n, 6});
  nb::dict c;
  c["whole_fluid"] = mo.whole_fluid;
  c["sampled_cells"] = mo.sampled_cells;
  c["subpoint_ascents"] = mo.subpoint_ascents;
  c["subpoint_unresolved"] = mo.subpoint_unresolved;
  return c;
}

/// morsePublic's P8 R-M9 count (counters["rays"]["n_or_flip"]).
static long nOrFlips(const MorseResult& mr, std::size_t nw) {
  long flip = 0;  // R-M9: tested windows whose D1p.5 n_or sign differs from the ray normal's
  for (std::size_t i = 0; i < nw; ++i) {
    if (!mr.rin.test[i])
      continue;
    double dt = 0;
    for (int a = 0; a < 3; ++a)
      dt += mr.n_or[3 * i + std::size_t(a)] * mr.rin.n[3 * i + std::size_t(a)];
    flip += dt < 0 ? 1 : 0;
  }
  return flip;
}

#ifdef PECLET_PNM_MPI
/// P10's G-TWIN label query under MPI (S4): the owner of each point's cell gives its block's
/// merged label, the others -1, one MPI_Allreduce(max) per batch.
static void mergedLabelQuery(std::function<std::vector<long>(const std::vector<long>&)>& lq,
                             MorseResult& mr, std::array<int, 3> res, std::array<int, 3> bo) {
  lq = [&mr, res, bo](const std::vector<long>& gid) {
    std::vector<long> lab(gid.size(), -1), g(gid.size());
    const long gx = mr.gd[0], gy = mr.gd[1];
    for (std::size_t j = 0; j < gid.size(); ++j) {
      const long x = gid[j] % gx - bo[0], y = (gid[j] / gx) % gy - bo[1],
                 z = gid[j] / (gx * gy) - bo[2];
      if (x >= 0 && y >= 0 && z >= 0 && x < res[0] && y < res[1] && z < res[2])
        lab[j] = long(mr.merged[std::size_t(x + long(res[0]) * (y + long(res[1]) * z))]);
    }
    MPI_Allreduce(lab.data(), g.data(), int(lab.size()), MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    return g;
  };
}
#endif

/// counters["film_tie_partial"] (this rank's owned faces): the film-tie faces of which some but not
/// all labels of S_f are a patch (0 < #slots < m), whose q/m and w0/m throatFlux drops for each
/// label without one. Read off P7's face table: one row per (face, label with a slot), the rows of
/// a face consecutive, each carrying m = |S_f|.
static long filmTiePartial(const std::vector<std::int64_t>& fid,
                           const std::vector<std::int8_t>& mult) {
  long n = 0;
  for (std::size_t r = 0; r < fid.size();) {
    std::size_t e = r + 1;
    while (e < fid.size() && fid[e] == fid[r])
      ++e;
    n += long(e - r) < long(mult[r]) ? 1 : 0;
    r = e;
  }
  return n;
}

/// The public entry's morse branch (M.4.1): P0-P6 (morseRun), then P7 = the existing labels=
/// body on the merged labels; P7's outputs are returned under "pnm_" + their name (the study
/// map's names for pnm's per-patch outputs). global_shape_zyx set: the MPI entry.
static nb::dict morsePublic(
    nb::ndarray<float, nb::c_contig> sdf, std::optional<std::vector<int>> global_shape_zyx,
    const std::vector<double>& origin_zyx, const std::vector<double>& spacing_zyx,
    nb::ndarray<double, nb::c_contig> u, nb::ndarray<double, nb::c_contig> v,
    nb::ndarray<double, nb::c_contig> w, nb::ndarray<double, nb::c_contig> p,
    std::optional<nb::ndarray<double, nb::c_contig>> ox,
    std::optional<nb::ndarray<double, nb::c_contig>> oy,
    std::optional<nb::ndarray<double, nb::c_contig>> oz, const std::vector<double>& grad_p_zyx,
    nb::handle scene, nb::handle max_step) {
  const bool mpi = bool(global_shape_zyx);
  const char* who = mpi ? "extract_network_flow_mpi" : "extract_network_flow";
  std::string err;
  if (origin_zyx.size() != 3 || spacing_zyx.size() != 3 || grad_p_zyx.size() != 3 ||
      (mpi && global_shape_zyx->size() != 3))
    err = std::string(who) +
          ": origin_zyx, spacing_zyx, grad_p_zyx (and global_shape_zyx) need 3 entries";
  collective(mpi, err, who);
  std::array<int, 3> res;
  auto sv = to_sdf(sdf, res);
  std::array<int, 3> gd = res, bo{0, 0, 0};
  if ((bool)ox != (bool)oy || (bool)ox != (bool)oz)
    err = "pass all three openness arrays (ox,oy,oz) or none";
#ifdef PECLET_PNM_MPI
  if (mpi) {
    gd = {(*global_shape_zyx)[2], (*global_shape_zyx)[1], (*global_shape_zyx)[0]};
    std::array<int, 3> bs{};
    pnm::mpi_block_of(gd, MPI_COMM_WORLD, bo, bs);
    if (res != bs && err.empty())
      err = "sdf_local shape does not match this rank's mpi_block";
  }
#endif
  collective(mpi, err, who);
  auto fld = [&](const std::optional<nb::ndarray<double, nb::c_contig>>& o, const char* nm) {
    return o ? to_field(*o, res, nm) : std::vector<double>{};
  };
  MorseResult mr = morseRun(sv, res, gd, bo, origin_zyx, spacing_zyx, fld(ox, "ox"), fld(oy, "oy"),
                            fld(oz, "oz"), scene, max_step, mpi);
  // P7: the existing labels= body, unchanged, on the merged labels
  const auto t0 = std::chrono::steady_clock::now();
  std::array<float, 3> org{(float)origin_zyx[2], (float)origin_zyx[1], (float)origin_zyx[0]};
  std::array<float, 3> spc{(float)spacing_zyx[2], (float)spacing_zyx[1], (float)spacing_zyx[0]};
  std::array<double, 3> gp{grad_p_zyx[2], grad_p_zyx[1], grad_p_zyx[0]};
  pnm::NetworkFlow net;
#ifdef PECLET_PNM_MPI
  if (mpi)
    net = pnm::extract_network_flow_mpi(sv, gd, org, spc, to_field(u, res, "u"),
                                        to_field(v, res, "v"), to_field(w, res, "w"),
                                        to_field(p, res, "p"), fld(ox, "ox"), fld(oy, "oy"),
                                        fld(oz, "oz"), gp, MPI_COMM_WORLD, &mr.merged, true);
  else
#endif
    net = pnm::extract_network_flow_k(
        sv, res, org, spc, to_field(u, res, "u"), to_field(v, res, "v"), to_field(w, res, "w"),
        to_field(p, res, "p"), fld(ox, "ox"), fld(oy, "oy"), fld(oz, "oz"), gp, &mr.merged, true);
  // R1's face table feeds P9; it is not a public output (stripped before the pnm_ prefixing)
  std::vector<std::int64_t> face_fid = std::move(net.face_fid);
  const std::vector<std::int32_t> face_slot(net.face_patch.begin(), net.face_patch.end());
  std::vector<std::int8_t> face_mult = std::move(net.face_mult);
  const long n_patches = long(net.throats.size());
  net.has_face_table = false;
  net.face_fid.clear();
  net.face_patch.clear();
  net.face_mult.clear();
  pnm::NetworkFlow n7;  // P10 reads P7's per-patch sums (slot order)
  n7.throat_flow = net.throat_flow;
  n7.throat_pressure_work_flux = net.throat_pressure_work_flux;
  n7.throat_kinetic_energy_flux = net.throat_kinetic_energy_flux;
  n7.throat_area = net.throat_area;
  n7.throat_flux_moment_zyx = net.throat_flux_moment_zyx;
  n7.throat_centroid_zyx = net.throat_centroid_zyx;
  nb::dict nd = network_flow_dict(std::move(net));
  for (auto [k, val] : nd)
    mr.d[("pnm_" + nb::cast<std::string>(k)).c_str()] = val;
  nb::dict cnt = nb::borrow<nb::dict>(mr.d["counters"]);
  cnt["film_tie_partial"] = allSum(filmTiePartial(face_fid, face_mult), mpi);
  nb::dict secs = nb::borrow<nb::dict>(cnt["seconds"]);
  secs["p7"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // P8 (M.1.6): rays, features, cap, G-OVL per window of the P5 table (window index order)
  const auto t8 = std::chrono::steady_clock::now();
  const std::size_t nw = mr.rin.F.size();
  pm::RaysOut ro = mr.q->rays(mr.rin.xw.data(), mr.rin.n.data(), mr.rin.F.data(),
                              mr.rin.test.data(), long(nw), mpi);
  long flip = nOrFlips(mr, nw);
  nb::dict rd = raysDict(pm::RaysOut(ro), mr.rin, mr.xoff, mr.h_max, false, cnt);
  nb::borrow<nb::dict>(cnt["rays"])["n_or_flip"] = flip;
  for (auto [k, val] : rd)
    mr.d[k] = val;
  secs["rays"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t8).count();
  // P9 (M.1.6, L.2.1): patch top faces, net voxel geometry, images and arm shifts
  const auto t9 = std::chrono::steady_clock::now();
  pm::PatchesOut po;
  {
    const pm::NetworkIds& ids = mr.ids;
    pm::PatchTables tb;
    tb.n_pre = ids.n_pre;
    tb.n_merged = long(ids.merge.reps.size());
    tb.keys = ids.keys.data();
    tb.key_n = ids.key_n.data();
    tb.X = ids.X.data();
    tb.anchor = ids.anchor.data();
    tb.offset = ids.offset.data();
    tb.lab_map = ids.merge.lab_map.data();
    tb.reps = ids.merge.reps.data();
    po = mr.q->patches(sv.data(), mr.merged.data(), mr.ox.data(), mr.oy.data(), mr.oz.data(), mr.gd,
                       mr.h, mr.corner, n_patches, face_fid.data(), face_slot.data(),
                       face_mult.data(), long(face_fid.size()), tb, mr.p, mpi);
    patchesPublic(po, mr.d);
    long nfb = 0;
    for (const pm::PatchRec& r : po.patch)
      nfb += r.why ? 1 : 0;
    nb::dict pc;
    pc["patches"] = long(po.patch.size());
    pc["faces"] = po.faces;
    pc["ascents"] = allSum(po.ascents, mpi);
    pc["ident_solves"] = allSum(po.ident_solves, mpi);
    pc["verlet_fallbacks"] = allSum(po.verlet_fallbacks, mpi);
    pc["max_active"] = allMax(long(po.max_active), mpi);
    pc["fallback"] = nfb;
    cnt["patches"] = pc;
  }
  secs["p9"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t9).count();
  // P10 (M.1.6): rows, statuses, images, arms, legs, the map's sums (host, replicated); G-TWIN
  // reads the label grid on a single rank, and under MPI by S4's point query: the owner of each
  // point's cell gives its block's merged label, the others -1, one MPI_Allreduce(max) per batch
  const auto t10 = std::chrono::steady_clock::now();
  std::function<std::vector<long>(const std::vector<long>&)> lq;
#ifdef PECLET_PNM_MPI
  if (mpi)
    mergedLabelQuery(lq, mr, res, bo);
#endif
  pm::NetworkRowsOut no =
      runP10(po, mr.ids, mr.windows, mr.contacts, ro, mr.rin, mr.xoff, mr.wanc, n7, mr.gd, mr.h,
             mr.corner, mr.L, mr.h_min, mr.h_max, mpi ? nullptr : mr.merged.data(), std::move(lq));
  marginsPublic(no.margins, ro, mr.h_max, cnt);
  networkPublic(std::move(no), po, mr.windows, mr.h, mr.d, cnt);
  secs["p10"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t10).count();
  // P11: sub-voxel moments about X_p = premerge_X[pore_rep - 1]
  const auto t11 = std::chrono::steady_clock::now();
  {
    const pm::NetworkIds& ids = mr.ids;
    const std::size_t nmg = ids.merge.reps.size();
    std::vector<double> xp(3 * nmg);
    for (std::size_t i = 0; i < nmg; ++i)
      for (int a = 0; a < 3; ++a)
        xp[3 * i + std::size_t(a)] = ids.X[3 * std::size_t(ids.merge.reps[i] - 1) + std::size_t(a)];
    pm::MomentTables tb;
    tb.n_pre = ids.n_pre;
    tb.n_merged = long(nmg);
    tb.keys = ids.keys.data();
    tb.key_n = ids.key_n.data();
    tb.lab_map = ids.merge.lab_map.data();
    tb.Xp = xp.data();
    pm::MomentsOut mo = mr.q->moments(mr.merged.data(), long(mr.merged.size()), mr.gd, mr.h,
                                      mr.corner, tb, mr.p, mpi);
    cnt["moments"] = momentsPublic(std::move(mo), mr.d);
  }
  secs["p11"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t11).count();
  return mr.d;
}
