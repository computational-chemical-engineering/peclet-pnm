#ifndef PECLET_PNM_MORSE_STAGES_NETWORK_HPP
#define PECLET_PNM_MORSE_STAGES_NETWORK_HPP
/// Morse stages, P10: networkRows and its phases (the window table, patch groups and
/// their voxel geometry, window and pair rows, G-TWIN, labels, the per-pore row counts).
/// Included in place by stages.cpp at file scope; opens namespace pnm::morse itself.

namespace pnm::morse {
namespace {

/// Eigenvalues of a symmetric 3x3 (row-major) by cyclic Jacobi, descending (numpy eigvalsh order
/// reversed). Converges to round-off of the largest eigenvalue.
void eigSym3(const double* M, double* lam) {
  double a[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      a[i][j] = 0.5 * (M[3 * i + j] + M[3 * j + i]);
  for (int sweep = 0; sweep < 64; ++sweep) {
    const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off == 0.0)
      break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (a[p][q] == 0.0)
          continue;
        const double th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {  // A <- J^T A J
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        a[p][q] = a[q][p] = 0.0;
      }
  }
  lam[0] = a[0][0];
  lam[1] = a[1][1];
  lam[2] = a[2][2];
  std::sort(lam, lam + 3, [](double x, double y) { return x > y; });
}

double nrmP10(const double* v) {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

/// |x - floor(x) - 1/2|: how far a round-to-nearest of x is from its tie (counters["margins"]).
double halfGap(double x) {
  return std::fabs(x - std::floor(x) - 0.5);
}

/// Folds the half-gaps of mi(v)'s three quotients v[a] / L[a] into gap (a read beside mi).
void imageGap(const double* v, const double* L, double& gap) {
  for (int a = 0; a < 3; ++a)
    gap = std::min(gap, halfGap(v[a] / L[a]));
}

}  // namespace

std::vector<std::int64_t> patchOrder(const PatchesOut& po) {
  const std::size_t P = po.patch.size();
  std::vector<std::int64_t> o(P);
  for (std::size_t k = 0; k < P; ++k)
    o[k] = std::int64_t(k);
  std::sort(o.begin(), o.end(), [&](std::int64_t x, std::int64_t y) {
    return po.patch[std::size_t(x)].root < po.patch[std::size_t(y)].root;
  });
  for (std::size_t j = 0; j < P; ++j)
    if (po.patch[std::size_t(o[j])].root < 0 ||
        (j > 0 && po.patch[std::size_t(o[j])].root == po.patch[std::size_t(o[j - 1])].root))
      throw std::runtime_error("morse patchOrder: patch " + std::to_string(o[j]) +
                               " has a missing or repeated root (T1)");
  return o;
}

/// The window table WT (kept pair windows, in key order) with each kept window's image wk and side,
/// and the G-WRAP (ii) wraps of the self-loop and interior windows.
static void windowTable(std::size_t nW, const std::vector<WindowRec>& WR, const NetworkIds& ids,
                        const std::vector<std::int64_t>& lab_map, double Lb, const auto& lift,
                        const auto& Xs, NetworkRowsOut& o, std::vector<long>& WT,
                        std::vector<int>& sideA) {
  auto img = [&](const double* d, std::int64_t* k) {
    for (int a = 0; a < 3; ++a)
      k[a] = std::int64_t(std::nearbyint(d[a] / Lb));
  };
  for (std::size_t i = 0; i < nW; ++i) {
    const WindowRec& w = WR[i];
    const std::int8_t kind = ids.win_kind[i];
    const std::int32_t pre0 = ids.win_pre[2 * i], pre1 = ids.win_pre[2 * i + 1];
    if (kind == 2 || kind == 3) {
      o.selfloop += kind == 2;
      o.unresolved += kind == 3;
      if (kind == 2) {
        if (w.enkey[0] < 0 || w.enkey[1] < 0 || pre0 == 0) {
          o.untracked.push_back({long(i), 1, -1, {0, 0, 0}});
        } else {
          const long p = long(lab_map[std::size_t(pre0)]);
          double u0[3], u1[3], d[3];
          lift(w, 0, pre0, p, u0);
          lift(w, 1, pre1, p, u1);
          for (int a = 0; a < 3; ++a)
            d[a] = u1[a] - u0[a];
          NetworkRowsOut::Wrap e{long(i), 1, p, {0, 0, 0}};
          img(d, e.k);
          if (e.k[0] || e.k[1] || e.k[2])
            o.wrap2.push_back(e);
        }
      }
      continue;
    }
    if (kind == 1) {
      ++o.interior;
      if (w.enkey[0] < 0 || w.enkey[1] < 0) {
        o.untracked.push_back({long(i), 0, -1, {0, 0, 0}});
      } else {
        const long p = ids.win_merged[2 * i];
        double u0[3], u1[3], d[3];
        lift(w, 0, pre0, p, u0);
        lift(w, 1, pre1, p, u1);
        for (int a = 0; a < 3; ++a)
          d[a] = u1[a] - u0[a];
        NetworkRowsOut::Wrap e{long(i), 0, p, {0, 0, 0}};
        img(d, e.k);
        if (e.k[0] || e.k[1] || e.k[2])
          o.wrap2.push_back(e);
      }
      continue;
    }
    const long a = ids.win_merged[2 * i], b = ids.win_merged[2 * i + 1];
    const int sA = a < b ? 0 : 1, sB = 1 - sA;
    const long A = std::min(a, b), B = std::max(a, b);
    const std::int32_t pre[2] = {pre0, pre1};
    double uA[3], uB[3], dW[3];
    lift(w, sA, pre[sA], A, uA);
    lift(w, sB, pre[sB], B, uB);
    double kr = 0.0;
    for (int c = 0; c < 3; ++c) {
      dW[c] = uB[c] - uA[c] - (Xs(B, c) - Xs(A, c));
      kr = std::max(kr, std::fabs(dW[c] / Lb - std::nearbyint(dW[c] / Lb)));
    }
    img(dW, &o.wk[3 * i]);
    o.wkres[i] = kr;
    sideA[i] = sA;
    WT.push_back(long(i));
  }
  {
    auto keyLess = [&](long x, long y) {
      const WindowRec &u = WR[std::size_t(x)], &v = WR[std::size_t(y)];
      return std::lexicographical_compare(u.key, u.key + u.nkey, v.key, v.key + v.nkey);
    };
    if (!std::is_sorted(WT.begin(), WT.end(), keyLess)) {
      std::stable_sort(WT.begin(), WT.end(), keyLess);
      o.wt_resorted = 1;
    }
  }
}

/// Each patch (scene order) to the nearest kept window of its own image (L.2.2), else to the voxel
/// row of its (A, B, k); X.4 records a patch whose nearest window is of another image.
static void patchWindows(std::size_t nP, const NetworkInputs& in, const std::vector<PatchRec>& PR,
                         const std::map<std::pair<long, long>, std::vector<long>>& byp,
                         const double* Lv, const auto& base, NetworkRowsOut& o,
                         std::map<long, std::vector<long>>& thw,
                         std::map<std::array<std::int64_t, 5>, std::vector<long>>& thv) {
  auto kEq = [&](long i, const std::int64_t* k) {
    return o.wk[3 * i] == k[0] && o.wk[3 * i + 1] == k[1] && o.wk[3 * i + 2] == k[2];
  };
  auto torusMin = [&](const double* d) {
    double best = std::numeric_limits<double>::infinity();
    for (int kx = -1; kx <= 1; ++kx)
      for (int ky = -1; ky <= 1; ++ky)
        for (int kz = -1; kz <= 1; ++kz) {
          const double v[3] = {d[0] + kx * Lv[0], d[1] + ky * Lv[1], d[2] + kz * Lv[2]};
          best = std::min(best, nrmP10(v));
        }
    return best;
  };
  for (std::size_t j = 0; j < nP; ++j) {
    const std::size_t k = in.porder ? std::size_t(in.porder[j]) : j;
    const PatchRec& r = PR[k];
    double sf[3];
    for (int a = 0; a < 3; ++a)
      sf[a] = base(r.top_anc, a) + (a == r.top_d ? 0.5 * in.h[std::size_t(a)] : 0.0);
    const auto it = byp.find({long(r.a), long(r.b)});
    long bestAny = -1, best = -1;
    double dAny = 0, dBest = 0;
    if (it != byp.end())
      for (const long i : it->second) {
        double d[3];
        for (int a = 0; a < 3; ++a)
          d[a] = sf[a] - in.xw[3 * i + a];
        const double t = torusMin(d);
        if (bestAny < 0 || t < dAny) {
          dAny = t;
          bestAny = i;
        }  // ties: lowest window index
        if (kEq(i, r.k) && (best < 0 || t < dBest)) {
          dBest = t;
          best = i;
        }
      }
    if (bestAny >= 0 && !kEq(bestAny, r.k))
      o.x4_ne.push_back({long(k), bestAny});
    if (best >= 0)
      thw[best].push_back(long(k));
    else
      thv[{r.a, r.b, r.k[0], r.k[1], r.k[2]}].push_back(long(k));
  }
}

/// The scene contacts per merged pair (G.4.3), between two distinct merged pores.
static void contactMembers(
    const NetworkInputs& in, const NetworkIds& ids,
    std::map<std::pair<long, long>, std::vector<const ContactRec*>>& members) {
  for (const ContactRec& c : *in.contacts) {
    const long a = ids.cell_to_merged[std::size_t(c.P)], b = ids.cell_to_merged[std::size_t(c.Q)];
    if (a != b)
      members[{std::min(a, b), std::max(a, b)}].push_back(&c);
  }
}

/// The P7 slot midx of each scene patch (the j-th patch of a pair in scene order takes the pair's
/// j-th slot), map_moved and map_slot.
static void patchSlots(std::size_t nP, const NetworkInputs& in, const std::vector<PatchRec>& PR,
                       NetworkRowsOut& o, std::vector<std::size_t>& midx) {
  std::map<std::pair<long, long>, std::vector<std::size_t>> bySlot, byScene;
  for (std::size_t k = 0; k < nP; ++k)
    bySlot[{long(PR[k].a), long(PR[k].b)}].push_back(k);
  for (std::size_t j = 0; j < nP; ++j) {
    const std::size_t k = in.porder ? std::size_t(in.porder[j]) : j;
    byScene[{long(PR[k].a), long(PR[k].b)}].push_back(k);
  }
  for (const auto& [pr, sc] : byScene)
    for (std::size_t j = 0; j < sc.size(); ++j)
      midx[sc[j]] = bySlot[pr][j];
  for (std::size_t k = 0; k < nP; ++k)
    o.map_moved += midx[k] != k ? 1 : 0;
  o.map_slot.assign(midx.begin(), midx.end());
}

/// A window row without patches: its G-TWIN record, with the two label points queued in twq when
/// labels are available.
static void windowTwin(std::size_t i, long Ag, long Bg, const NetworkInputs& in, const double* Lv,
                       std::vector<std::array<long, 5>>& twq, NetworkRowsOut& o) {
  ++o.nopatch;
  std::int8_t cov = -1;
  if (in.labels || in.labelQuery) {
    auto gidAt = [&](double sgn) {
      long g = 0, stride = 1;
      for (int a = 0; a < 3; ++a) {
        const double x =
            in.xw[3 * i + std::size_t(a)] + sgn * 2.0 * in.h_max * in.n[3 * i + std::size_t(a)];
        double m = std::fmod(x - in.corner[std::size_t(a)], Lv[a]);
        if (m < 0)
          m += Lv[a];
        const long N = in.cells[std::size_t(a)];
        const long c = pyModL(long(std::floor(m / in.h[std::size_t(a)])), N);
        g += c * stride;
        stride *= N;
      }
      return g;
    };
    // S4: the labels at the two points are read after the rows (one batch for every G-TWIN query)
    twq.push_back({gidAt(-1.0), gidAt(1.0), long(Ag), long(Bg), long(o.twin.size())});
    cov = 0;
  }
  o.twin.push_back({long(i), long(o.row.size()), cov});
}

/// The row's voxel-group area, inscribed radius and lambda_2 of its second moment (NaN without
/// patches).
static void voxelStats(const std::vector<long>& ks, const double* mom, double Wt, double vmax,
                       const NetworkInputs& in, NetRow& row) {
  if (!ks.empty()) {
    double M[9], lam[3];
    for (int a = 0; a < 9; ++a)
      M[a] = mom[a] / Wt;
    eigSym3(M, lam);
    row.vox_area = Wt;
    row.vox_rins = vmax;
    row.lam2 = lam[1] / (in.h_min * in.h_min);
  } else {
    row.vox_area = 0.0;
    row.vox_rins = row.lam2 = std::numeric_limits<double>::quiet_NaN();
  }
}

/// The row's leg-closure residual res (legs against X_B - X_A + L k) and the running maximum
/// th_res.
static void rowResidual(long Ag, long Bg, const std::int64_t* kg, double Lb, const auto& Xs,
                        NetRow& row, NetworkRowsOut& o) {
  double rs = 0;
  for (int a = 0; a < 3; ++a)
    rs = std::max(rs, std::fabs(row.legs[0][a] - row.legs[1][a] - (Xs(Bg, a) - Xs(Ag, a)) -
                                Lb * double(kg[a])));
  row.res = rs / Lb;
  if (row.res > o.th_res) {
    o.th_res = row.res;
    o.th_res_row = long(o.row.size());
  }
}

/// v3_map2.labels of a row: q, W, K, A^vox, c^vox, M1 in ascending patch index (x-y-z). gap takes
/// the half-gaps of every image and map decision on the P7 centroids (read beside each decision).
static void rowLabels(const std::vector<long>& ks, long Ag, const std::vector<std::size_t>& midx,
                      const NetworkInputs& in, const std::vector<PatchRec>& PR, double Lb,
                      const auto& Xs, const auto& mi, NetRow& row, double& gap) {
  const double* Lv = in.L.data();
  if (ks.empty()) {
    for (int a = 0; a < 3; ++a)
      row.cvox[a] = Xs(Ag, a) + row.legs[0][a];  // c_t (label-inert)
  } else {
    const std::size_t f = midx[std::size_t(ks[0])];
    auto cz = [&](std::size_t k, int a) { return in.cen_zyx[3 * k + std::size_t(2 - a)]; };
    double ref[3], sAr[3] = {0, 0, 0}, lAgm[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a)
      ref[a] = cz(f, a);
    std::vector<std::array<double, 3>> lA(ks.size());
    bool I1 = false, I2 = false, C3 = false;
    double rA0[3];
    for (std::size_t j = 0; j < ks.size(); ++j) {
      const std::size_t s7 = std::size_t(ks[j]), k = midx[s7];  // s7 the scene patch, k its P7 slot
      row.q += in.q[k];
      row.Wf += in.W[k];
      row.K += in.K[k];
      row.Avox += in.area[k];
      double v[3], t[3];
      for (int a = 0; a < 3; ++a)
        v[a] = cz(k, a) - ref[a];
      mi(v, t);
      imageGap(v, Lv, gap);
      for (int a = 0; a < 3; ++a)
        sAr[a] += in.area[k] * t[a];
      for (int a = 0; a < 3; ++a)
        v[a] = cz(k, a) - Xs(Ag, a);
      mi(v, lA[j].data());
      imageGap(v, Lv, gap);
      for (int a = 0; a < 3; ++a) {
        const double rA = std::nearbyint((cz(k, a) - Xs(Ag, a)) / Lb);
        if (j == 0)
          rA0[a] = rA;
        I2 |= std::nearbyint((cz(k, a) - ref[a]) / Lb) != rA - rA0[a];
        gap = std::min(
            {gap, halfGap((cz(k, a) - Xs(Ag, a)) / Lb), halfGap((cz(k, a) - ref[a]) / Lb)});
        if (PR[s7].delta[0][a] || PR[s7].delta[1][a])
          I1 = true;
      }
      const bool sh = I1 && (PR[s7].delta[0][0] || PR[s7].delta[0][1] || PR[s7].delta[0][2] ||
                             PR[s7].delta[1][0] || PR[s7].delta[1][1] || PR[s7].delta[1][2]);
      if (sh)
        for (int a = 0; a < 3; ++a)
          lA[j][std::size_t(a)] += Lb * double(PR[s7].delta[0][a]);
      for (int a = 0; a < 3; ++a)
        lAgm[a] += in.area[k] * lA[j][std::size_t(a)];
    }
    for (int a = 0; a < 3; ++a) {
      row.cvox[a] = ref[a] + sAr[a] / row.Avox;
      lAgm[a] /= row.Avox;
    }
    for (std::size_t j = 0; j < ks.size(); ++j)
      for (int a = 0; a < 3; ++a) {
        C3 |= !(std::fabs(lA[j][std::size_t(a)] - lAgm[a]) < 0.5 * Lb);
        gap = std::min(gap, std::fabs(std::fabs(lA[j][std::size_t(a)] - lAgm[a]) / Lb - 0.5));
      }
    row.map_fails = std::int8_t((I1 ? 1 : 0) | (I2 ? 2 : 0) | (C3 ? 4 : 0));
    if (row.map_fails)
      for (int a = 0; a < 3; ++a)
        row.cvox[a] = ref[a] + (lAgm[a] - lA[0][std::size_t(a)]);
    for (std::size_t j = 0; j < ks.size(); ++j) {
      const std::size_t k = midx[std::size_t(ks[j])];
      double v[3], t[3];
      for (int a = 0; a < 3; ++a)
        v[a] = cz(k, a) - row.cvox[a];
      mi(v, t);
      imageGap(v, Lv, gap);
      for (int a = 0; a < 3; ++a)
        row.M1[a] += in.M1_zyx[3 * k + std::size_t(2 - a)] +
                     in.q[k] * (row.map_fails ? lA[j][std::size_t(a)] - lAgm[a] : t[a]);
    }
  }
}

/// G-TWIN `covered` (S4) of the queued twin points: direct label reads, or one batched point query.
static void twinCovered(const NetworkInputs& in, const std::vector<std::array<long, 5>>& twq,
                        NetworkRowsOut& o) {
  if (!twq.empty()) {  // G-TWIN `covered` (S4): direct reads, or the batched point query under MPI
    std::vector<long> gid(2 * twq.size()), lab(2 * twq.size());
    for (std::size_t j = 0; j < twq.size(); ++j) {
      gid[2 * j] = twq[j][0];
      gid[2 * j + 1] = twq[j][1];
    }
    if (in.labels)
      for (std::size_t j = 0; j < gid.size(); ++j)
        lab[j] = long(in.labels[gid[j]]);
    else
      lab = in.labelQuery(gid);
    for (std::size_t j = 0; j < twq.size(); ++j)
      o.twin[std::size_t(twq[j][4])].covered =
          std::int8_t(lab[2 * j] == twq[j][2] && lab[2 * j + 1] == twq[j][3]);
  }
}

/// The merged pores' positions X (v3_map2.geometry), the nonwindow rows of window pairs and the row
/// counts kp per merged pore (v3_map2.features: WINDOW = statuses 0, 1, 3).
static void poreXAndKp(std::size_t nM,
                       const std::map<std::pair<long, long>, std::vector<long>>& byp,
                       const auto& Xs, NetworkRowsOut& o) {
  o.X.resize(3 * nM);  // v3_map2.geometry: corner + (anchor[rep] + 1/2) spacing + offset[rep]
  for (std::size_t q = 0; q < nM; ++q)
    for (int a = 0; a < 3; ++a)
      o.X[3 * q + std::size_t(a)] = Xs(long(q + 1), a);
  o.kp_window.assign(nM, 0);
  o.kp_all.assign(nM, 0);
  for (std::size_t r = 0; r < o.row.size(); ++r) {
    const NetRow& R = o.row[r];
    if (R.window < 0 && byp.count({R.A, R.B}))
      o.nonwin_new.push_back(long(r));
    const bool win = R.status == 0 || R.status == 1 || R.status == 3;
    for (const long p : {R.A, R.B}) {
      ++o.kp_all[std::size_t(p - 1)];
      if (win)
        ++o.kp_window[std::size_t(p - 1)];
    }
  }
}

/// The net voxel geometry of a row's patch group (networkRows): area Wt, centroid cvox (relative to
/// the anchor a0 of the group's first patch), area vector, second moment, inscribed radius; the
/// selected legs of a group that fails a frame check (L.2.3 + L.8); the centroid cw in the world
/// frame.
struct VoxelGroup {
  double Wt = 0, cvox[3] = {0, 0, 0}, avec[3] = {0, 0, 0}, mom[9] = {0}, vmax = 0;
  const std::int64_t* a0 = nullptr;
  bool sel = false;
  double legsSel[2][3];
  double cw[3];
};

/// L.2.3 + L.8: the group frame checks I1, I2, C3 of a row's patch group as row.fails; a failing
/// group takes its centroid, second moment and legs in the frame of the area-weighted legs (sel).
static void groupFrame(const std::vector<long>& ks, long Ag, long Bg, const std::int64_t* kg,
                       const std::vector<PatchRec>& PR, double Lb, const auto& Xs, const auto& mi,
                       const std::vector<std::array<double, 3>>& rel, VoxelGroup& g, NetRow& row) {
  auto& [Wt, cvox, avec, mom, vmax, a0, sel, legsSel, cw] = g;
  double lAg[3] = {0, 0, 0};
  for (const long k : ks)
    for (int a = 0; a < 3; ++a)
      lAg[a] += PR[std::size_t(k)].area * PR[std::size_t(k)].ell[0][a];
  for (int a = 0; a < 3; ++a)
    lAg[a] /= Wt;
  bool I1 = false, I2 = false;
  double c3 = 0;
  double mA0[3];
  for (std::size_t j = 0; j < ks.size(); ++j) {
    const PatchRec& r = PR[std::size_t(ks[j])];
    double v[3], mA[3];
    for (int a = 0; a < 3; ++a)
      v[a] = r.c[a] - Xs(Ag, a);
    mi(v, mA);
    if (j == 0)
      for (int a = 0; a < 3; ++a)
        mA0[a] = mA[a];
    for (int a = 0; a < 3; ++a) {
      I1 |= r.delta[0][a] != 0 || r.delta[1][a] != 0;
      I2 |= std::nearbyint(((rel[j][std::size_t(a)] - rel[0][std::size_t(a)]) - (mA[a] - mA0[a])) /
                           Lb) != 0.0;
      c3 = std::max(c3, std::fabs(r.ell[0][a] - lAg[a]));
    }
  }
  const bool C3 = !(c3 < 0.5 * Lb);
  row.fails = std::int8_t((I1 ? 1 : 0) | (I2 ? 2 : 0) | (C3 ? 4 : 0));
  if (row.fails) {
    sel = true;
    const PatchRec& r0 = PR[std::size_t(ks[0])];
    for (int a = 0; a < 3; ++a)
      cvox[a] = r0.cen[a] + (lAg[a] - r0.ell[0][a]);
    for (double& x : mom)
      x = 0;
    for (const long k : ks) {
      const PatchRec& r = PR[std::size_t(k)];
      double d[3];
      for (int a = 0; a < 3; ++a)
        d[a] = r.ell[0][a] - lAg[a];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          mom[3 * a + b] += r.mom[3 * a + b] + r.area * (d[a] * d[b]);
    }
    for (int a = 0; a < 3; ++a) {
      legsSel[0][a] = lAg[a];
      legsSel[1][a] = lAg[a] - ((Xs(Bg, a) - Xs(Ag, a)) + Lb * double(kg[a]));
    }
  }
}

/// The voxel geometry of a row's nonempty patch group: area-weighted sums over the patches, the
/// group frame, the img2 entry (a patch whose image k differs from the row's) and the world
/// centroid.
static void patchGroup(const std::vector<long>& ks, long Ag, long Bg, const std::int64_t* kg,
                       const NetworkInputs& in, const auto& adiff, const auto& Xs, const auto& mi,
                       const auto& base, VoxelGroup& g, NetRow& row, NetworkRowsOut& o) {
  const std::vector<PatchRec>& PR = in.patches->patch;
  const double Lb = in.L[0];
  auto& [Wt, cvox, avec, mom, vmax, a0, sel, legsSel, cw] = g;
  a0 = PR[std::size_t(ks[0])].top_anc;
  std::vector<std::array<double, 3>> rel(ks.size());
  for (std::size_t j = 0; j < ks.size(); ++j) {
    const PatchRec& r = PR[std::size_t(ks[j])];
    Wt += r.area;
    adiff(a0, r.top_anc, r.cen, rel[j].data());
  }
  for (std::size_t j = 0; j < ks.size(); ++j)
    for (int a = 0; a < 3; ++a)
      cvox[a] += PR[std::size_t(ks[j])].area * rel[j][std::size_t(a)];
  for (int a = 0; a < 3; ++a)
    cvox[a] /= Wt;
  vmax = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < ks.size(); ++j) {
    const PatchRec& r = PR[std::size_t(ks[j])];
    for (int a = 0; a < 3; ++a)
      avec[a] += r.avec[a];
    double d[3];
    for (int a = 0; a < 3; ++a)
      d[a] = rel[j][std::size_t(a)] - cvox[a];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        mom[3 * a + b] += r.mom[3 * a + b] + r.area * (d[a] * d[b]);
    vmax = std::max(vmax, r.vmax);
  }
  // L.2.3 + L.8 group frame
  groupFrame(ks, Ag, Bg, kg, PR, Lb, Xs, mi, rel, g, row);
  for (const long k : ks)
    if (PR[std::size_t(k)].k[0] != kg[0] || PR[std::size_t(k)].k[1] != kg[1] ||
        PR[std::size_t(k)].k[2] != kg[2]) {
      o.img2.push_back(long(o.row.size()));
      break;
    }
  for (int a = 0; a < 3; ++a)
    cw[a] = base(a0, a) + cvox[a];
}

/// A row in voxel form (status st, legs lg): the group's anchor and centroid, the normal from its
/// area vector (else from the min-image X_B - X_A), area, throat and inscribed radii, and the
/// second moment with the in-voxel term Wt h_max^2 / 12.
static void voxelForm(std::int8_t st, const double (*lg)[3], const VoxelGroup& g, long Ag, long Bg,
                      double Wh2, const auto& Xp, const auto& mi, NetRow& row) {
  const auto& [Wt, cvox, avec, mom, vmax, a0, sel, legsSel, cw] = g;
  row.status = st;
  for (int a = 0; a < 3; ++a) {
    row.anc[a] = a0[a];
    row.xstar[a] = row.c[a] = cvox[a];
  }
  const double nv = nrmP10(avec);
  if (nv >= 1e-12 * Wt) {
    for (int a = 0; a < 3; ++a)
      row.n[a] = avec[a] / nv;
  } else {
    double v[3], t[3];
    for (int a = 0; a < 3; ++a)
      v[a] = Xp(Bg, a) - Xp(Ag, a);
    mi(v, t);
    const double tn = nrmP10(t);
    for (int a = 0; a < 3; ++a)
      row.n[a] = t[a] / tn;
  }
  row.area = nv;
  row.r_t = std::max(std::sqrt(nv / M_PI), 1e-3 * std::min(nrmP10(lg[0]), nrmP10(lg[1])));
  row.rins = std::max(vmax, 1e-3 * row.r_t);
  for (int a = 0; a < 9; ++a)
    row.S[a] = mom[a] + ((a % 4 == 0) ? Wt * Wh2 : 0.0);
  row.grazing = std::numeric_limits<double>::quiet_NaN();
  for (int s = 0; s < 2; ++s)
    for (int a = 0; a < 3; ++a)
      row.legs[s][a] = lg[s][a];
}

/// A window row with patches or a RAY_PASS verdict: the ray geometry (o1), else status 2 with the
/// voxel geometry of its patches (o2, D.1.5); legs at c_t; ovl_margin and window_row.
static void windowRow(std::size_t i, long Ag, long Bg, bool pass, const std::vector<int>& sideA,
                      const NetworkInputs& in, const auto& lift, const auto& mi, const auto& Xp,
                      double Wh2, const VoxelGroup& g, NetRow& row, NetworkRowsOut& o) {
  const NetworkIds& ids = *in.ids;
  const RaysOut& ro = *in.rays;
  const WindowRec& w = (*in.windows)[i];
  const double* cw = g.cw;
  // legs at c_t from the tracked images of the window's ascent ends
  auto legsAt = [&](const double* ct, double(*lg)[3]) {
    const long pid[2] = {Ag, Bg};
    const int sd[2] = {sideA[i], 1 - sideA[i]};
    for (int s = 0; s < 2; ++s) {
      double X[3];
      lift(w, sd[s], ids.win_pre[2 * i + std::size_t(sd[s])], pid[s], X);
      for (int a = 0; a < 3; ++a)
        lg[s][a] = ct[a] - X[a];
    }
  };
  if (pass) {
    o.window_out[i] = 0;
    row.status = w.status;
    double ct[3];
    for (int a = 0; a < 3; ++a) {
      row.anc[a] = in.wanc[3 * i + std::size_t(a)];
      row.xstar[a] = in.xoff[3 * i + std::size_t(a)];
      row.c[a] = in.xoff[3 * i + std::size_t(a)] + ro.c_off[3 * i + std::size_t(a)];
      row.n[a] = in.n[3 * i + std::size_t(a)];
      ct[a] = in.xw[3 * i + std::size_t(a)] + ro.c_off[3 * i + std::size_t(a)];
    }
    row.area = ro.area[i];
    row.r_t = ro.r_t[i];
    row.rins = w.F;
    for (int a = 0; a < 9; ++a)
      row.S[a] = ro.S[9 * i + std::size_t(a)];
    row.grazing = ro.grazing[i];
    legsAt(ct, row.legs);
  } else {
    o.window_out[i] = 1;  // (o2): status 2, D.1.5 voxel geometry
    double ct[3], v[3], t[3], lg[2][3];
    for (int a = 0; a < 3; ++a)
      v[a] = cw[a] - in.xw[3 * i + std::size_t(a)];
    mi(v, t);
    for (int a = 0; a < 3; ++a)
      ct[a] = in.xw[3 * i + std::size_t(a)] + t[a];
    legsAt(ct, lg);
    voxelForm(2, lg, g, Ag, Bg, Wh2, Xp, mi, row);
  }
  row.ovl_margin = ro.margin[i];
  o.window_row[i] = long(o.row.size());
}

/// A row of a pair without a window: status 4 when every scene contact of the pair is complete (5
/// when lambda_2 of the group's second moment is at least h_min^2 / 3), else 2; legs to cw (or the
/// selected legs) and the contacts' why codes.
static void pairRow(long Ag, long Bg,
                    const std::map<std::pair<long, long>, std::vector<const ContactRec*>>& members,
                    const NetworkInputs& in, const auto& mi, const auto& Xp, double Wh2,
                    const VoxelGroup& g, NetRow& row) {
  const auto& [Wt, cvox, avec, mom, vmax, a0, sel, legsSel, cw] = g;
  const auto mit = members.find({Ag, Bg});
  bool comp = mit != members.end() && !mit->second.empty();
  if (comp)
    for (const ContactRec* c : mit->second)
      comp &= c->complete != 0;
  std::int8_t st = comp ? 4 : 2;
  if (st == 4) {
    double M[9], lam[3];
    for (int a = 0; a < 9; ++a)
      M[a] = mom[a] / Wt;
    eigSym3(M, lam);
    if (lam[1] / (in.h_min * in.h_min) >= 1.0 / 3.0)
      st = 5;
  }
  double lg[2][3];
  if (!sel) {
    double v[3];
    for (int a = 0; a < 3; ++a)
      v[a] = cw[a] - Xp(Ag, a);
    mi(v, lg[0]);
    for (int a = 0; a < 3; ++a)
      v[a] = cw[a] - Xp(Bg, a);
    mi(v, lg[1]);
  } else {
    for (int s = 0; s < 2; ++s)
      for (int a = 0; a < 3; ++a)
        lg[s][a] = legsSel[s][a];
  }
  voxelForm(st, lg, g, Ag, Bg, Wh2, Xp, mi, row);
  row.ovl_margin = std::numeric_limits<double>::quiet_NaN();
  if (mit != members.end())
    for (const ContactRec* c : mit->second)
      row.why.push_back(c->why);
}

/// counters["margins"] of a row (reads after the row's tests): the status 4/5 test of pairRow on
/// row.lam2 (voxelStats' lambda_2 / h_min^2 of the same group moment), and, for a row voxelForm
/// built (vform), its n test nv >= 1e-12 Wt as nv / Wt (nv = row.area).
static void rowMargins(bool vform, const VoxelGroup& g, const NetRow& row, NetworkRowsOut& o) {
  NetworkRowsOut::Margins& m = o.margins;
  if (row.window < 0 && (row.status == 4 || row.status == 5))
    m.lam2 = std::min(m.lam2, std::fabs(row.lam2 - 1.0 / 3.0));
  if (vform) {
    const double r = row.area / g.Wt;
    m.nv_wt = std::min(m.nv_wt, r);
    m.nv_wt_log = std::min(m.nv_wt_log, std::fabs(std::log10(r) + 12.0));
  }
}

NetworkRowsOut networkRows(const NetworkInputs& in) {
  const NetworkIds& ids = *in.ids;
  const std::vector<WindowRec>& WR = *in.windows;
  const RaysOut& ro = *in.rays;
  const std::vector<PatchRec>& PR = in.patches->patch;
  const std::size_t nW = WR.size(), nP = PR.size(), nM = ids.merge.reps.size();
  const double* Lv = in.L.data();
  const double Lb = in.L[0];
  const auto& reps = ids.merge.reps;
  const auto& lab_map = ids.merge.lab_map;
  NetworkRowsOut o;
  auto Xp = [&](long q, int a) {
    return ids.X[3 * std::size_t(reps[std::size_t(q - 1)] - 1) + std::size_t(a)];
  };
  auto Xs = [&](long q, int a) {
    const std::size_t v = 3 * std::size_t(reps[std::size_t(q - 1)] - 1) + std::size_t(a);
    return (in.corner[std::size_t(a)] + (double(ids.anchor[v]) + 0.5) * in.h[std::size_t(a)]) +
           ids.offset[v];
  };
  auto base = [&](const std::int64_t* anc, int a) {
    return in.corner[std::size_t(a)] + (double(anc[a]) + 0.5) * in.h[std::size_t(a)];
  };
  auto mi = [&](const double* v, double* out) { miP9(v, Lv, out); };
  auto adiff = [&](const std::int64_t* a1, const std::int64_t* a2, const double* y2, double* out) {
    for (int a = 0; a < 3; ++a) {
      const long N = in.cells[std::size_t(a)];
      const long d = pyModL(long(a2[a] - a1[a]) + N / 2, N) - N / 2;
      out[a] = double(d) * in.h[std::size_t(a)] + y2[a];
    }
  };
  // lift (G.5 / L.2.1): M if the end's pre-merge id is p's top, else M + mi(X_p - M)
  auto lift = [&](const WindowRec& w, int s, std::int32_t pre, long p, double* U) {
    if (long(reps[std::size_t(p - 1)]) == long(pre)) {
      for (int a = 0; a < 3; ++a)
        U[a] = w.exM[s][a];
      return;
    }
    double t[3], v[3];
    for (int a = 0; a < 3; ++a)
      v[a] = Xp(p, a) - w.exM[s][a];
    mi(v, t);
    const double r = std::max({std::fabs(t[0]), std::fabs(t[1]), std::fabs(t[2])}) / Lb;
    if (r > o.rx2)
      o.rx2 = r;
    for (int a = 0; a < 3; ++a)
      U[a] = w.exM[s][a] + t[a];
  };
  // ---- the window table WT (kept pair windows) and G-WRAP (ii)
  o.wk.assign(3 * nW, 0);
  o.wkres.assign(nW, 0.0);
  o.window_out.assign(nW, -1);
  o.window_row.assign(nW, -1);
  std::vector<long> WT;
  std::vector<int> sideA(nW, 0);
  windowTable(nW, WR, ids, lab_map, Lb, lift, Xs, o, WT, sideA);
  auto WA = [&](long i) {
    const long a = ids.win_merged[2 * i], b = ids.win_merged[2 * i + 1];
    return std::min(a, b);
  };
  auto WB = [&](long i) {
    const long a = ids.win_merged[2 * i], b = ids.win_merged[2 * i + 1];
    return std::max(a, b);
  };
  // ---- patch -> window of its own image (L.2.2), else one voxel row per (A, B, k)
  std::map<std::pair<long, long>, std::vector<long>> byp;
  for (const long i : WT)
    byp[{WA(i), WB(i)}].push_back(i);
  std::map<long, std::vector<long>> thw;                         // window -> patches
  std::map<std::array<std::int64_t, 5>, std::vector<long>> thv;  // (A, B, k) -> patches
  patchWindows(nP, in, PR, byp, Lv, base, o, thw, thv);
  // contacts per merged pair (G.4.3)
  std::map<std::pair<long, long>, std::vector<const ContactRec*>> members;
  contactMembers(in, ids, members);
  o.patch_row.assign(nP, -1);
  std::vector<std::size_t> midx(nP);
  patchSlots(nP, in, PR, o, midx);
  // ---- rows: windows (window index), then voxel keys sorted
  std::vector<std::array<long, 5>>
      twq;  // G-TWIN point pairs: gid at -2 h_max n, at +2 h_max n, A, B, twin
  std::vector<std::pair<long, std::array<std::int64_t, 5>>> order;
  for (const long i : WT)
    order.push_back({i, {0, 0, 0, 0, 0}});
  for (const auto& kv : thv)
    order.push_back({-1, kv.first});
  const double Wh2 = in.h_max * in.h_max / 12.0;
  for (const auto& [wi, vkey] : order) {
    const std::vector<long> empty;
    const std::vector<long>& ks = wi >= 0 ? (thw.count(wi) ? thw[wi] : empty) : thv[vkey];
    const long Ag = wi >= 0 ? WA(wi) : long(vkey[0]), Bg = wi >= 0 ? WB(wi) : long(vkey[1]);
    std::int64_t kg[3];
    for (int a = 0; a < 3; ++a)
      kg[a] = wi >= 0 ? o.wk[3 * std::size_t(wi) + std::size_t(a)] : vkey[std::size_t(2 + a)];
    NetRow row;
    row.A = Ag;
    row.B = Bg;
    for (int a = 0; a < 3; ++a)
      row.k[a] = kg[a];
    row.window = wi;
    row.npatch = std::int32_t(ks.size());
    // net voxel geometry of the group (ks ascending patch index)
    VoxelGroup g;
    if (!ks.empty())
      patchGroup(ks, Ag, Bg, kg, in, adiff, Xs, mi, base, g, row, o);
    if (wi >= 0) {
      const std::size_t i = std::size_t(wi);
      const WindowRec& w = WR[i];
      const std::int8_t v = ro.verdict[i];
      const bool pass = v == kRayPass;
      row.wstatus = w.status;
      if (ks.empty() && !pass) {
        o.window_out[i] = 2;  // X.2 (o3)
        continue;
      }
      if (ks.empty()) {
        windowTwin(i, Ag, Bg, in, Lv, twq, o);
      }
      windowRow(i, Ag, Bg, pass, sideA, in, lift, mi, Xp, Wh2, g, row, o);
    } else {
      pairRow(Ag, Bg, members, in, mi, Xp, Wh2, g, row);
    }
    voxelStats(ks, g.mom, g.Wt, g.vmax, in, row);
    rowMargins(wi < 0 || ro.verdict[std::size_t(wi)] != kRayPass, g, row, o);
    rowResidual(Ag, Bg, kg, Lb, Xs, row, o);
    // ---- v3_map2.labels: q, W, K, A^vox, c^vox, M1 in ascending patch index (x-y-z)
    rowLabels(ks, Ag, midx, in, PR, Lb, Xs, mi, row, o.margins.half);
    for (const long k : ks)
      o.patch_row[std::size_t(k)] = long(o.row.size());
    o.row.push_back(std::move(row));
  }
  // nonwindow rows of window pairs; kp (v3_map2.features: WINDOW = statuses 0, 1, 3)
  twinCovered(in, twq, o);
  poreXAndKp(nM, byp, Xs, o);
  return o;
}

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_STAGES_NETWORK_HPP
