#ifndef PECLET_PNM_MORSE_STAGES_IDS_RAYS_HPP
#define PECLET_PNM_MORSE_STAGES_IDS_RAYS_HPP
/// Morse stages, P6 (final ids, E.1, window classes: networkIds) and P8 (window rays, features,
/// cap, G-OVL: SceneQueries::rays). Included in place by stages.cpp inside namespace pnm::morse.

namespace {

/// The snapshot's scene_path_f._UF in effect: only the partition it induces is read (comp roots
/// group, tops are re-assigned after each union), so the root choice is free.
struct UnionFind {
  std::vector<long> p;
  explicit UnionFind(long n) : p(static_cast<std::size_t>(n)) {
    for (long i = 0; i < n; ++i)
      p[std::size_t(i)] = i;
  }
  long find(long x) {
    while (p[std::size_t(x)] != x) {
      p[std::size_t(x)] = p[std::size_t(p[std::size_t(x)])];
      x = p[std::size_t(x)];
    }
    return x;
  }
  void unite(long a, long b) {
    a = find(a);
    b = find(b);
    if (a != b)
      p[std::size_t(b)] = a;
  }
};

/// numpy's float np.mod (npy_divmod): fmod, then the divisor's sign.
double npMod(double a, double b) {
  double m = std::fmod(a, b);
  if (m != 0.0) {
    if ((b < 0) != (m < 0))
      m += b;
  } else {
    m = std::copysign(0.0, b);
  }
  return m;
}

}  // namespace

/// morse_net3.build: the merged pores with a cell keep ids 1.. in rep order (o.reps), the rest are
/// dropped (o.dropped); o.lab_map the final merged id per pre-merge id.
static void renumberCellPores(long n, const std::int8_t* has_cell,
                              const std::vector<std::int64_t>& reps,
                              const std::vector<std::int64_t>& map0, MergeOut& o) {
  std::vector<char> cell(reps.size() + 1, 0);
  for (long i = 1; i <= n; ++i)
    if (has_cell[i - 1])
      cell[std::size_t(map0[std::size_t(i)])] = 1;
  std::vector<std::int64_t> nid(reps.size() + 1, 0);
  std::int64_t k = 0;
  for (std::size_t m = 1; m <= reps.size(); ++m) {
    if (cell[m]) {
      nid[m] = ++k;
      o.reps.push_back(reps[m - 1]);
    } else {
      o.dropped.push_back(reps[m - 1]);
    }
  }
  o.lab_map.assign(static_cast<std::size_t>(n) + 1, 0);
  for (long i = 1; i <= n; ++i)
    o.lab_map[std::size_t(i)] = nid[std::size_t(map0[std::size_t(i)])];
}

MergeOut mergeElder(long n, std::vector<MergeWindow> wins, const double* R,
                    const std::int8_t* has_cell) {
  for (const MergeWindow& w : wins)
    if (w.a < 1 || w.a > n || w.b < 1 || w.b > n || w.a == w.b)
      throw std::runtime_error("morse merge: a window's ends must be two distinct ids in 1..n_pre");
  // merge_components: sorted by (-R_ins, min(a,b), max(a,b), key); keys are unique per window
  std::sort(wins.begin(), wins.end(), [](const MergeWindow& x, const MergeWindow& y) {
    if (x.F != y.F)
      return x.F > y.F;
    const std::int64_t x0 = std::min(x.a, x.b), y0 = std::min(y.a, y.b);
    if (x0 != y0)
      return x0 < y0;
    const std::int64_t x1 = std::max(x.a, x.b), y1 = std::max(y.a, y.b);
    if (x1 != y1)
      return x1 < y1;
    return keyLess(x.key.data(), int(x.key.size()), y.key.data(), int(y.key.size()));
  });
  // (R, gid) order; gid = node + 1
  auto older = [R](long u, long v) { return R[u] < R[v] || (R[u] == R[v] && u < v); };  // u < v
  MergeOut o;
  UnionFind lev(n), mer(n);
  std::vector<long> top(static_cast<std::size_t>(n));
  for (long i = 0; i < n; ++i)
    top[std::size_t(i)] = i;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const MergeWindow& w : wins) {
    const long a = long(w.a - 1), b = long(w.b - 1);
    const long A = lev.find(a), B = lev.find(b);
    if (A == B) {
      o.rows.insert(o.rows.end(), {double(a), double(b), w.F, nan, 0.0});
      continue;
    }
    const long ta = top[std::size_t(A)], tb = top[std::size_t(B)];
    const long young = older(ta, tb) ? ta : tb, elder = older(ta, tb) ? tb : ta;
    const double ref = kKappaM * R[young];
    const bool ok = w.F >= ref;
    const double margin = w.F / ref - 1.0;
    if (std::fabs(margin) <= kNearTie) {
      o.tie_window.push_back(w.index);
      o.tie_margin.push_back(margin);
    }
    if (ok)
      mer.unite(a, b);
    lev.unite(A, B);
    top[std::size_t(lev.find(A))] = elder;
    o.rows.insert(o.rows.end(), {double(a), double(b), w.F, R[young], ok ? 1.0 : 0.0});
  }
  // merge_map: each component's member of largest (R, gid); reps ascending, ids 1..
  std::vector<long> best(static_cast<std::size_t>(n), -1);
  for (long i = 0; i < n; ++i) {
    const long c = mer.find(i);
    long& bc = best[std::size_t(c)];
    if (bc < 0 || older(bc, i))
      bc = i;
  }
  std::vector<std::int64_t> rep(static_cast<std::size_t>(n) + 1, 0);
  for (long i = 0; i < n; ++i)
    rep[std::size_t(i) + 1] = best[std::size_t(mer.find(i))] + 1;
  std::vector<std::int64_t> reps(rep.begin() + 1, rep.end());
  std::sort(reps.begin(), reps.end());
  reps.erase(std::unique(reps.begin(), reps.end()), reps.end());
  std::vector<std::int64_t> newid(static_cast<std::size_t>(n) + 1, 0);
  for (std::size_t m = 0; m < reps.size(); ++m)
    newid[std::size_t(reps[m])] = std::int64_t(m + 1);
  std::vector<std::int64_t> map0(static_cast<std::size_t>(n) + 1, 0);
  for (long i = 1; i <= n; ++i)
    map0[std::size_t(i)] = newid[std::size_t(rep[std::size_t(i)])];
  // morse_net3.build: merged pores without a cell are dropped, the rest renumbered
  renumberCellPores(n, has_cell, reps, map0, o);
  return o;
}

NetworkIds networkIds(const SceneQueries& q, const PartitionOut& part, const WindowsOut& win,
                      std::array<int, 3> cells, std::array<double, 3> h,
                      std::array<double, 3> corner) {
  NetworkIds o;
  const long K = part.n_keys;
  const std::size_t KC = kCertKeyCap;
  o.n_cell_keys = K;
  if (long(win.has_cell.size()) != K)
    throw std::runtime_error("morse ids: the window stage was run on another key table");
  // morse_net3.premerge_ids: cell keys (rep x, F), then each window end's key not yet seen, at
  // its first occurrence (window index, side - then +), with R = phi(M)
  struct Pos {
    double x[3];
    double F;
    int cell;  // cell key index, -1 window-only
  };
  std::map<KeyV, Pos> pos;
  for (long j = 0; j < K; ++j) {
    const std::uint64_t* kj = part.keys.data() + std::size_t(j) * KC;
    Pos p{{part.rep_x[3 * std::size_t(j)], part.rep_x[3 * std::size_t(j) + 1],
           part.rep_x[3 * std::size_t(j) + 2]},
          part.rep_F[std::size_t(j)],
          int(j)};
    pos.emplace(KeyV(kj, kj + part.key_n[std::size_t(j)]), p);
  }
  for (const WindowRec& w : win.windows)
    for (int sd = 0; sd < 2; ++sd)
      if (w.enkey[sd] >= 0) {
        KeyV kv(w.ekey[sd], w.ekey[sd] + w.enkey[sd]);
        if (!pos.count(kv))
          pos.emplace(std::move(kv), Pos{{w.exM[sd][0], w.exM[sd][1], w.exM[sd][2]},
                                         std::numeric_limits<double>::quiet_NaN(),
                                         -1});
      }
  const long n = long(pos.size());
  o.n_pre = n;
  o.keys.assign(std::size_t(n) * KC, 0);
  o.key_n.resize(std::size_t(n));
  o.X.resize(3 * std::size_t(n));
  o.R.resize(std::size_t(n));
  o.has_cell.assign(std::size_t(n), 0);
  o.cell_to_pre.assign(std::size_t(K) + 1, 0);
  std::map<KeyV, std::int32_t> kid;
  std::vector<double> wx;
  std::vector<long> wi;
  long i = 0;
  for (const auto& [kv, p] : pos) {
    std::copy(kv.begin(), kv.end(), o.keys.begin() + std::ptrdiff_t(std::size_t(i) * KC));
    o.key_n[std::size_t(i)] = std::int32_t(kv.size());
    for (int a = 0; a < 3; ++a)
      o.X[3 * std::size_t(i) + std::size_t(a)] = p.x[a];
    o.R[std::size_t(i)] = p.F;
    if (p.cell >= 0) {
      o.cell_to_pre[std::size_t(p.cell) + 1] = std::int32_t(i + 1);
      o.has_cell[std::size_t(i)] = win.has_cell[std::size_t(p.cell)];
    } else {
      wx.insert(wx.end(), p.x, p.x + 3);
      wi.push_back(i);
    }
    kid.emplace(kv, std::int32_t(i + 1));
    ++i;
  }
  if (!wi.empty()) {
    std::vector<double> f(wi.size());
    q.phi(wx.data(), long(wi.size()), f.data());
    for (std::size_t j = 0; j < wi.size(); ++j)
      o.R[std::size_t(wi[j])] = f[j];
  }
  // window ends, E.1 over the pair windows
  const std::size_t nw = win.windows.size();
  o.win_pre.assign(2 * nw, 0);
  std::vector<MergeWindow> mw;
  for (std::size_t w = 0; w < nw; ++w) {
    const WindowRec& r = win.windows[w];
    for (int sd = 0; sd < 2; ++sd)
      if (r.enkey[sd] >= 0)
        o.win_pre[2 * w + std::size_t(sd)] = kid.at(KeyV(r.ekey[sd], r.ekey[sd] + r.enkey[sd]));
    if (r.attr == 0)
      mw.push_back(MergeWindow{o.win_pre[2 * w], o.win_pre[2 * w + 1], r.F,
                               KeyV(r.key, r.key + r.nkey), long(w)});
  }
  o.merge = mergeElder(n, std::move(mw), o.R.data(), o.has_cell.data());
  const std::vector<std::int64_t>& lm = o.merge.lab_map;
  // morse_net3.build's classes: self-loop / unattributed by attribution, interior iff both ends
  // reach the same merged pore
  o.win_merged.assign(2 * nw, 0);
  o.win_kind.assign(nw, 0);
  for (std::size_t w = 0; w < nw; ++w) {
    for (int sd = 0; sd < 2; ++sd)
      o.win_merged[2 * w + std::size_t(sd)] =
          std::int32_t(lm[std::size_t(o.win_pre[2 * w + std::size_t(sd)])]);
    const std::int8_t at = win.windows[w].attr;
    if (at == 1) {
      o.win_kind[w] = 2;
      ++o.selfloop;
    } else if (at == 2) {
      o.win_kind[w] = 3;
      ++o.unattributed;
    } else if (o.win_merged[2 * w] == o.win_merged[2 * w + 1]) {
      o.win_kind[w] = 1;
      ++o.interior;
    }
  }
  o.cell_to_merged.assign(std::size_t(K) + 1, 0);
  for (long j = 0; j <= K; ++j)
    o.cell_to_merged[std::size_t(j)] = std::int32_t(lm[std::size_t(o.cell_to_pre[std::size_t(j)])]);
  for (const std::int32_t m : win.mor1)
    o.mor1.push_back(o.cell_to_pre[std::size_t(m)]);
  // pore_anchor / pore_offset (morse_net3.build's output, x-y-z): panc = floor(mod(X - corner,
  // L) / h) % cells, offset = X - (corner + (panc + 0.5) h)
  const std::array<double, 3> L{double(cells[0]) * h[0], double(cells[1]) * h[1],
                                double(cells[2]) * h[2]};  // the LeafTable's L (ingestScene)
  o.anchor.resize(3 * std::size_t(n));
  o.offset.resize(3 * std::size_t(n));
  for (long p = 0; p < n; ++p)
    for (int a = 0; a < 3; ++a) {
      const std::size_t e = 3 * std::size_t(p) + std::size_t(a);
      const double wr = npMod(o.X[e] - corner[std::size_t(a)], L[std::size_t(a)]);
      const std::int64_t c =
          std::int64_t(std::floor(wr / h[std::size_t(a)])) % cells[std::size_t(a)];
      o.anchor[e] = c;
      o.offset[e] = o.X[e] - (corner[std::size_t(a)] + (double(c) + 0.5) * h[std::size_t(a)]);
    }
  return o;
}

std::vector<std::int32_t> mapLabels(const std::int32_t* lab, long n,
                                    const std::vector<std::int32_t>& map) {
  const auto M = upload(map, "morse_label_map");
  const long nm = long(map.size());
  Kokkos::View<std::int32_t*, Mem> In("morse_label_in", n), Out("morse_label_out", n);
  Kokkos::deep_copy(
      In,
      Kokkos::View<const std::int32_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
          lab, n));
  long bad = 0;
  Kokkos::parallel_reduce(
      "morse_label_map", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long i, long& b) {
        const std::int32_t v = In(i);
        if (v < 0 || long(v) >= nm) {
          b += 1;
          Out(i) = 0;
        } else {
          Out(i) = M(v);
        }
      },
      bad);
  if (bad)
    throw std::runtime_error("morse labels: " + std::to_string(bad) + " labels outside the map");
  std::vector<std::int32_t> out(static_cast<std::size_t>(n));
  download(Out, out.data());
  return out;
}

// ---- P8: window rays, features, cap, G-OVL
namespace {

/// One window's P8 record (allgathered; trivially copyable).
struct RayRec {
  long win = 0;
  std::int8_t verdict = kRayUntested, v5_long = 0, half = 0, pad[5] = {0, 0, 0, 0, 0};
  std::int32_t images = 0, band[2] = {0, 0}, pad2 = 0;
  double area, r_t, grazing, margin, r50, rmax, capw, f0;
  double c_off[3], S[9];
  double r[kNRay];
};

}  // namespace

RaysOut SceneQueries::rays(const double* xw, const double* n, const double* F,
                           const std::int8_t* test, long m, bool use_mpi) const {
  const SceneData<Mem> s = impl_->s;
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse rays: this build has no MPI (PECLET_PNM_MPI)");
#endif
  const int nranks = comm.size(), rank = comm.rank();
  collectiveThrow(comm, (s.L[0] == s.L[1] && s.L[0] == s.L[2])
                            ? std::string()
                            : std::string("morse rays: the ray cap (X.1) and G-OVL are defined "
                                          "for a cubic box only"));
  const double L = s.L[0];
  const double rcap = 0.5 * L;                    // L/2: `half` and self_overlap's box
  const double floorL = kCapFloorL * 2.0 * rcap;  // X.1: the cap floor 2 L
  const double h_min = s.h_min, h_max = s.h_max;
  // ---- this rank's windows (round robin over the tested ones)
  std::vector<long> mine;
  {
    long j = 0;
    for (long i = 0; i < m; ++i)
      if (test[i]) {
        if (j % nranks == rank)
          mine.push_back(i);
        ++j;
      }
  }
  const long nl = long(mine.size());
  // (cos th_i, sin th_i): the embedded table, uploaded: one ray basis on every backend and host
  const auto CS = rayBasis();
  Kokkos::View<double**, Mem> XN("morse_ray_xn", nl > 0 ? nl : 1, 7);
  {
    auto h = Kokkos::create_mirror_view(XN);
    for (long u = 0; u < nl; ++u) {
      const long i = mine[std::size_t(u)];
      for (int a = 0; a < 3; ++a) {
        h(u, a) = xw[3 * i + a];
        h(u, 3 + a) = n[3 * i + a];
      }
      h(u, 6) = F[i];
    }
    Kokkos::deep_copy(XN, h);
  }
  // per window: verdict v5_long half images band0 band1 | area r_t grazing margin r50 rmax capw
  // f0 c_off(3) S(9)
  Kokkos::View<std::int32_t**, Mem> OI("morse_ray_oi", nl > 0 ? nl : 1, 6);
  Kokkos::View<double**, Mem> OD("morse_ray_od", nl > 0 ? nl : 1, 20);
  Kokkos::View<double**, Mem> OR("morse_ray_or", nl > 0 ? nl : 1, kNRay);
  if (nl > 0) {
    using TP = Kokkos::TeamPolicy<Exec>;
    using SD = Kokkos::View<double*, typename Exec::scratch_memory_space,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using SI = Kokkos::View<std::int8_t*, typename Exec::scratch_memory_space,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    // r_i in level-1 team scratch (32 KB: the OpenMP level-0 limit), the flags in level 0
    const std::size_t shm0 = SI::shmem_size(kNRay), shm1 = SD::shmem_size(kNRay);
    auto body = KOKKOS_LAMBDA(const typename TP::member_type& t) {
      const long u = t.league_rank();
      SD R(t.team_scratch(1), kNRay);
      SI FL(t.team_scratch(0), kNRay);
      const Real x[3] = {XN(u, 0), XN(u, 1), XN(u, 2)};
      const Real nn[3] = {XN(u, 3), XN(u, 4), XN(u, 5)};
      const Real Fw = XN(u, 6);
      Real e1[3], e2[3];
      rayFrame(nn, e1, e2);
      const Real f0 = phiCoarse(s, x);
      const Real dmin = 1e-3 * pyMin(f0, h_min);
      const Real r50 = 50.0 * pyMax(f0, h_min);
      const Real capw = pyMax(50.0 * pyMax(f0, h_min), floorL);  // X.1
      // ---- the rays (independent), r_i and flags to team scratch
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, kNRay), [&](int i) {
        Real U[3];
        rayDir(i, CS, e1, e2, U);
        Real rr;
        std::int8_t fl = rayMarch(s, x, U, f0, {dmin, r50, capw}, rr);
        if ((fl & kRayWall) && rayGrazing(s, x, U, rr, h_min))
          fl |= kRayGraz;
        R(i) = rr;
        FL(i) = fl;
      });
      t.team_barrier();
      int ncap = 0, nlong = 0;
      Real rmax = -Kokkos::Experimental::infinity_v<Real>;
      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(t, kNRay), [&](int i, int& a) { a += (FL(i) & kRayCap) ? 1 : 0; },
          ncap);
      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(t, kNRay),
          [&](int i, int& a) { a += (FL(i) & kRayLong) ? 1 : 0; }, nlong);
      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(t, kNRay),
          [&](int i, Real& a) {
            if (R(i) > a)
              a = R(i);
          },
          Kokkos::Max<Real>(rmax));
      const bool v5 = ncap == 0;
      // ---- G-OVL (morse_net3.self_overlap): every thread walks the same image list
      bool ok = true;
      Real margin = -Kokkos::Experimental::infinity_v<Real>;
      int nimg = 0, b0 = 0, b1 = 0;
      if (v5) {
        const Real M = pyMax(Fw, h_max);
        const Real radOld = 2.0 * rmax + 2.0 * h_max;
        const Real rad = radOld + 2.0 * M;
        const long km = long(Kokkos::ceil(rad / L));
        for (long i0 = -km; i0 <= km; ++i0)
          for (long i1 = -km; i1 <= km; ++i1)
            for (long i2 = -km; i2 <= km; ++i2) {
              if (i0 == 0 && i1 == 0 && i2 == 0)
                continue;
              const Real kL[3] = {Real(i0) * L, Real(i1) * L, Real(i2) * L};
              const Real nk2 = (kL[0] * kL[0] + kL[1] * kL[1]) + kL[2] * kL[2];
              const Real nk = Kokkos::sqrt(nk2);
              if (!(nk <= rad))
                continue;
              const Real dn = (kL[0] * nn[0] + kL[1] * nn[1]) + kL[2] * nn[2];
              if (!(Kokkos::fabs(dn) <= 2.0 * M))
                continue;
              ++nimg;
              const bool nw = nk > radOld;
              b0 += nw ? 1 : 0;
              const Real v[3] = {kL[0] - dn * nn[0], kL[1] - dn * nn[1], kL[2] - dn * nn[2]};
              const Real nv = Kokkos::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
              if (nv == 0.0) {
                ok = false;
                margin = Kokkos::Experimental::infinity_v<Real>;
                b1 += nw ? 1 : 0;
                continue;
              }
              const Real uv[3] = {v[0] / nv, v[1] / nv, v[2] / nv};
              Kokkos::MinMaxScalar<Real> mm;
              Kokkos::parallel_reduce(
                  Kokkos::TeamThreadRange(t, kNRay),
                  [&](int i, Kokkos::MinMaxScalar<Real>& a) {
                    Real U[3];
                    rayDir(i, CS, e1, e2, U);
                    const Real r = R(i);
                    const Real P[3] = {r * U[0], r * U[1], r * U[2]};
                    const Real sv = (P[0] * uv[0] + P[1] * uv[1]) + P[2] * uv[2];
                    if (sv < a.min_val)
                      a.min_val = sv;
                    if (sv > a.max_val)
                      a.max_val = sv;
                  },
                  Kokkos::MinMax<Real>(mm));
              const Real E = mm.max_val - mm.min_val;
              const bool okk = E <= nv - 2.0 * h_max;
              ok = ok && okk;
              b1 += (nw && !okk) ? 1 : 0;
              margin = pyMax(margin, E - nv);
            }
        if (nimg == 0)
          margin = Kokkos::Experimental::quiet_NaN_v<Real>;
      } else {
        margin = Kokkos::Experimental::quiet_NaN_v<Real>;
      }
      // ---- features, one thread, ray order (window_rays)
      Kokkos::single(Kokkos::PerTeam(t), [&]() {
        const Real nan = Kokkos::Experimental::quiet_NaN_v<Real>;
        for (int i = 0; i < kNRay; ++i)
          OR(u, i) = R(i);
        OI(u, 0) = !v5 ? kRayCapHit : (ok ? kRayPass : kRayOvl);
        OI(u, 1) = nlong > 0 ? 1 : 0;
        OI(u, 2) = (!v5 || rmax > rcap) ? 1 : 0;
        OI(u, 3) = nimg;
        OI(u, 4) = b0;
        OI(u, 5) = b1;
        for (int c = 0; c < 20; ++c)
          OD(u, c) = nan;
        OD(u, 3) = margin;
        OD(u, 4) = r50;
        OD(u, 6) = capw;
        OD(u, 7) = f0;
        if (!v5)
          return;
        OD(u, 5) = rmax;
        const Real pi = 3.141592653589793;
        const Real dth = 2.0 * pi / Real(kNRay);
        Real s2 = 0, s3[3] = {0, 0, 0}, s4[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int nwall = 0, ngraz = 0;
        for (int i = 0; i < kNRay; ++i) {
          Real U[3];
          rayDir(i, CS, e1, e2, U);
          const Real r = R(i);
          s2 += r * r;
          const Real r3 = Kokkos::pow(r, 3.0), r4 = Kokkos::pow(r, 4.0);
          for (int a = 0; a < 3; ++a)
            s3[a] += r3 * U[a];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
              s4[3 * a + b] += (r4 * U[a]) * U[b];
          nwall += (FL(i) & kRayWall) ? 1 : 0;
          ngraz += (FL(i) & kRayGraz) ? 1 : 0;
        }
        const Real area = 0.5 * dth * s2;
        const Real cf = dth / (3.0 * area);
        Real c2[3];
        for (int a = 0; a < 3; ++a)
          c2[a] = cf * s3[a];
        OD(u, 0) = area;
        OD(u, 1) = Kokkos::sqrt(area / pi);
        OD(u, 2) = nwall > 0 ? Real(ngraz) / Real(nwall) : 0.0;
        for (int a = 0; a < 3; ++a)
          OD(u, 8 + a) = c2[a];
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b)
            OD(u, 11 + 3 * a + b) = (dth / 4.0) * s4[3 * a + b] - area * (c2[a] * c2[b]);
      });
    };
    TP probe(nl, 1);
    probe.set_scratch_size(0, Kokkos::PerTeam(shm0));
    probe.set_scratch_size(1, Kokkos::PerTeam(shm1));
    const int ts = std::max(1, std::min(256, probe.team_size_max(body, Kokkos::ParallelForTag())));
    TP pol(nl, ts);
    pol.set_scratch_size(0, Kokkos::PerTeam(shm0));
    pol.set_scratch_size(1, Kokkos::PerTeam(shm1));
    Kokkos::parallel_for("morse_rays", pol, body);
    Kokkos::fence();
  }
  // ---- records, allgathered, scattered into window order
  std::vector<RayRec> rec(static_cast<std::size_t>(nl));
  {
    auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), OI);
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), OD);
    auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), OR);
    for (long u = 0; u < nl; ++u) {
      RayRec& r = rec[std::size_t(u)];
      r.win = mine[std::size_t(u)];
      r.verdict = std::int8_t(hi(u, 0));
      r.v5_long = std::int8_t(hi(u, 1));
      r.half = std::int8_t(hi(u, 2));
      r.images = hi(u, 3);
      r.band[0] = hi(u, 4);
      r.band[1] = hi(u, 5);
      r.area = hd(u, 0);
      r.r_t = hd(u, 1);
      r.grazing = hd(u, 2);
      r.margin = hd(u, 3);
      r.r50 = hd(u, 4);
      r.rmax = hd(u, 5);
      r.capw = hd(u, 6);
      r.f0 = hd(u, 7);
      for (int a = 0; a < 3; ++a)
        r.c_off[a] = hd(u, 8 + a);
      for (int a = 0; a < 9; ++a)
        r.S[a] = hd(u, 11 + a);
      for (int i = 0; i < kNRay; ++i)
        r.r[i] = hr(u, i);
    }
  }
  const std::vector<RayRec> all = comm.allgatherv(rec);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  RaysOut o;
  o.rcap = rcap;
  o.floor = floorL;
  const std::size_t M = std::size_t(m);
  o.verdict.assign(M, kRayUntested);
  o.v5_long.assign(M, 0);
  o.half.assign(M, 0);
  o.rays.assign(M * kNRay, nan);
  for (auto* v : {&o.area, &o.r_t, &o.grazing, &o.margin, &o.r50, &o.rmax, &o.capw, &o.f0})
    v->assign(M, nan);
  o.c_off.assign(3 * M, nan);
  o.S.assign(9 * M, nan);
  o.images.assign(M, 0);
  o.band.assign(2 * M, 0);
  for (const RayRec& r : all) {
    const std::size_t i = std::size_t(r.win);
    o.verdict[i] = r.verdict;
    o.v5_long[i] = r.v5_long;
    o.half[i] = r.half;
    o.images[i] = r.images;
    o.band[2 * i] = r.band[0];
    o.band[2 * i + 1] = r.band[1];
    o.area[i] = r.area;
    o.r_t[i] = r.r_t;
    o.grazing[i] = r.grazing;
    o.margin[i] = r.margin;
    o.r50[i] = r.r50;
    o.rmax[i] = r.rmax;
    o.capw[i] = r.capw;
    o.f0[i] = r.f0;
    for (int a = 0; a < 3; ++a)
      o.c_off[3 * i + std::size_t(a)] = r.c_off[a];
    for (int a = 0; a < 9; ++a)
      o.S[9 * i + std::size_t(a)] = r.S[a];
    for (int k = 0; k < kNRay; ++k)
      o.rays[i * kNRay + std::size_t(k)] = r.r[k];
  }
  return o;
}

void windowAnchor(const double* xw, long m, std::array<int, 3> cells, std::array<double, 3> h,
                  std::array<double, 3> corner, std::array<double, 3> L, std::int64_t* anc,
                  double* xoff) {
  for (long i = 0; i < m; ++i)
    for (int a = 0; a < 3; ++a) {
      const double wr = npMod(xw[3 * i + a] - corner[std::size_t(a)], L[std::size_t(a)]);
      std::int64_t k = std::int64_t(std::floor(wr / h[std::size_t(a)]));
      k = ((k % cells[std::size_t(a)]) + cells[std::size_t(a)]) % cells[std::size_t(a)];
      anc[3 * i + a] = k;
      xoff[3 * i + a] =
          xw[3 * i + a] - (corner[std::size_t(a)] + (double(k) + 0.5) * h[std::size_t(a)]);
    }
}

#endif  // PECLET_PNM_MORSE_STAGES_IDS_RAYS_HPP
