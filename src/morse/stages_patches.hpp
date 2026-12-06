#ifndef PECLET_PNM_MORSE_STAGES_PATCHES_HPP
#define PECLET_PNM_MORSE_STAGES_PATCHES_HPP
/// Morse stages, P9 (patch top faces, net voxel geometry, images: SceneQueries::patches) and
/// P11 (the pore moments: SceneQueries::moments).
/// Included in place by stages.cpp inside namespace pnm::morse.

namespace {

/// One row of P7's face table with its face data, as routed to the patch's owner rank.
struct P9Row {
  std::int64_t fid = 0;
  std::int32_t slot = 0, la = 0, lb = 0;  ///< merged labels of the face's cell and its +d cell
  std::int8_t mult = 1, pad[3] = {0, 0, 0};
  double val = 0, w0 = 0;  ///< 0.5 (sdf_c + sdf_{c+e_d}); opn(c + e_d) h_e h_f
};

/// morse_net3.mi: v - L round(v / L) (numpy round: half to even).
void miP9(const double* v, const double* L, double* out) {
  for (int a = 0; a < 3; ++a)
    out[a] = v[a] - L[a] * std::nearbyint(v[a] / L[a]);
}

long pyModL(long a, long n) {
  const long r = a % n;
  return r < 0 ? r + n : r;
}

}  // namespace

/// P9 rows in the patch table's face order.
static void sortPatchFaceRows(std::vector<P9Row>& rows) {
  // scene_path_g.patch_table's face order: slot, then non-tie first, value descending, fid
  // ascending
  std::sort(rows.begin(), rows.end(), [](const P9Row& x, const P9Row& y) {
    if (x.slot != y.slot)
      return x.slot < y.slot;
    const bool tx = x.mult >= 2, ty = y.mult >= 2;
    if (tx != ty)
      return ty;
    if (x.val != y.val)
      return x.val > y.val;
    return x.fid < y.fid;
  });
}

/// The rows [i0, i1) of patch sl (i0 advanced to its first row); throws unless the first row is
/// the device top face.
static std::size_t patchRowRange(const std::vector<P9Row>& rows, const std::vector<long>& top,
                                 long sl, std::size_t& i0) {
  while (i0 < rows.size() && rows[i0].slot < sl)
    ++i0;
  std::size_t i1 = i0;
  while (i1 < rows.size() && rows[i1].slot == sl)
    ++i1;
  if (i1 == i0 || rows[i0].fid != top[std::size_t(sl)] || rows[i0].mult >= 2)
    throw std::runtime_error("morse patches: patch " + std::to_string(sl) +
                             ": the sorted first face is not the device top face");
  return i1;
}

/// Patch P's face counts, tie count, maximum value and normal from its rows [i0, i1).
static void patchCounts(const std::vector<P9Row>& rows, std::size_t i0, std::size_t i1,
                        const P9Row& f0, PatchRec& P) {
  // counts (H.8.3: units of 1/12) and the normal from the signed counts
  P.vmax = f0.val;
  for (std::size_t r = i0; r < i1; ++r) {
    const P9Row& w = rows[r];
    const int d = int(w.fid % 3);
    const long sg = w.la < w.lb ? 1 : -1;
    P.ntie += w.mult >= 2 ? 1 : 0;
    P.cnt12[d] += sg * (12 / w.mult);
    P.nfaces12 += 12 / w.mult;
    if (w.val > P.vmax)
      P.vmax = w.val;
  }
  {
    double cf[3];
    for (int a = 0; a < 3; ++a)
      cf[a] = double(P.ntie ? P.cnt12[a] : P.cnt12[a] / 12);
    if (cf[0] != 0.0 || cf[1] != 0.0 || cf[2] != 0.0) {
      const double nrm = std::sqrt(cf[0] * cf[0] + cf[1] * cf[1] + cf[2] * cf[2]);
      for (int a = 0; a < 3; ++a)
        P.n0[a] = cf[a] / nrm;
    } else {
      for (int a = 0; a < 3; ++a)
        P.n0[a] = std::numeric_limits<double>::quiet_NaN();
    }
  }
}

/// Patch P's area, centroid offset, area vector and second moments from its rows [i0, i1).
template <class AncOf>
static void patchFaceSums(const std::vector<P9Row>& rows, std::size_t i0, std::size_t i1,
                          const long* N, const std::array<double, 3>& h, const AncOf& ancOf,
                          PatchRec& P) {
  // voxel sums about the top face's lower cell (R2: double h, weights 1/|S_f|), face order
  const std::size_t m = i1 - i0;
  std::vector<double> rel(3 * m), ww(m);
  for (std::size_t j = 0; j < m; ++j) {
    const P9Row& w = rows[i0 + j];
    const int d = int(w.fid % 3);
    std::int64_t ca[3];
    ancOf(w.fid / 3, ca);
    for (int a = 0; a < 3; ++a) {
      const long dd = pyModL(long(ca[a] - P.top_anc[a]) + N[a] / 2, N[a]) - N[a] / 2;
      const double off = a == d ? 0.5 * h[std::size_t(a)] : 0.0;
      rel[3 * j + std::size_t(a)] = double(dd) * h[std::size_t(a)] + off;
    }
    ww[j] = w.w0 * (1.0 / double(w.mult));
  }
  double W = 0.0;
  for (std::size_t j = 0; j < m; ++j)
    W += ww[j];
  P.area = W;
  double sc[3] = {0.0, 0.0, 0.0};
  for (std::size_t j = 0; j < m; ++j)
    for (int a = 0; a < 3; ++a)
      sc[a] += ww[j] * rel[3 * j + std::size_t(a)];
  for (int a = 0; a < 3; ++a)
    P.cen[a] = sc[a] / W;
  for (std::size_t j = 0; j < m; ++j) {
    const P9Row& w = rows[i0 + j];
    P.avec[w.fid % 3] += ww[j] * double(w.la < w.lb ? 1 : -1);
    double dc[3];
    for (int a = 0; a < 3; ++a)
      dc[a] = rel[3 * j + std::size_t(a)] - P.cen[a];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        P.mom[3 * a + b] += ww[j] * dc[a] * dc[b];
  }
}

/// Patch P's wrapped centroid and its two ascent starts (the top face's cell centres).
static void patchCentroidAndStarts(PatchRec& P, const P9Row& f0, long sl, const long* N,
                                   const std::array<double, 3>& corner,
                                   const std::array<double, 3>& h, const double* Lv) {
  // pnm's wrapped centroid (morse_net3.patch_images): corner + mod(base(anc) + cen - corner, L)
  for (int a = 0; a < 3; ++a) {
    const std::size_t u = std::size_t(a);
    const double cb = (corner[u] + (double(P.top_anc[a]) + 0.5) * h[u]) + P.cen[a];
    P.c[a] = corner[u] + npMod(cb - corner[u], Lv[a]);
  }
  // the ascent starts: centres of the top face's cells, x_A in pore a
  {
    const int d = P.top_d;
    std::int64_t up[3] = {P.top_anc[0], P.top_anc[1], P.top_anc[2]};
    up[d] = (up[d] + 1) % N[d];
    const std::int64_t* lo = P.top_anc;
    const std::int64_t* xa_anc = nullptr;
    double sgn = 0.0;
    if (f0.la == P.a && f0.lb == P.b) {
      xa_anc = lo;
      sgn = 1.0;
    } else if (f0.lb == P.a && f0.la == P.b) {
      xa_anc = up;
      sgn = -1.0;
    } else {
      throw std::runtime_error("morse patches: patch " + std::to_string(sl) +
                               ": top face cells do not carry its pair");
    }
    for (int a = 0; a < 3; ++a) {
      const std::size_t u = std::size_t(a);
      P.x0[0][a] = corner[u] + (double(xa_anc[a]) + 0.5) * h[u];
      const double e = a == d ? h[u] : 0.0;
      P.x0[1][a] = sgn > 0 ? P.x0[0][a] + e : P.x0[0][a] - e;
    }
  }
}

/// The two ascent starts of each patch, 3 per start.
static std::vector<double> patchAscentStarts(const std::vector<PatchRec>& mine, const long na) {
  std::vector<double> x0(std::size_t(3 * na));
  for (std::size_t u = 0; u < mine.size(); ++u)
    for (int sd = 0; sd < 2; ++sd)
      for (int a = 0; a < 3; ++a)
        x0[6 * u + 3 * std::size_t(sd) + std::size_t(a)] = mine[u].x0[sd][a];
  return x0;
}

/// The patch ascents' Verlet fallbacks and largest active set into o; throws on an active-set
/// overflow.
static void countPatchAscents(Kokkos::View<std::int32_t*, Mem> FB,
                              Kokkos::View<std::int32_t*, Mem> MA, const long na, PatchesOut& o) {
  long over = 0, fb = 0;
  int ma = 0;
  Kokkos::parallel_reduce(
      "morse_p9_asc_counters", Kokkos::RangePolicy<Exec>(0, na),
      KOKKOS_LAMBDA(long i, long& ov, long& f1, int& m1) {
        const int a = MA(i) < 0 ? -MA(i) : MA(i);
        if (MA(i) < 0)
          ++ov;
        f1 += FB(i);
        if (a > m1)
          m1 = a;
      },
      over, fb, Kokkos::Max<int>(ma));
  o.verlet_fallbacks = fb;
  o.max_active = ma;
  if (over > 0)
    throw std::runtime_error("morse patches: " + std::to_string(over) +
                             " patch ascents met an active set above " +
                             std::to_string(kActiveCap) + " (M.1.3, R-M6)");
}

/// morse_net3.build's kid: pre-merge key -> pre-merge id (1-based).
static std::map<KeyV, long> preMergeIds(const PatchTables& tb) {
  std::map<KeyV, long> kid;
  for (long i = 0; i < tb.n_pre; ++i) {
    const std::uint64_t* r = tb.keys + std::size_t(i) * kCertKeyCap;
    kid.emplace(KeyV(r, r + tb.key_n[i]), i + 1);
  }
  return kid;
}

/// Patch P's two ascent ends: certified pre-merge id (epre), point (exM) and the why bits 0, 1.
static void patchEnds(PatchRec& P, const long* pq, const std::size_t u, const std::vector<int>& res,
                      const std::vector<double>& xm, const std::map<KeyV, long>& kid,
                      const IdentState& st, const PatchTables& tb) {
  for (int sd = 0; sd < 2; ++sd) {
    const std::size_t i = 2 * u + std::size_t(sd);
    P.epre[sd] = 0;
    if (res[i] >= 0) {
      const auto it = kid.find(st.keyList[std::size_t(res[i])]);
      if (it != kid.end())
        P.epre[sd] = std::int32_t(it->second);
    }
    for (int a = 0; a < 3; ++a)
      P.exM[sd][a] = xm[3 * i + std::size_t(a)];
    if (P.epre[sd] == 0 || tb.lab_map[P.epre[sd]] != pq[sd])
      P.why |= std::int8_t(1 << sd);
  }
}

/// Patch P's image vector k, the end offsets delta and ell, and the residual (G-IMG.4).
static void patchImages(PatchRec& P, const long* pq, const PatchTables& tb,
                        const std::array<double, 3>& corner, const std::array<double, 3>& h,
                        const double* Lv, const double Lb, const SceneData<Mem>& s) {
  auto Xs = [&](long q, double* out) {  // stored centre of merged pore q (1-based)
    const long pre = long(tb.reps[q - 1]) - 1;
    for (int a = 0; a < 3; ++a) {
      const std::size_t u = std::size_t(a), v = std::size_t(3 * pre + a);
      out[a] = (corner[u] + (double(tb.anchor[v]) + 0.5) * h[u]) + tb.offset[v];
    }
  };
  double mca[3], t[3];
  for (int a = 0; a < 3; ++a)
    t[a] = P.c[a] - P.x0[0][a];
  miP9(t, Lv, mca);
  if (std::max({std::fabs(mca[0]), std::fabs(mca[1]), std::fabs(mca[2])}) > 0.5 * Lb - s.h_max)
    P.why |= std::int8_t(4);
  double XA[3], XB[3], lA[3], lB[3], dX[3];
  Xs(P.a, XA);
  Xs(P.b, XB);
  for (int a = 0; a < 3; ++a)
    t[a] = P.c[a] - XA[a];
  miP9(t, Lv, lA);
  for (int a = 0; a < 3; ++a)
    t[a] = P.c[a] - XB[a];
  miP9(t, Lv, lB);
  for (int a = 0; a < 3; ++a)
    dX[a] = XB[a] - XA[a];
  if (P.why) {  // G-IMG.4 min-image fallback, delta = 0
    for (int a = 0; a < 3; ++a)
      P.k[a] = std::int64_t(std::nearbyint((P.c[a] - XB[a]) / Lb)) -
               std::int64_t(std::nearbyint((P.c[a] - XA[a]) / Lb));
  } else {
    double U[2][3];
    for (int sd = 0; sd < 2; ++sd) {  // lift: M if m is p's top, else M + mi(X_p - M)
      const long q = pq[sd];
      const double* xM = P.exM[sd];
      if (long(tb.reps[q - 1]) == long(P.epre[sd])) {
        for (int a = 0; a < 3; ++a)
          U[sd][a] = xM[a];
      } else {
        const long rp = long(tb.reps[q - 1]) - 1;
        double v[3], tt[3];
        for (int a = 0; a < 3; ++a)
          v[a] = tb.X[3 * rp + a] - xM[a];
        miP9(v, Lv, tt);
        const double r2 = std::max({std::fabs(tt[0]), std::fabs(tt[1]), std::fabs(tt[2])}) / Lb;
        if (r2 > P.rx2)
          P.rx2 = r2;
        for (int a = 0; a < 3; ++a)
          U[sd][a] = xM[a] + tt[a];
      }
    }
    for (int a = 0; a < 3; ++a) {
      P.k[a] = std::int64_t(std::nearbyint(((U[1][a] - U[0][a]) - dX[a]) / Lb));
      const double cu = P.x0[0][a] + mca[a];
      P.delta[0][a] = std::int64_t(std::nearbyint(((cu - U[0][a]) - lA[a]) / Lb));
      P.delta[1][a] = std::int64_t(std::nearbyint(((cu - U[1][a]) - lB[a]) / Lb));
    }
  }
  double rmax = 0.0;
  for (int a = 0; a < 3; ++a) {
    P.ell[0][a] = lA[a] + Lb * double(P.delta[0][a]);
    P.ell[1][a] = lB[a] + Lb * double(P.delta[1][a]);
    rmax = std::max(rmax, std::fabs(((P.ell[0][a] - P.ell[1][a]) - dX[a]) - Lb * double(P.k[a])));
  }
  P.res = rmax / Lb;
}

PatchesOut SceneQueries::patches(const float* sdf, const std::int32_t* lab, const double* ox,
                                 const double* oy, const double* oz, std::array<int, 3> cells,
                                 std::array<double, 3> h, std::array<double, 3> corner,
                                 long n_patches, const std::int64_t* face_fid,
                                 const std::int32_t* face_slot, const std::int8_t* face_mult,
                                 long n_rows, const PatchTables& tb, AscentParams p,
                                 bool use_mpi) const {
  const SceneData<Mem> s = impl_->s;
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse patches: this build has no MPI (PECLET_PNM_MPI)");
#endif
  const int nranks = comm.size(), rank = comm.rank();
  collectiveThrow(comm, (s.L[0] == s.L[1] && s.L[0] == s.L[2])
                            ? std::string()
                            : std::string("morse patches: L.2.1 is defined for a cubic box only"));
  const double Lv[3] = {s.L[0], s.L[1], s.L[2]};
  const double Lb = s.L[0];
  const long np_ = n_patches;
  PatchesOut o;
  // ---- the block's sdf, merged labels and openness with the g = 1 halo
  BlockHalo<float, Mem> haloF(comm, cells);
  BlockHalo<std::int32_t, Mem> haloL(comm, cells);
  BlockHalo<double, Mem> haloO(comm, cells);
  const auto bo = haloL.origin();
  CompletionGeo g;
  g.nx = haloL.size()[0];
  g.ny = haloL.size()[1];
  g.nz = haloL.size()[2];
  g.ex = g.nx + 2;
  g.ey = g.ny + 2;
  g.ez = g.nz + 2;
  const long nc = long(g.nx) * g.ny * g.nz, ne = haloL.numExt();
  Kokkos::View<float*, Mem> FE("morse_p9_sdf", ne);
  Kokkos::View<std::int32_t*, Mem> LE("morse_p9_lab", ne);
  Kokkos::View<double*, Mem> OE[3] = {Kokkos::View<double*, Mem>("morse_p9_ox", ne),
                                      Kokkos::View<double*, Mem>("morse_p9_oy", ne),
                                      Kokkos::View<double*, Mem>("morse_p9_oz", ne)};
  {
    using HostU = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::View<float*, Mem> f0("morse_p9_f0", nc);
    Kokkos::View<std::int32_t*, Mem> l0("morse_p9_l0", nc);
    Kokkos::deep_copy(f0, Kokkos::View<const float*, Kokkos::HostSpace, HostU>(sdf, nc));
    Kokkos::deep_copy(l0, Kokkos::View<const std::int32_t*, Kokkos::HostSpace, HostU>(lab, nc));
    Kokkos::parallel_for(
        "morse_p9_stage", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
          const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                    iz = int(q / (long(g.nx) * g.ny));
          const long e = g.ext(ix + 1, iy + 1, iz + 1);
          FE(e) = f0(q);
          LE(e) = l0(q);
        });
    const double* src[3] = {ox, oy, oz};
    for (int d = 0; d < 3; ++d) {
      Kokkos::View<double*, Mem> o0("morse_p9_o0", nc);
      Kokkos::deep_copy(o0, Kokkos::View<const double*, Kokkos::HostSpace, HostU>(src[d], nc));
      const Kokkos::View<double*, Mem> od = OE[d];
      Kokkos::parallel_for(
          "morse_p9_stage_open", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
            const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                      iz = int(q / (long(g.nx) * g.ny));
            od(g.ext(ix + 1, iy + 1, iz + 1)) = o0(q);
          });
    }
    Kokkos::fence();
  }
  haloF.exchange(FE);
  haloL.exchange(LE);
  for (int d = 0; d < 3; ++d)
    haloO.exchange(OE[d]);
  // ---- per row (device): value, weight, the two labels
  const long nr = n_rows;
  const auto FID = upload(std::vector<std::int64_t>(face_fid, face_fid + nr), "morse_p9_fid");
  const auto SL = upload(std::vector<std::int32_t>(face_slot, face_slot + nr), "morse_p9_slot");
  const auto MU = upload(std::vector<std::int8_t>(face_mult, face_mult + nr), "morse_p9_mult");
  Kokkos::View<double*, Mem> VAL("morse_p9_val", nr), W0("morse_p9_w0", nr);
  Kokkos::View<std::int32_t*, Mem> LA("morse_p9_la", nr), LB("morse_p9_lb", nr);
  // scene_path_g.patch_table: area_d = (h_y h_z, h_x h_z, h_x h_y), double h
  const double ar0 = h[1] * h[2], ar1 = h[0] * h[2], ar2 = h[0] * h[1];
  const long gx = cells[0], gy = cells[1];
  const long b0 = bo[0], b1 = bo[1], b2 = bo[2];
  const Kokkos::View<double*, Mem> OX = OE[0], OY = OE[1], OZ = OE[2];
  long bad = 0;
  Kokkos::parallel_reduce(
      "morse_p9_rows", Kokkos::RangePolicy<Exec>(0, nr),
      KOKKOS_LAMBDA(long r, long& b) {
        const std::int64_t fid = FID(r);
        const std::int64_t gid = fid / 3;
        const int d = int(fid % 3);
        const long lx = long(gid % gx) - b0, ly = long((gid / gx) % gy) - b1,
                   lz = long(gid / (gx * gy)) - b2;
        if (fid < 0 || lx < 0 || ly < 0 || lz < 0 || lx >= g.nx || ly >= g.ny || lz >= g.nz ||
            SL(r) < 0 || SL(r) >= np_ || MU(r) < 1 || MU(r) > 12) {
          b += 1;
          return;
        }
        const long c = g.ext(int(lx) + 1, int(ly) + 1, int(lz) + 1);
        const long nb =
            g.ext(int(lx) + 1 + (d == 0), int(ly) + 1 + (d == 1), int(lz) + 1 + (d == 2));
        VAL(r) = 0.5 * (double(FE(c)) + double(FE(nb)));
        LA(r) = LE(c);
        LB(r) = LE(nb);
        const double opn = faceOpenness(OX, OY, OZ, d, nb);
        W0(r) = opn * (d == 0 ? ar0 : (d == 1 ? ar1 : ar2));
      },
      bad);
  collectiveThrow(comm, bad > 0 ? "morse patches: a face-table row outside this rank's block, "
                                  "its slot range or |S_f| in [1, 12]"
                                : std::string());
  // ---- top face (M.1.6): non-tie, value max, then fid min; device segmented reduction (exact)
  std::vector<double> vmx(std::size_t(np_), -std::numeric_limits<double>::infinity());
  std::vector<long> top(std::size_t(np_), std::numeric_limits<long>::max());
  {
    auto VMX = upload(vmx, "morse_p9_vmax");
    Kokkos::parallel_for(
        "morse_p9_vmax", Kokkos::RangePolicy<Exec>(0, nr), KOKKOS_LAMBDA(long r) {
          if (MU(r) < 2)
            Kokkos::atomic_max(&VMX(SL(r)), VAL(r));
        });
    download(VMX, vmx.data());
    comm.allreduceMax(vmx);
    VMX = upload(vmx, "morse_p9_vmax");
    auto TOP = upload(top, "morse_p9_top");
    Kokkos::parallel_for(
        "morse_p9_top", Kokkos::RangePolicy<Exec>(0, nr), KOKKOS_LAMBDA(long r) {
          if (MU(r) < 2 && VAL(r) == VMX(SL(r)))
            Kokkos::atomic_min(&TOP(SL(r)), long(FID(r)));
        });
    download(TOP, top.data());
    comm.allreduceMin(top);
  }
  {
    long none = 0;
    for (const long t : top)
      none += t == std::numeric_limits<long>::max() ? 1 : 0;
    collectiveThrow(comm, none > 0 ? "morse patches: " + std::to_string(none) +
                                         " patches without a non-tie face (H.8.3)"
                                   : std::string());
  }
  // ---- T1 root (oracle patch order): min fid over core faces (f32 > 0 on both cells, film_hop's
  // core predicate), else over all the patch's rows; device atomic min (exact), allreduced
  std::vector<long> rcore(std::size_t(np_), std::numeric_limits<long>::max()), rall = rcore;
  {
    auto RC = upload(rcore, "morse_p9_rcore");
    auto RA = upload(rall, "morse_p9_rall");
    Kokkos::parallel_for(
        "morse_p9_root", Kokkos::RangePolicy<Exec>(0, nr), KOKKOS_LAMBDA(long r) {
          const std::int64_t fid = FID(r);
          const std::int64_t gid = fid / 3;
          const int d = int(fid % 3);
          const int lx = int(long(gid % gx) - b0), ly = int(long((gid / gx) % gy) - b1),
                    lz = int(long(gid / (gx * gy)) - b2);
          const long c = g.ext(lx + 1, ly + 1, lz + 1);
          const long nb = g.ext(lx + 1 + (d == 0), ly + 1 + (d == 1), lz + 1 + (d == 2));
          Kokkos::atomic_min(&RA(SL(r)), long(fid));
          if (FE(c) > 0.0f && FE(nb) > 0.0f)
            Kokkos::atomic_min(&RC(SL(r)), long(fid));
        });
    download(RC, rcore.data());
    download(RA, rall.data());
    comm.allreduceMin(rcore);
    comm.allreduceMin(rall);
  }
  o.faces = comm.allreduceSum(nr);
  // ---- rows to the patch's owner (slot mod n_ranks)
  std::vector<P9Row> rows;
  {
    const std::size_t nru = static_cast<std::size_t>(nr);
    std::vector<double> val(nru), w0(nru);
    std::vector<std::int32_t> la(nru), lb(nru);
    download(VAL, val.data());
    download(W0, w0.data());
    download(LA, la.data());
    download(LB, lb.data());
    std::vector<std::vector<P9Row>> send(static_cast<std::size_t>(nranks));
    for (long r = 0; r < nr; ++r) {
      P9Row w;
      w.fid = face_fid[r];
      w.slot = face_slot[r];
      w.mult = face_mult[r];
      w.la = la[std::size_t(r)];
      w.lb = lb[std::size_t(r)];
      w.val = val[std::size_t(r)];
      w.w0 = w0[std::size_t(r)];
      send[std::size_t(w.slot % nranks)].push_back(w);
    }
    for (auto& v : comm.alltoallv(send))
      rows.insert(rows.end(), v.begin(), v.end());
  }
  sortPatchFaceRows(rows);
  const long N[3] = {cells[0], cells[1], cells[2]};
  auto ancOf = [&](std::int64_t gid, std::int64_t* a) {
    a[0] = gid % N[0];
    a[1] = (gid / N[0]) % N[1];
    a[2] = gid / (N[0] * N[1]);
  };
  std::vector<PatchRec> mine;
  std::string err;
  try {
    std::size_t i0 = 0;
    for (long sl = rank; sl < np_; sl += nranks) {
      std::size_t i1 = patchRowRange(rows, top, sl, i0);
      const P9Row& f0 = rows[i0];
      PatchRec P;
      P.slot = sl;
      P.a = std::min(f0.la, f0.lb);
      P.b = std::max(f0.la, f0.lb);
      P.top_fid = f0.fid;
      P.root = rcore[std::size_t(sl)] != std::numeric_limits<long>::max() ? rcore[std::size_t(sl)]
                                                                          : rall[std::size_t(sl)];
      P.top_d = int(f0.fid % 3);
      ancOf(f0.fid / 3, P.top_anc);
      patchCounts(rows, i0, i1, f0, P);
      patchFaceSums(rows, i0, i1, N, h, ancOf, P);
      patchCentroidAndStarts(P, f0, sl, N, corner, h, Lv);
      mine.push_back(P);
      i0 = i1;
    }
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  // ---- two ascents per patch (morse_net3.asc_ends: ASC s0 = h_min / 20 at the production s_max,
  // IDENT with a fresh memo, the certified maximum)
  try {
    const long na = 2 * long(mine.size());
    o.ascents = na;
    std::vector<double> x0 = patchAscentStarts(mine, na);
    AscentConsts k;
    k.h_min = s.h_min;
    k.s0 = s.h_min / 20.0;
    k.smax = p.max_step > 0.0 ? p.max_step : s.h_min / 8.0;
    k.smin = 1e-7 * s.h_min;
    k.maxit = long(std::nearbyint(20000.0 * pyMax(1.0, (s.h_min / 8.0) / k.smax)));
    const auto X0 = upload(x0, "morse_p9_x0");
    Kokkos::View<double*, Mem> Y("morse_p9_y", 3 * na);
    Kokkos::View<std::int8_t*, Mem> FL("morse_p9_flag", na);
    Kokkos::View<std::int32_t*, Mem> RB("morse_p9_rb", na), FB("morse_p9_fb", na),
        MA("morse_p9_ma", na);
    SView SS("morse_p9_S", na);
    Kokkos::View<int*, Mem> KS("morse_p9_kept", na);
    Kokkos::parallel_for(
        "morse_p9_asc", Kokkos::RangePolicy<Exec>(0, na), KOKKOS_LAMBDA(long i) {
          const double xs[3] = {X0(3 * i), X0(3 * i + 1), X0(3 * i + 2)};
          AscentScratch w;
          AscentResultPoint r;
          ascendOne(s, xs, k, w, r);
          for (int a = 0; a < 3; ++a)
            Y(3 * i + a) = r.y[a];
          FL(i) = std::int8_t(r.flag);
          const int kept = r.nS < kSCap ? r.nS : kSCap;
          KS(i) = kept;
          for (int a = 0; a < kSCap; ++a)
            SS(i, a) = a < kept ? r.S[a] : 0;
          RB(i) = r.rebuilds;
          FB(i) = r.fallbacks;
          MA(i) = r.activeOverflow ? -r.maxActive : r.maxActive;
        });
    countPatchAscents(FB, MA, na, o);
    Kokkos::View<int*, Mem> RES("morse_p9_res", na);
    Kokkos::View<std::int8_t*, Mem> CAU("morse_p9_cause", na), RUN("morse_p9_rung", na);
    Kokkos::View<double*, Mem> XM("morse_p9_xm", 3 * na);
    IdentState st;  // a fresh memo (morse_net3.patch_images: the windows' IDENT stats stay theirs)
    long rg[kRungs] = {0, 0, 0, 0}, rs[kRungs] = {0, 0, 0, 0};
    identStarts(*this, s, impl_->owner, impl_->share, st, Y, SS, KS, FL, na, RES, CAU, RUN, XM, rg,
                rs);
    o.ident_solves = long(st.memo.size());
    std::vector<double> xm(std::size_t(3 * na));
    std::vector<int> res(static_cast<std::size_t>(na));
    download(XM, xm.data());
    download(RES, res.data());
    // morse_net3.build's kid (key -> pre-merge id), Xs and Xp
    std::map<KeyV, long> kid = preMergeIds(tb);
    for (std::size_t u = 0; u < mine.size(); ++u) {
      PatchRec& P = mine[u];
      const long pq[2] = {P.a, P.b};
      patchEnds(P, pq, u, res, xm, kid, st, tb);
      patchImages(P, pq, tb, corner, h, Lv, Lb, s);
    }
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  o.patch.assign(std::size_t(np_), PatchRec{});
  for (const PatchRec& P : comm.allgatherv(mine))
    o.patch[std::size_t(P.slot)] = P;
  return o;
}

// ------------------------------------------------------------------ P11
/// P11's collective checks: the labels cover this rank's ORB block and none exceeds n_merged.
static void checkMomentLabels(const Comm& comm, const std::int32_t* lab, long n_lab, const long nc,
                              const long nm) {
  collectiveThrow(comm, n_lab == nc ? std::string()
                                    : std::string("morse moments: labels do not match this rank's "
                                                  "ORB block (") +
                                          std::to_string(n_lab) + " cells, block " +
                                          std::to_string(nc) + ")");
  {
    long bad = 0;
    for (long i = 0; i < n_lab && n_lab == nc; ++i)
      bad += (lab[i] > nm) ? 1 : 0;
    collectiveThrow(
        comm, bad == 0 ? std::string()
                       : std::string("morse moments: ") + std::to_string(bad) +
                             " cells carry a merged label above n_merged = " + std::to_string(nm));
  }
}

/// The pre-merge id of each rank-local IDENT key (0: none).
static std::vector<std::int64_t> keyPreMergeIds(const MomentTables& tb, const IdentState& st) {
  // key -> pre-merge id (morse_net3: kid.get(key, 0)), per rank-local key once
  std::map<KeyV, long> kid;
  for (long i = 0; i < tb.n_pre; ++i) {
    const std::uint64_t* r = tb.keys + std::size_t(i) * kCertKeyCap;
    kid.emplace(KeyV(r, r + tb.key_n[i]), i + 1);
  }
  std::vector<std::int64_t> pre_of(st.keyList.size(), 0);
  for (std::size_t j = 0; j < st.keyList.size(); ++j) {
    const auto it = kid.find(st.keyList[j]);
    pre_of[j] = it == kid.end() ? 0 : it->second;
  }
  return pre_of;
}

/// The merged label of each sub-point ascent (its owner's label when unresolved), the unresolved
/// count into cnt[3] and, with subpoints, the sub-point output of o.
static std::vector<std::int32_t> subpointLabels(Kokkos::View<int*, Mem> RES,
                                                Kokkos::View<std::int32_t*, Mem> OWN,
                                                Kokkos::View<double*, Mem> X0, long na,
                                                bool subpoints,
                                                const std::vector<std::int64_t>& pre_of,
                                                const MomentTables& tb, long* cnt, MomentsOut& o) {
  std::vector<int> res(static_cast<std::size_t>(na));
  std::vector<std::int64_t> pre(subpoints ? std::size_t(na) : 0);
  std::vector<std::int32_t> own(static_cast<std::size_t>(na)), lb(static_cast<std::size_t>(na));
  download(RES, res.data());
  download(OWN, own.data());
  long unres = 0;
  for (std::size_t i = 0; i < res.size(); ++i) {
    const std::int64_t pr = res[i] >= 0 ? pre_of[std::size_t(res[i])] : 0;
    if (subpoints)
      pre[i] = pr;
    if (pr > 0) {
      lb[i] = std::int32_t(tb.lab_map[pr]);
    } else {
      lb[i] = own[i];
      ++unres;
    }
  }
  cnt[3] = unres;
  if (subpoints) {
    o.sub_x.resize(std::size_t(3 * na));
    download(X0, o.sub_x.data());
    o.sub_own = own;
    o.sub_lab = lb;
    o.sub_pre = std::move(pre);
  }
  return lb;
}

/// P11's Allreduce of the sums, counts and counters, and the oracle's finish (replicated) into o.
static void finishMoments(const Comm& comm, Kokkos::View<double**, Mem> S,
                          Kokkos::View<long long**, Mem> N, const long nm, const long* cnt,
                          const MomentsGeo& m, const MomentTables& tb, MomentsOut& o) {
  std::vector<double> Sh(std::size_t(nm * kMomSums), 0.0);
  std::vector<long> Nh(std::size_t(nm * kMomCounts), 0);
  if (nm > 0) {
    auto hS = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), S);
    auto hN = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), N);
    for (long q = 0; q < nm; ++q) {
      for (int j = 0; j < kMomSums; ++j)
        Sh[std::size_t(q * kMomSums + j)] = hS(q, j);
      for (int j = 0; j < kMomCounts; ++j)
        Nh[std::size_t(q * kMomCounts + j)] = long(hN(q, j));
    }
  }
  comm.allreduceSum(Sh);
  comm.allreduceSum(Nh);  // exact: integer counts (E-M8)
  std::vector<long> cv(cnt, cnt + 4);
  comm.allreduceSum(cv);
  o.whole_fluid = cv[0];
  o.sampled_cells = cv[1];
  o.subpoint_ascents = cv[2];
  o.subpoint_unresolved = cv[3];
  o.V.resize(std::size_t(nm));
  o.c.resize(std::size_t(3 * nm));
  o.centroid.resize(std::size_t(3 * nm));
  o.G6.resize(std::size_t(6 * nm));
  for (long q = 0; q < nm; ++q) {
    double* r = Sh.data() + q * kMomSums;
    const long nw = Nh[std::size_t(q * kMomCounts + kMomWhole)],
               ns = Nh[std::size_t(q * kMomCounts + kMomSubpt)];
    const double V = m.hv * double(nw) + m.hv8 * double(ns);  // E-M8: hv n_w + (hv / 8) n_s
    r[0] = V;
    double c[3];
    for (int a = 0; a < 3; ++a)
      c[a] = r[1 + a] / V;  // S1 / V[:, None]
    // Gm = S2 - (V c_i) c_j; gz = (G22, G21, G20, G11, G10, G00)
    const double g22 = r[9] - (V * c[2]) * c[2], g21 = r[8] - (V * c[2]) * c[1],
                 g20 = r[7] - (V * c[2]) * c[0], g11 = r[6] - (V * c[1]) * c[1],
                 g10 = r[5] - (V * c[1]) * c[0], g00 = r[4] - (V * c[0]) * c[0];
    o.V[std::size_t(q)] = V;
    for (int a = 0; a < 3; ++a) {
      o.c[std::size_t(3 * q + a)] = c[a];
      o.centroid[std::size_t(3 * q + a)] = tb.Xp[3 * q + a] + c[a];  // Xp + c
    }
    const double gz[6] = {g22, g21, g20, g11, g10, g00};
    for (int j = 0; j < 6; ++j)
      o.G6[std::size_t(6 * q + j)] = gz[j];
  }
  o.S = std::move(Sh);
  o.N = std::move(Nh);
}

MomentsOut SceneQueries::moments(const std::int32_t* lab, long n_lab, std::array<int, 3> cells,
                                 std::array<double, 3> h, std::array<double, 3> corner,
                                 const MomentTables& tb, AscentParams p, bool use_mpi,
                                 bool subpoints) const {
  const SceneData<Mem> s = impl_->s;
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse moments: this build has no MPI (PECLET_PNM_MPI)");
#endif
  MomentsOut o;
  const long nm = tb.n_merged;
  BlockHalo<std::int32_t, Mem> haloL(comm, cells);
  const auto bo = haloL.origin();
  MomentsGeo m;
  m.g.nx = haloL.size()[0];
  m.g.ny = haloL.size()[1];
  m.g.nz = haloL.size()[2];
  m.g.ex = m.g.nx + 2;
  m.g.ey = m.g.ny + 2;
  m.g.ez = m.g.nz + 2;
  const long nc = long(m.g.nx) * m.g.ny * m.g.nz, ne = haloL.numExt();
  checkMomentLabels(comm, lab, n_lab, nc, nm);
  for (int a = 0; a < 3; ++a) {
    m.corner[a] = corner[std::size_t(a)];
    m.h[a] = h[std::size_t(a)];
    m.L[a] = s.L[a];
  }
  const double hmax = std::max({h[0], h[1], h[2]});
  m.thr = std::sqrt(3.0) / 2.0 * hmax;  // np.sqrt(3) / 2 * float(h.max())
  m.hv = (h[0] * h[1]) * h[2];          // np.prod(h)
  m.hv8 = m.hv / double(kMomSub);       // hv / len(off)
  momentsOffsets(m);
  const long ox = bo[0], oy = bo[1], oz = bo[2];
  Kokkos::View<std::int32_t*, Mem> LE("morse_p11_lab", ne);
  {
    using HostU = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::View<std::int32_t*, Mem> l0("morse_p11_l0", nc);
    Kokkos::deep_copy(l0, Kokkos::View<const std::int32_t*, Kokkos::HostSpace, HostU>(lab, nc));
    const CompletionGeo g = m.g;
    Kokkos::parallel_for(
        "morse_p11_stage", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
          const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                    iz = int(q / (long(g.nx) * g.ny));
          LE(g.ext(ix + 1, iy + 1, iz + 1)) = l0(q);
        });
    Kokkos::fence();
  }
  haloL.exchange(LE);
  std::vector<double> xp(std::size_t(3 * nm));
  for (std::size_t i = 0; i < xp.size(); ++i)
    xp[i] = tb.Xp[i];
  const auto XP = upload(xp, "morse_p11_xp");
  Kokkos::View<double**, Mem> S("morse_p11_S", nm > 0 ? nm : 1, kMomSums);
  Kokkos::View<long long**, Mem> N("morse_p11_N", nm > 0 ? nm : 1, kMomCounts);  // E-M8
  std::string err;
  long cnt[4] = {0, 0, 0, 0};  // whole fluid, sampled, ascents, unresolved (this rank)
  try {
    // ---- pass A (one thread per owned cell): whole fluid cells, non-boundary sub-points; the
    // boundary cells' fluid sub-points are marked for IDENT (bit k = sub-point k)
    Kokkos::View<std::uint8_t*, Mem> MK("morse_p11_mask", nc);
    long wf = 0, sc = 0;
    Kokkos::parallel_reduce(
        "morse_p11_cells", Kokkos::RangePolicy<Exec>(0, nc),
        KOKKOS_LAMBDA(long q, long& w1, long& s1) {
          const int ix = int(q % m.g.nx), iy = int((q / m.g.nx) % m.g.ny),
                    iz = int(q / (long(m.g.nx) * m.g.ny));
          const std::int32_t own = LE(m.g.ext(ix + 1, iy + 1, iz + 1));
          const bool bd = momBoundary(LE, m.g, ix, iy, iz);
          Real c[3];
          m.centre(ox + ix, oy + iy, oz + iz, c);
          const Real f = phiCoarse(s, c);
          std::uint8_t mask = 0;
          if (Kokkos::fabs(f) >= m.thr && !bd) {
            if (f > 0 && own > 0) {
              momAccumulate(S, N, XP, m, c, own, m.hv, kMomWhole);
              ++w1;
            }
          } else {
            ++s1;
            for (int k = 0; k < kMomSub; ++k) {
              const Real x[3] = {c[0] + m.off[k][0], c[1] + m.off[k][1], c[2] + m.off[k][2]};
              if (!(phiCoarse(s, x) > 0))
                continue;
              if (bd)
                mask = std::uint8_t(mask | (1u << k));
              else if (own > 0)
                momAccumulate(S, N, XP, m, x, own, m.hv8, kMomSubpt);
            }
          }
          MK(q) = mask;
        },
        wf, sc);
    cnt[0] = wf;
    cnt[1] = sc;
    // ---- the IDENT list: boundary fluid sub-points in (cell, k) order
    Kokkos::View<long*, Mem> OFF("morse_p11_off", nc + 1);
    long na = 0;
    Kokkos::parallel_scan(
        "morse_p11_scan", Kokkos::RangePolicy<Exec>(0, nc),
        KOKKOS_LAMBDA(long q, long& acc, const bool fin) {
          if (fin)
            OFF(q) = acc;
          int b = 0;
          for (int k = 0; k < kMomSub; ++k)
            b += (MK(q) >> k) & 1;
          acc += b;
        },
        na);
    cnt[2] = na;
    Kokkos::View<double*, Mem> X0("morse_p11_x0", 3 * (na > 0 ? na : 1));
    Kokkos::View<std::int32_t*, Mem> OWN("morse_p11_own", na > 0 ? na : 1);
    Kokkos::parallel_for(
        "morse_p11_fill", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
          const std::uint8_t mask = MK(q);
          if (!mask)
            return;
          const int ix = int(q % m.g.nx), iy = int((q / m.g.nx) % m.g.ny),
                    iz = int(q / (long(m.g.nx) * m.g.ny));
          const std::int32_t own = LE(m.g.ext(ix + 1, iy + 1, iz + 1));
          Real c[3];
          m.centre(ox + ix, oy + iy, oz + iz, c);
          long j = OFF(q);
          for (int k = 0; k < kMomSub; ++k) {
            if (!((mask >> k) & 1))
              continue;
            for (int a = 0; a < 3; ++a)
              X0(3 * j + a) = c[a] + m.off[k][a];
            OWN(j) = own;
            ++j;
          }
        });
    Kokkos::fence();
    if (na > 0) {
      // ---- ASC (s0 = h_min / 20, the bed's s_max) and IDENT with a fresh memo (as P9)
      AscentConsts k;
      k.h_min = s.h_min;
      k.s0 = s.h_min / 20.0;
      k.smax = p.max_step > 0.0 ? p.max_step : s.h_min / 8.0;
      k.smin = 1e-7 * s.h_min;
      k.maxit = long(std::nearbyint(20000.0 * pyMax(1.0, (s.h_min / 8.0) / k.smax)));
      Kokkos::View<double*, Mem> Y("morse_p11_y", 3 * na);
      Kokkos::View<std::int8_t*, Mem> FL("morse_p11_flag", na);
      Kokkos::View<std::int32_t*, Mem> FB("morse_p11_fb", na), MA("morse_p11_ma", na);
      SView SS("morse_p11_S", na);
      Kokkos::View<int*, Mem> KS("morse_p11_kept", na);
      Kokkos::parallel_for(
          "morse_p11_asc", Kokkos::RangePolicy<Exec>(0, na), KOKKOS_LAMBDA(long i) {
            const double xs[3] = {X0(3 * i), X0(3 * i + 1), X0(3 * i + 2)};
            AscentScratch w;
            AscentResultPoint r;
            ascendOne(s, xs, k, w, r);
            for (int a = 0; a < 3; ++a)
              Y(3 * i + a) = r.y[a];
            FL(i) = std::int8_t(r.flag);
            const int kept = r.nS < kSCap ? r.nS : kSCap;
            KS(i) = kept;
            for (int a = 0; a < kSCap; ++a)
              SS(i, a) = a < kept ? r.S[a] : 0;
            FB(i) = r.fallbacks;
            MA(i) = r.activeOverflow ? -r.maxActive : r.maxActive;
          });
      long over = 0, fb = 0;
      int ma = 0;
      Kokkos::parallel_reduce(
          "morse_p11_asc_counters", Kokkos::RangePolicy<Exec>(0, na),
          KOKKOS_LAMBDA(long i, long& ov, long& f1, int& m1) {
            const int a = MA(i) < 0 ? -MA(i) : MA(i);
            if (MA(i) < 0)
              ++ov;
            f1 += FB(i);
            if (a > m1)
              m1 = a;
          },
          over, fb, Kokkos::Max<int>(ma));
      o.verlet_fallbacks = fb;
      o.max_active = ma;
      if (over > 0)
        throw std::runtime_error("morse moments: " + std::to_string(over) +
                                 " sub-point ascents met an active set above " +
                                 std::to_string(kActiveCap) + " (M.1.3, R-M6)");
      Kokkos::View<int*, Mem> RES("morse_p11_res", na);
      Kokkos::View<std::int8_t*, Mem> CAU("morse_p11_cause", na), RUN("morse_p11_rung", na);
      Kokkos::View<double*, Mem> XM;  // not wanted
      IdentState st;
      long rg[kRungs] = {0, 0, 0, 0}, rs[kRungs] = {0, 0, 0, 0};
      identStarts(*this, s, impl_->owner, impl_->share, st, Y, SS, KS, FL, na, RES, CAU, RUN, XM,
                  rg, rs);
      o.ident_solves = long(st.memo.size());
      std::vector<std::int64_t> pre_of = keyPreMergeIds(tb, st);
      std::vector<std::int32_t> lb =
          subpointLabels(RES, OWN, X0, na, subpoints, pre_of, tb, cnt, o);
      const auto LB = upload(lb, "morse_p11_lb");
      Kokkos::parallel_for(
          "morse_p11_sub", Kokkos::RangePolicy<Exec>(0, na), KOKKOS_LAMBDA(long i) {
            if (LB(i) <= 0)
              return;
            const Real x[3] = {X0(3 * i), X0(3 * i + 1), X0(3 * i + 2)};
            momAccumulate(S, N, XP, m, x, LB(i), m.hv8, kMomSubpt);
          });
      Kokkos::fence();
    }
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  // ---- Allreduce and the oracle's finish (replicated)
  finishMoments(comm, S, N, nm, cnt, m, tb, o);
  return o;
}

#endif  // PECLET_PNM_MORSE_STAGES_PATCHES_HPP
