#ifndef PECLET_PNM_MORSE_STAGES_PARTITION_HPP
#define PECLET_PNM_MORSE_STAGES_PARTITION_HPP
/// Morse stages, P1-P3 partition (M.1.3, M.2: SceneQueries::partition, the identification rounds
/// and the elder merge) and P4 completion (M.1.4).
/// Included in place by stages.cpp inside namespace pnm::morse.

namespace {

using Ids4 = std::array<std::uint64_t, 4>;
using KeyV = std::vector<std::uint64_t>;

/// One Ident.memo entry (morse_asc.Ident.cert): raw class, certified point, F, key (rank-local
/// index into IdentState::keyList when certified, else -1).
struct MemoRec {
  std::int8_t raw = kRawUncertified;
  double x[3] = {0, 0, 0};
  double F = 0;
  int key = -1;
};

/// Fixed-size records for the allgathervs (M.2 items 3, 4).
struct KeyRec {
  std::uint64_t id[kCertKeyCap];
  std::int32_t n;
  std::int32_t pad;
};
struct RepRec {
  KeyRec key;
  std::uint64_t T[4];
  double x[3];
  double F;
};

/// Python tuple order of keys: lexicographic, a prefix below its extensions.
bool keyLess(const std::uint64_t* a, int na, const std::uint64_t* b, int nb) {
  return std::lexicographical_compare(a, a + na, b, b + nb);
}

/// Rank-local IDENT state: the memo keyed by absolute T (numpy's Ident.memo) and the keys of its
/// certified points.
struct IdentState {
  std::map<Ids4, MemoRec> memo;
  std::map<KeyV, int> keyIndex;
  std::vector<KeyV> keyList;
  int keyOf(const std::uint64_t* k, int n) {
    KeyV v(k, k + n);
    auto it = keyIndex.find(v);
    if (it != keyIndex.end())
      return it->second;
    const int i = int(keyList.size());
    keyIndex.emplace(v, i);
    keyList.push_back(std::move(v));
    return i;
  }
};

using SView = Kokkos::View<std::uint64_t* [kSCap], Mem>;

/// Start i's certified point to xmOut(3 i ..): end e1's point EX(3 e1 ..) when the match is unique
/// (not multi, e1 >= 0), else zeros.
KOKKOS_INLINE_FUNCTION void storeMatchPoint(const Kokkos::View<double*, Mem>& xmOut,
                                            const Kokkos::View<double*, Mem>& EX, long i, long e1,
                                            bool multi) {
  for (int a = 0; a < 3; ++a)
    xmOut(3 * i + a) = (!multi && e1 >= 0) ? EX(3 * e1 + a) : 0.0;
}

/// One IDENT pass (morse_asc.identify's loop over sorted(groups), or one rung of Ident.full) over
/// m starts with sets S (kept K) at end points Y: sort-unique of S (hash, then exact), the
/// 4-subsets of each S in itertools.combinations order minus the same-particle rule, one CERT(T, 3)
/// per T not yet in the memo, and per start the distinct keys of S's certified points within
/// rho_id = 1e-3 h_min of y. Out: keyOut (rank-local key, -1) and status (0 none, 1 one, 2 multi);
/// xmOut (optional, 3m; empty: not written) the certified point of the matched key (Ident.rung's
/// M[key][0]: the first certified point within rho_id carrying that key, in certs order).
long identRound(const SceneQueries& q, Real h_min, const std::vector<int>& owner,
                const std::vector<std::int8_t>& share, IdentState& st, const SView& S,
                const Kokkos::View<int*, Mem>& K, const Kokkos::View<double*, Mem>& Y, long m,
                const Kokkos::View<int*, Mem>& keyOut,
                const Kokkos::View<std::int8_t*, Mem>& status,
                const Kokkos::View<double*, Mem>& xmOut) {
  if (m == 0)
    return 0;
  Kokkos::View<std::uint64_t*, Mem> H("morse_ident_hash", m);
  Kokkos::View<long*, Mem> ord("morse_ident_ord", m);
  Kokkos::parallel_for(
      "morse_ident_hash", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long i) {
        std::uint64_t s[kSCap];
        const int k = K(i);
        for (int e = 0; e < k; ++e)
          s[e] = S(i, e);
        H(i) = sHash(s, k);
        ord(i) = i;
      });
  const SOrder<Mem> cmp{H, S, K};
  Kokkos::sort(Exec(), ord, cmp);
  Kokkos::View<long*, Mem> grp("morse_ident_grp", m), head("morse_ident_head", m);
  long G = 0;
  Kokkos::parallel_scan(
      "morse_ident_groups", Kokkos::RangePolicy<Exec>(0, m),
      KOKKOS_LAMBDA(long p, long& acc, const bool fin) {
        const bool h = p == 0 || !cmp.sameS(ord(p), ord(p - 1));
        if (fin) {
          grp(ord(p)) = h ? acc : acc - 1;
          if (h)
            head(acc) = ord(p);
        }
        if (h)
          acc += 1;
      },
      G);
  // the distinct S to the host (O(N_S), not O(cells))
  Kokkos::View<std::uint64_t* [kSCap], Mem> HS("morse_ident_hs", G);
  Kokkos::View<int*, Mem> HK("morse_ident_hk", G);
  Kokkos::parallel_for(
      "morse_ident_heads", Kokkos::RangePolicy<Exec>(0, G), KOKKOS_LAMBDA(long g) {
        const long i = head(g);
        HK(g) = K(i);
        for (int e = 0; e < kSCap; ++e)
          HS(g, e) = e < K(i) ? S(i, e) : 0;
      });
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), HS);
  auto hk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), HK);
  // 4-subsets per group (combinations order), same-particle rule (morse_asc.Scene.same_particle)
  auto sameParticle = [&](const Ids4& T) {
    for (int a = 1; a < 4; ++a)
      if (owner[std::size_t(idLeaf(T[a]))] != owner[std::size_t(idLeaf(T[0]))] ||
          idKx(T[a]) != idKx(T[0]) || idKy(T[a]) != idKy(T[0]) || idKz(T[a]) != idKz(T[0]))
        return false;
    return share[std::size_t(idLeaf(T[0]))] != 0;
  };
  std::vector<std::vector<Ids4>> gT(static_cast<std::size_t>(G));
  std::set<Ids4> fresh;
  for (long g = 0; g < G; ++g) {
    const int k = hk(g);
    for (int a = 0; a < k; ++a)
      for (int b = a + 1; b < k; ++b)
        for (int c = b + 1; c < k; ++c)
          for (int d = c + 1; d < k; ++d) {
            const Ids4 T{hs(g, a), hs(g, b), hs(g, c), hs(g, d)};
            if (sameParticle(T))
              continue;
            gT[std::size_t(g)].push_back(T);
            if (!st.memo.count(T))
              fresh.insert(T);
          }
  }
  if (!fresh.empty()) {  // one CERT(T, 3) per new T (a pure function of T: M.2 item 2)
    const long nt = long(fresh.size());
    std::vector<std::int64_t> rows(std::size_t(nt) * 16);
    std::vector<std::int32_t> kk(std::size_t(nt), 4);
    long i = 0;
    for (const Ids4& T : fresh) {
      for (int e = 0; e < 4; ++e) {
        std::int64_t* r = &rows[std::size_t(i * 16 + e * 4)];
        r[0] = idLeaf(T[e]);
        r[1] = idKx(T[e]);
        r[2] = idKy(T[e]);
        r[3] = idKz(T[e]);
      }
      ++i;
    }
    const std::vector<CertRecord> rec = q.cert(rows.data(), kk.data(), nt, 4, 3, false);
    i = 0;
    for (const Ids4& T : fresh) {
      const CertRecord& c = rec[std::size_t(i++)];
      MemoRec r;
      r.raw = c.raw;
      for (int a = 0; a < 3; ++a)
        r.x[a] = c.x[a];
      r.F = c.F;
      if (c.raw == kRawCertified)
        r.key = st.keyOf(c.key, c.nKey);
      st.memo.emplace(T, r);
    }
  }
  // per group: its certified points (Ident.certs order), CSR
  std::vector<long> off(std::size_t(G) + 1, 0);
  std::vector<int> ek;
  std::vector<double> ex;
  for (long g = 0; g < G; ++g) {
    for (const Ids4& T : gT[std::size_t(g)]) {
      const MemoRec& r = st.memo.at(T);
      if (r.raw != kRawCertified)
        continue;
      ek.push_back(r.key);
      ex.insert(ex.end(), r.x, r.x + 3);
    }
    off[std::size_t(g) + 1] = long(ek.size());
  }
  const auto OFF = upload(off, "morse_ident_off");
  const auto EK = upload(ek, "morse_ident_ek");
  const auto EX = upload(ex, "morse_ident_ex");
  const Real rho = 1e-3 * h_min;  // Ident.rung: rho = 1e-3 * h_min
  const bool wantX = xmOut.extent(0) > 0;
  Kokkos::parallel_for(
      "morse_ident_match", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long i) {
        const long g = grp(i);
        const Real y[3] = {Y(3 * i), Y(3 * i + 1), Y(3 * i + 2)};
        int k1 = -1;
        long e1 = -1;
        bool multi = false;
        for (long e = OFF(g); e < OFF(g + 1) && !multi; ++e) {
          const Real x[3] = {EX(3 * e), EX(3 * e + 1), EX(3 * e + 2)};
          if (!(dist3(x, y) <= rho))
            continue;
          if (k1 < 0) {
            k1 = EK(e);
            e1 = e;
          } else if (EK(e) != k1) {
            multi = true;
          }
        }
        keyOut(i) = multi ? -1 : k1;
        status(i) = std::int8_t(multi ? 2 : (k1 >= 0 ? 1 : 0));
        if (wantX)
          storeMatchPoint(xmOut, EX, i, e1, multi);
      });
  Kokkos::fence();
  return G;
}

/// IDENT of n pass-1 ends (morse_asc.identify, its fallbacks Ident.full; M.1.3): a capped start is
/// UNRESOLVED (cap); the others run pass 2 on their pass-1 S (rung 0), then each fallback rung r
/// is one more identRound over the starts still undecided with S = S_at(y, RUNGS[r]); after rung
/// 3, UNRESOLVED (notmax). Out per start: RES (rank-local key, -1), CAU (0 ok, 1 cap, 2 multi,
/// 3 notmax), RUN (deciding rung; -1 cap, 4 notmax), XM (optional, 3n; empty: not written) the
/// matched certified point (the x of Ident.rung's M[key] at the deciding rung).
void identStarts(const SceneQueries& q, const SceneData<Mem>& s, const std::vector<int>& owner,
                 const std::vector<std::int8_t>& share, IdentState& st,
                 const Kokkos::View<double*, Mem>& Y, const SView& SS,
                 const Kokkos::View<int*, Mem>& KS, const Kokkos::View<std::int8_t*, Mem>& FL,
                 long n, const Kokkos::View<int*, Mem>& RES,
                 const Kokkos::View<std::int8_t*, Mem>& CAU,
                 const Kokkos::View<std::int8_t*, Mem>& RUN, const Kokkos::View<double*, Mem>& XM,
                 long* rungGroups, long* rungStarts) {
  const bool wantX = XM.extent(0) > 0;
  Kokkos::View<std::int8_t*, Mem> DEC("morse_part_decided", n);
  Kokkos::parallel_for(
      "morse_part_init", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
        RES(i) = -1;
        const bool cap = FL(i) != 0;
        CAU(i) = std::int8_t(cap ? 1 : 3);  // cap, else notmax until a rung decides
        RUN(i) = std::int8_t(cap ? -1 : kRungs);
        DEC(i) = std::int8_t(cap ? 1 : 0);
        if (wantX)
          for (int a = 0; a < 3; ++a)
            XM(3 * i + a) = 0.0;
      });
  for (int r = 0; r < kRungs; ++r) {
    Kokkos::View<long*, Mem> act("morse_part_active", n);
    long m = 0;
    Kokkos::parallel_scan(
        "morse_part_active_scan", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(long i, long& acc, const bool fin) {
          if (DEC(i))
            return;
          if (fin)
            act(acc) = i;
          acc += 1;
        },
        m);
    rungStarts[r] = m;
    if (m == 0)
      continue;
    SView S("morse_part_rS", m);
    Kokkos::View<int*, Mem> KR("morse_part_rK", m);
    Kokkos::View<double*, Mem> YR("morse_part_rY", 3 * m);
    const Real dr = rungDelta(r);
    const int rr = r;
    Kokkos::parallel_for(
        "morse_part_rung_S", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long j) {
          const long i = act(j);
          const Real y[3] = {Y(3 * i), Y(3 * i + 1), Y(3 * i + 2)};
          for (int a = 0; a < 3; ++a)
            YR(3 * j + a) = y[a];
          if (rr == 0) {  // pass 2: the pass-1 S (S_tuple: min(nS, 10) entries)
            KR(j) = KS(i);
            for (int a = 0; a < kSCap; ++a)
              S(j, a) = SS(i, a);
          } else {  // Ident.full rung rr: S_at(y, RUNGS[rr])
            std::uint64_t t[kSCap];
            int nS = 0;
            const int kept = sAt(s, y, dr, t, nS);
            KR(j) = kept;
            for (int a = 0; a < kSCap; ++a)
              S(j, a) = a < kept ? t[a] : 0;
          }
        });
    Kokkos::View<int*, Mem> KO("morse_part_rkey", m);
    Kokkos::View<std::int8_t*, Mem> SO("morse_part_rstatus", m);
    Kokkos::View<double*, Mem> XR;
    if (wantX)
      XR = Kokkos::View<double*, Mem>("morse_part_rxm", 3 * m);
    rungGroups[r] = identRound(q, s.h_min, owner, share, st, S, KR, YR, m, KO, SO, XR);
    Kokkos::parallel_for(
        "morse_part_rung_apply", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long j) {
          const long i = act(j);
          if (SO(j) == 0)
            return;
          DEC(i) = 1;
          RUN(i) = std::int8_t(rr);
          if (SO(j) == 1) {
            RES(i) = KO(j);
            CAU(i) = 0;
            if (wantX)
              for (int a = 0; a < 3; ++a)
                XM(3 * i + a) = XR(3 * j + a);
          } else {
            CAU(i) = 2;
          }
        });
  }
  Kokkos::fence();
}

/// Collective failure (M.2 item 13): every rank throws the same message.
void collectiveThrow(const Comm& comm, const std::string& mine) {
  const long bad = comm.allreduceMax(long(mine.empty() ? 0 : 1));
  if (bad)
    throw std::runtime_error(mine.empty() ? "morse partition: failed on another rank" : mine);
}

}  // namespace

/// The ASC pass-1 counters of the n starts (Verlet builds, fallbacks, max active set, max nS);
/// collective throw if a start met an active set above kActiveCap.
static void ascentCounters(const Comm& comm, long n, Kokkos::View<std::int32_t*, Mem> MA,
                           Kokkos::View<std::int32_t*, Mem> RB, Kokkos::View<std::int32_t*, Mem> FB,
                           Kokkos::View<std::int32_t*, Mem> NS, PartitionOut& o) {
  long over = 0, rb = 0, fb = 0;
  int ma = 0, mns = 0;
  Kokkos::parallel_reduce(
      "morse_part_asc_counters", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long i, long& ov, long& r1, long& f1, int& m1, int& m2) {
        const int a = MA(i) < 0 ? -MA(i) : MA(i);
        if (MA(i) < 0)
          ++ov;
        r1 += RB(i);
        f1 += FB(i);
        if (a > m1)
          m1 = a;
        if (NS(i) > m2)
          m2 = NS(i);
      },
      over, rb, fb, Kokkos::Max<int>(ma), Kokkos::Max<int>(mns));
  o.verlet_builds = rb;
  o.verlet_fallbacks = fb;
  o.max_active = ma;
  o.max_nS = mns;
  collectiveThrow(comm, over > 0 ? "morse ASC: " + std::to_string(over) +
                                       " starts met an active set above " +
                                       std::to_string(kActiveCap) + " (M.1.3, R-M6)"
                                 : std::string());
}

/// This rank's keys that some start resolved to (res >= 0), in local key order.
static std::vector<KeyRec> resolvedKeys(const IdentState& st, long n, const std::vector<int>& res) {
  std::vector<char> used(st.keyList.size(), 0);
  for (long i = 0; i < n; ++i)
    if (res[std::size_t(i)] >= 0)
      used[std::size_t(res[std::size_t(i)])] = 1;
  std::vector<KeyRec> mine;
  for (std::size_t j = 0; j < st.keyList.size(); ++j) {
    if (!used[j])
      continue;
    KeyRec r{};
    r.n = std::int32_t(st.keyList[j].size());
    for (std::size_t e = 0; e < st.keyList[j].size(); ++e)
      r.id[e] = st.keyList[j][e];
    mine.push_back(r);
  }
  return mine;
}

/// This rank's least certified T per key (st.memo is ascending in T): the representative
/// candidates.
static std::vector<RepRec> localRepresentatives(const IdentState& st) {
  std::vector<RepRec> reps;
  std::vector<char> seen(st.keyList.size(), 0);
  for (const auto& kv : st.memo) {  // std::map: ascending T, so the first per key is the least
    const MemoRec& r = kv.second;
    if (r.raw != kRawCertified || seen[std::size_t(r.key)])
      continue;
    seen[std::size_t(r.key)] = 1;
    RepRec q{};
    const KeyV& kk = st.keyList[std::size_t(r.key)];
    q.key.n = std::int32_t(kk.size());
    for (std::size_t e = 0; e < kk.size(); ++e)
      q.key.id[e] = kk[e];
    for (int a = 0; a < 4; ++a)
      q.T[a] = kv.first[std::size_t(a)];
    for (int a = 0; a < 3; ++a)
      q.x[a] = r.x[a];
    q.F = r.F;
    reps.push_back(q);
  }
  return reps;
}

PartitionOut SceneQueries::partition(std::array<int, 3> cells, std::array<double, 3> h,
                                     std::array<double, 3> corner, AscentParams p,
                                     bool use_mpi) const {
  const SceneData<Mem> s = impl_->s;
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse partition: this build has no MPI (PECLET_PNM_MPI)");
#endif
  PartitionOut o;
  comm.block(cells, o.block_origin, o.block_size);
  // ---- P1 start set on the block: phi(centre) > -sqrt(3) h_max, ascending global flat index
  const long gx = cells[0], gy = cells[1];
  const long b0 = o.block_origin[0], b1 = o.block_origin[1], b2 = o.block_origin[2];
  const long bx = o.block_size[0], by = o.block_size[1], bz = o.block_size[2];
  const long nb = bx * by * bz;
  const double c0 = corner[0], c1 = corner[1], c2 = corner[2];
  const double h0 = h[0], h1 = h[1], h2 = h[2];
  const double thr = -std::sqrt(3.0) * s.h_max;  // morse_route2: phi > -np.sqrt(3) * sc.h_max
  Kokkos::View<long*, Mem> keep("morse_part_keep", nb);
  Kokkos::parallel_for(
      "morse_part_start", Kokkos::RangePolicy<Exec>(0, nb), KOKKOS_LAMBDA(long g) {
        const long ix = b0 + g % bx, iy = b1 + (g / bx) % by, iz = b2 + g / (bx * by);
        const double pt[3] = {c0 + (double(ix) + 0.5) * h0, c1 + (double(iy) + 0.5) * h1,
                              c2 + (double(iz) + 0.5) * h2};
        keep(g) = phiCoarse(s, pt) > thr ? 1 : 0;
      });
  long n = 0;
  Kokkos::View<std::int64_t*, Mem> FLAT("morse_part_flat", nb);
  Kokkos::View<double*, Mem> X("morse_part_x0", 3 * nb);
  Kokkos::parallel_scan(
      "morse_part_start_scan", Kokkos::RangePolicy<Exec>(0, nb),
      KOKKOS_LAMBDA(long g, long& acc, const bool fin) {
        const long k = keep(g);
        if (fin && k) {
          const long ix = b0 + g % bx, iy = b1 + (g / bx) % by, iz = b2 + g / (bx * by);
          FLAT(acc) = (iz * gy + iy) * gx + ix;
          X(3 * acc) = c0 + (double(ix) + 0.5) * h0;
          X(3 * acc + 1) = c1 + (double(iy) + 0.5) * h1;
          X(3 * acc + 2) = c2 + (double(iz) + 0.5) * h2;
        }
        acc += k;
      },
      n);
  o.n = n;
  // ---- P2 ASC pass 1 (the kernel of SceneQueries::ascend, S kept as ids)
  AscentConsts k;
  k.h_min = s.h_min;
  k.s0 = p.initial_step > 0.0 ? p.initial_step : s.h_min / 20.0;
  k.smax = p.max_step > 0.0 ? p.max_step : s.h_min / 8.0;
  k.smin = 1e-7 * s.h_min;
  k.maxit = long(std::nearbyint(20000.0 * pyMax(1.0, (s.h_min / 8.0) / k.smax)));
  o.cap = k.maxit;
  Kokkos::View<double*, Mem> Y("morse_part_y", 3 * n), F("morse_part_f", n);
  Kokkos::View<std::int8_t*, Mem> FL("morse_part_flag", n);
  Kokkos::View<std::int32_t*, Mem> IT("morse_part_it", n), NS("morse_part_ns", n);
  SView SS("morse_part_S", n);
  Kokkos::View<int*, Mem> KS("morse_part_kept", n);
  Kokkos::View<std::int32_t*, Mem> RB("morse_part_rebuilds", n), FB("morse_part_fallbacks", n),
      MA("morse_part_maxactive", n);
  Kokkos::parallel_for(
      "morse_part_asc", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
        const double xs[3] = {X(3 * i), X(3 * i + 1), X(3 * i + 2)};
        AscentScratch w;
        AscentResultPoint r;
        ascendOne(s, xs, k, w, r);
        Y(3 * i) = r.y[0];
        Y(3 * i + 1) = r.y[1];
        Y(3 * i + 2) = r.y[2];
        F(i) = r.f;
        FL(i) = std::int8_t(r.flag);
        IT(i) = std::int32_t(r.it);
        NS(i) = std::int32_t(r.nS);
        const int kept = r.nS < kSCap ? r.nS : kSCap;
        KS(i) = kept;
        for (int a = 0; a < kSCap; ++a)
          SS(i, a) = a < kept ? r.S[a] : 0;
        RB(i) = r.rebuilds;
        FB(i) = r.fallbacks;
        MA(i) = r.activeOverflow ? -r.maxActive : r.maxActive;
      });
  ascentCounters(comm, n, MA, RB, FB, NS, o);
  // ---- P3 IDENT pass 2 and the rungs (rank-local: no communication; M-c)
  Kokkos::View<int*, Mem> RES("morse_part_res", n);
  Kokkos::View<std::int8_t*, Mem> CAU("morse_part_cause", n), RUN("morse_part_rung", n);
  IdentState st;
  std::string err;
  try {
    identStarts(*this, s, impl_->owner, impl_->share, st, Y, SS, KS, FL, n, RES, CAU, RUN,
                Kokkos::View<double*, Mem>(), o.rung_groups, o.rung_starts);
    o.groups = o.rung_groups[0];
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  o.solves = long(st.memo.size());
  for (const auto& kv : st.memo)
    o.cls[int(kv.second.raw)] += 1;
  // ---- host copies of the per-start outputs
  o.flat.resize(n);
  o.y.resize(3 * n);
  o.f.resize(n);
  o.flag.resize(n);
  o.iterations.resize(n);
  o.nS.resize(n);
  o.cause.resize(n);
  o.rung.resize(n);
  std::vector<int> res(n);
  {
    auto sub = Kokkos::subview(FLAT, std::make_pair(0L, n));
    Kokkos::View<std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hf(
        o.flat.data(), n);
    Kokkos::deep_copy(hf, sub);
  }
  download(Y, o.y.data());
  download(F, o.f.data());
  download(FL, o.flag.data());
  download(IT, o.iterations.data());
  download(NS, o.nS.data());
  download(CAU, o.cause.data());
  download(RUN, o.rung.data());
  download(RES, res.data());
  // ---- the global key table (M.2 item 4): every rank's resolved keys, allgatherv, sorted union
  std::vector<KeyRec> mine = resolvedKeys(st, n, res);
  std::vector<KeyRec> all = comm.allgatherv(mine);
  auto recLess = [](const KeyRec& a, const KeyRec& b) { return keyLess(a.id, a.n, b.id, b.n); };
  auto recEq = [&](const KeyRec& a, const KeyRec& b) { return !recLess(a, b) && !recLess(b, a); };
  std::sort(all.begin(), all.end(), recLess);
  all.erase(std::unique(all.begin(), all.end(), recEq), all.end());
  const long K = long(all.size());
  o.n_keys = K;
  o.keys.assign(std::size_t(K) * kCertKeyCap, 0);
  o.key_n.resize(std::size_t(K));
  for (long j = 0; j < K; ++j) {
    o.key_n[std::size_t(j)] = all[std::size_t(j)].n;
    for (int e = 0; e < all[std::size_t(j)].n; ++e)
      o.keys[std::size_t(j) * kCertKeyCap + std::size_t(e)] = all[std::size_t(j)].id[e];
  }
  auto globalOf = [&](const std::uint64_t* id, int nk) -> long {
    KeyRec r{};
    r.n = nk;
    for (int e = 0; e < nk; ++e)
      r.id[e] = id[e];
    auto it = std::lower_bound(all.begin(), all.end(), r, recLess);
    return (it != all.end() && recEq(*it, r)) ? long(it - all.begin()) : -1;
  };
  std::vector<long> l2g(st.keyList.size(), -1);
  for (std::size_t j = 0; j < st.keyList.size(); ++j)
    l2g[j] = globalOf(st.keyList[j].data(), int(st.keyList[j].size()));
  o.lab.resize(std::size_t(n));
  for (long i = 0; i < n; ++i) {
    const int r = res[std::size_t(i)];
    o.lab[std::size_t(i)] = r >= 0 ? std::int32_t(l2g[std::size_t(r)] + 1) : -1;
  }
  // ---- representatives (M.2 item 3): each rank's least certified T per key, allgatherv, host min
  std::vector<RepRec> reps = localRepresentatives(st);
  const std::vector<RepRec> allr = comm.allgatherv(reps);
  o.rep_T.assign(std::size_t(K) * 4, 0);
  o.rep_x.assign(std::size_t(K) * 3, 0.0);
  o.rep_F.assign(std::size_t(K), 0.0);
  std::vector<char> have(std::size_t(K), 0);
  for (const RepRec& q : allr) {
    const long j = globalOf(q.key.id, q.key.n);
    if (j < 0)
      continue;
    const std::uint64_t* cur = &o.rep_T[std::size_t(j) * 4];
    if (have[std::size_t(j)] && !std::lexicographical_compare(q.T, q.T + 4, cur, cur + 4))
      continue;
    have[std::size_t(j)] = 1;
    for (int a = 0; a < 4; ++a)
      o.rep_T[std::size_t(j) * 4 + std::size_t(a)] = q.T[a];
    for (int a = 0; a < 3; ++a)
      o.rep_x[std::size_t(j) * 3 + std::size_t(a)] = q.x[a];
    o.rep_F[std::size_t(j)] = q.F;
  }
  for (long j = 0; j < K; ++j)
    if (!have[std::size_t(j)])
      throw std::runtime_error("morse partition: a cell key without a representative (bug)");
  return o;
}

// ------------------------------------------------------------------ P4 completion (M.1.4)
namespace {

/// flood_seg's pick for owned cell (ix, iy, iz): the label of the labelled (> 0) neighbour among
/// the 26 with the largest orderKey(sdf, gid), 0 when none is labelled.
KOKKOS_INLINE_FUNCTION std::int32_t bestNeighbourLabel(const CompletionGeo& g,
                                                       const Kokkos::View<std::int32_t*, Mem>& LA,
                                                       const Kokkos::View<float*, Mem>& FE, int ix,
                                                       int iy, int iz) {
  std::uint64_t best = 0;
  std::int32_t bl = 0;
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0 && dz == 0)
          continue;
        const int lx = ix + 1 + dx, ly = iy + 1 + dy, lz = iz + 1 + dz;
        const long q = g.ext(lx, ly, lz);
        const std::int32_t l = LA(q);
        if (l <= 0)
          continue;
        const std::uint64_t key = orderKey(FE(q), g.gid(lx, ly, lz));
        if (key > best) {
          best = key;
          bl = l;
        }
      }
  return bl;
}

}  // namespace

std::vector<std::int32_t> complete(const float* sdf, const std::int32_t* lab,
                                   std::array<int, 3> gdims, std::array<double, 3> spacing,
                                   bool use_mpi, CompleteStats* stats) {
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse complete: this build has no MPI (PECLET_PNM_MPI)");
#endif
  BlockHalo<float, Mem> haloF(comm, gdims);
  BlockHalo<std::int32_t, Mem> haloL(comm, gdims);
  const auto org = haloF.origin();
  const auto sz = haloF.size();
  CompletionGeo geo;
  geo.ex = sz[0] + 2;
  geo.ey = sz[1] + 2;
  geo.ez = sz[2] + 2;
  geo.ox = org[0] - 1;
  geo.oy = org[1] - 1;
  geo.oz = org[2] - 1;
  geo.nx = sz[0];
  geo.ny = sz[1];
  geo.nz = sz[2];
  geo.gnx = gdims[0];
  geo.gny = gdims[1];
  geo.gnz = gdims[2];
  const long n = long(sz[0]) * sz[1] * sz[2];
  const long ne = haloF.numExt();
  // flood_seg.flood: h = float32 spacings promoted; delta = h_min / 64; f_low = -sqrt(3) h_max;
  // k_low = floor(f_low / delta) - 1; band = floor(f / delta) where f > f_low, else k_low
  const double hs[3] = {double(float(spacing[0])), double(float(spacing[1])),
                        double(float(spacing[2]))};
  const double hmin = std::min(std::min(hs[0], hs[1]), hs[2]);
  const double hmax = std::max(std::max(hs[0], hs[1]), hs[2]);
  const double delta = hmin / 64.0;
  const double f_low = -std::sqrt(3.0) * hmax;
  const long k_low = long(std::floor(f_low / delta)) - 1;
  Kokkos::View<float*, Mem> FE("morse_cpl_f", ne);
  Kokkos::View<std::int32_t*, Mem> LA("morse_cpl_la", ne), LB("morse_cpl_lb", ne);
  {
    Kokkos::View<float*, Mem> f0("morse_cpl_f0", n);
    Kokkos::View<std::int32_t*, Mem> l0("morse_cpl_l0", n);
    Kokkos::deep_copy(
        f0, Kokkos::View<const float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                sdf, n));
    Kokkos::deep_copy(l0, Kokkos::View<const std::int32_t*, Kokkos::HostSpace,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(lab, n));
    const CompletionGeo g = geo;
    Kokkos::parallel_for(
        "morse_cpl_stage", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long o) {
          const int ix = int(o % g.nx), iy = int((o / g.nx) % g.ny),
                    iz = int(o / (long(g.nx) * g.ny));
          const long e = g.ext(ix + 1, iy + 1, iz + 1);
          FE(e) = f0(o);
          LA(e) = l0(o) > 0 ? l0(o) : 0;
        });
    Kokkos::fence();
  }
  haloF.exchange(FE);
  haloL.exchange(LA);
  Kokkos::View<long*, Mem> B("morse_cpl_band", n);
  const CompletionGeo g = geo;
  long kmin = 0, kmax = 0, kall = 0, npend = 0;
  Kokkos::parallel_reduce(
      "morse_cpl_band", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long o, long& mn, long& mx, long& ma, long& np) {
        const int ix = int(o % g.nx), iy = int((o / g.nx) % g.ny),
                  iz = int(o / (long(g.nx) * g.ny));
        const long e = g.ext(ix + 1, iy + 1, iz + 1);
        const double fd = double(FE(e));
        const long b = fd > f_low ? long(Kokkos::floor(fd / delta)) : k_low;
        B(o) = b;
        if (b > ma)
          ma = b;
        if (LA(e) > 0)
          return;
        np += 1;
        if (b < mn)
          mn = b;
        if (b > mx)
          mx = b;
      },
      Kokkos::Min<long>(kmin), Kokkos::Max<long>(kmax), Kokkos::Max<long>(kall), npend);
  npend = comm.allreduceSum(npend);
  kall = comm.allreduceMax(kall);
  CompleteStats cs;
  cs.delta = delta;
  cs.f_low = f_low;
  cs.k_low = k_low;
  cs.k_max = kall;
  cs.pending = npend;
  std::vector<long> bands;
  if (npend > 0) {
    kmin = comm.allreduceMin(npend > 0 && kmin <= kmax ? kmin : std::numeric_limits<long>::max());
    kmax = comm.allreduceMax(kmax);
    // the distinct bands of pending cells: a histogram over [kmin, kmax], summed over ranks
    const long nbins = kmax - kmin + 1;
    Kokkos::View<long*, Mem> hist("morse_cpl_hist", nbins);
    const long lo = kmin;
    Kokkos::parallel_for(
        "morse_cpl_hist", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long o) {
          const int ix = int(o % g.nx), iy = int((o / g.nx) % g.ny),
                    iz = int(o / (long(g.nx) * g.ny));
          if (LA(g.ext(ix + 1, iy + 1, iz + 1)) > 0)
            return;
          Kokkos::atomic_inc(&hist(B(o) - lo));
        });
    std::vector<long> hh(std::size_t(nbins), 0);
    download(hist, hh.data());
    comm.allreduceSum(hh);
    for (long b = nbins - 1; b >= 0; --b)
      if (hh[std::size_t(b)] > 0)
        bands.push_back(lo + b);
    if (bands.empty() || bands.back() != k_low)
      bands.push_back(k_low);  // M.1.4: plus K_low
  }
  // band-ordered Jacobi sweeps (flood_seg.flood S4)
  for (const long kcur : bands) {
    cs.bands += 1;
    while (true) {
      long changed = 0, remaining = 0;
      Kokkos::parallel_reduce(
          "morse_cpl_sweep", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(long o, long& ch, long& rem) {
            const int ix = int(o % g.nx), iy = int((o / g.nx) % g.ny),
                      iz = int(o / (long(g.nx) * g.ny));
            const long e = g.ext(ix + 1, iy + 1, iz + 1);
            const std::int32_t cur = LA(e);
            if (cur > 0 || B(o) < kcur) {
              LB(e) = cur;
              return;
            }
            const std::int32_t bl = bestNeighbourLabel(g, LA, FE, ix, iy, iz);
            LB(e) = bl;
            if (bl > 0)
              ch += 1;
            else
              rem += 1;
          },
          changed, remaining);
      std::vector<long> red{changed, remaining};
      comm.allreduceSum(red);  // one Allreduce per sweep
      cs.sweeps += 1;
      std::swap(LA, LB);
      haloL.exchange(LA);
      if (red[0] == 0 || red[1] == 0)
        break;
    }
  }
  std::vector<std::int32_t> out(std::size_t(n), 0);
  {
    Kokkos::View<std::int32_t*, Mem> l0("morse_cpl_out", n);
    long unl = 0;
    Kokkos::parallel_reduce(
        "morse_cpl_pack", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(long o, long& u) {
          const int ix = int(o % g.nx), iy = int((o / g.nx) % g.ny),
                    iz = int(o / (long(g.nx) * g.ny));
          const std::int32_t v = LA(g.ext(ix + 1, iy + 1, iz + 1));
          l0(o) = v > 0 ? v : 0;
          if (v <= 0)
            u += 1;
        },
        unl);
    download(l0, out.data());
    cs.unlabelled = comm.allreduceSum(unl);
  }
  if (stats)
    *stats = cs;
  return out;
}

#endif  // PECLET_PNM_MORSE_STAGES_PARTITION_HPP
