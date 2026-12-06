#ifndef PECLET_PNM_MORSE_STAGES_WINDOWS_HPP
#define PECLET_PNM_MORSE_STAGES_WINDOWS_HPP
/// Morse stages, P5: the windows of the merged partition (M.1.5, M.2: SceneQueries::windows and
/// its phases).
/// Included in place by stages.cpp inside namespace pnm::morse.

namespace {

using Ids3 = std::array<std::uint64_t, 3>;

/// A (contact, K_f) record (P5b), routed to the contact's owner.
struct ConRec {
  std::int32_t P, Q, nK, over;
  std::int64_t count;  ///< faces carrying it
  std::uint64_t K[kKfCap];
};

bool conLess(const ConRec& a, const ConRec& b) {
  if (a.P != b.P)
    return a.P < b.P;
  if (a.Q != b.Q)
    return a.Q < b.Q;
  if (a.over != b.over)
    return a.over < b.over;
  if (a.nK != b.nK)
    return a.nK < b.nK;
  const int k = a.nK < kKfCap ? a.nK : kKfCap;
  return std::lexicographical_compare(a.K, a.K + k, b.K, b.K + k);
}
bool conSame(const ConRec& a, const ConRec& b) {
  return !conLess(a, b) && !conLess(b, a);
}

/// Device order on face indices: (P, Q, over, |K|, K lexicographic, index).
struct FaceOrder {
  Kokkos::View<const std::int32_t*, Mem> P, Q, N;
  Kokkos::View<const std::int8_t*, Mem> O;
  Kokkos::View<const std::uint64_t* [kKfCap], Mem> K;
  KOKKOS_INLINE_FUNCTION bool same(long a, long b) const {
    if (P(a) != P(b) || Q(a) != Q(b) || O(a) != O(b) || N(a) != N(b))
      return false;
    const int k = N(a) < kKfCap ? N(a) : kKfCap;
    for (int e = 0; e < k; ++e)
      if (K(a, e) != K(b, e))
        return false;
    return true;
  }
  KOKKOS_INLINE_FUNCTION bool operator()(long a, long b) const {
    if (P(a) != P(b))
      return P(a) < P(b);
    if (Q(a) != Q(b))
      return Q(a) < Q(b);
    if (O(a) != O(b))
      return O(a) < O(b);
    if (N(a) != N(b))
      return N(a) < N(b);
    const int k = N(a) < kKfCap ? N(a) : kKfCap;
    for (int e = 0; e < k; ++e)
      if (K(a, e) != K(b, e))
        return K(a, e) < K(b, e);
    return a < b;
  }
};

/// A certified window candidate (P5d): its canonical T and CERT(T, 2) record.
struct CandRec {
  std::uint64_t T[3];
  CertRecord rec;
};

/// An attribution end (P5e).
struct AttrRec {
  std::int32_t win, side, nkey, it;
  std::int8_t cause, rung, flag, pad[5];
  std::uint64_t key[kCertKeyCap];
  double y[3], xM[3];
};

/// morse_asc.Scene.same_particle for a triple of leaf-image ids.
KOKKOS_INLINE_FUNCTION bool sameParticle3(const Kokkos::View<const int*, Mem>& own,
                                          const Kokkos::View<const std::int8_t*, Mem>& shr,
                                          std::uint64_t a, std::uint64_t b, std::uint64_t c) {
  const long la = idLeaf(a), lb = idLeaf(b), lc = idLeaf(c);
  if (own(lb) != own(la) || own(lc) != own(la))
    return false;
  if (idKx(b) != idKx(a) || idKy(b) != idKy(a) || idKz(b) != idKz(a))
    return false;
  if (idKx(c) != idKx(a) || idKy(c) != idKy(a) || idKz(c) != idKz(a))
    return false;
  return shr(la) != 0;
}

/// contact_subsets' inclusion test on two canonical (ascending) K_f sets, rows of RK: is set r
/// (its nrr leaves) contained in set j (RN(j) leaves)?
KOKKOS_INLINE_FUNCTION bool sortedSubset(const Kokkos::View<std::uint64_t*, Mem>& RK,
                                         const Kokkos::View<std::int32_t*, Mem>& RN, long r,
                                         int nrr, long j) {
  int a = 0, b = 0;
  while (a < nrr && b < RN(j)) {
    const std::uint64_t va = RK(r * kKfCap + a), vb = RK(j * kKfCap + b);
    if (va == vb) {
      ++a;
      ++b;
    } else if (va > vb) {
      ++b;
    } else {
      break;
    }
  }
  return a == nrr;
}

/// The leaf triples (a < b < c) of set r (its nrr leaves, row r of RK) that are not one particle
/// image (sameParticle3 false): the triples the set emits.
KOKKOS_INLINE_FUNCTION std::int32_t crossParticleTriples(
    const Kokkos::View<const int*, Mem>& own, const Kokkos::View<const std::int8_t*, Mem>& shr,
    const Kokkos::View<std::uint64_t*, Mem>& RK, long r, int nrr) {
  std::int32_t cnt = 0;
  for (int a = 0; a < nrr; ++a)
    for (int b = a + 1; b < nrr; ++b)
      for (int c2 = b + 1; c2 < nrr; ++c2)
        if (!sameParticle3(own, shr, RK(r * kKfCap + a), RK(r * kKfCap + b), RK(r * kKfCap + c2)))
          ++cnt;
  return cnt;
}

/// face_candidates' K_f of one face at x: the coarse-list leaf images with d_j(x) <= thr, the
/// first kKfCap of them to t in list order; returns how many there are (may exceed kKfCap).
template <class SD>
KOKKOS_INLINE_FUNCTION int coarseCandidates(const SD& s, const Real* x, Real thr,
                                            std::uint64_t* t) {
  int cnt = 0;
  forEachCoarse(s, x, [&](std::uint64_t id, Real dd, const Real*) {
    if (!(dd <= thr))
      return;
    if (cnt < kKfCap)
      t[cnt] = id;
    cnt += 1;
  });
  return cnt;
}

/// Face j's K_f row: the kept ids t[0..kept) sorted to canonical order (insertion sort), then
/// zero-padded to kKfCap.
KOKKOS_INLINE_FUNCTION void storeCanonicalKf(const Kokkos::View<std::uint64_t* [kKfCap], Mem>& FK,
                                             long j, std::uint64_t* t, int kept) {
  for (int a2 = 1; a2 < kept; ++a2) {  // canonical order (already, by the list's order)
    const std::uint64_t v = t[a2];
    int c = a2 - 1;
    while (c >= 0 && t[c] > v) {
      t[c + 1] = t[c];
      --c;
    }
    t[c + 1] = v;
  }
  for (int e = 0; e < kKfCap; ++e)
    FK(j, e) = e < kept ? t[e] : 0;
}

/// The openness of the axis-d face at ext cell nb (OX, OY, OZ: per axis d = 0, 1, 2).
KOKKOS_INLINE_FUNCTION double faceOpenness(const Kokkos::View<double*, Mem>& OX,
                                           const Kokkos::View<double*, Mem>& OY,
                                           const Kokkos::View<double*, Mem>& OZ, int d, long nb) {
  return d == 0 ? OX(nb) : (d == 1 ? OY(nb) : OZ(nb));
}

}  // namespace

/// P5a: the interface faces of the block (faceInit: lab_a != lab_b, both > 0, openness(+d cell)
/// > 0) as f = 3 q + d, ascending; nf their count.
static Kokkos::View<long*, Mem> interfaceFaces(CompletionGeo g, const long nc,
                                               Kokkos::View<std::int32_t*, Mem> LE,
                                               const Kokkos::View<double*, Mem> (&OE)[3],
                                               long& nf) {
  const Kokkos::View<double*, Mem> OX = OE[0], OY = OE[1], OZ = OE[2];
  Kokkos::View<long*, Mem> FI("morse_win_fi", 3 * nc);
  Kokkos::parallel_scan(
      "morse_win_faces", Kokkos::RangePolicy<Exec>(0, 3 * nc),
      KOKKOS_LAMBDA(long f, long& acc, const bool fin) {
        const long q = f / 3;
        const int d = int(f % 3);
        const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                  iz = int(q / (long(g.nx) * g.ny));
        const std::int32_t a = LE(g.ext(ix + 1, iy + 1, iz + 1));
        const long nb = g.ext(ix + 1 + (d == 0), iy + 1 + (d == 1), iz + 1 + (d == 2));
        const std::int32_t b = LE(nb);
        const double opn = faceOpenness(OX, OY, OZ, d, nb);
        const bool itf = a != b && a > 0 && b > 0 && opn > 0.0;
        if (fin && itf)
          FI(acc) = f;
        acc += itf ? 1 : 0;
      },
      nf);
  return FI;
}

/// The face outputs of WindowsOut (rank-local, ascending fid): fid, lo, hi, nK, xf, phif, K.
static void faceOutputs(long nf, Kokkos::View<std::int64_t*, Mem> FID,
                        Kokkos::View<std::int32_t*, Mem> FP, Kokkos::View<std::int32_t*, Mem> FQ,
                        Kokkos::View<std::int32_t*, Mem> FN, Kokkos::View<double*, Mem> FX,
                        Kokkos::View<double*, Mem> FPHI,
                        Kokkos::View<std::uint64_t* [kKfCap], Mem> FK, WindowsOut& o) {
  o.fid.resize(static_cast<std::size_t>(nf));
  o.lo.resize(static_cast<std::size_t>(nf));
  o.hi.resize(static_cast<std::size_t>(nf));
  o.nK.resize(static_cast<std::size_t>(nf));
  o.xf.resize(std::size_t(3 * nf));
  o.phif.resize(static_cast<std::size_t>(nf));
  o.K.assign(std::size_t(nf) * kKfCap, 0);
  download(FID, o.fid.data());
  download(FP, o.lo.data());
  download(FQ, o.hi.data());
  download(FN, o.nK.data());
  download(FX, o.xf.data());
  download(FPHI, o.phif.data());
  {
    auto hk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), FK);
    for (long j = 0; j < nf; ++j)
      for (int e = 0; e < kKfCap; ++e)
        o.K[std::size_t(j * kKfCap + e)] = hk(j, e);
  }
}

/// P5b (local): sort-unique of the faces by (contact, K_f); one ConRec per distinct record, with
/// its face count.
static std::vector<ConRec> localContactRecords(long nf, Kokkos::View<std::int32_t*, Mem> FP,
                                               Kokkos::View<std::int32_t*, Mem> FQ,
                                               Kokkos::View<std::int32_t*, Mem> FN,
                                               Kokkos::View<std::int8_t*, Mem> FO,
                                               Kokkos::View<std::uint64_t* [kKfCap], Mem> FK) {
  std::vector<ConRec> mine;
  Kokkos::View<long*, Mem> ord("morse_win_ord", nf);
  Kokkos::parallel_for(
      "morse_win_ord_init", Kokkos::RangePolicy<Exec>(0, nf),
      KOKKOS_LAMBDA(long j) { ord(j) = j; });
  const FaceOrder cmp{FP, FQ, FN, FO, FK};
  if (nf > 1)
    Kokkos::sort(Exec(), ord, cmp);
  Kokkos::View<long*, Mem> head("morse_win_head", nf + 1);
  long G = 0;
  Kokkos::parallel_scan(
      "morse_win_unique", Kokkos::RangePolicy<Exec>(0, nf),
      KOKKOS_LAMBDA(long q, long& acc, const bool fin) {
        const bool hd = q == 0 || !cmp.same(ord(q), ord(q - 1));
        if (fin && hd)
          head(acc) = q;
        if (hd)
          acc += 1;
      },
      G);
  Kokkos::View<ConRec*, Mem> R("morse_win_rec", G);
  const long nf_ = nf;
  Kokkos::parallel_for(
      "morse_win_rec", Kokkos::RangePolicy<Exec>(0, G), KOKKOS_LAMBDA(long u) {
        const long q0 = head(u), q1 = u + 1 < G ? head(u + 1) : nf_;
        const long j = ord(q0);
        ConRec r;
        r.P = FP(j);
        r.Q = FQ(j);
        r.nK = FN(j);
        r.over = FO(j);
        r.count = q1 - q0;
        for (int e = 0; e < kKfCap; ++e)
          r.K[e] = FK(j, e);
        R(u) = r;
      });
  mine.resize(static_cast<std::size_t>(G));
  download(R, mine.data());
  return mine;
}

/// P5b (owner): route each record to o(P, Q) = (P + Q) mod n_ranks; there sort and merge equal
/// records (face counts add).
static std::vector<ConRec> ownedContactRecords(const Comm& comm, const std::vector<ConRec>& mine,
                                               const int nranks) {
  std::vector<std::vector<ConRec>> send(static_cast<std::size_t>(nranks));
  for (const ConRec& r : mine)
    send[std::size_t((long(r.P) + long(r.Q)) % nranks)].push_back(r);
  const std::vector<std::vector<ConRec>> recv = comm.alltoallv(send);
  std::vector<ConRec> recs;
  for (const auto& v : recv)
    recs.insert(recs.end(), v.begin(), v.end());
  std::sort(recs.begin(), recs.end(), conLess);
  {
    std::vector<ConRec> u;
    for (const ConRec& r : recs) {
      if (!u.empty() && conSame(u.back(), r))
        u.back().count += r.count;
      else
        u.push_back(r);
    }
    recs.swap(u);
  }
  return recs;
}

/// The contacts of this owner: segments [cs[c], cs[c + 1]) of equal (P, Q) in recs.
static std::vector<long> contactSegments(const std::vector<ConRec>& recs) {
  std::vector<long> cs{0};
  for (std::size_t i = 1; i <= recs.size(); ++i)
    if (i == recs.size() || recs[i].P != recs[i - 1].P || recs[i].Q != recs[i - 1].Q)
      cs.push_back(long(i));
  if (recs.empty())
    cs.assign(1, 0);
  return cs;
}

/// Per contact one team: the maximal K_f sets, their canonical triples (same-particle rule) and
/// counts. Out: maxf per record, the triples trip with their contact tripCon, o.triples_emitted.
static void contactTriples(const std::vector<ConRec>& recs, const std::vector<long>& cs,
                           const long ncon, const long nr, const std::vector<int>& owner,
                           const std::vector<std::int8_t>& share, std::vector<std::int8_t>& maxf,
                           std::vector<Ids3>& trip, std::vector<long>& tripCon, WindowsOut& o) {
  std::vector<std::int32_t> ntr(std::size_t(nr), 0);
  std::vector<std::int32_t> rn(static_cast<std::size_t>(nr)), ro(static_cast<std::size_t>(nr));
  std::vector<std::uint64_t> rk(std::size_t(nr) * kKfCap);
  for (long i = 0; i < nr; ++i) {
    rn[std::size_t(i)] = recs[std::size_t(i)].nK;
    ro[std::size_t(i)] = recs[std::size_t(i)].over;
    for (int e = 0; e < kKfCap; ++e)
      rk[std::size_t(i * kKfCap + e)] = recs[std::size_t(i)].K[e];
  }
  const auto RN = upload(rn, "morse_win_rn");
  const auto RO = upload(ro, "morse_win_ro");
  const auto RK = upload(rk, "morse_win_rk");
  const auto CS = upload(cs, "morse_win_cs");
  const auto OWN = upload(owner, "morse_win_owner");
  const auto SHR = upload(share, "morse_win_share");
  const Kokkos::View<const int*, Mem> own = OWN;
  const Kokkos::View<const std::int8_t*, Mem> shr = SHR;
  Kokkos::View<std::int32_t*, Mem> NT("morse_win_nt", nr);
  Kokkos::View<std::int8_t*, Mem> MF("morse_win_maxf", nr);
  using TP = Kokkos::TeamPolicy<Exec>;
  if (ncon > 0)
    Kokkos::parallel_for(
        "morse_win_maxsets", TP(ncon, Kokkos::AUTO), KOKKOS_LAMBDA(const TP::member_type& t) {
          const long c = t.league_rank();
          const long r0 = CS(c), r1 = CS(c + 1);
          Kokkos::parallel_for(Kokkos::TeamThreadRange(t, r0, r1), [&](long r) {
            // contact_subsets: maximal among the contact's distinct sets (no strict superset);
            // a set with more than 16 leaves marks the contact oversize and is skipped
            bool maximal = RO(r) == 0;
            const int nrr = RN(r);
            for (long j = r0; j < r1 && maximal; ++j) {
              if (j == r || RO(j) || RN(j) <= nrr)
                continue;
              if (sortedSubset(RK, RN, r, nrr, j))
                maximal = false;
            }
            MF(r) = std::int8_t(maximal || RO(r) ? 1 : 0);
            std::int32_t cnt = 0;
            if (maximal)
              cnt = crossParticleTriples(own, shr, RK, r, nrr);
            NT(r) = maximal ? cnt : 0;
          });
        });
  download(NT, ntr.data());
  download(MF, maxf.data());
  std::vector<long> off(std::size_t(nr) + 1, 0);
  for (long i = 0; i < nr; ++i)
    off[std::size_t(i) + 1] = off[std::size_t(i)] + ntr[std::size_t(i)];
  const long nt = off[std::size_t(nr)];
  o.triples_emitted = nt;
  const auto OFF = upload(off, "morse_win_toff");
  Kokkos::View<std::uint64_t*, Mem> TR("morse_win_tr", 3 * nt);
  Kokkos::parallel_for(
      "morse_win_triples", Kokkos::RangePolicy<Exec>(0, nr), KOKKOS_LAMBDA(long r) {
        if (NT(r) == 0)
          return;
        long w = OFF(r);
        const int nrr = RN(r);
        for (int a = 0; a < nrr; ++a)
          for (int b = a + 1; b < nrr; ++b)
            for (int c2 = b + 1; c2 < nrr; ++c2) {
              const std::uint64_t ta = RK(r * kKfCap + a), tb = RK(r * kKfCap + b),
                                  tc = RK(r * kKfCap + c2);
              if (sameParticle3(own, shr, ta, tb, tc))
                continue;
              // canon: least member (ta, the set is canonical) at image 0
              const long k0 = idKx(ta), k1 = idKy(ta), k2 = idKz(ta);
              TR(3 * w) = leafImageId(idLeaf(ta), 0, 0, 0);
              TR(3 * w + 1) = leafImageId(idLeaf(tb), idKx(tb) - k0, idKy(tb) - k1, idKz(tb) - k2);
              TR(3 * w + 2) = leafImageId(idLeaf(tc), idKx(tc) - k0, idKy(tc) - k1, idKz(tc) - k2);
              ++w;
            }
      });
  std::vector<std::uint64_t> tr(std::size_t(3 * nt));
  download(TR, tr.data());
  trip.resize(static_cast<std::size_t>(nt));
  tripCon.resize(static_cast<std::size_t>(nt));
  for (long c = 0; c < ncon; ++c)
    for (long r = cs[std::size_t(c)]; r < cs[std::size_t(c) + 1]; ++r)
      for (long w = off[std::size_t(r)]; w < off[std::size_t(r) + 1]; ++w) {
        trip[std::size_t(w)] = {tr[std::size_t(3 * w)], tr[std::size_t(3 * w + 1)],
                                tr[std::size_t(3 * w + 2)]};
        tripCon[std::size_t(w)] = c;
      }
}

/// P5d: allgatherv of the certified candidates; per window key the least canonical T; the window
/// index is the order of the representative T. Fills o.windows; returns key -> window index.
static std::map<KeyV, long> windowsFromCandidates(const Comm& comm, const std::vector<Ids3>& uT,
                                                  const long m, const SceneData<Mem>& s,
                                                  WindowsOut& o) {
  std::vector<CandRec> cand;
  for (long i = 0; i < m; ++i) {
    const CertRecord& c = o.rec[std::size_t(i)];
    if (c.cls != kRawCertified)
      continue;
    CandRec q{};
    for (int e = 0; e < 3; ++e)
      q.T[e] = uT[std::size_t(i)][std::size_t(e)];
    q.rec = c;
    cand.push_back(q);
  }
  std::vector<CandRec> allc = comm.allgatherv(cand);
  std::sort(allc.begin(), allc.end(), [](const CandRec& a, const CandRec& b) {
    return std::lexicographical_compare(a.T, a.T + 3, b.T, b.T + 3);
  });
  allc.erase(
      std::unique(allc.begin(), allc.end(),
                  [](const CandRec& a, const CandRec& b) { return std::equal(a.T, a.T + 3, b.T); }),
      allc.end());
  std::map<KeyV, long> widx;
  std::vector<WindowRec>& W = o.windows;
  const double L[3] = {s.L[0], s.L[1], s.L[2]};
  for (const CandRec& q : allc) {
    const CertRecord& c = q.rec;
    KeyV kv(c.wkey, c.wkey + c.nWKey);
    auto it = widx.find(kv);
    if (it != widx.end()) {
      W[std::size_t(it->second)].nT += 1;
      continue;
    }
    widx.emplace(kv, long(W.size()));
    WindowRec w{};
    for (int e = 0; e < kCertKeyCap; ++e)
      w.key[e] = e < c.nWKey ? c.wkey[e] : 0;
    w.nkey = c.nWKey;
    for (int e = 0; e < 3; ++e)
      w.T[e] = q.T[e];
    w.nT = 1;
    w.nG = c.nG;
    w.nA = c.nA;
    w.status = c.status;
    w.F = c.F;
    w.HL = c.HL;
    for (int a = 0; a < 3; ++a) {
      w.k0[a] = c.wk0[a];
      const double sh = double(c.wk0[a]) * L[a];  // to the key frame (least member of A* at 0)
      w.x[a] = c.x[a] - sh;
      w.xw[a] = c.xw[a] - sh;
      w.xp[a] = c.xp[a] - sh;
      w.xm[a] = c.xm[a] - sh;
      w.n[a] = c.n[a];
      w.n_or[a] = c.n[a];
    }
    w.ext[0] = c.ext[0];
    w.ext[1] = c.ext[1];
    W.push_back(w);
  }
  return widx;
}

/// P5e: attribution of this rank's windows (window i on rank i mod n_ranks): ASC(x_-+ -+ t_a n,
/// s0 = t_a) + IDENT of both ends. Out: ar (two per window), their t_a and the ascent counters.
static void attributeWindows(const SceneQueries& q, const SceneData<Mem>& s,
                             const std::vector<int>& owner, const std::vector<std::int8_t>& share,
                             const AscentParams p, const int rank, const int nranks, const long nw,
                             std::vector<AttrRec>& ar, WindowsOut& o) {
  std::vector<WindowRec>& W = o.windows;
  std::vector<long> mineW;
  for (long i = rank; i < nw; i += nranks)
    mineW.push_back(i);
  const long na = 2 * long(mineW.size());
  o.attr_starts = na;
  std::vector<double> x0(std::size_t(3 * na)), ta(static_cast<std::size_t>(na));
  for (std::size_t u = 0; u < mineW.size(); ++u) {
    WindowRec& w = W[std::size_t(mineW[u])];
    const double t = 0.05 * pyMin(s.h_min, w.F);  // t_a = 0.05 min(h_min, F)
    w.t_a = t;
    for (int a = 0; a < 3; ++a) {
      x0[6 * u + a] = w.xm[a] - t * w.n[a];
      x0[6 * u + 3 + a] = w.xp[a] + t * w.n[a];
    }
    ta[2 * u] = t;
    ta[2 * u + 1] = t;
  }
  AscentConsts k;
  k.h_min = s.h_min;
  k.smax = p.max_step > 0.0 ? p.max_step : s.h_min / 8.0;
  k.smin = 1e-7 * s.h_min;
  k.maxit = long(std::nearbyint(20000.0 * pyMax(1.0, (s.h_min / 8.0) / k.smax)));
  k.s0 = 0.0;
  const auto X0 = upload(x0, "morse_win_x0");
  const auto TA = upload(ta, "morse_win_ta");
  Kokkos::View<double*, Mem> Y("morse_win_y", 3 * na);
  Kokkos::View<std::int8_t*, Mem> FL("morse_win_flag", na);
  Kokkos::View<std::int32_t*, Mem> IT("morse_win_it", na), RB("morse_win_rb", na),
      FB("morse_win_fb", na), MA("morse_win_ma", na);
  SView SS("morse_win_S", na);
  Kokkos::View<int*, Mem> KS("morse_win_kept", na);
  Kokkos::parallel_for(
      "morse_win_asc", Kokkos::RangePolicy<Exec>(0, na), KOKKOS_LAMBDA(long i) {
        const double xs[3] = {X0(3 * i), X0(3 * i + 1), X0(3 * i + 2)};
        AscentConsts kk = k;
        kk.s0 = TA(i);
        AscentScratch w;
        AscentResultPoint r;
        ascendOne(s, xs, kk, w, r);
        for (int a = 0; a < 3; ++a)
          Y(3 * i + a) = r.y[a];
        FL(i) = std::int8_t(r.flag);
        IT(i) = std::int32_t(r.it);
        const int kept = r.nS < kSCap ? r.nS : kSCap;
        KS(i) = kept;
        for (int a = 0; a < kSCap; ++a)
          SS(i, a) = a < kept ? r.S[a] : 0;
        RB(i) = r.rebuilds;
        FB(i) = r.fallbacks;
        MA(i) = r.activeOverflow ? -r.maxActive : r.maxActive;
      });
  long over = 0, rb = 0, fb = 0;
  int ma = 0;
  Kokkos::parallel_reduce(
      "morse_win_asc_counters", Kokkos::RangePolicy<Exec>(0, na),
      KOKKOS_LAMBDA(long i, long& ov, long& r1, long& f1, int& m1) {
        const int a = MA(i) < 0 ? -MA(i) : MA(i);
        if (MA(i) < 0)
          ++ov;
        r1 += RB(i);
        f1 += FB(i);
        if (a > m1)
          m1 = a;
      },
      over, rb, fb, Kokkos::Max<int>(ma));
  o.verlet_builds = rb;
  o.verlet_fallbacks = fb;
  o.max_active = ma;
  if (over > 0)
    throw std::runtime_error("morse windows: " + std::to_string(over) +
                             " attribution ascents met an active set above " +
                             std::to_string(kActiveCap) + " (M.1.3, R-M6)");
  Kokkos::View<int*, Mem> RES("morse_win_res", na);
  Kokkos::View<std::int8_t*, Mem> CAU("morse_win_cause", na), RUN("morse_win_rung", na);
  Kokkos::View<double*, Mem> XM("morse_win_xm", 3 * na);
  IdentState st;  // a fresh memo, as morse_win.attribute's Ident(sc)
  long rg[kRungs] = {0, 0, 0, 0}, rs[kRungs] = {0, 0, 0, 0};
  identStarts(q, s, owner, share, st, Y, SS, KS, FL, na, RES, CAU, RUN, XM, rg, rs);
  o.ident_solves = long(st.memo.size());
  std::vector<double> y(std::size_t(3 * na)), xm(std::size_t(3 * na));
  std::vector<std::int8_t> fl(static_cast<std::size_t>(na)), cau(static_cast<std::size_t>(na)),
      run(static_cast<std::size_t>(na));
  std::vector<std::int32_t> it(static_cast<std::size_t>(na));
  std::vector<int> res(static_cast<std::size_t>(na));
  download(Y, y.data());
  download(XM, xm.data());
  download(FL, fl.data());
  download(CAU, cau.data());
  download(RUN, run.data());
  download(IT, it.data());
  download(RES, res.data());
  ar.resize(static_cast<std::size_t>(na));
  for (long i = 0; i < na; ++i) {
    AttrRec& a = ar[std::size_t(i)];
    a = AttrRec{};
    a.win = std::int32_t(mineW[std::size_t(i / 2)]);
    a.side = std::int32_t(i % 2);
    a.it = it[std::size_t(i)];
    a.cause = cau[std::size_t(i)];
    a.rung = run[std::size_t(i)];
    a.flag = fl[std::size_t(i)];
    a.nkey = -1;
    if (res[std::size_t(i)] >= 0) {
      const KeyV& kv = st.keyList[std::size_t(res[std::size_t(i)])];
      a.nkey = std::int32_t(kv.size());
      for (std::size_t e = 0; e < kv.size(); ++e)
        a.key[e] = kv[e];
    }
    for (int c = 0; c < 3; ++c) {
      a.y[c] = y[std::size_t(3 * i + c)];
      a.xM[c] = xm[std::size_t(3 * i + c)];
    }
  }
}

/// The attribution records of all ranks onto the replicated windows; per window t_a, attr
/// (0 attributed, 1 self-loop, 2 unattributed) and the R-M9 orientation n_or.
static void applyAttribution(const Comm& comm, const std::vector<AttrRec>& ar,
                             const SceneData<Mem>& s, std::vector<WindowRec>& W) {
  const std::vector<AttrRec> all = comm.allgatherv(ar);
  for (const AttrRec& a : all) {
    WindowRec& w = W[std::size_t(a.win)];
    const int sd = a.side;
    w.enkey[sd] = a.nkey;
    for (int e = 0; e < kCertKeyCap; ++e)
      w.ekey[sd][e] = e < a.nkey ? a.key[e] : 0;
    w.eit[sd] = a.it;
    w.ecause[sd] = a.cause;
    w.erung[sd] = a.rung;
    w.eflag[sd] = a.flag;
    for (int c = 0; c < 3; ++c) {
      w.ey[sd][c] = a.y[c];
      w.exM[sd][c] = a.xM[c];
    }
  }
  for (WindowRec& w : W) {
    w.t_a = 0.05 * pyMin(s.h_min, w.F);
    if (w.enkey[0] < 0 || w.enkey[1] < 0) {
      w.attr = 2;  // either end UNRESOLVED: unattributed
    } else if (w.enkey[0] == w.enkey[1] &&
               std::equal(w.ekey[0], w.ekey[0] + w.enkey[0], w.ekey[1])) {
      w.attr = 1;  // m- = m+: self-loop
    } else {
      w.attr = 0;
      // R-M9: n from the lower to the higher pre-merge id (pre-merge ids are in key order)
      if (!keyLess(w.ekey[0], w.enkey[0], w.ekey[1], w.enkey[1]))
        for (int a = 0; a < 3; ++a)
          w.n_or[a] = -w.n[a];
    }
  }
}

/// G-MOR.1 on the replicated tables: o.has_cell per key, and o.mor1 the keys (1-based) with a
/// cell in the scene but no attributed window end.
static void keyCoverage(const Comm& comm, CompletionGeo g, const long nc,
                        Kokkos::View<std::int32_t*, Mem> LE, long n_keys, const std::uint64_t* keys,
                        const std::int32_t* key_n, WindowsOut& o) {
  std::vector<WindowRec>& W = o.windows;
  Kokkos::View<int*, Mem> HC("morse_win_hc", n_keys);
  Kokkos::parallel_for(
      "morse_win_hascell", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
        const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                  iz = int(q / (long(g.nx) * g.ny));
        const std::int32_t v = LE(g.ext(ix + 1, iy + 1, iz + 1));
        if (v > 0)
          Kokkos::atomic_max(&HC(v - 1), 1);
      });
  std::vector<int> hc(std::size_t(n_keys), 0);
  download(HC, hc.data());
  std::vector<long> hcl(hc.begin(), hc.end());
  comm.allreduceSum(hcl);
  o.has_cell.resize(static_cast<std::size_t>(n_keys));
  std::set<KeyV> attributed;
  for (const WindowRec& w : W)
    if (w.attr == 0)
      for (int sd = 0; sd < 2; ++sd)
        attributed.insert(KeyV(w.ekey[sd], w.ekey[sd] + w.enkey[sd]));
  for (long j = 0; j < n_keys; ++j) {
    o.has_cell[std::size_t(j)] = std::int8_t(hcl[std::size_t(j)] > 0 ? 1 : 0);
    const std::uint64_t* kj = keys + j * kCertKeyCap;
    if (hcl[std::size_t(j)] > 0 && !attributed.count(KeyV(kj, kj + key_n[j])))
      o.mor1.push_back(std::int32_t(j + 1));
  }
}

/// Contact completeness on the owner (G.4.3, morse_net3.build's complete(c)); o.contacts = the
/// contacts of all ranks, sorted by (P, Q).
static void contactCompleteness(const Comm& comm, const std::vector<ConRec>& recs,
                                const std::vector<long>& cs, const long ncon,
                                const std::vector<std::int8_t>& maxf,
                                const std::vector<std::vector<long>>& conT,
                                const std::map<KeyV, long>& widx, WindowsOut& o) {
  std::vector<WindowRec>& W = o.windows;
  std::vector<ContactRec> crs(static_cast<std::size_t>(ncon));
  for (long c = 0; c < ncon; ++c) {
    ContactRec& r = crs[std::size_t(c)];
    r.P = recs[std::size_t(cs[std::size_t(c)])].P;
    r.Q = recs[std::size_t(cs[std::size_t(c)])].Q;
    for (long i = cs[std::size_t(c)]; i < cs[std::size_t(c) + 1]; ++i) {
      const ConRec& q = recs[std::size_t(i)];
      r.nfaces += q.count;
      r.nsets += 1;
      r.nmax += maxf[std::size_t(i)];
      r.maxset = std::max(r.maxset, q.nK);
      if (q.over)
        r.over = 1;
    }
    r.ntriples = std::int32_t(conT[std::size_t(c)].size());
    // G.4.3 (morse_net3.build's complete(c)): the first failure in ascending T order
    if (r.over) {
      r.why = 1;
    } else {
      for (const long ti : conT[std::size_t(c)]) {
        const CertRecord& q = o.rec[std::size_t(ti)];
        if (q.cls == kRawUncertified) {
          r.why = 2;
          break;
        }
        if (q.cls == kRawCertified &&
            W[std::size_t(widx.at(KeyV(q.wkey, q.wkey + q.nWKey)))].attr == 2) {
          r.why = 3;
          break;
        }
      }
    }
    if (r.why == 0 && (std::binary_search(o.mor1.begin(), o.mor1.end(), r.P) ||
                       std::binary_search(o.mor1.begin(), o.mor1.end(), r.Q)))
      r.why = 4;
    r.complete = std::int8_t(r.why == 0 ? 1 : 0);
  }
  o.contacts = comm.allgatherv(crs);
  std::sort(o.contacts.begin(), o.contacts.end(), [](const ContactRec& a, const ContactRec& b) {
    return a.P != b.P ? a.P < b.P : a.Q < b.Q;
  });
}

WindowsOut SceneQueries::windows(const std::int32_t* lab, const double* ox, const double* oy,
                                 const double* oz, std::array<int, 3> cells,
                                 std::array<double, 3> h, std::array<double, 3> corner,
                                 const std::uint64_t* keys, const std::int32_t* key_n, long n_keys,
                                 AscentParams p, bool use_mpi) const {
  const SceneData<Mem> s = impl_->s;
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  if (use_mpi)
    throw std::runtime_error("morse windows: this build has no MPI (PECLET_PNM_MPI)");
#endif
  WindowsOut o;
  const int nranks = comm.size(), rank = comm.rank();
  // ---- the block, its labels and openness with the g = 1 halo (pnm faceInit reads the +d cell)
  BlockHalo<std::int32_t, Mem> haloL(comm, cells);
  BlockHalo<double, Mem> haloO(comm, cells);
  o.block_origin = haloL.origin();
  o.block_size = haloL.size();
  CompletionGeo g;
  g.nx = o.block_size[0];
  g.ny = o.block_size[1];
  g.nz = o.block_size[2];
  g.ex = g.nx + 2;
  g.ey = g.ny + 2;
  g.ez = g.nz + 2;
  const long nc = long(g.nx) * g.ny * g.nz, ne = haloL.numExt();
  Kokkos::View<std::int32_t*, Mem> LE("morse_win_lab", ne);
  Kokkos::View<double*, Mem> OE[3] = {Kokkos::View<double*, Mem>("morse_win_ox", ne),
                                      Kokkos::View<double*, Mem>("morse_win_oy", ne),
                                      Kokkos::View<double*, Mem>("morse_win_oz", ne)};
  long badLab = 0;
  {
    using HostU = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::View<std::int32_t*, Mem> l0("morse_win_l0", nc);
    Kokkos::deep_copy(l0, Kokkos::View<const std::int32_t*, Kokkos::HostSpace, HostU>(lab, nc));
    const long nk = n_keys;
    Kokkos::parallel_reduce(
        "morse_win_stage_lab", Kokkos::RangePolicy<Exec>(0, nc),
        KOKKOS_LAMBDA(long q, long& bad) {
          const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                    iz = int(q / (long(g.nx) * g.ny));
          const std::int32_t v = l0(q);
          if (v < 0 || v > nk)
            bad += 1;
          LE(g.ext(ix + 1, iy + 1, iz + 1)) = v > 0 && v <= nk ? v : 0;
        },
        badLab);
    const double* src[3] = {ox, oy, oz};
    for (int d = 0; d < 3; ++d) {
      Kokkos::View<double*, Mem> o0("morse_win_o0", nc);
      Kokkos::deep_copy(o0, Kokkos::View<const double*, Kokkos::HostSpace, HostU>(src[d], nc));
      const Kokkos::View<double*, Mem> od = OE[d];
      Kokkos::parallel_for(
          "morse_win_stage_open", Kokkos::RangePolicy<Exec>(0, nc), KOKKOS_LAMBDA(long q) {
            const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                      iz = int(q / (long(g.nx) * g.ny));
            od(g.ext(ix + 1, iy + 1, iz + 1)) = o0(q);
          });
    }
    Kokkos::fence();
  }
  collectiveThrow(comm, badLab > 0 ? "morse windows: labels outside [0, n_keys]" : std::string());
  haloL.exchange(LE);
  for (int d = 0; d < 3; ++d)
    haloO.exchange(OE[d]);
  // ---- P5a: interface faces (faceInit: lab_a != lab_b, both > 0, openness(+d cell) > 0)
  const long gx = cells[0], gy = cells[1];
  const long b0 = o.block_origin[0], b1 = o.block_origin[1], b2 = o.block_origin[2];
  long nf = 0;
  Kokkos::View<long*, Mem> FI = interfaceFaces(g, nc, LE, OE, nf);
  o.faces_total = comm.allreduceSum(nf);
  Kokkos::View<std::int64_t*, Mem> FID("morse_win_fid", nf);
  Kokkos::View<std::int32_t*, Mem> FP("morse_win_fp", nf), FQ("morse_win_fq", nf),
      FN("morse_win_fn", nf);
  Kokkos::View<std::int8_t*, Mem> FO("morse_win_fo", nf);
  Kokkos::View<std::uint64_t* [kKfCap], Mem> FK("morse_win_fk", nf);
  Kokkos::View<double*, Mem> FX("morse_win_fx", 3 * nf), FPHI("morse_win_fphi", nf);
  long bandOver = 0;
  {
    const double c0 = corner[0], c1 = corner[1], c2 = corner[2];
    const double h0 = h[0], h1 = h[1], h2 = h[2];
    const double betaC = impl_->st.beta_c;
    Kokkos::parallel_reduce(
        "morse_win_kf", Kokkos::RangePolicy<Exec>(0, nf),
        KOKKOS_LAMBDA(long j, long& bo) {
          const long f = FI(j);
          const long q = f / 3;
          const int d = int(f % 3);
          const int ix = int(q % g.nx), iy = int((q / g.nx) % g.ny),
                    iz = int(q / (long(g.nx) * g.ny));
          const long cx = b0 + ix, cy = b1 + iy, cz = b2 + iz;
          FID(j) = 3 * ((cz * gy + cy) * gx + cx) + d;
          const std::int32_t a = LE(g.ext(ix + 1, iy + 1, iz + 1));
          const std::int32_t b = LE(g.ext(ix + 1 + (d == 0), iy + 1 + (d == 1), iz + 1 + (d == 2)));
          FP(j) = a < b ? a : b;
          FQ(j) = a < b ? b : a;
          // morse_win.contact_faces: corner + (cell + 0.5) h + 0.5 h e_d (unwrapped)
          const double x[3] = {(c0 + (double(cx) + 0.5) * h0) + (0.5 * h0) * (d == 0 ? 1.0 : 0.0),
                               (c1 + (double(cy) + 0.5) * h1) + (0.5 * h1) * (d == 1 ? 1.0 : 0.0),
                               (c2 + (double(cz) + 0.5) * h2) + (0.5 * h2) * (d == 2 ? 1.0 : 0.0)};
          for (int e = 0; e < 3; ++e)
            FX(3 * j + e) = x[e];
          // face_candidates: K_f = {j : d_j(x_f) <= max(phi(x_f), 0) + 2 e}, e = 2 h_min
          const Real phi = phiCoarse(s, x);
          const Real thr = pyMax(phi, 0.0) + (2.0 * 2.0) * s.h_min;
          FPHI(j) = phi;
          if (thr - phi > betaC)
            bo += 1;  // M.1.2: the coarse list would not be exact
          std::uint64_t t[kKfCap];
          const int cnt = coarseCandidates(s, x, thr, t);
          const int kept = cnt < kKfCap ? cnt : kKfCap;
          storeCanonicalKf(FK, j, t, kept);
          FN(j) = cnt;
          FO(j) = std::int8_t(cnt > kKfCap ? 1 : 0);
        },
        bandOver);
  }
  collectiveThrow(
      comm, bandOver > 0 ? "morse windows: a K_f band exceeds beta_c (M.1.2)" : std::string());
  // face outputs (rank-local, ascending fid)
  faceOutputs(nf, FID, FP, FQ, FN, FX, FPHI, FK, o);
  // ---- P5b: local sort-unique of (contact, K_f), route to o(P, Q) = (P + Q) mod n_ranks
  std::vector<ConRec> mine = localContactRecords(nf, FP, FQ, FN, FO, FK);
  o.records_local = long(mine.size());
  std::vector<ConRec> recs = ownedContactRecords(comm, mine, nranks);
  o.records_owned = long(recs.size());
  // contacts of this owner: segments of equal (P, Q)
  std::vector<long> cs = contactSegments(recs);
  const long ncon = long(cs.size()) - 1;
  const long nr = long(recs.size());
  // ---- per contact one team: maximal sets, canonical triples (same-particle rule), counts
  std::vector<std::int8_t> maxf(std::size_t(nr), 0);
  std::vector<Ids3> trip;
  std::vector<long> tripCon;
  contactTriples(recs, cs, ncon, nr, impl_->owner, impl_->share, maxf, trip, tripCon, o);
  // distinct canonical triples of this rank; per contact its distinct triples (ascending)
  std::vector<Ids3> uT(trip);
  std::sort(uT.begin(), uT.end());
  uT.erase(std::unique(uT.begin(), uT.end()), uT.end());
  std::vector<std::vector<long>> conT(static_cast<std::size_t>(ncon));
  for (std::size_t w = 0; w < trip.size(); ++w)
    conT[std::size_t(tripCon[w])].push_back(
        long(std::lower_bound(uT.begin(), uT.end(), trip[w]) - uT.begin()));
  for (auto& v : conT) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
  // ---- P5c: one thread per distinct canonical T: CERT(T, 2) + isolation / plateau
  const long m = long(uT.size());
  std::string err;
  try {
    std::vector<std::int64_t> rows(std::size_t(m) * 12);
    std::vector<std::int32_t> kk(std::size_t(m), 3);
    for (long i = 0; i < m; ++i)
      for (int e = 0; e < 3; ++e) {
        std::int64_t* r = &rows[std::size_t(i * 12 + e * 4)];
        const std::uint64_t id = uT[std::size_t(i)][std::size_t(e)];
        r[0] = idLeaf(id);
        r[1] = idKx(id);
        r[2] = idKy(id);
        r[3] = idKz(id);
      }
    if (m > 0)
      o.rec = cert(rows.data(), kk.data(), m, 3, 2, true);
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  o.T.resize(std::size_t(m) * 3);
  for (long i = 0; i < m; ++i)
    for (int e = 0; e < 3; ++e)
      o.T[std::size_t(i * 3 + e)] = uT[std::size_t(i)][std::size_t(e)];
  // ---- P5d: allgatherv candidates; per key the least canonical T; window index = rep T order
  std::map<KeyV, long> widx = windowsFromCandidates(comm, uT, m, s, o);
  std::vector<WindowRec>& W = o.windows;
  const long nw = long(W.size());
  // ---- P5e: attribution, window i on rank i mod n_ranks: ASC(x_-+ -+ t_a n, s0 = t_a) + IDENT
  std::vector<AttrRec> ar;
  try {
    attributeWindows(*this, s, impl_->owner, impl_->share, p, rank, nranks, nw, ar, o);
  } catch (const std::exception& e) {
    err = e.what();
  }
  collectiveThrow(comm, err);
  applyAttribution(comm, ar, s, W);
  // ---- P5f: G-MOR.1 on the replicated tables, contact completeness (G.4.3) on the owner
  keyCoverage(comm, g, nc, LE, n_keys, keys, key_n, o);
  contactCompleteness(comm, recs, cs, ncon, maxf, conT, widx, o);
  return o;
}

#endif  // PECLET_PNM_MORSE_STAGES_WINDOWS_HPP
