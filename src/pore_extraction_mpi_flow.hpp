// Phases of extract_network_flow_mpi; included in place by pore_extraction_mpi.hpp inside namespace
// pnm; not a standalone header.
#pragma once

// supplied labels: this rank's block must hold one label per owned cell (collective throw)
inline void checkLabelsBlockSize(const std::vector<int>* labels_local, std::size_t nInner,
                                 MPI_Comm comm) {
  namespace dm = detail_mpi;
  if (labels_local) {
    const int bad = labels_local->size() != nInner ? 1 : 0;
    if (dm::allreduceMaxInt(bad, comm))
      throw std::runtime_error(
          "labels: the block size does not match the decomposition on at "
          "least one rank (this rank: " +
          std::to_string(labels_local->size()) + " values for " + std::to_string(nInner) +
          " cells)");
  }
}

// supplied labels: the global anchor gid per label (largest (sdf, gid)); empty without them
inline peclet::core::View<Index> labelAnchorGids(bool useAnchors, int np, const Exec& space,
                                                 const BlockGeo& geo, peclet::core::View<int> segE,
                                                 peclet::core::View<float> sdfE, MPI_Comm comm) {
  namespace kn = kernels;
  using peclet::core::View;
  View<Index> anchorGid("pnm::nfmpi::anchor_gid", useAnchors ? np : 0);
  if (useAnchors) {
    View<float> best("pnm::nfmpi::anchor_sdf", np);
    Kokkos::deep_copy(best, -Kokkos::Experimental::infinity_v<float>);
    Kokkos::deep_copy(anchorGid, Index(-1));
    kn::labelAnchorValue(space, geo, segE, sdfE, best);
    std::vector<float> bl = downloadN(best, std::size_t(np)), bg(np);
    MPI_Allreduce(bl.data(), bg.data(), np, MPI_FLOAT, MPI_MAX, comm);
    uploadVec(bg, best);
    kn::labelAnchorGid(space, geo, segE, sdfE, best, anchorGid);
    std::vector<Index> al = downloadN(anchorGid, std::size_t(np)), ag(np);
    static_assert(sizeof(Index) == sizeof(std::int64_t));
    MPI_Allreduce(al.data(), ag.data(), np, MPI_INT64_T, MPI_MAX, comm);
    for (int k = 0; k < np; ++k)  // identical on every rank: a collective throw
      if (ag[k] < 0)
        throw std::runtime_error("labels: label " + std::to_string(k + 1) + " of 1.." +
                                 std::to_string(np) + " has no cell (pores must be 1..N)");
    uploadVec(ag, anchorGid);
  }
  return anchorGid;
}

// film-tie capacity overflow: collective -- the count is Allreduce'd, the lists gathered
inline void checkTieCapacity(Kokkos::View<int, Mem> nover, Kokkos::View<Index*, Mem> overFid,
                             MPI_Comm comm) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  const int lover = readScalar(nover);
  long long gover = 0, lo64 = lover;
  MPI_Allreduce(&lo64, &gover, 1, MPI_LONG_LONG, MPI_SUM, comm);
  if (gover > 0) {
    auto loc = downloadN(overFid, std::size_t(std::min(lover, kn::kTieOverList)));
    auto all = dm::allgatherv(loc, comm);
    std::sort(all.begin(), all.end());
    if (all.size() > std::size_t(kn::kTieOverList))
      all.resize(kn::kTieOverList);
    throw std::runtime_error("[pnm::mpi] " + kn::tieOverflowMessage(gover, all));
  }
}

// global unique (patch root, pair) -> throat slots, ordered by (pair, root fid)
inline void globalThroatSlots(Kokkos::View<Index*, Mem> faceLab, Kokkos::View<Index*, Mem> fpairL,
                              std::size_t nfL, MPI_Comm comm, kernels::ThroatSlots& slots) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  auto flabH = downloadN(faceLab, nfL);
  auto fpairH = downloadN(fpairL, nfL);
  std::vector<std::pair<Index, Index>> locR;  // (root, pair)
  for (std::size_t f = 0; f < nfL; ++f)
    if (flabH[f] >= 0)
      locR.push_back({flabH[f], fpairH[f]});
  dm::sortUnique(locR);
  auto allR = dm::allgatherv(locR, comm);
  dm::sortUnique(allR);
  slots = kn::throatSlots(std::move(allR));
}

// the moment-frame fixpoint: sweep k = 1, 2, ... until no rank changed anything; collective, the
// sweep count and the Allreduce'd stop are identical on every rank
template <class Sweep>
inline void frameSweepToFixpoint(const char* what, Kokkos::View<int, Mem> changed, MPI_Comm comm,
                                 Sweep&& sweep) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  for (int k = 1;; ++k) {
    if (k > kn::kFrameMaxSweeps)
      throw std::runtime_error(std::string("[pnm::mpi] the ") + what +
                               " frame did not converge in " + std::to_string(kn::kFrameMaxSweeps) +
                               " sweeps");
    Kokkos::deep_copy(changed, 0);
    sweep(k);
    if (!dm::allreduceMaxInt(readScalar(changed), comm))
      break;
  }
}

// this rank's g=1 extended block of extract_network_flow_mpi and what its phases share: the
// decomposition, the grid, the block geometry, the execution space, the Index halo engine and the
// communicator
struct FlowBlockMpi {
  const peclet::core::decomp::BlockDecomposer<3>& dec;
  int rank;
  std::array<int, 3> gdims;
  std::array<float, 3> origin, spacing;
  BlockGeo geo;
  Exec space;
  peclet::core::halo::GridHalo<Index>& haloI;
  MPI_Comm comm;
};

// the pore anchors: per pore the peak voxel's min-image position (host and device) and its
// integer global coords
struct PoreAnchorsMpi {
  std::vector<double> ancX, ancY, ancZ;
  std::vector<int> pkx, pky, pkz;
  peclet::core::View<double> ancXD, ancYD, ancZD;
};

// global pore list: each owned basin peak (with supplied labels: each label's anchor cell) emits
// (id, Pore, trilinear pressure), allgathered into out.pores and out.pore_pressure. The 2x2x2
// interpolation cube around a peak can reach 2 cells out, so p gets its own g=2 halo. anchorGid is
// empty without supplied labels; np > 0.
inline PoreAnchorsMpi poreListMpi(const FlowBlockMpi& b, peclet::core::View<int> segE,
                                  peclet::core::View<float> sdfE,
                                  peclet::core::View<Index> anchorGid, int np,
                                  const std::vector<double>& p_h, NetworkFlow& out) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  using peclet::core::View;
  using peclet::core::halo::GridHalo;
  using peclet::core::halo::GridHaloTopology;
  const Exec& space = b.space;
  const BlockGeo g = b.geo;
  const auto inner = kn::ownedRange(space, b.geo);
  const std::size_t nInner = b.geo.numOwned();
  const std::array<float, 3>&origin = b.origin, &spacing = b.spacing;
  const bool useAnchors = anchorGid.extent(0) != 0;
  GridHaloTopology<3> topo2;
  topo2.buildTopology(b.dec, b.rank, 2, {true, true, true}, b.comm);
  GridHalo<double> haloP2;
  haloP2.init(topo2);
  const BlockGeo g2 = dm::blockGeoOf(topo2, b.gdims, 2);
  View<double> pE2 = dm::stageInner(space, g2, p_h, "pnm::nfmpi::pE2");
  haloP2.exchange(pE2);

  std::vector<PoreRec> recs;
  {
    Kokkos::View<PoreRec*, Mem> buf("pnm::nfmpi::precs", nInner ? nInner : 1);
    Kokkos::View<int, Mem> cnt("pnm::nfmpi::pcnt");
    Kokkos::deep_copy(cnt, 0);
    const float oxo = origin[0], oyo = origin[1], ozo = origin[2];
    const float sx = spacing[0], sy = spacing[1], sz = spacing[2];
    const BlockGeo gg = g2;
    Kokkos::parallel_for(
        "pnm::nfmpi::pores", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
          const int lx = ix + 1, ly = iy + 1, lz = iz + 1;
          const Index ci = g.cell(lx, ly, lz);
          if (useAnchors) {
            const int L = segE(ci);
            if (L <= 0 || anchorGid(L - 1) != g.gid(lx, ly, lz))
              return;
          } else {
            const float cv = sdfE(ci);
            if (cv <= 0.0f)
              return;
            if (!kn::isPeak(g, sdfE, {lx, ly, lz}, cv, g.gid(lx, ly, lz)))
              return;
          }
          PoreRec rec;
          rec.id = segE(ci);
          g.gcoord(lx, ly, lz, rec.pgx, rec.pgy, rec.pgz);
          rec.po = kn::poreAt(g, sdfE, {lx, ly, lz}, oxo, oyo, ozo, sx, sy, sz);
          // trilinear p at the refined position: base cells are within peak +- 2 (g2 ring)
          const double gp3[3] = {(rec.po.x - oxo) / sx, (rec.po.y - oyo) / sy,
                                 (rec.po.z - ozo) / sz};
          rec.press = kn::trilinear(gg, pE2, gp3);
          const int s0 = Kokkos::atomic_fetch_add(&cnt(), 1);
          buf(s0) = rec;
        });
    space.fence();
    recs = downloadN(buf, std::size_t(readScalar(cnt)));
  }
  auto allRecs = dm::allgatherv(recs, b.comm);
  out.pores.resize(np);
  out.pore_pressure.assign(np, 0.0);
  PoreAnchorsMpi a;
  std::vector<double>&ancX = a.ancX, &ancY = a.ancY, &ancZ = a.ancZ;
  std::vector<int>&pkx = a.pkx, &pky = a.pky, &pkz = a.pkz;
  ancX.resize(np), ancY.resize(np), ancZ.resize(np);  // peak-voxel min-image anchors
  pkx.resize(np), pky.resize(np), pkz.resize(np);     // ... and their integer global coords
  for (const auto& r0 : allRecs) {
    out.pores[r0.id - 1] = r0.po;
    out.pore_pressure[r0.id - 1] = r0.press;
    pkx[r0.id - 1] = r0.pgx;
    pky[r0.id - 1] = r0.pgy;
    pkz[r0.id - 1] = r0.pgz;
    ancX[r0.id - 1] = origin[0] + r0.pgx * double(spacing[0]);
    ancY[r0.id - 1] = origin[1] + r0.pgy * double(spacing[1]);
    ancZ[r0.id - 1] = origin[2] + r0.pgz * double(spacing[2]);
  }
  a.ancXD = View<double>("pnm::nfmpi::ancX", np);
  a.ancYD = View<double>("pnm::nfmpi::ancY", np);
  a.ancZD = View<double>("pnm::nfmpi::ancZ", np);
  uploadVec(ancX, a.ancXD);
  uploadVec(ancY, a.ancYD);
  uploadVec(ancZ, a.ancZD);
  return a;
}

// the per-patch throats: the patch label per owned face (faceLab), the film-tie labels (ftie)
// with their per-(direction, j) extended fields, and the global throat slots
struct PatchesMpi {
  Kokkos::View<Index*, Mem> faceLab, ftie;
  peclet::core::View<Index> ftieE[3 * kernels::kTieExtra];
  kernels::SplitTies<peclet::core::View<Index>> nbTie;
  kernels::ThroatSlots slots;
};

// the owned film-tie labels onto their per-(direction, j) extended fields, exchanged
inline void scatterTiesMpi(const FlowBlockMpi& b, PatchesMpi& pt) {
  namespace kn = kernels;
  const Exec& space = b.space;
  const BlockGeo g = b.geo;
  const auto inner = kn::ownedRange(space, b.geo);
  const Kokkos::View<Index*, Mem> ftie = pt.ftie;
  peclet::core::View<Index>* ftieE = pt.ftieE;
  auto& haloI = b.haloI;
  for (int c = 0; c < 3 * kn::kTieExtra; ++c) {
    auto fq = ftieE[c];
    const int dd0 = c / kn::kTieExtra, j0 = c % kn::kTieExtra;
    Kokkos::parallel_for(
        "pnm::nfmpi::ftie_scatter", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
          fq(g.cell(ix + 1, iy + 1, iz + 1)) =
              ftie(kn::kTieExtra * (3 * g.owned(ix, iy, iz) + dd0) + j0);
        });
    space.fence();
    haloI.exchange(ftieE[c]);
  }
}

// per-patch throats: distributed CCL over the interface faces. Local union-find on owned faces
// (fid = 3*gid(cell)+d, same identity/adjacency as single-rank), per-component min fid, then ONE
// global merge of the cross-block face-adjacency graph -- the marker-CCL recipe. The patch root
// (min global fid) is decomposition-independent, so the throat list matches the single-rank order
// exactly.
inline PatchesMpi interfacePatchesMpi(
    const FlowBlockMpi& b, peclet::core::View<int> flowLab, peclet::core::View<float> sdfE,
    const kernels::FaceOpenness<peclet::core::View<double>>& openE) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  using peclet::core::View;
  const Exec& space = b.space;
  const BlockGeo& geo = b.geo;
  const BlockGeo g = b.geo;
  const auto inner = kn::ownedRange(space, b.geo);
  const std::size_t nInner = b.geo.numOwned(), nExt = b.geo.numExt();
  auto& haloI = b.haloI;
  const MPI_Comm comm = b.comm;
  const std::size_t nfL = 3 * nInner;
  PatchesMpi pt;
  pt.faceLab =
      Kokkos::View<Index*, Mem>("pnm::nfmpi::faceLab", nfL);  // final: patch label (min fid)
  Kokkos::View<Index*, Mem>& faceLab = pt.faceLab;
  // film-tie labels (kernels::kTieExtra per owned face, -1 = none) and
  // their per-(direction, j) extended fields, exchanged so a face sees its neighbours' label sets
  pt.ftie = Kokkos::View<Index*, Mem>("pnm::nfmpi::ftie", kn::kTieExtra * nfL);
  Kokkos::View<Index*, Mem>& ftie = pt.ftie;
  Kokkos::deep_copy(ftie, Index(-1));
  const kn::FaceLabels<Kokkos::View<Index*, Mem>, Kokkos::View<Index*, Mem>> faceLabs{faceLab,
                                                                                      ftie};
  View<Index>* ftieE = pt.ftieE;
  for (int c = 0; c < 3 * kn::kTieExtra; ++c) {
    ftieE[c] = View<Index>("pnm::nfmpi::ftieE", nExt);
    Kokkos::deep_copy(ftieE[c], Index(-1));
  }
  kn::SplitTies<View<Index>>& nbTie = pt.nbTie;
  for (int c = 0; c < 3 * kn::kTieExtra; ++c)
    nbTie.v[c] = ftieE[c];
  auto scatterTies = [&]() { scatterTiesMpi(b, pt); };
  constexpr Index kSent = kn::kSent;  // film awaiting attachment
  {
    Kokkos::View<int*, Mem> parent("pnm::nfmpi::fparent", nfL);
    Kokkos::View<Index*, Mem> fpairL("pnm::nfmpi::fpairL", nfL);
    Kokkos::View<char*, Mem> fcoreL("pnm::nfmpi::fcoreL", nfL);
    Kokkos::View<int, Mem> changed("pnm::nfmpi::fch");
    Kokkos::View<Index*, Mem> mg("pnm::nfmpi::fmg", nfL);  // component root -> min global fid
    auto rootOf = KOKKOS_LAMBDA(int p) {
      return mg(p);
    };
    // per-direction extended fields of the face labels / pair keys: exchanged so a boundary face
    // can see its ghost-side neighbours (the marker CCL exchanges one cell field; a face field is
    // three of them)
    View<Index> flabE[3], fpairE[3];
    for (int d = 0; d < 3; ++d) {
      flabE[d] = View<Index>("pnm::nfmpi::flabE", nExt);
      fpairE[d] = View<Index>("pnm::nfmpi::fpairE", nExt);
      Kokkos::deep_copy(flabE[d], Index(-1));
      Kokkos::deep_copy(fpairE[d], Index(-1));
    }
    const kn::SplitFaces<View<Index>> nbLab{flabE[0], flabE[1], flabE[2]};
    const kn::SplitFaces<View<Index>> nbPair{fpairE[0], fpairE[1], fpairE[2]};
    // scatter the owned face labels of direction d (all attached labels, or only the faces
    // parent >= 0 — the tier currently being merged) and exchange
    auto scatterLabels = [&](bool byParent) {
      for (int d = 0; d < 3; ++d) {
        auto fl = flabE[d];
        const int dd0 = d;
        Kokkos::parallel_for(
            "pnm::nfmpi::face_scatter", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
              const Index f = 3 * g.owned(ix, iy, iz) + dd0;
              const Index lbl = faceLab(f);
              const bool take = byParent ? (parent(f) >= 0) : (lbl >= 0 && lbl < kSent);
              fl(g.cell(ix + 1, iy + 1, iz + 1)) = take ? lbl : Index(-1);
            });
        space.fence();
        haloI.exchange(flabE[d]);
      }
    };
    // cross-block adjacency pairs (owned face with parent >= 0 vs ghost-cell face of the same
    // pair), then ONE global merge applied to the owned labels of that tier
    const std::int64_t maxbp = std::int64_t(nInner) * 8 + 1024;
    Kokkos::View<Index*, Mem> bpairs("pnm::nfmpi::fbp", std::size_t(2 * maxbp));
    Kokkos::View<int, Mem> bcnt("pnm::nfmpi::fbpcnt");
    auto boundaryMerge = [&]() {
      Kokkos::deep_copy(bcnt, 0);
      Kokkos::parallel_for(
          "pnm::nfmpi::face_bpairs", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
            if (!g.onSurface(ix, iy, iz))
              return;  // only faces within one cell of a block face can touch a ghost face
            const Index o = g.owned(ix, iy, iz);
            for (int d = 0; d < 3; ++d) {
              if (parent(3 * o + d) < 0)
                continue;  // this tier's faces only
              const Index myl = faceLab(3 * o + d);
              const Index pk = fpairL(3 * o + d);
              for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                  for (int dx = -1; dx <= 1; ++dx) {
                    if (g.inOwned(ix + dx, iy + dy, iz + dz))
                      continue;
                    const Index e2 = g.cell(ix + 1 + dx, iy + 1 + dy, iz + 1 + dz);
                    for (int d2 = 0; d2 < 3; ++d2) {
                      const Index ol = nbLab(e2, d2);
                      if (ol < 0 || ol == myl)
                        continue;
                      if (nbPair(e2, d2) != pk)
                        continue;
                      if (!kn::facesAdjacent(dx, dy, dz, d, d2))
                        continue;
                      const int s0 = Kokkos::atomic_fetch_add(&bcnt(), 1);
                      if (s0 < maxbp) {
                        bpairs(2 * s0) = myl < ol ? myl : ol;
                        bpairs(2 * s0 + 1) = myl < ol ? ol : myl;
                      }
                    }
                  }
            }
          });
      space.fence();
      const auto loc =
          dm::localPairs(bpairs, std::size_t(std::min<std::int64_t>(readScalar(bcnt), maxbp)));
      const dm::MergeRemap merge = dm::globalMerge(loc, comm);
      dm::applyRemap(
          space, merge, faceLab, nfL, KOKKOS_LAMBDA(std::size_t f) { return parent(f) >= 0; });
    };
    // one local CCL tier: fixpoint over the faces with parent >= 0, then their min global fid
    auto cclTier = [&]() {
      kn::cclFixpoint(space, parent, nfL, changed,
                      [&]() { kn::faceMerge(space, geo, parent, fpairL, changed); });
      Kokkos::deep_copy(mg, Index(0x7fffffffffffffffLL));
      kn::faceMinGid(space, geo, parent, mg);
    };

    // interface predicate + CORE tier (both cells fluid-centered — see single-rank rationale)
    kn::faceInit(space, geo, flowLab, sdfE, openE, fcoreL, parent, fpairL);
    cclTier();
    kn::faceLabelCore(space, nfL, parent, fpairL, faceLab, rootOf);
    // pair keys onto the extended fields (once) + the core labels, exchange, boundary merge
    for (int d = 0; d < 3; ++d) {
      auto fq = fpairE[d];
      const int dd0 = d;
      Kokkos::parallel_for(
          "pnm::nfmpi::pair_scatter", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
            fq(g.cell(ix + 1, iy + 1, iz + 1)) = fpairL(3 * g.owned(ix, iy, iz) + dd0);
          });
      space.fence();
      haloI.exchange(fpairE[d]);
    }
    scatterLabels(false);
    boundaryMerge();
    // film attachment: each film face joins the core patches
    // nearest to it in face hops (all of them at equal hops). Level-synchronous across ranks: sweep
    // k reads the label sets and hop distances of sweep k - 1 (scattered + exchanged per
    // direction), so the result is the single-rank one.
    {
      Kokkos::View<int*, Mem> fdist("pnm::nfmpi::fdist", nfL);
      kn::filmDistInit(space, nfL, fcoreL, fdist);
      View<Index> fdistE[3];
      for (int d = 0; d < 3; ++d) {
        fdistE[d] = View<Index>("pnm::nfmpi::fdistE", nExt);
        Kokkos::deep_copy(fdistE[d], Index(kn::kFarHop));
      }
      const kn::SplitFaces<View<Index>> nbDist{fdistE[0], fdistE[1], fdistE[2]};
      auto scatterDist = [&]() {
        for (int d = 0; d < 3; ++d) {
          auto fq = fdistE[d];
          const int dd0 = d;
          Kokkos::parallel_for(
              "pnm::nfmpi::fdist_scatter", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
                fq(g.cell(ix + 1, iy + 1, iz + 1)) = Index(fdist(3 * g.owned(ix, iy, iz) + dd0));
              });
          space.fence();
          haloI.exchange(fdistE[d]);
        }
      };
      Kokkos::View<int, Mem> nover("pnm::nfmpi::tie_over");
      Kokkos::View<Index*, Mem> overFid("pnm::nfmpi::tie_over_fid", kn::kTieOverList);
      int rounds2 = 0;
      for (int k = 1;; ++k) {
        scatterLabels(false);
        scatterTies();
        scatterDist();
        Kokkos::deep_copy(changed, 0);
        kn::filmAttachSweep(space, geo, faceLabs, fpairL, fdist, nbLab, nbTie, nbPair, nbDist, k,
                            changed, nover, overFid);
        if (!dm::allreduceMaxInt(readScalar(changed), comm))
          break;
        if (++rounds2 > 100000) {
          // collective: the round count and the Allreduce'd stop are identical on every rank
          throw std::runtime_error("[pnm::mpi] film attachment did not converge");
        }
      }
      // capacity overflow: collective — the count is Allreduce'd, the lists gathered
      checkTieCapacity(nover, overFid, comm);
    }
    // leftover films (no core patch reachable anywhere): own patches — local CCL + one boundary
    // merge, exactly like the core tier but restricted to still-kSent faces
    kn::leftoverInit(space, nfL, faceLab, parent);
    cclTier();
    kn::faceLabelLeftover(space, nfL, parent, faceLab, rootOf);
    scatterLabels(true);
    boundaryMerge();
    // global unique (patch root, pair) -> throat list, ordered by (pair, root fid)
    globalThroatSlots(faceLab, fpairL, nfL, comm, pt.slots);
  }
  return pt;
}

// the moment frames: pore cell offsets from the peak voxel (poffE, extended) and patch face offsets
// (foff, owned faces), with the frame status bits per pore and per throat
struct FramesMpi {
  peclet::core::View<Index> poffE;
  Kokkos::View<Index*, Mem> foff;
  Kokkos::View<int*, Mem> pstat, tstat;
};

inline FramesMpi momentFramesMpi(
    const FlowBlockMpi& b, PatchesMpi& pt, peclet::core::View<int> segE,
    peclet::core::View<float> sdfE, peclet::core::View<int> flowLab,
    const kernels::ThroatSlotsView<Kokkos::View<Index*, Mem>, Kokkos::View<int*, Mem>>& slotsD,
    const kernels::PeakVoxels<Kokkos::View<int*, Mem>>& pkD, int np) {
  namespace kn = kernels;
  using peclet::core::View;
  using R1 = kn::R1;
  const Exec& space = b.space;
  const BlockGeo& geo = b.geo;
  const BlockGeo g = b.geo;
  const auto inner = kn::ownedRange(space, b.geo);
  const std::size_t nExt = b.geo.numExt(), nfL = 3 * b.geo.numOwned(), nt = slotsD.n;
  auto& haloI = b.haloI;
  const MPI_Comm comm = b.comm;
  const std::array<int, 3>& gdims = b.gdims;
  const Kokkos::View<Index*, Mem>& faceLab = pt.faceLab;
  const kn::FaceLabels<Kokkos::View<Index*, Mem>, Kokkos::View<Index*, Mem>> faceLabs{pt.faceLab,
                                                                                      pt.ftie};
  const kn::SplitTies<View<Index>>& nbTie = pt.nbTie;
  // moment frame (pore_kernels.hpp "moment frame"): pore cell offsets from the peak
  // voxel, then patch face offsets, unwrapped by connectivity. Level-synchronous across ranks:
  // sweep k reads the offsets and distances of sweep k - 1 (exchanged; per direction for the
  // faces, as the film attachment), so every offset and status is the single-rank one.
  kn::frameCheckDims(gdims);
  FramesMpi fr;
  fr.poffE = View<Index>("pnm::nfmpi::poff", nExt);
  View<Index>&poffE = fr.poffE, pdistE("pnm::nfmpi::pdist", nExt);
  fr.foff = Kokkos::View<Index*, Mem>("pnm::nfmpi::foff", nfL);
  Kokkos::View<Index*, Mem>&foff = fr.foff, fdistF("pnm::nfmpi::fdistF", nfL);
  const kn::MomentFrame<View<Index>, View<Index>> poreFrame{poffE, pdistE}, faceFrame{foff, fdistF};
  fr.pstat = Kokkos::View<int*, Mem>("pnm::nfmpi::pstat", np);
  fr.tstat = Kokkos::View<int*, Mem>("pnm::nfmpi::tstat", nt);
  Kokkos::View<int*, Mem>&pstat = fr.pstat, &tstat = fr.tstat;
  {
    Kokkos::View<int, Mem> changed("pnm::nfmpi::frame_changed");
    // collective: the sweep count and the Allreduce'd stop are identical on every rank
    auto sweepToFixpoint = [&](const char* what, auto&& sweep) {
      frameSweepToFixpoint(what, changed, comm, sweep);
    };
    auto allreduceView = [&](const auto& v, MPI_Datatype type, MPI_Op op) {
      auto h = downloadN(v, v.extent(0)), r = h;
      MPI_Allreduce(h.data(), r.data(), int(h.size()), type, op, comm);
      uploadVec(r, v);
    };
    Kokkos::deep_copy(poffE, Index(0));
    Kokkos::deep_copy(pdistE, Index(kn::kFarHop));
    kn::poreFrameInit(space, geo, segE, sdfE, pkD, poreFrame);
    // the component of the peak; then every further fluid component of a pore at once, from
    // its cell nearest the peak (component minimum of poreSeedKey by Jacobi min sweeps)
    auto poreSweeps = [&]() {
      sweepToFixpoint("pore", [&](int k) {
        haloI.exchange(poffE);
        haloI.exchange(pdistE);
        kn::poreFrameSweep(space, geo, segE, sdfE, poreFrame, k, changed);
      });
    };
    poreSweeps();
    {
      View<Index> ka("pnm::nfmpi::frame_ckeyA", nExt), kb("pnm::nfmpi::frame_ckeyB", nExt);
      Kokkos::deep_copy(ka, kn::kNoKey);
      Kokkos::deep_copy(kb, kn::kNoKey);
      kn::poreCompKeyInit(space, geo, segE, sdfE, pkD, gdims, pdistE, ka);
      sweepToFixpoint("component", [&](int) {
        haloI.exchange(ka);
        kn::poreCompKeySweep(space, geo, segE, sdfE, pdistE, ka, kb, changed);
        std::swap(ka, kb);
      });
      kn::poreCompSeed(space, geo, segE, sdfE, pkD, gdims, poreFrame, ka, pstat);
    }
    poreSweeps();
    // (the last sweep changed nothing and read exchanged ghosts: the ghosts are current)
    kn::poreFrameCheck(space, geo, segE, sdfE, poreFrame, pstat);
    allreduceView(pstat, MPI_INT, MPI_BOR);
    Kokkos::View<int*, Mem> hasSeed("pnm::nfmpi::frame_seed", nt);
    Kokkos::View<Index*, Mem> nearKey("pnm::nfmpi::frame_near", nt);
    Kokkos::deep_copy(nearKey, Index(0x7fffffffffffffffLL));
    kn::faceFrameSeed(space, geo, flowLab, segE, sdfE, faceLab, slotsD, pkD, gdims, poreFrame,
                      pstat, faceFrame, hasSeed, nearKey);
    kn::poreFrameFinish(space, geo, segE, sdfE, pkD, gdims, poreFrame, pstat);
    allreduceView(hasSeed, MPI_INT, MPI_MAX);
    allreduceView(nearKey, MPI_INT64_T, MPI_MIN);
    kn::faceFrameSeedNearest(space, geo, flowLab, faceLab, slotsD, pkD, gdims, faceFrame, hasSeed,
                             nearKey);
    // per-direction extended face fields: the final patch labels (once), offsets and distances
    View<Index> flabE[3], foffE[3], fdistE[3];
    for (int d = 0; d < 3; ++d) {
      flabE[d] = View<Index>("pnm::nfmpi::frame_labE", nExt);
      foffE[d] = View<Index>("pnm::nfmpi::frame_offE", nExt);
      fdistE[d] = View<Index>("pnm::nfmpi::frame_distE", nExt);
      Kokkos::deep_copy(flabE[d], Index(-1));
      Kokkos::deep_copy(foffE[d], Index(0));
      Kokkos::deep_copy(fdistE[d], Index(kn::kFarHop));
    }
    auto scatterFaces = [&](const Kokkos::View<Index*, Mem>& src, View<Index>* dstE) {
      for (int d = 0; d < 3; ++d) {
        auto fq = dstE[d];
        const int dd0 = d;
        Kokkos::parallel_for(
            "pnm::nfmpi::frame_scatter", inner, KOKKOS_LAMBDA(int ix, int iy, int iz) {
              fq(g.cell(ix + 1, iy + 1, iz + 1)) = src(3 * g.owned(ix, iy, iz) + dd0);
            });
        space.fence();
        haloI.exchange(dstE[d]);
      }
    };
    scatterFaces(faceLab, flabE);
    const kn::SplitFaces<View<Index>> nbLab{flabE[0], flabE[1], flabE[2]};
    const kn::SplitFaces<View<Index>> nbOff{foffE[0], foffE[1], foffE[2]};
    const kn::SplitFaces<View<Index>> nbDist{fdistE[0], fdistE[1], fdistE[2]};
    sweepToFixpoint("patch", [&](int k) {
      scatterFaces(foff, foffE);
      scatterFaces(fdistF, fdistE);
      kn::faceFrameSweep(space, geo, faceLab, faceFrame, nbLab, nbOff, nbDist, k, changed);
    });
    scatterTiesMpi(b, pt);
    kn::faceFrameCheck(space, geo, faceLabs, slotsD, faceFrame, nbLab, nbTie, nbOff, nbDist, tstat);
    allreduceView(tstat, MPI_INT, MPI_BOR);
    Kokkos::parallel_for(
        "pnm::nfmpi::frame_nearest_flag", R1(space, 0, nt), KOKKOS_LAMBDA(std::size_t t) {
          if (hasSeed(t) == 0)
            tstat(t) |= kn::kFrameNearestSeed;
        });
    space.fence();
  }
  return fr;
}

// the four halo engines of extract_network_flow_mpi's g=1 block, one per field type, initialized in
// this order from the block's topology
struct FlowHalosMpi {
  peclet::core::halo::GridHalo<float> f;
  peclet::core::halo::GridHalo<Index> i;
  peclet::core::halo::GridHalo<int> s;
  peclet::core::halo::GridHalo<double> d;
  explicit FlowHalosMpi(const peclet::core::halo::GridHaloTopology<3>& topo) {
    f.init(topo);
    i.init(topo);
    s.init(topo);
    d.init(topo);
  }
};

// 3. flow-basin labels for EVERY cell of the extended block (ghosts exchanged by `haloS`): the
// supplied labels (`supplied`: segE holds them; collective throw on a negative one), else the LABEL
// propagated along the steepest-ascent forest
inline peclet::core::View<int> flowBasinLabelsMpi(const FlowBlockMpi& blk,
                                                  peclet::core::View<float> sdfE,
                                                  peclet::core::View<int> segE, bool supplied,
                                                  peclet::core::halo::GridHalo<int>& haloS) {
  namespace dm = detail_mpi;
  namespace kn = kernels;
  using peclet::core::View;
  using R1 = kn::R1;
  const Exec& space = blk.space;
  const BlockGeo& geo = blk.geo;
  const MPI_Comm comm = blk.comm;
  const std::size_t nExt = geo.numExt();
  View<int> flowLab;
  if (supplied) {
    // supplied labels: they ARE the flow basins of every cell (segE, ghosts exchanged)
    int mn = kn::minLabel(space, geo, segE), gmn = 0;
    MPI_Allreduce(&mn, &gmn, 1, MPI_INT, MPI_MIN, comm);
    if (gmn < 0)
      throw std::runtime_error("labels: negative label " + std::to_string(gmn) +
                               " (pores are 1..N, 0 = none)");
    flowLab = segE;
  } else {
    View<Index> labWork("pnm::nfmpi::labWork", nExt);
    {
      Kokkos::deep_copy(labWork, Index(-1));  // ghosts: "finalized, label 0" until exchanged
      kn::forestInit(
          space, geo, sdfE, labWork, KOKKOS_LAMBDA(Index ci) { return sdfE(ci) <= 0.0f; },
          KOKKOS_LAMBDA(Index ci, Index) { return -(Index(segE(ci)) + 1); },  // pore: own label
          KOKKOS_LAMBDA(Index, Index) { return Index(-1); });  // solid max: label 0 (excluded)
      dm::resolveToFixpoint(space, geo, blk.haloI, labWork, comm, "flow-basin resolution");
    }
    flowLab = View<int>("pnm::nfmpi::flowLab", nExt);
    Kokkos::parallel_for(
        "pnm::nfmpi::basin_label", R1(space, 0, nExt),
        KOKKOS_LAMBDA(std::size_t e) { flowLab(e) = int(-labWork(e) - 1); });
    space.fence();
    haloS.exchange(flowLab);
  }
  return flowLab;
}

// the peak-voxel anchors as integer global coords on the device (throat moments, pore volume sums)
inline kernels::PeakVoxels<Kokkos::View<int*, Mem>> peakVoxelsMpi(const PoreAnchorsMpi& pa,
                                                                  int np) {
  Kokkos::View<int*, Mem> pkXD("pnm::nfmpi::pkX", np), pkYD("pnm::nfmpi::pkY", np),
      pkZD("pnm::nfmpi::pkZ", np);
  uploadVec(pa.pkx, pkXD);
  uploadVec(pa.pky, pkYD);
  uploadVec(pa.pkz, pkZD);
  return {pkXD, pkYD, pkZD};
}

// the global sum of a rank-local device array into the host vector h (h.size() values)
inline void allreduceSum(const peclet::core::View<double>& d, std::vector<double>& h,
                         MPI_Comm comm) {
  auto loc = downloadN(d, h.size());
  MPI_Allreduce(loc.data(), h.data(), int(h.size()), MPI_DOUBLE, MPI_SUM, comm);
}
