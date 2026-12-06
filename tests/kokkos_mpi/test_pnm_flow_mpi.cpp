// peclet-pnm — distributed network-flow extraction vs the single-rank oracle.
//
// A sphere-lattice SDF + deterministic smooth MAC fields (u,v,w,p and openness — not a physical
// flow; the bookkeeping only needs consistency) are extracted (a) via extract_network_flow_mpi
// distributed over the ORB blocks and (b) via the single-rank extract_network_flow_k on rank 0.
// The distributed result is global and identical on every rank; it must match the oracle: throat
// list and pore ids exactly; Q/A/dp/pressures/residuals and the momentum/energy/volume-mean
// extension to accumulation-order tolerance (both paths sum with atomics); pore volumes and
// volume centroids bitwise (exact integer sums); pore positions to the CUDA FMA-contraction
// tolerance. Two configs:
// with openness fields and fully open. np = 1, 2, 4, any Kokkos backend.
// The `labels=` entry (docs/network_solve.md) runs the same comparison on
// supplied labels — pnm's own ascent labels (pnm::ascent_labels_k) and a merged labelling (label
// k -> ceil(k/2), anchors no longer the basin peaks) — with the gate's tolerances: integer outputs
// bitwise, every float64 array within 1e-13 of max|oracle|. On the ascent labels the single-rank
// labels path must also reproduce the default extraction BITWISE in every field.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <Kokkos_Core.hpp>
#include <type_traits>
#include <vector>

#include "../synthetic_sdf.hpp"
#include "pore_extraction.hpp"
#include "pore_extraction_mpi.hpp"

using pnm::Pore;

namespace {

double fld(int c, int gx, int gy, int gz, std::array<int, 3> gd) {
  const double x = 2.0 * M_PI * gx / gd[0], y = 2.0 * M_PI * gy / gd[1],
               z = 2.0 * M_PI * gz / gd[2];
  switch (c) {
    case 0:
      return std::sin(x) * std::cos(y) + 0.3 * std::cos(2 * z);
    case 1:
      return std::cos(x) * std::sin(z) - 0.2 * std::sin(y);
    case 2:
      return std::sin(y) * std::sin(z) + 0.1 * std::cos(x);
    case 3:
      return std::cos(x + y) + 0.5 * std::sin(z - x);  // p
    default: {
      const double s = 0.5 + 0.5 * std::sin(x + 2 * y - z);  // openness in [0,1]
      return s < 0.02 ? 0.0 : s;
    }
  }
}

bool close(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

// Momentum/volume extension arrays: same length, and every entry within rtol * max|oracle| of the
// oracle (atomic accumulation order); rtol = 0 demands bitwise equality (the order-independent
// integer sums: volumes, volume centroids). Prints the measured max deviation. `floor` bounds the
// scale from below: an array whose exact value cancels to zero (the merged-label pore means of
// these periodic fields are ~5e-16 against |p| <= 1.5) is held to rtol*floor absolutely instead of
// to a meaningless relative bound.
bool closeArray(const char* cfg, const char* key, const std::vector<double>& d,
                const std::vector<double>& o, double rtol, double floor = 1e-300) {
  if (d.size() != o.size()) {
    std::printf("[%s] FAIL %s: size %zu vs %zu\n", cfg, key, d.size(), o.size());
    return false;
  }
  double scale = floor, dev = 0.0;
  for (double x : o)
    scale = std::max(scale, std::fabs(x));
  bool ok = true;
  for (std::size_t i = 0; i < o.size(); ++i) {
    dev = std::max(dev, std::fabs(d[i] - o[i]));
    ok = ok && (rtol == 0.0 ? d[i] == o[i] : close(d[i], o[i], rtol * scale));
  }
  std::printf("[%s] %s %s: n=%zu max|dev|/max|ref| = %.3e%s\n", cfg, ok ? "ok  " : "FAIL", key,
              o.size(), dev / scale, rtol == 0.0 ? " (bitwise)" : "");
  return ok;
}

// Every field of two single-rank extractions equal: pores, throats and the order-free arrays
// (integer / max reductions, the trilinear pressure) bitwise; the atomic-sum arrays bitwise when
// the accumulation order is fixed (one host thread — run the test at OMP_NUM_THREADS=1 for the full
// bitwise gate), else within 1e-13 of max|b| (the atomic-order standard).
bool sameNetwork(const char* cfg, const pnm::NetworkFlow& a, const pnm::NetworkFlow& b) {
  using NF = pnm::NetworkFlow;
  bool ok = a.throats == b.throats && a.pores.size() == b.pores.size();
  for (std::size_t k = 0; ok && k < a.pores.size(); ++k)
    ok = a.pores[k].x == b.pores[k].x && a.pores[k].y == b.pores[k].y &&
         a.pores[k].z == b.pores[k].z && a.pores[k].radius == b.pores[k].radius;
  const std::vector<double> NF::*orderFree[] = {
      &NF::pore_pressure, &NF::pore_volume, &NF::pore_volume_centroid_zyx,
      &NF::throat_inscribed_radius, &NF::pore_gyration_zyx};
  const std::vector<double> NF::*atomic[] = {&NF::pore_residual,
                                             &NF::throat_flow,
                                             &NF::throat_area,
                                             &NF::throat_dp,
                                             &NF::throat_momentum_flux_zyx,
                                             &NF::throat_kinetic_energy_flux,
                                             &NF::throat_pressure_work_flux,
                                             &NF::throat_normal_zyx,
                                             &NF::throat_centroid_zyx,
                                             &NF::throat_dp_mean,
                                             &NF::pore_mean_pressure,
                                             &NF::pore_mean_kinetic_energy,
                                             &NF::pore_mean_velocity_zyx,
                                             &NF::throat_flux_moment_zyx,
                                             &NF::throat_leg_zyx,
                                             &NF::throat_area_moment_zyx};
  const bool fixedOrder =
      std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace> &&
      Kokkos::DefaultExecutionSpace().concurrency() == 1;
  for (auto m : orderFree)
    ok = ok && (a.*m) == (b.*m);  // vector== compares element-wise with ==, i.e. bitwise here
  double worst = 0.0;
  for (auto m : atomic) {
    const auto &x = a.*m, &y = b.*m;
    if (x.size() != y.size()) {
      ok = false;
      continue;
    }
    if (fixedOrder) {
      ok = ok && x == y;
      continue;
    }
    double scale = 1e-300, dev = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      scale = std::max(scale, std::fabs(y[i]));
      dev = std::max(dev, std::fabs(x[i] - y[i]));
    }
    worst = std::max(worst, dev / scale);
    ok = ok && dev <= 1e-13 * scale;
  }
  std::printf(
      "[%s] %s labels= on the ascent labels vs the default extraction: pores, throats, "
      "%zu order-free arrays bitwise; %zu atomic-sum arrays %s (max rel dev %.3e)\n",
      cfg, ok ? "ok  " : "FAIL", std::size(orderFree), std::size(atomic),
      fixedOrder ? "bitwise (one host thread)" : "<= 1e-13", worst);
  return ok;
}

enum class Labels { kNone, kAscent, kMerged, kBar };

// The moment-frame fixture: pore 1 = a bar of 22 cells along x (> L/2 = 18 of the
// 36-cell box) between the lattice spheres plus a separate 2x2x2 fluid speck (a second fluid
// component of the label), pore 2 = every other cell (wraps the box).
constexpr int kBarX0 = 2, kBarX1 = 24, kBarY0 = 13, kBarY1 = 17, kBarZ0 = 10, kBarZ1 = 14;
constexpr int kSpX0 = 17, kSpY0 = 14, kSpZ0 = 0;  // speck: [x0, x0+2) x [y0, y0+2) x [z0, z0+2)
bool inBar(int x, int y, int z) {
  return x >= kBarX0 && x < kBarX1 && y >= kBarY0 && y < kBarY1 && z >= kBarZ0 && z < kBarZ1;
}
bool inSpeck(int x, int y, int z) {
  return x >= kSpX0 && x < kSpX0 + 2 && y >= kSpY0 && y < kSpY0 + 2 && z >= kSpZ0 && z < kSpZ0 + 2;
}
int barLabel(int x, int y, int z) {
  return inBar(x, y, z) || inSpeck(x, y, z) ? 1 : 2;
}

int runConfig(const char* name, bool withOpen, MPI_Comm comm, Labels lmode = Labels::kNone) {
  const std::array<int, 3> gd{36, 30, 24};
  const std::array<float, 3> org{0.5f, -1.0f, 2.0f};
  const std::array<float, 3> spc{0.5f, 1.0f, 1.5f};
  const std::array<double, 3> gp{1.0e-3, -2.0e-3, 0.5e-3};
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  std::array<int, 3> bo{}, bs{};
  pnm::mpi_block_of(gd, comm, bo, bs);
  const std::size_t nl = std::size_t(bs[0]) * bs[1] * bs[2];
  std::vector<float> sdfL(nl);
  std::vector<double> fldL[7];
  for (int c = 0; c < 7; ++c)
    fldL[c].resize(nl);
  for (int z = 0; z < bs[2]; ++z)
    for (int y = 0; y < bs[1]; ++y)
      for (int x = 0; x < bs[0]; ++x) {
        const std::size_t i = (std::size_t(z) * bs[1] + y) * bs[0] + x;
        const int gx = bo[0] + x, gy = bo[1] + y, gz = bo[2] + z;
        sdfL[i] = pnm::test::sphereLatticeSdf(gx, gy, gz, gd);
        for (int c = 0; c < 4; ++c)
          fldL[c][i] = fld(c, gx, gy, gz, gd);
        for (int c = 4; c < 7; ++c)
          fldL[c][i] = fld(4, gx + c, gy, gz, gd);  // three distinct openness fields
      }
  // supplied labels (every rank builds the global labels single-rank, then slices its block)
  std::vector<int> labG, labL;
  if (lmode != Labels::kNone) {
    std::vector<float> sdfAll(std::size_t(gd[0]) * gd[1] * gd[2]);
    for (int z = 0; z < gd[2]; ++z)
      for (int y = 0; y < gd[1]; ++y)
        for (int x = 0; x < gd[0]; ++x)
          sdfAll[(std::size_t(z) * gd[1] + y) * gd[0] + x] =
              pnm::test::sphereLatticeSdf(x, y, z, gd);
    if (lmode == Labels::kBar) {
      labG.resize(sdfAll.size());
      for (int z = 0; z < gd[2]; ++z)
        for (int y = 0; y < gd[1]; ++y)
          for (int x = 0; x < gd[0]; ++x)
            labG[(std::size_t(z) * gd[1] + y) * gd[0] + x] = barLabel(x, y, z);
    } else {
      labG = pnm::ascent_labels_k(sdfAll, gd, spc);
    }
    if (lmode == Labels::kMerged)
      for (int& l : labG)
        l = (l + 1) / 2;
    labL.resize(nl);
    for (int z = 0; z < bs[2]; ++z)
      for (int y = 0; y < bs[1]; ++y)
        for (int x = 0; x < bs[0]; ++x)
          labL[(std::size_t(z) * bs[1] + y) * bs[0] + x] =
              labG[(std::size_t(bo[2] + z) * gd[1] + bo[1] + y) * gd[0] + bo[0] + x];
  }
  const bool useLab = lmode != Labels::kNone;
  std::vector<double> none;
  auto dist = pnm::extract_network_flow_mpi(
      sdfL, gd, org, spc, fldL[0], fldL[1], fldL[2], fldL[3], withOpen ? fldL[4] : none,
      withOpen ? fldL[5] : none, withOpen ? fldL[6] : none, gp, comm, useLab ? &labL : nullptr);

  int fail = 0;
  if (rank == 0) {
    const std::size_t n = std::size_t(gd[0]) * gd[1] * gd[2];
    std::vector<float> sdfG(n);
    std::vector<double> fldG[7];
    for (int c = 0; c < 7; ++c)
      fldG[c].resize(n);
    for (int z = 0; z < gd[2]; ++z)
      for (int y = 0; y < gd[1]; ++y)
        for (int x = 0; x < gd[0]; ++x) {
          const std::size_t i = (std::size_t(z) * gd[1] + y) * gd[0] + x;
          sdfG[i] = pnm::test::sphereLatticeSdf(x, y, z, gd);
          for (int c = 0; c < 4; ++c)
            fldG[c][i] = fld(c, x, y, z, gd);
          for (int c = 4; c < 7; ++c)
            fldG[c][i] = fld(4, x + c, y, z, gd);
        }
    auto orc = pnm::extract_network_flow_k(sdfG, gd, org, spc, fldG[0], fldG[1], fldG[2], fldG[3],
                                           withOpen ? fldG[4] : none, withOpen ? fldG[5] : none,
                                           withOpen ? fldG[6] : none, gp, useLab ? &labG : nullptr);
    if (lmode == Labels::kAscent) {
      auto def = pnm::extract_network_flow_k(sdfG, gd, org, spc, fldG[0], fldG[1], fldG[2], fldG[3],
                                             withOpen ? fldG[4] : none, withOpen ? fldG[5] : none,
                                             withOpen ? fldG[6] : none, gp);
      fail = sameNetwork(name, orc, def) ? 0 : 1;
    }
    double qs = 1e-30;
    for (double q : orc.throat_flow)
      qs = std::max(qs, std::fabs(q));
    if (dist.throats != orc.throats) {
      std::printf("[%s] FAIL throat list: %zu vs %zu\n", name, dist.throats.size(),
                  orc.throats.size());
      fail = 1;
    } else {
      for (std::size_t t = 0; t < orc.throats.size() && !fail; ++t) {
        if (!close(dist.throat_flow[t], orc.throat_flow[t], 1e-10 * qs) ||
            !close(dist.throat_area[t], orc.throat_area[t], 1e-10 * qs) ||
            !close(dist.throat_dp[t], orc.throat_dp[t], 1e-8)) {
          std::printf("[%s] FAIL throat %zu: Q %.15e vs %.15e  A %.15e vs %.15e  dp %g vs %g\n",
                      name, t, dist.throat_flow[t], orc.throat_flow[t], dist.throat_area[t],
                      orc.throat_area[t], dist.throat_dp[t], orc.throat_dp[t]);
          fail = 1;
        }
      }
    }
    if (dist.pores.size() != orc.pores.size()) {
      std::printf("[%s] FAIL pore count %zu vs %zu\n", name, dist.pores.size(), orc.pores.size());
      fail = 1;
    } else {
      for (std::size_t k = 0; k < orc.pores.size() && !fail; ++k) {
        const Pore &a = dist.pores[k], &b = orc.pores[k];
        if (a.radius != b.radius || !close(a.x, b.x, 1e-5 * spc[0]) ||
            !close(a.y, b.y, 1e-5 * spc[1]) || !close(a.z, b.z, 1e-5 * spc[2]) ||
            !close(dist.pore_pressure[k], orc.pore_pressure[k], 1e-9) ||
            !close(dist.pore_residual[k], orc.pore_residual[k], 1e-10 * qs)) {
          std::printf("[%s] FAIL pore %zu (r %.9g vs %.9g, p %.15e vs %.15e)\n", name, k, a.radius,
                      b.radius, dist.pore_pressure[k], orc.pore_pressure[k]);
          fail = 1;
        }
      }
    }
    if (!fail) {
      // the extension: atomic-order tolerance like Q/A, bitwise for the integer volume sums
      // (the labels= gate: every float64 array within 1e-13 of max|oracle|)
      const double rt = useLab ? 1e-13 : 1e-10;
      const double fl = useLab ? 1.0 : 1e-300;  // O(1) MAC fields: see closeArray
      bool ok = true;
      if (useLab) {
        ok &= closeArray(name, "throat_flow", dist.throat_flow, orc.throat_flow, rt, fl);
        ok &= closeArray(name, "throat_area", dist.throat_area, orc.throat_area, rt, fl);
        ok &= closeArray(name, "throat_dp", dist.throat_dp, orc.throat_dp, rt, fl);
        ok &= closeArray(name, "pore_pressure", dist.pore_pressure, orc.pore_pressure, rt, fl);
        ok &= closeArray(name, "pore_residual", dist.pore_residual, orc.pore_residual, rt, fl);
      }
      ok &= closeArray(name, "throat_momentum_flux_zyx", dist.throat_momentum_flux_zyx,
                       orc.throat_momentum_flux_zyx, rt, fl);
      ok &= closeArray(name, "throat_kinetic_energy_flux", dist.throat_kinetic_energy_flux,
                       orc.throat_kinetic_energy_flux, rt, fl);
      ok &= closeArray(name, "throat_pressure_work_flux", dist.throat_pressure_work_flux,
                       orc.throat_pressure_work_flux, rt, fl);
      ok &= closeArray(name, "throat_normal_zyx", dist.throat_normal_zyx, orc.throat_normal_zyx, rt,
                       fl);
      ok &= closeArray(name, "throat_centroid_zyx", dist.throat_centroid_zyx,
                       orc.throat_centroid_zyx, rt, fl);
      ok &= closeArray(name, "throat_dp_mean", dist.throat_dp_mean, orc.throat_dp_mean, rt, fl);
      ok &= closeArray(name, "pore_volume", dist.pore_volume, orc.pore_volume, 0.0);
      ok &= closeArray(name, "pore_mean_pressure", dist.pore_mean_pressure, orc.pore_mean_pressure,
                       rt, fl);
      ok &= closeArray(name, "pore_mean_kinetic_energy", dist.pore_mean_kinetic_energy,
                       orc.pore_mean_kinetic_energy, rt, fl);
      ok &= closeArray(name, "pore_mean_velocity_zyx", dist.pore_mean_velocity_zyx,
                       orc.pore_mean_velocity_zyx, rt, fl);
      ok &= closeArray(name, "pore_volume_centroid_zyx", dist.pore_volume_centroid_zyx,
                       orc.pore_volume_centroid_zyx, 0.0);
      // junction-law outputs (design §1.3: <= 1e-13 of max|array|; the inscribed-radius max and
      // the exact-integer gyration are order-independent, hence bitwise)
      const double rj = 1e-13;
      ok &= closeArray(name, "throat_flux_moment_zyx", dist.throat_flux_moment_zyx,
                       orc.throat_flux_moment_zyx, rj, fl);
      ok &= closeArray(name, "throat_leg_zyx", dist.throat_leg_zyx, orc.throat_leg_zyx, rj, fl);
      ok &= closeArray(name, "throat_area_moment_zyx", dist.throat_area_moment_zyx,
                       orc.throat_area_moment_zyx, rj, fl);
      ok &= closeArray(name, "throat_inscribed_radius", dist.throat_inscribed_radius,
                       orc.throat_inscribed_radius, 0.0);
      ok &=
          closeArray(name, "pore_gyration_zyx", dist.pore_gyration_zyx, orc.pore_gyration_zyx, 0.0);
      // moment frame: integer statuses, bitwise
      const bool fs = dist.throat_frame_status == orc.throat_frame_status &&
                      dist.pore_frame_status == orc.pore_frame_status &&
                      orc.throat_frame_status.size() == orc.throats.size() &&
                      orc.pore_frame_status.size() == orc.pores.size();
      int nw = 0;
      for (auto s : orc.throat_frame_status)
        nw += (s & pnm::kernels::kFrameOld) != 0;
      std::printf("[%s] %s frame status: %zu throats (%d old frame), %zu pores (bitwise)\n", name,
                  fs ? "ok  " : "FAIL", orc.throat_frame_status.size(), nw,
                  orc.pore_frame_status.size());
      ok &= fs;
      // film ties: the per-throat tie-face counts and the total, bitwise
      const bool ts = dist.throat_tie_faces == orc.throat_tie_faces &&
                      dist.num_tie_faces == orc.num_tie_faces &&
                      orc.throat_tie_faces.size() == orc.throats.size();
      int nt2 = 0;
      for (int c : orc.throat_tie_faces)
        nt2 += c > 0;
      std::printf("[%s] %s film ties: %lld tie faces in %d throats (bitwise)\n", name,
                  ts ? "ok  " : "FAIL", orc.num_tie_faces, nt2);
      ok &= ts;
      if (lmode == Labels::kBar) {
        // pore 1 = bar + speck (status: further component), pore 2 wraps. Every throat (pair 1-2,
        // status 0) is the bar's or the speck's surface: its centroid (mod L) is the bar or speck
        // centre exactly. Pore 1's volume centroid: the component holding the anchor (largest
        // (sdf, gid)) in the anchor's image, the other in the min-image of its cell nearest the
        // anchor (min squared min-image offset, then min gid) — the frame's definition.
        bool bar = orc.pore_frame_status.size() == 2 &&
                   orc.pore_frame_status[0] == pnm::kernels::kFrameUnreached &&
                   orc.pore_frame_status[1] == pnm::kernels::kFrameWraps;
        const double cbar[3] = {0.5 * (kBarX0 + kBarX1 - 1), 0.5 * (kBarY0 + kBarY1 - 1),
                                0.5 * (kBarZ0 + kBarZ1 - 1)};
        const double csp[3] = {kSpX0 + 0.5, kSpY0 + 0.5, kSpZ0 + 0.5};
        double dev = 0.0;
        for (std::size_t t = 0; t < orc.throats.size(); ++t) {
          bar = bar && orc.throat_frame_status[t] == 0 && orc.throats[t].first == 1;
          double db = 0.0, ds = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double L = gd[a] * double(spc[a]);
            const double c = orc.throat_centroid_zyx[3 * t + 2 - a] - org[a];
            const double eb = c - cbar[a] * spc[a], es = c - csp[a] * spc[a];
            db = std::max(db, std::fabs(eb - L * std::round(eb / L)));
            ds = std::max(ds, std::fabs(es - L * std::round(es / L)));
          }
          dev = std::max(dev, std::min(db, ds));
        }
        long long best = -1;
        float bs = -1e30f;
        int an[3] = {0, 0, 0};
        for (int z = 0; z < gd[2]; ++z)
          for (int y = 0; y < gd[1]; ++y)
            for (int x = 0; x < gd[0]; ++x) {
              if (barLabel(x, y, z) != 1)
                continue;
              const float f = pnm::test::sphereLatticeSdf(x, y, z, gd);
              const long long gid = (static_cast<long long>(z) * gd[1] + y) * gd[0] + x;
              if (f > bs || (f == bs && gid > best)) {
                bs = f;
                best = gid;
                an[0] = x;
                an[1] = y;
                an[2] = z;
              }
            }
        auto mi = [&](int v, int a) {
          return ((v - an[a]) % gd[a] + gd[a] + gd[a] / 2) % gd[a] - gd[a] / 2;
        };
        auto shiftOf = [&](bool speck, int sh[3]) {  // image shift of a component (cells)
          long long bk = -1;
          for (int z = 0; z < gd[2]; ++z)
            for (int y = 0; y < gd[1]; ++y)
              for (int x = 0; x < gd[0]; ++x) {
                if (speck ? !inSpeck(x, y, z) : !inBar(x, y, z))
                  continue;
                const int c[3] = {x, y, z};
                long long d2 = 0;
                int o[3];
                for (int a = 0; a < 3; ++a) {
                  o[a] = mi(c[a], a);
                  d2 += static_cast<long long>(o[a]) * o[a];
                }
                const long long key =
                    (d2 << 33) | ((static_cast<long long>(z) * gd[1] + y) * gd[0] + x);
                if (bk < 0 || key < bk) {
                  bk = key;
                  for (int a = 0; a < 3; ++a)
                    sh[a] = an[a] + o[a] - c[a];
                }
              }
        };
        int shb[3], shs[3];
        shiftOf(false, shb);
        shiftOf(true, shs);
        const double nb = double(kBarX1 - kBarX0) * (kBarY1 - kBarY0) * (kBarZ1 - kBarZ0), ns = 8.0;
        double cvol[3];
        for (int a = 0; a < 3; ++a)
          cvol[a] = (nb * (cbar[a] + shb[a]) + ns * (csp[a] + shs[a])) / (nb + ns);
        for (int a = 0; a < 3; ++a)
          dev = std::max(
              dev, std::fabs(orc.pore_volume_centroid_zyx[2 - a] - (org[a] + cvol[a] * spc[a])));
        bar = bar && orc.throats.size() >= 2 && dev <= 1e-12;
        std::printf("[%s] %s bar fixture: %zu throats, statuses, centroid vs exact %.3e\n", name,
                    bar ? "ok  " : "FAIL", orc.throats.size(), dev);
        ok &= bar;
      }
      fail = ok ? 0 : 1;
    }
    if (!fail)
      std::printf("[%s] PASS: %zu pores, %zu throats match the single-rank oracle\n", name,
                  orc.pores.size(), orc.throats.size());
  }
  MPI_Bcast(&fail, 1, MPI_INT, 0, comm);
  return fail;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int fail = 0;
  {
    Kokkos::ScopeGuard kokkos(argc, argv);
    fail += runConfig("openness", true, MPI_COMM_WORLD);
    fail += runConfig("fully_open", false, MPI_COMM_WORLD);
    fail += runConfig("labels_ascent_openness", true, MPI_COMM_WORLD, Labels::kAscent);
    fail += runConfig("labels_ascent_fully_open", false, MPI_COMM_WORLD, Labels::kAscent);
    fail += runConfig("labels_merged_openness", true, MPI_COMM_WORLD, Labels::kMerged);
    fail += runConfig("labels_bar_fully_open", false, MPI_COMM_WORLD, Labels::kBar);
  }
  MPI_Finalize();
  return fail ? 1 : 0;
}
