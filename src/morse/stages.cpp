/// Morse route: the stage translation unit.
///
/// Compiled in its own target (pnm_morse_stages) with -ffp-contract=off (host) and --fmad=false
/// (CUDA); the ONLY includer of src/morse/*.hpp kernels. Explicitly instantiated for the build's
/// default execution space. Stages: scene ingestion, the leaf kernel, coarse bins and
/// the Verlet list, phi and scene_sdf_mismatch (P0, P1); the start set (P1),
/// ASC pass 1 with Wolfe's min-norm and the S set (P2).

#include "stages.hpp"

#include <algorithm>
#include <cmath>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "ascent.hpp"
#include "cert.hpp"
#include "comm.hpp"
#include "leaf.hpp"
#include "moments.hpp"
#include "partition.hpp"
#include "peclet/core/geom/scene_builder.hpp"
#include "ray_table.hpp"
#include "rays.hpp"

namespace pnm::morse {

using Exec = Kokkos::DefaultExecutionSpace;
using Mem = Exec::memory_space;
template struct SceneData<Mem>;  // explicit instantiation for the build's execution space

// ------------------------------------------------------------------ M.1.1 ingestion (host)
namespace {

namespace cg = peclet::core::geom;
using V3 = peclet::core::Vec3<double>;
using Q4 = peclet::core::Quat<double>;

struct Acc {  // node-canonical -> world: p_world = t + s * rotate(q, p)
  V3 t{0, 0, 0};
  Q4 q{0, 0, 0, 1};
  double s = 1.0;
};

Acc compose(const Acc& a, const cg::Transform<double>& tr) {
  Acc c;
  c.t = peclet::core::add(a.t, peclet::core::scale(peclet::core::rotate(a.q, tr.translation), a.s));
  c.q = peclet::core::mulQuat(a.q, tr.rotation);
  c.s = a.s * tr.scale;
  return c;
}

const char* kindName(int k) {
  switch (k) {
    case cg::kGrid:
      return "grid";
    case cg::kSphere:
      return "sphere";
    case cg::kHollowCylinder:
      return "hollow_cylinder";
    case cg::kBox:
      return "box";
    case cg::kHollowCylinderShell:
      return "hollow_cylinder_shell";
    case cg::kCapsule:
      return "capsule";
    case cg::kTorus:
      return "torus";
    case cg::kCone:
      return "cone";
    case cg::kEllipsoid:
      return "ellipsoid";
    case cg::kSuperquadric:
      return "superquadric";
    case cg::kUnion:
      return "union";
    case cg::kIntersection:
      return "intersection";
    case cg::kDifference:
      return "difference";
    default:
      return "unknown";
  }
}

void emitLeaf(LeafTable& t, const cg::ShapeNode<double>& n, const Acc& a, int owner) {
  const double S = a.s;
  int typ;
  double p[3] = {0, 0, 0};
  if (n.kind == cg::kSphere) {
    typ = kSphereLeaf;
    p[0] = n.params[0] * S;
  } else if (n.kind == cg::kBox) {
    typ = kBoxLeaf;
    p[0] = n.params[0] * S;
    p[1] = n.params[1] * S;
    p[2] = n.params[2] * S;
  } else {  // kCone with rBottom == rTop: core's finite cylinder (primitives.hpp Cone)
    typ = kCylinderLeaf;
    p[0] = n.params[0] * S;
    p[1] = n.params[2] * S;
  }
  t.typ.push_back(typ);
  t.cen.insert(t.cen.end(), {a.t.x, a.t.y, a.t.z});
  // R (row-major, body -> world) by the oracle's formula, not core's
  // rotate(q, e_j), which differs by <= 5 ulp: normalise q = (x, y, z, w) as numpy's norm does
  // (((x^2 + y^2) + z^2) + w^2, then q / |q|), then the explicit matrix of
  // scripts/m1/scene_m1.py:quat_to_R. No contraction (this TU's -ffp-contract=off).
  const double nq = std::sqrt(((a.q.x * a.q.x + a.q.y * a.q.y) + a.q.z * a.q.z) + a.q.w * a.q.w);
  const double x = a.q.x / nq, y = a.q.y / nq, z = a.q.z / nq, w = a.q.w / nq;
  t.rot.insert(t.rot.end(), {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                             2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                             2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)});
  t.par.insert(t.par.end(), {p[0], p[1], p[2]});
  t.owner.push_back(owner);
}

void walk(LeafTable& t, const std::vector<cg::ShapeNode<double>>& nodes, int idx, const Acc& parent,
          int owner, int depth) {
  if (idx < 0 || idx >= int(nodes.size()))
    throw std::runtime_error("morse scene: instance " + std::to_string(owner) +
                             " references node " + std::to_string(idx) + " out of range (" +
                             std::to_string(nodes.size()) + " nodes)");
  if (depth >= cg::kMaxTreeDepth)
    throw std::runtime_error("morse scene: shape tree deeper than " +
                             std::to_string(cg::kMaxTreeDepth));
  const auto& n = nodes[idx];
  const Acc a = compose(parent, n.transform);
  if (n.kind == cg::kUnion) {  // leaves left to right (M.1.1 leaf order)
    walk(t, nodes, n.aux0, a, owner, depth + 1);
    walk(t, nodes, n.aux1, a, owner, depth + 1);
    return;
  }
  const bool ok = n.kind == cg::kSphere || n.kind == cg::kBox ||
                  (n.kind == cg::kCone && n.params[0] == n.params[1]);
  if (!ok) {
    std::string what = kindName(n.kind);
    if (n.kind == cg::kCone)
      what += " with rBottom != rTop";
    throw std::runtime_error("morse scene: instance " + std::to_string(owner) + " node " +
                             std::to_string(idx) + " is a " + what +
                             "; the Morse route takes unions of sphere, box and finite-cylinder "
                             "leaves only");
  }
  emitLeaf(t, n, a, owner);
}

}  // namespace

void completeRadii(LeafTable& t) {
  const std::size_t n = t.typ.size();
  if (t.cen.size() != 3 * n || t.rot.size() != 9 * n || t.par.size() != 3 * n ||
      t.owner.size() != n)
    throw std::runtime_error("morse leaf table: array sizes disagree with " + std::to_string(n) +
                             " leaves");
  if (t.share.size() != n)
    t.share.assign(n, std::int8_t(-1));
  t.rb.resize(n);
  t.rho.resize(n);
  for (std::size_t l = 0; l < n; ++l) {
    const double* p = &t.par[3 * l];
    if (t.typ[l] == kSphereLeaf) {
      t.rb[l] = p[0];
      t.rho[l] = p[0];
    } else if (t.typ[l] == kBoxLeaf) {
      t.rb[l] = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      t.rho[l] = std::min(p[0], std::min(p[1], p[2]));
    } else if (t.typ[l] == kCylinderLeaf) {
      t.rb[l] = std::sqrt(p[0] * p[0] + p[1] * p[1]);
      t.rho[l] = std::min(p[0], p[1]);
    } else {
      throw std::runtime_error("morse leaf table: leaf " + std::to_string(l) + " has type " +
                               std::to_string(t.typ[l]));
    }
  }
}

LeafTable ingestScene(const std::vector<int>& ni, const std::vector<double>& nr,
                      const std::vector<int>& ii, const std::vector<double>& ir,
                      std::array<int, 3> cells, std::array<double, 3> h,
                      std::array<double, 3> corner, std::int8_t hypot) {
  if (ni.size() % cg::kNodeIntStride || nr.size() % cg::kNodeRealStride ||
      ni.size() / cg::kNodeIntStride != nr.size() / cg::kNodeRealStride)
    throw std::runtime_error("morse scene: node arrays are not whole 3-int / 16-real records");
  if (ii.size() % cg::kInstanceIntStride)
    throw std::runtime_error("morse scene: instance ints are not whole 2-int records");
  const std::size_t nn = ni.size() / cg::kNodeIntStride, nins = ii.size() / cg::kInstanceIntStride;
  int stride = cg::kInstanceRealStride;
  if (nins > 0) {
    if (ir.size() == nins * std::size_t(cg::kInstanceRealStride))
      stride = cg::kInstanceRealStride;
    else if (ir.size() == nins * std::size_t(cg::kInstanceRealStrideLegacy))
      stride = cg::kInstanceRealStrideLegacy;
    else
      throw std::runtime_error("morse scene: instance reals are neither 18 nor 17 per record");
  }
  std::vector<cg::ShapeNode<double>> nodes;
  nodes.reserve(nn);
  for (std::size_t i = 0; i < nn; ++i)
    nodes.push_back(
        cg::decodeNode<double>(&ni[i * cg::kNodeIntStride], &nr[i * cg::kNodeRealStride]));
  // Box (M.1.1): periodic, cubic, L = cells * spacing.
  LeafTable t;
  t.hypot = hypot;  // before completeShare: the share flag runs the leaf kernel
  for (int a = 0; a < 3; ++a) {
    if (cells[a] <= 0 || !(h[a] > 0))
      throw std::runtime_error("morse scene: grid cells and spacing must be positive");
    t.L[a] = double(cells[a]) * h[a];
    t.corner[a] = corner[a];
  }
  const double Lmax = std::max(t.L[0], std::max(t.L[1], t.L[2]));
  for (int a = 0; a < 3; ++a)
    if (std::abs(t.L[a] - Lmax) > 1e-12 * Lmax)
      throw std::runtime_error("morse scene: the box must be cubic (extents " +
                               std::to_string(t.L[0]) + ", " + std::to_string(t.L[1]) + ", " +
                               std::to_string(t.L[2]) + ")");
  t.h_min = std::min(h[0], std::min(h[1], h[2]));
  t.h_max = std::max(h[0], std::max(h[1], h[2]));
  for (std::size_t i = 0; i < nins; ++i) {
    const auto inst =
        cg::decodeInstance<double>(&ii[i * cg::kInstanceIntStride], &ir[i * stride], stride);
    Acc a0;
    a0 = compose(a0, inst.transform);
    const std::size_t before = t.typ.size();
    walk(t, nodes, inst.shapeRoot, a0, int(i), 0);
    // share (M.1.1): false for a single-leaf instance; a multi-leaf instance stays -1 here and is
    // decided by M.3's Phase 1 in completeShare below.
    const std::int8_t sh = (t.typ.size() - before >= 2) ? std::int8_t(-1) : std::int8_t(0);
    t.share.resize(t.typ.size(), sh);
  }
  completeRadii(t);
  completeShare(t);
  return t;
}

void completeShare(LeafTable& t) {
  bool pending = false;
  for (auto v : t.share)
    pending = pending || v < 0;
  if (!pending)
    return;
  const SceneQueries q(t);
  const std::vector<std::int8_t> f = q.shareFlags();
  for (std::size_t l = 0; l < t.share.size(); ++l)
    if (t.share[l] < 0)
      t.share[l] = f[l];
}

// ------------------------------------------------------------------ device scene + bins (M.1.2)
struct SceneQueries::Impl {
  SceneData<Mem> s;
  BinStats st;
  std::vector<int> owner;          ///< host copy (share flags)
  std::vector<std::int8_t> share;  ///< host copy of the share flag (IDENT same-particle rule)
};

namespace {

template <class T>
Kokkos::View<T*, Mem> upload(const std::vector<T>& v, const char* label) {
  Kokkos::View<T*, Mem> d(label, v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i)
    h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

template <class V>
V uploadN(const std::vector<double>& v, std::size_t n, const char* label) {
  V d(label, n);
  auto h = Kokkos::create_mirror_view(d);
  const std::size_t w = v.size() / (n ? n : 1);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t a = 0; a < w; ++a)
      h(i, a) = v[i * w + a];
  Kokkos::deep_copy(d, h);
  return d;
}

}  // namespace

namespace {

/// Coarse bin b (M.1.2): every leaf image (l, k in {-1,0,1}^3) with
///   |b - c| - R_l - r_B <= U_B + beta_c + mu,   U_B = min_(l,k) (|b - c| - rho_l) + r_B,
/// in canonical (l, k) order. Returns the count; writes ids at bstart(b) when fill. One thread.
KOKKOS_INLINE_FUNCTION long binList(const SceneData<Mem>& s, long b, double rB, double beta,
                                    double mu, bool fill, double& thr) {
  const long i2 = b % s.nb[2], i1 = (b / s.nb[2]) % s.nb[1], i0 = b / (long(s.nb[1]) * s.nb[2]);
  const double bc[3] = {s.corner[0] + (double(i0) + 0.5) * s.bs[0],
                        s.corner[1] + (double(i1) + 0.5) * s.bs[1],
                        s.corner[2] + (double(i2) + 0.5) * s.bs[2]};
  auto dist = [&](int l, int kk) {
    const int k0 = kk / 9 - 1, k1 = (kk / 3) % 3 - 1, k2 = kk % 3 - 1;
    const double ex = bc[0] - (s.cen(l, 0) + k0 * s.L[0]);
    const double ey = bc[1] - (s.cen(l, 1) + k1 * s.L[1]);
    const double ez = bc[2] - (s.cen(l, 2) + k2 * s.L[2]);
    return Kokkos::sqrt(ex * ex + ey * ey + ez * ez);
  };
  double U = Kokkos::Experimental::infinity_v<double>;
  for (int l = 0; l < s.nl; ++l)
    for (int kk = 0; kk < 27; ++kk)
      U = Kokkos::fmin(U, dist(l, kk) - s.rho(l));
  U += rB;
  thr = U + beta + mu;
  long c = 0;
  const long base = fill ? s.bstart(b) : 0;
  for (int l = 0; l < s.nl; ++l)
    for (int kk = 0; kk < 27; ++kk)
      if (dist(l, kk) - s.rb(l) - rB <= thr) {
        if (fill)
          s.bent(base + c) = leafImageId(l, kk / 9 - 1, (kk / 3) % 3 - 1, kk % 3 - 1);
        ++c;
      }
  return c;
}

/// Count - scan - fill of the coarse bins, one thread per bin (P0). Free function: CUDA extended
/// lambdas cannot live in a constructor.
void buildBins(SceneData<Mem>& s, long nbt, double rB, double beta, double mu, double& thrMax,
               long& total) {
  {
    const SceneData<Mem> sd = s;
    Kokkos::parallel_reduce(
        "morse_bin_count", Kokkos::RangePolicy<Exec>(0, nbt),
        KOKKOS_LAMBDA(long b, double& tm) {
          double thr;
          sd.bstart(b + 1) = binList(sd, b, rB, beta, mu, false, thr);
          tm = Kokkos::fmax(tm, thr);
        },
        Kokkos::Max<double>(thrMax));
  }
  {
    const SceneData<Mem> sd = s;
    Kokkos::parallel_scan(
        "morse_bin_scan", Kokkos::RangePolicy<Exec>(0, nbt + 1),
        KOKKOS_LAMBDA(long b, long& acc, bool final) {
          acc += sd.bstart(b);
          if (final)
            sd.bstart(b) = acc;
        },
        total);
  }
  s.bent = Kokkos::View<std::uint64_t*, Mem>("morse_bent", total);
  {
    const SceneData<Mem> sd = s;
    Kokkos::parallel_for(
        "morse_bin_fill", Kokkos::RangePolicy<Exec>(0, nbt), KOKKOS_LAMBDA(long b) {
          double thr;
          binList(sd, b, rB, beta, mu, true, thr);
        });
  }
}

}  // namespace

/// The leaf table's hypot policy: kHypotCr, or kHypotLibm on a host-accessible execution space.
static void checkHypotPolicy(const LeafTable& tc) {
  if (tc.hypot != kHypotCr && tc.hypot != kHypotLibm)
    throw std::runtime_error("morse scene: hypot policy must be kHypotCr or kHypotLibm");
  if (tc.hypot == kHypotLibm && !Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible)
    throw std::runtime_error(
        std::string("morse scene: hypot=\"libm\" (std::hypot) is host only; this "
                    "build's execution space is ") +
        Exec::name());
}

SceneQueries::SceneQueries(const LeafTable& t, QueryParams q) : impl_(std::make_unique<Impl>()) {
  LeafTable tc = t;
  if (tc.rb.size() != tc.typ.size() || tc.rho.size() != tc.typ.size())
    completeRadii(tc);
  auto& s = impl_->s;
  s.nl = tc.size();
  s.typ = upload(tc.typ, "morse_typ");
  s.cen = uploadN<decltype(s.cen)>(tc.cen, s.nl, "morse_cen");
  s.rot = uploadN<decltype(s.rot)>(tc.rot, s.nl, "morse_rot");
  s.par = uploadN<decltype(s.par)>(tc.par, s.nl, "morse_par");
  s.rb = upload(tc.rb, "morse_rb");
  s.rho = upload(tc.rho, "morse_rho");
  {  // owner and the multi-leaf flag (morse_cvx2._multi: bincount(part)[part] > 1)
    std::vector<int> own(tc.typ.size(), 0);
    if (tc.owner.size() == tc.typ.size())
      own = tc.owner;
    std::vector<std::int8_t> mul(own.size(), 0);
    std::vector<long> cnt;
    for (int o : own) {
      if (o < 0)
        throw std::runtime_error("morse scene: negative leaf owner");
      if (std::size_t(o) >= cnt.size())
        cnt.resize(std::size_t(o) + 1, 0);
      cnt[std::size_t(o)] += 1;
    }
    for (std::size_t l = 0; l < own.size(); ++l)
      mul[l] = cnt[std::size_t(own[l])] > 1 ? 1 : 0;
    s.owner = upload(own, "morse_owner");
    impl_->owner = own;
    impl_->share.assign(own.size(), 0);
    if (tc.share.size() == own.size())
      impl_->share = tc.share;
    s.multi = upload(mul, "morse_multi");
  }
  for (int a = 0; a < 3; ++a) {
    s.L[a] = tc.L[a];
    s.corner[a] = tc.corner[a];
  }
  s.h_min = tc.h_min;
  s.h_max = tc.h_max;
  checkHypotPolicy(tc);
  s.hypot = tc.hypot;
  if (!(s.h_min > 0) || !(s.L[0] > 0) || !(s.L[1] > 0) || !(s.L[2] > 0))
    throw std::runtime_error("morse scene: h_min and L must be positive");
  s.delta = q.verlet_delta > 0 ? q.verlet_delta : 2.0 * s.h_min;
  s.mu = 1e-6 * s.h_min;
  for (int a = 0; a < 3; ++a) {
    const long rule = std::max(1L, std::min(64L, long(std::floor(s.L[a] / (4.0 * s.h_min)))));
    s.nb[a] = q.bins_per_axis > 0 ? q.bins_per_axis : int(rule);
    s.bs[a] = s.L[a] / s.nb[a];
  }
  const double e = 2.0 * s.h_min;
  const double beta = std::max(s.h_min + 2.0 * s.delta, 2.0 * e + s.h_max);  // beta_c
  const long nbt = long(s.nb[0]) * s.nb[1] * s.nb[2];
  s.bstart = Kokkos::View<long*, Mem>("morse_bstart", nbt + 1);
  const double mu = s.mu;
  const double rB = 0.5 * std::sqrt(s.bs[0] * s.bs[0] + s.bs[1] * s.bs[1] + s.bs[2] * s.bs[2]);
  double thrMax = 0;
  long total = 0;
  buildBins(s, nbt, rB, beta, mu, thrMax, total);
  long maxList = 0;
  Kokkos::fence();
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.bstart);
  for (long b = 0; b < nbt; ++b)
    maxList = std::max(maxList, hb(b + 1) - hb(b));
  // Completeness of the 27 images: an image |k_a| >= 2 lies >= L - off_l from every bin centre,
  // off_l = how far c_l sits outside the box; the listing radius must stay below that.
  double off = 0, rbMax = 0;
  for (int l = 0; l < s.nl; ++l) {
    rbMax = std::max(rbMax, tc.rb[l]);
    for (int a = 0; a < 3; ++a) {
      const double c = tc.cen[3 * l + a];
      off = std::max(off, std::max(tc.corner[a] - c, c - (tc.corner[a] + tc.L[a])));
    }
  }
  const double radius = thrMax + rbMax + rB;
  const double Lmin = std::min(s.L[0], std::min(s.L[1], s.L[2]));
  if (!(radius < Lmin - off))
    throw std::runtime_error("morse scene: candidate radius " + std::to_string(radius) +
                             " reaches beyond the 27 periodic images (L = " + std::to_string(Lmin) +
                             ", centre offset " + std::to_string(off) + ")");
  auto& st = impl_->st;
  st.nb = {s.nb[0], s.nb[1], s.nb[2]};
  st.entries = total;
  st.max_list = maxList;
  st.beta_c = beta;
  st.delta = s.delta;
  st.max_radius = radius;
}

SceneQueries::~SceneQueries() = default;

BinStats SceneQueries::bins() const {
  return impl_->st;
}

namespace {
Kokkos::View<double*, Mem> uploadPts(const double* x, long n, const char* label) {
  Kokkos::View<double*, Mem> d(label, 3 * n);
  Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(x,
                                                                                            3 * n);
  Kokkos::deep_copy(d, h);
  return d;
}
template <class T>
void download(const Kokkos::View<T*, Mem>& d, T* out) {
  Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(out, d.extent(0));
  Kokkos::deep_copy(h, d);
}
}  // namespace

void SceneQueries::phi(const double* x, long n, double* out) const {
  const SceneData<Mem> s = impl_->s;
  auto X = uploadPts(x, n, "morse_x");
  Kokkos::View<double*, Mem> F("morse_phi", n);
  Kokkos::parallel_for(
      "morse_phi", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
        const double p[3] = {X(3 * i), X(3 * i + 1), X(3 * i + 2)};
        F(i) = phiCoarse(s, p);
      });
  download(F, out);
}

long SceneQueries::phiVerlet(const double* x, const double* ref, long n, double* out) const {
  const SceneData<Mem> s = impl_->s;
  auto X = uploadPts(x, n, "morse_x");
  auto XR = uploadPts(ref, n, "morse_xr");
  Kokkos::View<double*, Mem> F("morse_phi", n);
  long over = 0;
  Kokkos::parallel_reduce(
      "morse_phi_verlet", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long i, long& ov) {
        const double p[3] = {X(3 * i), X(3 * i + 1), X(3 * i + 2)};
        const double r[3] = {XR(3 * i), XR(3 * i + 1), XR(3 * i + 2)};
        Verlet v;
        verletBuild(s, r, v);
        if (v.overflow)
          ++ov;
        F(i) = ::pnm::morse::phiVerlet(s, v, p);
      },
      over);
  download(F, out);
  return over;
}

void SceneQueries::leafEval(const double* x, const std::int64_t* lk, long n, double* d,
                            double* nrm) const {
  const SceneData<Mem> s = impl_->s;
  auto X = uploadPts(x, n, "morse_x");
  Kokkos::View<std::int64_t*, Mem> K("morse_lk", 4 * n);
  {
    Kokkos::View<const std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(
        lk, 4 * n);
    Kokkos::deep_copy(K, h);
  }
  // range check on the host copy (a bad leaf index must not read past the tables)
  for (long i = 0; i < n; ++i)
    if (lk[4 * i] < 0 || lk[4 * i] >= s.nl)
      throw std::runtime_error("morse leaf_eval: leaf index " + std::to_string(lk[4 * i]) +
                               " out of range");
  Kokkos::View<double*, Mem> D("morse_d", n), N("morse_n", 3 * n);
  Kokkos::parallel_for(
      "morse_leaf_eval", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
        const double p[3] = {X(3 * i), X(3 * i + 1), X(3 * i + 2)};
        double nn[3];
        D(i) = evalImage(s, K(4 * i), {K(4 * i + 1), K(4 * i + 2), K(4 * i + 3)}, p, nn);
        N(3 * i) = nn[0];
        N(3 * i + 1) = nn[1];
        N(3 * i + 2) = nn[2];
      });
  download(D, d);
  download(N, nrm);
}

Mismatch SceneQueries::sceneSdfMismatch(const float* sdf, std::array<int, 3> blk,
                                        std::array<long, 3> off, std::array<double, 3> h,
                                        std::array<double, 3> corner, bool use_mpi,
                                        double* phi_out) const {
  const SceneData<Mem> s = impl_->s;
  const long nx = blk[0], ny = blk[1], nz = blk[2], n = nx * ny * nz;
  Kokkos::View<float*, Mem> S("morse_sdf", n);
  {
    Kokkos::View<const float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hs(sdf,
                                                                                              n);
    Kokkos::deep_copy(S, hs);
  }
  Kokkos::View<double*, Mem> F("morse_phi_cells", n);
  const double c0 = corner[0], c1 = corner[1], c2 = corner[2];
  const double h0 = h[0], h1 = h[1], h2 = h[2];
  const long o0 = off[0], o1 = off[1], o2 = off[2];
  const double band = 3.0 * s.h_max, hmin = s.h_min;
  double mx = 0;
  long cnt = 0;
  // cell centres in morse_route2.grid_centres' operation order: corner + (i + 0.5) * h
  Kokkos::parallel_reduce(
      "morse_mismatch", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long g, double& m, long& c) {
        const long ix = g % nx, iy = (g / nx) % ny, iz = g / (nx * ny);
        const double p[3] = {c0 + (double(ix + o0) + 0.5) * h0, c1 + (double(iy + o1) + 0.5) * h1,
                             c2 + (double(iz + o2) + 0.5) * h2};
        const double f = phiCoarse(s, p);
        F(g) = f;
        const double sv = double(S(g));
        if (Kokkos::fabs(sv) <= band) {
          const double dev = Kokkos::fabs(sv - f) / hmin;
          m = Kokkos::fmax(m, dev);
          ++c;
        }
      },
      Kokkos::Max<double>(mx), cnt);
  if (phi_out)
    download(F, phi_out);
  Comm comm;
#ifdef PECLET_PNM_MPI
  if (use_mpi)
    comm = Comm(MPI_COMM_WORLD);
#else
  (void)use_mpi;
#endif
  Mismatch r;
  r.max = comm.allreduceMax(mx);
  r.cells = comm.allreduceSum(cnt);
  if (!(r.max <= 0.5))
    throw std::runtime_error("morse scene: scene_sdf_mismatch = " + std::to_string(r.max) +
                             " h_min > 0.5 over " + std::to_string(r.cells) +
                             " band cells: wrong scene, wrong axes or wrong box");
  return r;
}

// ------------------------------------------------------------------ P1 start set, P2 ASC pass 1
std::vector<std::int64_t> SceneQueries::startSet(std::array<int, 3> cells, std::array<double, 3> h,
                                                 std::array<double, 3> corner,
                                                 std::vector<double>* x0) const {
  const SceneData<Mem> s = impl_->s;
  const long nx = cells[0], ny = cells[1], nz = cells[2], n = nx * ny * nz;
  const double c0 = corner[0], c1 = corner[1], c2 = corner[2];
  const double h0 = h[0], h1 = h[1], h2 = h[2];
  const double thr = -std::sqrt(3.0) * s.h_max;  // morse_route2: phi > -np.sqrt(3) * sc.h_max
  Kokkos::View<long*, Mem> keep("morse_start_keep", n);
  // cell centres in morse_route2.grid_centres' operation order: corner + (i + 0.5) * h
  Kokkos::parallel_for(
      "morse_start_phi", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long g) {
        const long ix = g % nx, iy = (g / nx) % ny, iz = g / (nx * ny);
        const double p[3] = {c0 + (double(ix) + 0.5) * h0, c1 + (double(iy) + 0.5) * h1,
                             c2 + (double(iz) + 0.5) * h2};
        keep(g) = phiCoarse(s, p) > thr ? 1 : 0;
      });
  long total = 0;
  Kokkos::View<std::int64_t*, Mem> flatd("morse_start_flat", n);
  Kokkos::parallel_scan(
      "morse_start_scan", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long g, long& acc, const bool fin) {
        const long k = keep(g);
        if (fin && k)
          flatd(acc) = g;
        acc += k;
      },
      total);
  std::vector<std::int64_t> flat(total);
  {
    auto sub = Kokkos::subview(flatd, std::make_pair(0L, total));
    Kokkos::View<std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hf(
        flat.data(), total);
    Kokkos::deep_copy(hf, sub);
  }
  if (x0) {
    x0->resize(3 * total);
    for (long i = 0; i < total; ++i) {
      const long g = long(flat[i]);
      const long ix = g % nx, iy = (g / nx) % ny, iz = g / (nx * ny);
      (*x0)[3 * i] = c0 + (double(ix) + 0.5) * h0;
      (*x0)[3 * i + 1] = c1 + (double(iy) + 0.5) * h1;
      (*x0)[3 * i + 2] = c2 + (double(iz) + 0.5) * h2;
    }
  }
  return flat;
}

AscentOut SceneQueries::ascend(const double* x0, long n, AscentParams p) const {
  const SceneData<Mem> s = impl_->s;
  AscentConsts k;
  k.h_min = s.h_min;
  // morse_asc.ascend: s0 = h / 20, s_max = h / smax_frac, s_min = 1e-7 h,
  // cap = int(round(MAXIT * max(1.0, smax_frac / 8.0))) == round(20000 max(1, (h/8)/s_max)) (M.1.3)
  k.s0 = p.initial_step > 0.0 ? p.initial_step : s.h_min / 20.0;
  k.smax = p.max_step > 0.0 ? p.max_step : s.h_min / 8.0;
  k.smin = 1e-7 * s.h_min;
  k.maxit = long(std::nearbyint(20000.0 * pyMax(1.0, (s.h_min / 8.0) / k.smax)));
  AscentOut o;
  o.n = n;
  o.s0 = k.s0;
  o.smax = k.smax;
  o.smin = k.smin;
  o.cap = k.maxit;
  auto X = uploadPts(x0, n, "morse_asc_x0");
  Kokkos::View<double*, Mem> Y("morse_asc_y", 3 * n), F("morse_asc_f", n);
  Kokkos::View<std::int8_t*, Mem> FL("morse_asc_flag", n);
  Kokkos::View<std::int32_t*, Mem> IT("morse_asc_it", n), NS("morse_asc_ns", n);
  Kokkos::View<std::int64_t*, Mem> SS("morse_asc_S", 4 * kSCap * n);
  Kokkos::View<std::int32_t*, Mem> RB("morse_asc_rebuilds", n), FB("morse_asc_fallbacks", n),
      MA("morse_asc_maxactive", n);
  Kokkos::parallel_for(
      "morse_asc", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(long i) {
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
        for (int a = 0; a < kSCap; ++a) {
          const long o4 = (long(i) * kSCap + a) * 4;
          if (a < kept) {
            const std::uint64_t id = r.S[a];
            SS(o4) = idLeaf(id);
            SS(o4 + 1) = idKx(id);
            SS(o4 + 2) = idKy(id);
            SS(o4 + 3) = idKz(id);
          } else {
            for (int q = 0; q < 4; ++q)
              SS(o4 + q) = kSFill;
          }
        }
        RB(i) = r.rebuilds;
        FB(i) = r.fallbacks;
        MA(i) = r.activeOverflow ? -r.maxActive : r.maxActive;
      });
  o.y.resize(3 * n);
  o.f.resize(n);
  o.flag.resize(n);
  o.iterations.resize(n);
  o.nS.resize(n);
  o.S.resize(4 * kSCap * n);
  download(Y, o.y.data());
  download(F, o.f.data());
  download(FL, o.flag.data());
  download(IT, o.iterations.data());
  download(NS, o.nS.data());
  download(SS, o.S.data());
  std::vector<std::int32_t> rb(n), fb(n), ma(n);
  download(RB, rb.data());
  download(FB, fb.data());
  download(MA, ma.data());
  long over = 0;
  for (long i = 0; i < n; ++i) {
    o.rebuilds += rb[i];
    o.fallbacks += fb[i];
    const int a = ma[i] < 0 ? -ma[i] : ma[i];
    if (ma[i] < 0)
      ++over;
    o.max_active = std::max(o.max_active, a);
    o.max_nS = std::max(o.max_nS, int(o.nS[i]));
  }
  if (over > 0)
    throw std::runtime_error("morse ASC: " + std::to_string(over) +
                             " starts met an active set above " + std::to_string(kActiveCap) +
                             " (max " + std::to_string(o.max_active) + "; M.1.3, R-M6)");
  return o;
}

// ------------------------------------------------------------------ CERT (M.3) and share (M.1.1)
std::vector<CertRecord> SceneQueries::cert(const std::int64_t* T, const std::int32_t* kk, long m,
                                           int kmax, int index, bool window) const {
  if (kmax < 1 || kmax > kTCap)
    throw std::runtime_error("morse CERT: kmax must be in [1, 4]");
  std::vector<std::uint64_t> ids(std::size_t(m) * kTCap, 0);
  for (long i = 0; i < m; ++i) {
    if (kk[i] < 2 || kk[i] > kmax)
      throw std::runtime_error("morse CERT: subset " + std::to_string(i) + " has " +
                               std::to_string(kk[i]) + " leaves (2..4; M.3.1)");
    for (int e = 0; e < kk[i]; ++e) {
      const std::int64_t* r = &T[(i * kmax + e) * 4];
      if (r[0] < 0 || r[0] >= impl_->s.nl || std::abs(r[1]) > 100 || std::abs(r[2]) > 100 ||
          std::abs(r[3]) > 100)
        throw std::runtime_error("morse CERT: leaf image out of range in subset " +
                                 std::to_string(i));
      ids[std::size_t(i) * kTCap + e] = leafImageId(r[0], r[1], r[2], r[3]);
    }
  }
  Kokkos::View<std::uint64_t*, Mem> TI("morse_cert_T", ids.size());
  Kokkos::View<std::int32_t*, Mem> K("morse_cert_k", m);
  {
    auto h = Kokkos::create_mirror_view(TI);
    for (std::size_t i = 0; i < ids.size(); ++i)
      h(i) = ids[i];
    Kokkos::deep_copy(TI, h);
    auto hk = Kokkos::create_mirror_view(K);
    for (long i = 0; i < m; ++i)
      hk(i) = kk[i];
    Kokkos::deep_copy(K, hk);
  }
  Kokkos::View<CertRecord*, Mem> R("morse_cert_rec", m);
  const SceneData<Mem> s = impl_->s;
  CertConsts c;
  c.index = index;
  c.window = window;
  Kokkos::parallel_for(
      "morse_cert", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long i) {
        std::uint64_t t[kTCap];
        const int k = K(i);
        for (int e = 0; e < k; ++e)
          t[e] = TI(i * kTCap + e);
        Band b;
        CertRecord o;
        certOne(s, t, k, c, b, o);
        R(i) = o;
      });
  auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), R);
  std::vector<CertRecord> out(static_cast<std::size_t>(m));
  long over = 0;
  int bits = 0;
  for (long i = 0; i < m; ++i) {
    out[std::size_t(i)] = hr(i);
    if (hr(i).overflow) {
      ++over;
      bits |= hr(i).overflow;
    }
  }
  if (over > 0)
    throw std::runtime_error("morse CERT: " + std::to_string(over) +
                             " subsets overflowed a capacity (bits " + std::to_string(bits) +
                             ": 1 band 32, 2 Gamma 16, 4 key 32; M.3, R-M6)");
  return out;
}

std::vector<std::int8_t> SceneQueries::shareFlags() const {
  const auto& own = impl_->owner;
  const std::size_t n = own.size();
  std::vector<std::int8_t> out(n, 0);
  int no = 0;
  for (int o : own)
    no = std::max(no, o + 1);
  std::vector<std::vector<int>> inst(static_cast<std::size_t>(no));
  for (std::size_t l = 0; l < n; ++l)
    inst[std::size_t(own[l])].push_back(int(l));
  std::vector<int> multi;
  for (int o = 0; o < no; ++o)
    if (inst[std::size_t(o)].size() >= 2) {
      if (inst[std::size_t(o)].size() > std::size_t(kSetCap))
        throw std::runtime_error("morse share flag: instance " + std::to_string(o) + " has " +
                                 std::to_string(inst[std::size_t(o)].size()) +
                                 " leaves (Phase-1 capacity 32)");
      multi.push_back(o);
    }
  const long m = long(multi.size());
  if (m == 0)
    return out;
  Kokkos::View<std::uint64_t*, Mem> TI("morse_share_T", std::size_t(m) * kSetCap);
  Kokkos::View<std::int32_t*, Mem> K("morse_share_k", m);
  {
    auto h = Kokkos::create_mirror_view(TI);
    auto hk = Kokkos::create_mirror_view(K);
    for (long i = 0; i < m; ++i) {
      const auto& L = inst[std::size_t(multi[std::size_t(i)])];
      hk(i) = std::int32_t(L.size());
      for (std::size_t e = 0; e < L.size(); ++e)
        h(i * kSetCap + long(e)) = leafImageId(L[e], 0, 0, 0);
    }
    Kokkos::deep_copy(TI, h);
    Kokkos::deep_copy(K, hk);
  }
  Kokkos::View<std::int8_t*, Mem> SH("morse_share", m);
  const SceneData<Mem> s = impl_->s;
  Kokkos::parallel_for(
      "morse_share", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long i) {
        std::uint64_t t[kSetCap];
        const int k = K(i);
        for (int e = 0; e < k; ++e)
          t[e] = TI(i * kSetCap + e);
        Real x0[3];
        tStart(s, t, k, x0);
        Descent d;
        descend(s, t, k, x0, d);
        SH(i) = d.F < 0.0 ? 1 : 0;
      });
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), SH);
  for (long i = 0; i < m; ++i)
    for (int l : inst[std::size_t(multi[std::size_t(i)])])
      out[std::size_t(l)] = hs(i);
  return out;
}

void minNormBatch(const double* V, const std::int32_t* kk, long m, int kmax, double* g,
                  double* gn) {
  if (kmax < 1 || kmax > kActiveCap)
    throw std::runtime_error("morse minNormBatch: kmax must be in [1, 32]");
  for (long i = 0; i < m; ++i)
    if (kk[i] < 1 || kk[i] > kmax)
      throw std::runtime_error("morse minNormBatch: k[i] must be in [1, kmax]");
  Kokkos::View<double*, Mem> Vd("morse_mn_v", 3 * kmax * m), G("morse_mn_g", 3 * m),
      GN("morse_mn_gn", m);
  Kokkos::View<std::int32_t*, Mem> K("morse_mn_k", m);
  using UD =
      Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using UI =
      Kokkos::View<const std::int32_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::deep_copy(Vd, UD(V, 3 * kmax * m));
  Kokkos::deep_copy(K, UI(kk, m));
  Kokkos::parallel_for(
      "morse_minnorm", Kokkos::RangePolicy<Exec>(0, m), KOKKOS_LAMBDA(long i) {
        Real P[kActiveCap][3];
        const int k = K(i);
        for (int e = 0; e < k; ++e)
          for (int a = 0; a < 3; ++a)
            P[e][a] = Vd((i * kmax + e) * 3 + a);
        Real gg[3];
        GN(i) = minNorm(P, k, gg);
        G(3 * i) = gg[0];
        G(3 * i + 1) = gg[1];
        G(3 * i + 2) = gg[2];
      });
  download(G, g);
  download(GN, gn);
}

// ------------------------------------------------------------------ P8 ray basis (REVIEW-D1p F2)
namespace {

/// (cos th_i, sin th_i) of P8's rays (rayDir), uploaded from the embedded table (ray_table.hpp),
/// never from this host's libm.
Kokkos::View<double* [2], Mem> rayBasis() {
  static_assert(kRayTableSize == kNRay, "ray_table.hpp has one row per ray");
  Kokkos::View<double* [2], Mem> CS("morse_ray_cs", kNRay);
  auto h = Kokkos::create_mirror_view(CS);
  for (int i = 0; i < kNRay; ++i) {
    h(i, 0) = kRayCosSin[i][0];
    h(i, 1) = kRayCosSin[i][1];
  }
  Kokkos::deep_copy(CS, h);
  return CS;
}

}  // namespace

void rayTableProbe(double* cs, double* th) {
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rayBasis());
  for (int i = 0; i < kNRay; ++i) {
    cs[2 * i] = h(i, 0);
    cs[2 * i + 1] = h(i, 1);
    th[i] = rayAngle(i);
  }
}

// ------------------------------------------------------------------ pnm_morse_nofma
void nofmaProbe(const double* a, const double* b, const double* c, long n, double* out_dev,
                double* out_host) {
  Kokkos::View<double*, Mem> A("a", n), B("b", n), C("c", n), O("o", n);
  using U = Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::deep_copy(A, U(a, n));
  Kokkos::deep_copy(B, U(b, n));
  Kokkos::deep_copy(C, U(c, n));
  Kokkos::parallel_for(
      "morse_nofma", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long i) { O(i) = A(i) * B(i) + C(i); });
  download(O, out_dev);
  for (long i = 0; i < n; ++i)
    out_host[i] = a[i] * b[i] + c[i];
}

void hypotCrProbe(const double* x, const double* y, long n, double* out_dev, double* out_host) {
  Kokkos::View<double*, Mem> X("x", n), Y("y", n), O("o", n);
  using U = Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::deep_copy(X, U(x, n));
  Kokkos::deep_copy(Y, U(y, n));
  Kokkos::parallel_for(
      "morse_hypot_cr", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(long i) { O(i) = hypotCr(X(i), Y(i)); });
  download(O, out_dev);
  for (long i = 0; i < n; ++i)
    out_host[i] = hypotCr(x[i], y[i]);
}

// ------------------------------------------------------------------ P1-P3 partition (M.1.3, M.2)
#include "stages_partition.hpp"

// ------------------------------------------------------------------ P5 windows (M.1.5, M.2)
#include "stages_windows.hpp"

// ---- P6 (M.1.6, M.2 items 3, 4, 8): final ids, E.1, window classes; host, replicated (M-f)
#include "stages_ids_rays.hpp"

// ---- P9: patch top faces, net voxel geometry, images
#include "stages_patches.hpp"

}  // namespace pnm::morse

// ------------------------------------------------------------------ P10
#include "stages_network.hpp"
