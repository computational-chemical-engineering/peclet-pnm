#ifndef PECLET_PNM_MORSE_STAGES_HPP
#define PECLET_PNM_MORSE_STAGES_HPP
/// Morse route: the non-template stage entry points.
///
/// The kernels behind them (src/morse/{leaf,comm}.hpp, and the later stage headers) are compiled
/// in ONE translation unit, src/morse/stages.cpp, in its own target with floating-point contraction
/// off (-ffp-contract=off host, --fmad=false CUDA), explicitly instantiated for the build's
/// execution space. The binding TU and the default extraction path keep their own flags, so their
/// numerics cannot change. Host containers in, host containers out; points are x-y-z.

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace pnm::morse {

/// hypot policy of the leaf kernel (junction-law design M.10 E-M4), one byte of the LeafTable:
/// kHypotCr is the correctly rounded hypotCr (src/morse/leaf.hpp) on every backend, the default;
/// kHypotLibm is std::hypot (the libm the study's numba oracle calls), host execution spaces only
/// -- the device branch compiles hypotCr alone and SceneQueries throws on a device space. Private
/// (`_morse`, hypot="cr" | "libm"); no public argument, no environment variable (D3).
inline constexpr std::int8_t kHypotCr = 0;
inline constexpr std::int8_t kHypotLibm = 1;

/// The convex-leaf scene (M.1.1), in the layout of the study's morse_asc.Scene.
struct LeafTable {
  std::vector<int> typ;            ///< 0 sphere, 1 box, 2 finite cylinder (body y axis)
  std::vector<double> cen;         ///< (n, 3) leaf reference centres c_l
  std::vector<double> rot;         ///< (n, 3, 3) row-major, body -> world
  std::vector<double> par;         ///< (n, 3): sphere (r, 0, 0), box half extents, cyl (r, H/2, 0)
  std::vector<double> rb;          ///< bounding radius R_l about c_l
  std::vector<double> rho;         ///< inscribed radius rho_l about c_l
  std::vector<int> owner;          ///< instance (particle) index
  std::vector<std::int8_t> share;  ///< per leaf, its instance's share flag; -1 = not yet decided
                                   ///< (multi-leaf instance: CERT phase 1)
  std::array<double, 3> L{0, 0, 0};       ///< periodic box extent
  std::array<double, 3> corner{0, 0, 0};  ///< box corner
  double h_min = 0, h_max = 0;
  std::int8_t hypot = kHypotCr;  ///< E-M4 policy: kHypotCr or kHypotLibm (host only)
  int size() const { return int(typ.size()); }
};

/// Flatten core's scene encoding (the 4-tuple flow.Solver.set_scene takes) to a LeafTable (M.1.1).
/// Box: periodic, cubic, L = cells * spacing (x-y-z), the given corner. Throws std::runtime_error
/// on any rule of M.1.1 (a non-union CSG node, a leaf other than sphere / box / finite cylinder,
/// a non-cubic box). `hypot` is the table's E-M4 policy, set before the share flag is decided.
LeafTable ingestScene(const std::vector<int>& node_ints, const std::vector<double>& node_reals,
                      const std::vector<int>& instance_ints,
                      const std::vector<double>& instance_reals, std::array<int, 3> cells_xyz,
                      std::array<double, 3> spacing_xyz, std::array<double, 3> corner_xyz,
                      std::int8_t hypot = kHypotCr);

/// R_l and rho_l from typ / par (M.1.1); validates the table's shapes.
void completeRadii(LeafTable& t);

/// Fill every pending (-1) share entry (M.1.1): 0 for a single-leaf instance, M.3 Phase 1 for a
/// multi-leaf one (SceneQueries::shareFlags). Entries already 0/1 are kept.
void completeShare(LeafTable& t);

/// Candidate-query knobs (M.1.2). Performance only: every result is independent of them (gate .2).
struct QueryParams {
  int bins_per_axis = 0;      ///< 0: n_c = max(1, min(64, floor(L / (4 h_min))))
  double verlet_delta = 0.0;  ///< 0: Delta = 2 h_min
};

struct BinStats {
  std::array<int, 3> nb{1, 1, 1};
  long entries = 0, max_list = 0;
  double beta_c = 0, delta = 0, max_radius = 0;
};

struct Mismatch {
  double max = 0;  ///< scene_sdf_mismatch (D.1.8 A1), Allreduced
  long cells = 0;  ///< cells in the band |sdf| <= 3 h_max, Allreduced
};

/// ASC constants (M.1.3). 0 selects the cell default: s_max = h_min/8, s0 = h_min/20.
/// s_min = 1e-7 h_min and the cap round(20000 max(1, (h_min/8)/s_max)) follow.
struct AscentParams {
  double max_step = 0.0;
  double initial_step = 0.0;
};

/// Pass-1 outputs per start (asc_batch's Y, F, FL, IT, NS, SS) and per-call counters.
struct AscentOut {
  long n = 0;
  std::vector<double> y;          ///< (n, 3) x-y-z
  std::vector<double> f;          ///< phi(y)
  std::vector<std::int8_t> flag;  ///< 0 stop, 1 cap
  std::vector<std::int32_t> iterations;
  std::vector<std::int32_t> nS;  ///< |S| before keep-10
  std::vector<std::int64_t> S;   ///< (n, 10, 4) (l, kx, ky, kz), canonical; unused -(1 << 40)
  double s0 = 0, smax = 0, smin = 0;
  long cap = 0;
  long rebuilds = 0, fallbacks = 0;  ///< Verlet builds, and those that overflowed (coarse scan)
  int max_active = 0, max_nS = 0;    ///< R-M6 maxima
};

/// CERT capacities (M.3, R-M6): |T| <= 4, key entries <= 32.
inline constexpr int kCertTCap = 4;
inline constexpr int kCertKeyCap = 32;

/// Raw CERT classes (morse_cvx2.cert's `cls`) and the causes of morse_win.solve_subset (+ the
/// port's desc_cap, plateau_cap of M.3.3; desc_cap is Phase 1b's 200-iteration cap since E-M5).
enum CertRaw : int {
  kRawCertified = 0,
  kRawAbsent = 1,
  kRawUncertified = 2,
  kRawNopoint = 3,
  kRawInactive = 4
};
enum CertCause : int {
  kCauseCertified = 0,
  kCauseNopoint = 1,
  kCauseInactive = 2,
  kCauseC2 = 3,
  kCauseC3 = 4,
  kCauseIndex = 5,
  kCauseC1 = 6,
  kCauseC1C2 = 7,
  kCauseDescCap = 8,
  kCausePlateauCap = 9
};

/// One CERT result (POD: it is filled on the device and copied back as is).
struct CertRecord {
  std::int8_t raw = kRawUncertified;  ///< CertRaw
  std::int8_t cause = kCauseC1;       ///< CertCause
  std::int8_t cls = kRawUncertified;  ///< window class: certified / absent / uncertified (0/1/2)
  std::int8_t status = -1;            ///< windows: 0 isolated, 1 plateau, -1 none
  std::int8_t qp = 0;                 ///< least-norm lambda needed the QP
  std::int8_t qpCap = 0;              ///< the QP hit kQpIt
  std::int8_t intruder = 0;
  std::int8_t repOut = 0;    ///< TR holds a representative not in T
  std::int8_t overflow = 0;  ///< 1 band, 2 Gamma, 4 key (throws, R-M6)
  std::int8_t nT = 0, nTR = 0;
  std::int8_t nKey = 0, nWKey = 0;
  std::int16_t wk0[3] = {0, 0, 0};  ///< windows: image of the least member of A* at x_w (the
                                    ///< key frame of wkey, M.1.5 P5d), in T's frame
  std::int32_t index = -1, nG = -1, nA = -1, nred = 0, ncls = 0;
  std::int32_t it1 = 0, itN = 0;  ///< Phase-1 iterations (last system), Newton steps
  std::int8_t p1b = 0, noQp = 0;  ///< Phase-1b solves of the record, QPs without a support (E-M5)
  std::int8_t p1bFixed = 0;       ///< Phase-1b solves ended at a bitwise fixed point (E-M6)
  std::int32_t p1bIt = 0, p1bLs = 0;  ///< Phase-1b iterations (max over its solves), halvings (sum)
  double x[3] = {0, 0, 0};
  double F = 0, kkt = -1, lmin = 0, mn = -1, sepH = 0, dxH = 0;
  double xw[3] = {0, 0, 0}, xp[3] = {0, 0, 0}, xm[3] = {0, 0, 0}, n[3] = {0, 0, 0};
  double ext[2] = {0, 0};
  double HL = 0;
  std::uint64_t T[kCertTCap];       ///< T, canonical order
  std::uint64_t TR[kCertTCap];      ///< the reduced system (H.8.2)
  std::uint64_t key[kCertKeyCap];   ///< key_of(A*): (l, k - k0) as leaf-image ids
  std::uint64_t wkey[kCertKeyCap];  ///< window key (key of A* at x_w; = key when isolated)
};

/// The partition (P1-P3, M.1.3, M.2; morse_route2 cmd_partition + morse_asc.identify) of this
/// rank's ORB block. Per start (the block's cells with phi(centre) > -sqrt(3) h_max, ascending
/// global flat index x-fastest): the pass-1 outputs, the pre-merge label `lab` (1-based index of
/// the cell key in the global sorted key table, -1 UNRESOLVED), the cause (0 ok, 1 cap, 2 multi,
/// 3 notmax) and the rung (0..3 where decided, 4 notmax, -1 cap). Replicated on every rank: the
/// sorted key table and each key's representative (least absolute T over every rank's memo).
struct PartitionOut {
  std::array<int, 3> block_origin{0, 0, 0}, block_size{0, 0, 0};  ///< x-y-z cells
  long n = 0;
  std::vector<std::int64_t> flat;
  std::vector<double> y;  ///< (n, 3) x-y-z
  std::vector<double> f;
  std::vector<std::int8_t> flag;
  std::vector<std::int32_t> iterations, nS;
  std::vector<std::int32_t> lab;
  std::vector<std::int8_t> cause, rung;
  long n_keys = 0;
  std::vector<std::uint64_t> keys;   ///< (n_keys, kCertKeyCap) leaf-image ids, sorted
  std::vector<std::int32_t> key_n;   ///< entries per key
  std::vector<std::uint64_t> rep_T;  ///< (n_keys, 4) ids, canonical order
  std::vector<double> rep_x, rep_F;  ///< (n_keys, 3) x-y-z, (n_keys)
  // this rank's counters
  long groups = 0;                     ///< distinct S of pass 2 (morse_asc.identify ngroups)
  long solves = 0;                     ///< memo size (distinct T solved)
  long cls[5] = {0, 0, 0, 0, 0};       ///< memo raw classes (CertRaw)
  long rung_groups[4] = {0, 0, 0, 0};  ///< distinct S per rung pass
  long rung_starts[4] = {0, 0, 0, 0};  ///< starts entering each rung pass
  long cap = 0, verlet_builds = 0, verlet_fallbacks = 0;
  int max_active = 0, max_nS = 0;
};

/// Completion (P4, M.1.4; flood_seg.flood transcribed) counters, Allreduced.
struct CompleteStats {
  double delta = 0, f_low = 0;
  long k_low = 0, k_max = 0;
  long bands = 0;       ///< bands visited (distinct bands of pending cells, plus K_low)
  long sweeps = 0;      ///< Jacobi sweeps, the final no-change sweep of each band included
  long pending = 0;     ///< cells pending at the start
  long unlabelled = 0;  ///< cells still unlabelled at the end (label 0)
};

/// Completion of this rank's block: `sdf` the float32 SDF and `lab` the pre-completion labels of
/// the owned block (x fastest; > 0 labelled, <= 0 pending), global grid `gdims` (x-y-z), spacing
/// x-y-z (taken through float32, as pnm's). Every pending cell takes, band by band in descending
/// order of floor(f / Delta), Delta = h_min / 64, with f <= -sqrt(3) h_max all in K_low, the label
/// of the 26-neighbour (periodic) labelled at the sweep's start that maximises (f, gid); Jacobi
/// sweeps to no change, the g = 1 label halo exchanged and one Allreduce per sweep. Returns the
/// completed owned labels (0 = still unlabelled). `use_mpi`: the block is this rank's ORB block.
std::vector<std::int32_t> complete(const float* sdf, const std::int32_t* lab,
                                   std::array<int, 3> gdims, std::array<double, 3> spacing,
                                   bool use_mpi, CompleteStats* stats = nullptr);

/// K_f capacity (M.1.5 P5a): up to 16 leaf images per face, plus an oversize flag (|K_f| > 16).
inline constexpr int kKfCap = 16;

/// One contact (M.1.5 P5b, P5f; G.3.1, G.4.3), replicated after P5f. P < Q are pre-merge labels in
/// the provisional cell-key numbering (1-based into the key table the stage was given).
struct ContactRec {
  std::int32_t P = 0, Q = 0;
  std::int64_t nfaces = 0;    ///< interface faces of the contact (all ranks)
  std::int32_t nsets = 0;     ///< distinct K_f
  std::int32_t nmax = 0;      ///< maximal sets (an oversize K_f counted as one)
  std::int32_t maxset = 0;    ///< largest |K_f|
  std::int32_t ntriples = 0;  ///< distinct canonical triples
  std::int8_t over = 0;       ///< some K_f has more than 16 leaves (contact_subsets' oversize)
  std::int8_t complete = 0;   ///< G.4.3
  std::int8_t why = 0;        ///< 0 ok, 1 oversize, 2 uncertified, 3 unattributed, 4 mor1
  std::int8_t pad = 0;
};

/// One window (M.1.5 P5d, P5e), replicated, in window-index order (the order of its
/// representative T). Positions are in the key frame (the least member of A* at image 0).
struct WindowRec {
  std::uint64_t key[kCertKeyCap];  ///< window key (wkey), leaf-image ids
  std::uint64_t T[3];              ///< representative: the least certified canonical T of the key
  std::int32_t nkey = 0;
  std::int32_t nT = 0;  ///< certified canonical T with this key
  std::int32_t nG = 0, nA = 0;
  std::int16_t k0[3] = {0, 0, 0};  ///< key frame shift: positions = T frame - k0 L
  std::int8_t status = 0;          ///< 0 isolated, 1 plateau
  std::int8_t attr = 2;            ///< 0 pair, 1 self-loop, 2 unattributed
  double F = 0, HL = 0, t_a = 0;
  double x[3], xw[3], xp[3], xm[3];
  double n[3];     ///< the axis as CERT forms it (unoriented)
  double n_or[3];  ///< oriented from the lower to the higher pre-merge id (pair
                   ///< windows, R-M9); otherwise n
  double ext[2];
  // attribution, side 0 from x_- - t_a n, side 1 from x_+ + t_a n (morse_win.attribute)
  std::uint64_t ekey[2][kCertKeyCap];
  std::int32_t enkey[2] = {-1, -1};  ///< -1: UNRESOLVED
  std::int32_t eit[2] = {0, 0};      ///< ascent iterations
  std::int8_t ecause[2] = {0, 0};    ///< 0 ok, 1 cap, 2 multi, 3 notmax
  std::int8_t erung[2] = {0, 0};
  std::int8_t eflag[2] = {0, 0};  ///< ascent 0 stop, 1 cap
  std::int8_t pad[2] = {0, 0};
  double ey[2][3];   ///< ascent ends (tracked, unwrapped; key frame)
  double exM[2][3];  ///< the certified maxima M+- (in the ascent's frame)
};

/// The window stage (P5a-P5f, M.1.5) of this rank. Rank-local: the interface faces whose lower
/// cell is owned (ascending fid) and the distinct canonical triples this rank owns (with their
/// CERT(T, 2) records). Replicated: contacts, windows, the G-MOR.1 list.
struct WindowsOut {
  std::array<int, 3> block_origin{0, 0, 0}, block_size{0, 0, 0};
  std::vector<std::int64_t> fid;      ///< 3 * global flat (x fastest) + d
  std::vector<std::int32_t> lo, hi;   ///< labels, lo < hi
  std::vector<double> xf, phif;       ///< (n, 3) face points (unwrapped), phi(x_f)
  std::vector<std::int32_t> nK;       ///< |K_f|
  std::vector<std::uint64_t> K;       ///< (n, kKfCap) canonical ids, 0 unused (oversize: first 16)
  std::vector<std::uint64_t> T;       ///< (m, 3) this rank's distinct canonical triples
  std::vector<CertRecord> rec;        ///< their CERT(T, 2) with the window geometry
  std::vector<ContactRec> contacts;   ///< replicated, ascending (P, Q)
  std::vector<WindowRec> windows;     ///< replicated, window index order
  std::vector<std::int32_t> mor1;     ///< G-MOR.1 misses: labels (1-based cell keys), ascending
  std::vector<std::int8_t> has_cell;  ///< per cell key (Allreduced)
  // counters (this rank unless noted)
  long faces_total = 0;  ///< Allreduced
  long records_local = 0, records_owned = 0, triples_emitted = 0, attr_starts = 0;
  long ident_solves = 0, verlet_builds = 0, verlet_fallbacks = 0;
  int max_active = 0;
};

/// scene_path_f.NRAY: rays per window (P8).
inline constexpr int kNRay = 4096;
/// morse_net3.CAP_FLOOR_L: the ray cap floor in box edges.
inline constexpr double kCapFloorL = 2.0;
/// P8 ray-test verdicts (the outcome (o1)-(o3) needs the patch set: P9/P10).
inline constexpr std::int8_t kRayUntested = -1;  ///< not a kept pair window (interior, loop, ...)
inline constexpr std::int8_t kRayPass = 0;       ///< every ray terminated, G-OVL holds
inline constexpr std::int8_t kRayCapHit = 1;     ///< a ray reached cap_w (no rays)
inline constexpr std::int8_t kRayOvl = 2;        ///< G-OVL failure (H.8.4, complete list)

/// P8 (M.1.6, X.1, X.2, H.8.4) per window, in the caller's window order. Rays and features are
/// those of window_rays (rays in frame(n)); NaN where not computed (cap hit or untested).
struct RaysOut {
  double rcap = 0;   ///< L/2: the `half` reference and self_overlap's box (2 rcap = L)
  double floor = 0;  ///< kCapFloorL L
  std::vector<std::int8_t> verdict;  ///< kRay*
  std::vector<std::int8_t> v5_long;  ///< a ray marched beyond r50 (D.1.4's V5 would fail)
  std::vector<std::int8_t> half;     ///< cap hit or max r_i > rcap (the report record)
  std::vector<double> rays;          ///< (m, kNRay) r_i
  std::vector<double> area, r_t, grazing, margin;  ///< margin: G-OVL max (E - |v|), NaN none
  std::vector<double> r50, rmax, capw, f0;         ///< rmax = max r_i (NaN on a cap hit)
  std::vector<double> c_off;                       ///< (m, 3) centroid - x_w
  std::vector<double> S;                           ///< (m, 3, 3) area moment about the centroid
  std::vector<std::int32_t> images;                ///< (m) G-OVL images tested
  std::vector<std::int32_t> band;  ///< (m, 2) images beyond 2 r_max + 2 h_max, failures there
};

/// P9 per patch, in P7 slot order: scene_path_g.patch_table's top face
/// and net voxel geometry (double h, weights 1/|S_f|, sums in the patch's face order
/// (non-tie first, value descending, fid ascending), about the top face's lower cell) and
/// morse_net3.patch_images' image, arm shifts and tracked arms. Vectors x-y-z.
struct PatchRec {
  std::int64_t slot = -1;     ///< P7 slot (the patch index)
  std::int32_t a = 0, b = 0;  ///< merged pair of the top face, a < b
  std::int64_t top_fid = -1;  ///< 3 gid + d of the top face (its lower cell gid)
  /// T1: the oracle's patch label: min fid over the patch's core faces (film_hop core: f32 > 0 on
  /// both cells), else min fid over all its faces (leftover film). Ascending root = oracle order.
  std::int64_t root = -1;
  std::int64_t top_anc[3] = {0, 0, 0};
  std::int32_t top_d = 0, ntie = 0;   ///< top face axis; tie faces in the patch
  std::int64_t nfaces12 = 0;          ///< sum of 12 / |S_f| over the faces
  std::int64_t cnt12[3] = {0, 0, 0};  ///< per axis sum of sign * 12 / |S_f| (sign + iff a_f < b_f)
  double vmax = 0, area = 0;          ///< max value over every face; W = sum of the weights
  double avec[3] = {0, 0, 0}, cen[3] = {0, 0, 0}, n0[3] = {0, 0, 0};  ///< n0 NaN when cnt = 0
  double mom[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  ///< area moment about cen (row-major)
  double c[3] = {0, 0, 0};        ///< wrapped centroid corner + mod(base(anc) + cen - corner, L)
  std::int64_t k[3] = {0, 0, 0};  ///< patch image
  std::int64_t delta[2][3] = {{0, 0, 0}, {0, 0, 0}};  ///< arm shifts (A, B)
  double ell[2][3] = {{0, 0, 0}, {0, 0, 0}};          ///< tracked arms (A, B)
  double res = 0;                                     ///< L.2.1 identity residual / L
  double rx2 = 0;                 ///< max |mi(X_p - M)|_inf / L over this patch's lifts
  std::int32_t epre[2] = {0, 0};  ///< pre-merge id reached by the ascent from x_A / x_B (0 none)
  std::int8_t why = 0;            ///< G-IMG.4: bit 0 ascent misses A, 1 misses B, 2 centroid
  std::int8_t pad[7] = {0, 0, 0, 0, 0, 0, 0};
  double x0[2][3] = {{0, 0, 0}, {0, 0, 0}};   ///< ascent starts x_A, x_B
  double exM[2][3] = {{0, 0, 0}, {0, 0, 0}};  ///< certified maxima reached (0 when unresolved)
};

/// The replicated P6 tables P9's lift reads (morse_net3.build: kid, lab_map, reps, X, Xs).
struct PatchTables {
  long n_pre = 0, n_merged = 0;
  const std::uint64_t* keys = nullptr;    ///< (n_pre, kCertKeyCap) pre-merge keys, id = row + 1
  const std::int32_t* key_n = nullptr;    ///< (n_pre)
  const double* X = nullptr;              ///< (n_pre, 3) pre-merge X
  const std::int64_t* anchor = nullptr;   ///< (n_pre, 3) floor(mod(X - corner, L) / h) % cells
  const double* offset = nullptr;         ///< (n_pre, 3) X - (corner + (anchor + 1/2) h)
  const std::int64_t* lab_map = nullptr;  ///< (n_pre + 1) merged id per pre-merge id
  const std::int64_t* reps = nullptr;     ///< (n_merged) pre-merge id of each merged pore's top
};

struct PatchesOut {
  std::vector<PatchRec> patch;                               ///< replicated, P7 slot order
  long faces = 0;                                            ///< face-table rows (all ranks)
  long ascents = 0, ident_solves = 0, verlet_fallbacks = 0;  ///< this rank
  int max_active = 0;
};

/// P11 per-pore sum record: S0, S1 (x, y, z), S2 lower triangle (00, 10, 11, 20, 21, 22).
inline constexpr int kMomSums = 10;

/// P11 inputs: the replicated P6 tables the sub-point labels read
/// (morse_net3.moments' kid and lab_map) and X_p per merged pore. Keys packed (n_pre, kCertKeyCap).
struct MomentTables {
  long n_pre = 0, n_merged = 0;
  const std::uint64_t* keys = nullptr;    ///< (n_pre, kCertKeyCap) packed leaf-image ids
  const std::int32_t* key_n = nullptr;    ///< entries per key
  const std::int64_t* lab_map = nullptr;  ///< (n_pre + 1) pre-merge id -> merged id
  const double* Xp = nullptr;             ///< (n_merged, 3) x-y-z: premerge_X[pore_rep - 1]
};

/// P11 (M.1.6, M.2 items 11-12; morse_net3.moments, nsub = 2) per merged pore (index p - 1),
/// replicated: the integer counts N (n, 2: whole fluid cells n_w, fluid sub-points n_s;
/// Allreduced), V = hv n_w + (hv / 8) n_s, the sums S (n, 10: S0 = V, S1 x-y-z, S2
/// lower 00 10 11 20 21 22, Allreduced), the centroid offset c = S1 / V about X_p (x-y-z), the
/// centroid X_p + c and G = S2 - V c c^T (n, 6: zz, zy, zx, yy, yx, xx). Counters global
/// (Allreduced): whole fluid cells, sampled (non-whole) cells, sub-point ascents, unresolved
/// sub-points; this rank's ascent statistics.
struct MomentsOut {
  std::vector<double> S, V, c, centroid, G6;
  std::vector<long> N;  ///< (n, 2) n_w, n_s (E-M8; private API only)
  long whole_fluid = 0, sampled_cells = 0, subpoint_ascents = 0, subpoint_unresolved = 0;
  long ident_solves = 0, verlet_fallbacks = 0;
  int max_active = 0;
  /// With `subpoints` (private API, gate .8 (H)): this rank's IDENT sub-points in (cell, k)
  /// order: x (3 n) x-y-z, the cell's label, the key-mapped pre-merge id (0 unresolved or
  /// unknown) and the label accumulated.
  std::vector<double> sub_x;
  std::vector<std::int32_t> sub_own, sub_lab;
  std::vector<std::int64_t> sub_pre;
};

/// The leaf scene on the device with its coarse bins. Not copyable.
class SceneQueries {
 public:
  explicit SceneQueries(const LeafTable& t, QueryParams q = {});
  ~SceneQueries();
  SceneQueries(const SceneQueries&) = delete;
  SceneQueries& operator=(const SceneQueries&) = delete;

  BinStats bins() const;
  /// phi at n points (coarse list).
  void phi(const double* x_xyz, long n, double* out) const;
  /// phi at n points through a Verlet list built at ref_xyz (one per point); returns the number
  /// of Verlet overflows (coarse fallbacks).
  long phiVerlet(const double* x_xyz, const double* ref_xyz, long n, double* out) const;
  /// (d, n) of leaf-image lk = (l, kx, ky, kz) at x, one pair per point.
  void leafEval(const double* x_xyz, const std::int64_t* lk, long n, double* d,
                double* n_xyz) const;
  /// phi at the cell centres corner + (i + 1/2) h of a (Nz, Ny, Nx) block and the mismatch
  /// against its float32 SDF; throws (collectively) when the mismatch exceeds 0.5.
  /// phi_out (optional) receives phi in the SDF's layout.
  /// Start set (P1; morse_route2 `:239`): the flat (x-fastest) indices of the cells of a
  /// (Nx, Ny, Nz) grid whose centre corner + (i + 1/2) h has phi > -sqrt(3) h_max, ascending;
  /// x0_xyz (optional) receives those centres (n, 3).
  std::vector<std::int64_t> startSet(std::array<int, 3> cells_xyz,
                                     std::array<double, 3> spacing_xyz,
                                     std::array<double, 3> corner_xyz,
                                     std::vector<double>* x0_xyz = nullptr) const;
  /// ASC pass 1 (M.1.3) from n starts, one thread per start. Throws when an active set exceeds
  /// kActiveCap = 32 (R-M6).
  AscentOut ascend(const double* x0_xyz, long n, AscentParams p = {}) const;
  /// CERT of m leaf subsets: row i of T (m, kmax, 4) holds k[i] leaf images
  /// (l, kx, ky, kz), 2 <= k[i] <= 4; `index` is the index sought (3 IDENT, 2 windows); window
  /// adds the isolation / plateau geometry of G.3.2. One thread per subset. Throws on a band,
  /// Gamma or key overflow (R-M6).
  std::vector<CertRecord> cert(const std::int64_t* T, const std::int32_t* k, long m, int kmax,
                               int index, bool window) const;
  /// The partition of the grid (cells_xyz, spacing_xyz, corner_xyz) on this rank's ORB block
  /// (`use_mpi`; one rank: the whole grid): start set, ASC pass 1, IDENT pass 2 with the rung
  /// fallbacks, the global key table (allgatherv), representatives, pre-merge numbering (M.2).
  /// Throws (collectively) on a capacity overflow (R-M6).
  PartitionOut partition(std::array<int, 3> cells_xyz, std::array<double, 3> spacing_xyz,
                         std::array<double, 3> corner_xyz, AscentParams p = {},
                         bool use_mpi = false) const;
  /// The window stage (P5a-P5f) on this rank's ORB block (`use_mpi`; one rank:
  /// the whole grid): `lab` the completed pre-merge labels of the block (x fastest; 1-based into
  /// the replicated sorted key table keys (n_keys, kCertKeyCap) with key_n entries), ox / oy / oz
  /// the block's face openness (pnm's faceInit reads the +d neighbour's). Contact faces and K_f,
  /// routing to the owner (P + Q) mod n_ranks (alltoallv), maximal sets and canonical triples,
  /// CERT(T, 2) per distinct triple, the window table (allgatherv), attribution (window i on rank
  /// i mod n_ranks; ASC with s0 = t_a and s_max = p.max_step, default h_min / 8, then IDENT),
  /// contact completeness and G-MOR.1. Throws collectively.
  WindowsOut windows(const std::int32_t* lab, const double* ox, const double* oy, const double* oz,
                     std::array<int, 3> cells_xyz, std::array<double, 3> spacing_xyz,
                     std::array<double, 3> corner_xyz, const std::uint64_t* keys,
                     const std::int32_t* key_n, long n_keys, AscentParams p = {},
                     bool use_mpi = false) const;
  /// The share flag (M.1.1) of every instance with >= 2 leaves: min_x max_{i in inst} d_i < 0 by
  /// M.3's Phase 1 from the mean of its leaves' centres (image 0). Returns per leaf 0/1
  /// (single-leaf instances 0).
  std::vector<std::int8_t> shareFlags() const;
  /// P8 (morse_net3.build's window_rays and self_overlap
  /// calls) for m windows: x_w (m, 3) and the oriented normal n (m, 3) x-y-z, F = R_ins (m);
  /// test[i] = 0 skips window i (kRayUntested). cap_w = max(50 max(phi(x_w), h_min), 2 L);
  /// G-OVL over the complete image list of L.0 reading 3 in the morse_net3 form (the ball of
  /// radius 2 r_max + 2 h_max + 2 max(F, h_max), then |n.kL| <= 2 max(F, h_max)). One team per
  /// window (<= 256 threads), the features summed by one thread in ray order; window i on rank
  /// i mod n_ranks (`use_mpi`), records allgathered. The box must be cubic (throws collectively).
  RaysOut rays(const double* xw, const double* n, const double* F, const std::int8_t* test, long m,
               bool use_mpi = false) const;
  /// P9 for the n_patches patches of P7: this rank's rows of
  /// P7's face table (fid = 3 gid + d, slot, |S_f|) on its ORB block of the merged labels `lab`,
  /// the float32 `sdf` and the openness (x fastest; the +d cell's, read through the g = 1 halo).
  /// Per face value 0.5 (sdf_c + sdf_{c+e_d}) and weight opn h_e h_f / |S_f| on the device; the
  /// top face (non-tie, value max, fid min) by a device segmented reduction (exact, allreduced);
  /// the voxel sums on the host of the patch's owner rank (slot mod n_ranks, rows routed by
  /// alltoallv) in the face order; two ascents per patch from the top face's cell centres (s0 =
  /// h_min / 20, s_max = p.max_step, a fresh IDENT memo), images, arm shifts and the G-IMG.4
  /// fallback; records allgathered. Throws collectively.
  PatchesOut patches(const float* sdf, const std::int32_t* lab, const double* ox, const double* oy,
                     const double* oz, std::array<int, 3> cells_xyz,
                     std::array<double, 3> spacing_xyz, std::array<double, 3> corner_xyz,
                     long n_patches, const std::int64_t* face_fid, const std::int32_t* face_slot,
                     const std::int8_t* face_mult, long n_rows, const PatchTables& tb,
                     AscentParams p = {}, bool use_mpi = false) const;
  /// P11 on this rank's ORB block of the
  /// merged labels `lab` (n_lab cells, x fastest; `use_mpi`, else the whole grid): whole cells
  /// |phi(centre)| >= (sqrt(3)/2) h_max with no other merged label among the 26 neighbours (g = 1
  /// periodic label halo) are point masses at the centre; other cells take 2^3 sub-points, fluid
  /// iff phi > 0, labelled in label-boundary cells by IDENT(ASC(x, s0 = h_min / 20, s_max =
  /// p.max_step)) -> key -> pre-merge id -> merged id (unresolved or unknown: the cell's label),
  /// else by the cell's label. Sums by atomics, Allreduced. Throws collectively.
  MomentsOut moments(const std::int32_t* lab, long n_lab, std::array<int, 3> cells_xyz,
                     std::array<double, 3> spacing_xyz, std::array<double, 3> corner_xyz,
                     const MomentTables& tb, AscentParams p = {}, bool use_mpi = false,
                     bool subpoints = false) const;
  Mismatch sceneSdfMismatch(const float* sdf_zyx, std::array<int, 3> block_xyz,
                            std::array<long, 3> offset_xyz, std::array<double, 3> spacing_xyz,
                            std::array<double, 3> corner_xyz, bool use_mpi,
                            double* phi_out = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// E.1 merge threshold kappa_m (Q-M1: a constant, not API) and the near-tie band of R-M5.
inline constexpr double kKappaM = 0.95;
inline constexpr double kNearTie = 1e-9;

/// One pair window entering E.1: its pre-merge ends a != b (1-based), R_ins = F, its key, and the
/// caller's window index (near-tie listing only).
struct MergeWindow {
  std::int64_t a = 0, b = 0;
  double F = 0;
  std::vector<std::uint64_t> key;
  long index = 0;
};

/// P6 core (the snapshot's scene_path_f.merge_components, rule "elder", and
/// merge_map, then morse_net3.build's cell-less drop and renumbering), host, replicated.
struct MergeOut {
  std::vector<std::int64_t> lab_map;  ///< (n_pre + 1) final merged id per pre-merge id; [0] = 0
  std::vector<std::int64_t> reps;     ///< (n_merged) pre-merge id of each merged pore's top
  std::vector<std::int64_t> dropped;  ///< pre-merge reps of the cell-less merged pores, ascending
  std::vector<double> rows;           ///< (n_rows, 5) a-1, b-1, R_ins, R_young (NaN: loop), merged
  std::vector<long> tie_window;       ///< near ties |R_ins/(kappa_m R_young) - 1| <= kNearTie
  std::vector<double> tie_margin;     ///< their R_ins/(kappa_m R_young) - 1
};

/// E.1 on pre-merge pores 1..n_pre with R (n_pre) and gid = id: windows in (-F, min id, max id,
/// key) order; the level union-find keeps each component's top (largest (R, gid)); a window
/// joining two level components merges its pores iff F >= kappa_m R_young. The merged pore takes
/// its member of largest (R, gid); merged pores without a cell (has_cell, n_pre) are dropped and
/// the rest renumbered 1.. in ascending rep order.
MergeOut mergeElder(long n_pre, std::vector<MergeWindow> wins, const double* R,
                    const std::int8_t* has_cell);

/// P6 (M.1.6, M.2 items 3, 4, 8): final ids from the partition and window stages (replicated).
struct NetworkIds {
  long n_pre = 0, n_cell_keys = 0;
  std::vector<std::uint64_t> keys;        ///< (n_pre, kCertKeyCap) sorted union of cell keys and
  std::vector<std::int32_t> key_n;        ///< attribution maxima (morse_net3.premerge_ids)
  std::vector<double> X, R;               ///< (n_pre, 3) x-y-z, (n_pre): rep x / F, or M and phi(M)
  std::vector<std::int8_t> has_cell;      ///< (n_pre)
  std::vector<std::int32_t> cell_to_pre;  ///< (n_cell_keys + 1) cell-key label -> pre-merge id
  std::vector<std::int32_t> cell_to_merged;  ///< (n_cell_keys + 1) cell-key label -> merged id
  std::vector<std::int64_t> anchor;  ///< (n_pre, 3) x-y-z: floor(mod(X - corner, L) / h) % cells
  std::vector<double> offset;        ///< (n_pre, 3) x-y-z: X - (corner + (anchor + 0.5) h)
  MergeOut merge;
  std::vector<std::int32_t> win_pre;     ///< (n_windows, 2) pre-merge ids of the ends, 0: none
  std::vector<std::int32_t> win_merged;  ///< (n_windows, 2) merged ids of the ends, 0: none
  std::vector<std::int8_t> win_kind;     ///< 0 kept pair, 1 interior, 2 self-loop, 3 unattributed
  std::vector<std::int32_t> mor1;        ///< G-MOR.1 misses in pre-merge ids
  long interior = 0, selfloop = 0, unattributed = 0;
};

/// P6 from a partition and its window stage (both replicated tables): pre-merge ids (the sorted
/// union of the cell keys and the window ends' keys; a window-only maximum takes its first
/// occurrence's M, in window index then (-, +) order, and R = phi(M)), E.1 (mergeElder over the
/// pair windows), and the window classes of morse_net3.build. cells/spacing/corner x-y-z.
NetworkIds networkIds(const SceneQueries& q, const PartitionOut& part, const WindowsOut& win,
                      std::array<int, 3> cells_xyz, std::array<double, 3> spacing_xyz,
                      std::array<double, 3> corner_xyz);

/// P10 (M.1.6, X.2, G.4.3, H.8.1, L.2.2-L.2.4) inputs: replicated tables of P5, P6, P8, P9 and
/// P7's per-patch outputs (slot order). Vectors x-y-z; P7's centroid / M1 as P7 emits them (z-y-x).
struct NetworkInputs {
  std::array<int, 3> cells{0, 0, 0};
  std::array<double, 3> h{0, 0, 0}, corner{0, 0, 0}, L{0, 0, 0};
  double h_min = 0, h_max = 0;
  const NetworkIds* ids = nullptr;
  const std::vector<WindowRec>* windows = nullptr;  ///< window index order
  const std::vector<ContactRec>* contacts = nullptr;
  const RaysOut* rays = nullptr;       ///< per window
  const double* xw = nullptr;          ///< (W, 3) x_w as P8 received it
  const double* n = nullptr;           ///< (W, 3) n as P8 received it (A to B)
  const double* xoff = nullptr;        ///< (W, 3) x_w - anchor cell centre
  const std::int64_t* wanc = nullptr;  ///< (W, 3) window anchors
  const PatchesOut* patches = nullptr;
  const double *q = nullptr, *W = nullptr, *K = nullptr, *area = nullptr;  ///< (P)
  const double *M1_zyx = nullptr, *cen_zyx = nullptr;                      ///< (P, 3)
  const std::int32_t* labels = nullptr;  ///< full merged label grid (x fastest) or null
  /// S4 (G-TWIN under MPI), used when `labels` is null: the merged labels at global cell ids (x
  /// fastest), one batch per call; collective (every rank calls it with the same ids). Neither
  /// set: G-TWIN `covered` = -1.
  std::function<std::vector<long>(const std::vector<long>&)> labelQuery;
  /// S1/T1: the oracle's patch order (scene_path_g.patch_table numbering): porder[j] = the P7 slot
  /// of the j-th patch (patchOrder); null = slot order. Rows take their patches, and their first
  /// patch, in it.
  const std::int64_t* porder = nullptr;
};

/// One network row (morse_net3.build `rows`, v3_map2.labels' sums). Vectors x-y-z.
struct NetRow {
  std::int64_t A = 0, B = 0, k[3] = {0, 0, 0};
  std::int64_t window = -1;             ///< window index, -1 voxel row
  std::int8_t status = 0, wstatus = 0;  ///< wstatus: the window's P5 status (0 isolated, 1 plateau)
  std::int8_t fails = 0;                ///< net A-frame (G-IMG.5): bit 0 I1, 1 I2, 2 C3
  std::int8_t map_fails = 0;            ///< v3_map2's A-frame selection, same bits
  std::int32_t npatch = 0;
  std::int64_t anc[3] = {0, 0, 0};
  double xstar[3] = {0, 0, 0}, c[3] = {0, 0, 0}, n[3] = {0, 0, 0};
  double area = 0, r_t = 0, rins = 0, grazing = 0, S[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  double legs[2][3] = {{0, 0, 0}, {0, 0, 0}};
  double vox_area = 0, vox_rins = 0, lam2 = 0, ovl_margin = 0;
  double res = 0;                ///< L.2.1 identity residual / L
  std::vector<std::int8_t> why;  ///< voxel rows: the contacts' why codes (ContactRec::why)
  double q = 0, Wf = 0, K = 0, M1[3] = {0, 0, 0}, Avox = 0, cvox[3] = {0, 0, 0};  ///< map sums
};

struct NetworkRowsOut {
  std::vector<NetRow> row;
  std::vector<std::int64_t> patch_row;          ///< (P) -1 none
  std::vector<std::int64_t> window_row;         ///< (W) row of a window, -1 none
  std::vector<std::int8_t> window_out;          ///< (W) -1 not a kept pair, 0 (o1), 1 (o2), 2 (o3)
  std::vector<std::int64_t> wk;                 ///< (W, 3) window image (kept pair windows)
  std::vector<double> wkres;                    ///< (W) its residual / L
  std::vector<std::int64_t> kp_window, kp_all;  ///< (N) v3_map2.features' kp, kp_all
  std::vector<double> X;               ///< (N, 3) x-y-z merged pore centres (v3_map2.geometry X)
  std::vector<std::int64_t> map_slot;  ///< (P, by own slot) v3_map2.match's P7 slot of the patch
  struct Wrap {
    long window;
    std::int8_t kind;
    long pore;
    std::int64_t k[3];
  };  ///< kind 0 interior, 1 loop
  std::vector<Wrap> wrap2, untracked;  ///< G-WRAP (ii); untracked: pore = -1
  std::vector<std::array<long, 2>>
      x4_ne;               ///< (patch, nearest window of any image) with k != window k
  std::vector<long> img2;  ///< rows with patches of > 1 image (G-IMG.2 after)
  struct Twin {
    long window, row;
    std::int8_t covered;
  };  ///< covered -1: no label grid
  std::vector<Twin> twin;
  std::vector<long> nonwin_new;  ///< voxel rows of a pair that has a window
  double th_res = 0;
  long th_res_row = -1;
  double rx2 = 0;  ///< window lifts (P9's patch lifts carry their own)
  long interior = 0, selfloop = 0, unresolved = 0, nopatch = 0;
  long wt_resorted = 0;  ///< S2: 1 if the window index order was not sorted-key order (re-sorted)
  long map_moved = 0;    ///< patches whose v3_map2.match P7 slot differs from their own slot
  /// Distances of the row tests that read float sums to their thresholds (counters["margins"]):
  /// read beside each test, never part of it; +inf when no row takes the test.
  struct Margins {
    double lam2 = std::numeric_limits<double>::infinity();       ///< |lambda_2/h_min^2 - 1/3|, 4/5
    double half = std::numeric_limits<double>::infinity();       ///< |frac(d/L) - 1/2|, rowLabels
    double nv_wt = std::numeric_limits<double>::infinity();      ///< nv/Wt, voxelForm's n test
    double nv_wt_log = std::numeric_limits<double>::infinity();  ///< |log10(nv/Wt) + 12|
  } margins;
};

/// P10, host, replicated (morse_net3.build 447-689, v3_map2.labels 209-298): window images by
/// the lifted ascent ends, patch -> nearest window of its own image (torus distance over 27
/// shifts, ties by window index), the X.2 outcomes from P8's verdicts, non-window rows per
/// (A, B, k) sorted, statuses 2/4/5, L.2.3 arms, legs, the map's sums in ascending patch index.
NetworkRowsOut networkRows(const NetworkInputs& in);

/// T1: the port's patch order, the oracle's scene_path_g.patch_table numbering:
/// porder[j] = the P7 slot with the j-th smallest PatchRec::root. Throws on a missing or repeated
/// root (roots are distinct faces by construction).
std::vector<std::int64_t> patchOrder(const PatchesOut& po);

/// morse_net3.build's anchor of a window (host): anc = floor(mod(x_w - corner, L) / h) % cells,
/// xoff = x_w - (corner + (anc + 1/2) h); m points x-y-z. The ray row's `c` is xoff + c_off.
void windowAnchor(const double* xw, long m, std::array<int, 3> cells, std::array<double, 3> h,
                  std::array<double, 3> corner, std::array<double, 3> L, std::int64_t* anc,
                  double* xoff);

/// Labels through a map on the build's execution space: out[i] = map[lab[i]] (lab in
/// [0, map.size())); throws on a label outside it.
std::vector<std::int32_t> mapLabels(const std::int32_t* lab, long n,
                                    const std::vector<std::int32_t>& map);

/// Wolfe's minimum-norm point (morse_asc.minnorm) of m point sets on the build's execution space:
/// set i is V[i, 0..k[i]-1, :] of a (m, kmax, 3) array; g (m, 3), returns |g| in gn (m). (G.10 u3.)
void minNormBatch(const double* V, const std::int32_t* k, long m, int kmax, double* g, double* gn);

/// pnm_morse_ray_table (REVIEW-D1p F2): cs (kNRay, 2) = the ray basis P8 uploads to the build's
/// execution space, downloaded; th (kNRay) = the angles rayAngle(i) it tabulates.
void rayTableProbe(double* cs, double* th);

/// pnm_morse_nofma: out_dev[i] = a*b + c in a kernel of the build's execution space, out_host[i]
/// the same in a host loop, both compiled with this TU's flags.
void nofmaProbe(const double* a, const double* b, const double* c, long n, double* out_dev,
                double* out_host);

/// Gate .1d (E-M4): out_dev[i] = hypotCr(x[i], y[i]) in a kernel of the build's execution space,
/// out_host[i] the same in a host loop, both compiled with this TU's flags.
void hypotCrProbe(const double* x, const double* y, long n, double* out_dev, double* out_host);

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_STAGES_HPP
