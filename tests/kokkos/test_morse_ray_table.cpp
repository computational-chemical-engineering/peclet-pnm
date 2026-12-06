// pnm_morse_ray_table (REVIEW-D1p F2): P8's ray basis (cos th_i, sin th_i) is the embedded table of
// src/morse/ray_table.hpp, not this host's libm. (a) The table P8 uploads to the build's execution
// space, downloaded, equals the embedded constants bitwise: FAIL otherwise. (b) Reported, never
// failing: how many entries this host's std::cos / std::sin of th_i give differently (0 on the
// reference host; a nonzero count says this libm would have moved the rays without the table).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <vector>

#include "morse/ray_table.hpp"
#include "morse/stages.hpp"

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    namespace pm = pnm::morse;
    const int n = pm::kNRay;
    std::vector<double> cs(2 * std::size_t(n)), th(n);
    pm::rayTableProbe(cs.data(), th.data());
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < 2; ++k)
        if (std::memcmp(&cs[2 * i + k], &pm::kRayCosSin[i][k], sizeof(double)) != 0) {
          if (bad < 5)
            std::printf("entry (%d, %d): P8 uses %a, the embedded table has %a\n", i, k,
                        cs[2 * i + k], pm::kRayCosSin[i][k]);
          ++bad;
        }
    int dc = 0, ds = 0;
    double dmax = 0.0;
    for (int i = 0; i < n; ++i) {
      volatile double t = th[i];  // this host's libm at run time, not a compile-time fold
      const double c = std::cos(double(t)), s = std::sin(double(t));
      dc += c != pm::kRayCosSin[i][0];
      ds += s != pm::kRayCosSin[i][1];
      dmax = std::fmax(dmax, std::fmax(std::fabs(c - pm::kRayCosSin[i][0]),
                                       std::fabs(s - pm::kRayCosSin[i][1])));
    }
    std::printf(
        "pnm_morse_ray_table: %d rays, exec space %s: P8 basis != embedded table on %d "
        "entries: %s | this host's std::cos differs on %d, std::sin on %d (max |d| %.3g; "
        "info)\n",
        n, Kokkos::DefaultExecutionSpace::name(), bad, bad ? "FAIL" : "PASS", dc, ds, dmax);
  }
  Kokkos::finalize();
  return bad ? 1 : 0;
}
