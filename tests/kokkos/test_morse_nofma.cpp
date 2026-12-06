// pnm_morse_nofma: the Morse stage TU (src/morse/stages.cpp)
// must compile with floating-point contraction OFF on the build's execution space and on the host,
// or its kernels are not the transcription of the numba oracle. a*b + c is computed there in a
// kernel and in a host loop and compared bitwise with the two-rounding result (fl(fl(a*b) + c))
// and against the fused result, on inputs where the two differ.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <vector>

#include "morse/stages.hpp"

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    // a = b = 1 + 2^-30: a*b = 1 + 2^-29 + 2^-60 rounds to 1 + 2^-29; c = -(1 + 2^-29).
    // two roundings: 0; fused: 2^-60. Plus a few random-ish cases where the two differ.
    std::vector<double> a, b, c;
    const double e = std::ldexp(1.0, -30);
    a.push_back(1.0 + e);
    b.push_back(1.0 + e);
    c.push_back(-(1.0 + 2.0 * e));
    for (int i = 1; i < 64; ++i) {
      const double x = 1.0 + std::ldexp(double(i * 2654435761u % 1000003u), -40);
      const double y = 3.0 - std::ldexp(double(i * 40503u % 999983u), -38);
      volatile double p = x * y;  // the rounded product
      a.push_back(x);
      b.push_back(y);
      c.push_back(-double(p));
    }
    const long n = long(a.size());
    std::vector<double> dev(n), host(n);
    pnm::morse::nofmaProbe(a.data(), b.data(), c.data(), n, dev.data(), host.data());
    int differs = 0;
    for (long i = 0; i < n; ++i) {
      volatile double p = a[i] * b[i];
      volatile double ref = double(p) + c[i];
      const double fused = std::fma(a[i], b[i], c[i]);
      if (fused != double(ref))
        ++differs;
      if (std::memcmp(&dev[i], (const void*)&ref, sizeof(double)) != 0) {
        if (bad < 5)
          std::printf("device case %ld: %.17g != two-rounding %.17g (fused %.17g)\n", i, dev[i],
                      double(ref), fused);
        ++bad;
      }
      if (std::memcmp(&host[i], (const void*)&ref, sizeof(double)) != 0) {
        if (bad < 5)
          std::printf("host case %ld: %.17g != two-rounding %.17g (fused %.17g)\n", i, host[i],
                      double(ref), fused);
        ++bad;
      }
    }
    std::printf("pnm_morse_nofma: %ld cases (%d where fused != two-rounding), exec space %s: %s\n",
                n, differs, Kokkos::DefaultExecutionSpace::name(), bad ? "FAIL" : "PASS");
    if (differs == 0) {
      std::printf("pnm_morse_nofma: no discriminating case\n");
      bad = 1;
    }
  }
  Kokkos::finalize();
  return bad ? 1 : 0;
}
