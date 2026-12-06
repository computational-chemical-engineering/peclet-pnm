// Generator of src/morse/ray_table.hpp: the stages.cpp loop of fbbfd02 verbatim (rayAngle, std::cos,
// std::sin at -O3 -ffp-contract=off, GCC merges them into glibc sincos as in _pnm.so), printed %a.
#include <cmath>
#include <cstdio>
constexpr int kNRay = 4096;
inline double rayAngle(int i) {
  const double pi = 3.141592653589793;  // np.pi
  return ((double(i) + 0.5) * 2.0) * pi / double(kNRay);
}
int main() {
  static double h[kNRay][2];
  for (int i = 0; i < kNRay; ++i) {
    const double th = rayAngle(i);
    h[i][0] = std::cos(th);
    h[i][1] = std::sin(th);
  }
  for (int i = 0; i < kNRay; ++i) std::printf("%a %a\n", h[i][0], h[i][1]);
}
