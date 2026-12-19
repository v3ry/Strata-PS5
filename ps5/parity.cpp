#include "runtime.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

#include "oracle.hpp"

#include <vector>

struct Args {
  uint32_t cols, src, weights, dst;
  float eps;
};
static_assert(sizeof(Args) == 20);
int main(int argc, char **argv) try {
  if (argc != 2)
    return 2;
  constexpr uint32_t rows = 5;
  Arena arena((rows * 2 + 1) * 4096);
  auto data = arena.data;
  std::mt19937 gen(37);
  std::uniform_real_distribution<float> rand(-2, 2);
  double worst = 0;
  unsigned cases = 0;
  for (uint32_t n : {1, 63, 64, 65, 128, 256, 1025, 2048, 2560, 4096})
    for (bool weighted : {false, true})
      for (bool inplace : {false, true}) {
        Args a{n, 0, weighted ? rows * n : UINT32_MAX,
               inplace ? 0 : (rows + 1) * n, 1e-5f};
        std::vector<float> w(weighted ? n : 0);
        for (unsigned i = 0; i < w.size(); ++i)
          data[a.weights + i] = w[i] = rand(gen);
        std::vector<std::vector<double>> ref(rows, std::vector<double>(n));
        for (unsigned r = 0; r < rows; ++r) {
          for (unsigned i = 0; i < n; ++i)
            ref[r][i] = data[r * n + i] = rand(gen) * (r == 0   ? 0.f
                                                       : r == 1 ? 1e-6f
                                                                : 1.f);
          ref_rms_norm(ref[r], w, a.eps);
        }
        if (!inplace)
          std::fill_n(data + a.dst, rows * n, NAN);
        arena.run(argv[1], a, rows);
        for (unsigned i = 0; i < rows * n; ++i) {
          double err = std::abs(data[a.dst + i] - ref[i / n][i % n]);
          if (!(err <= 1e-5)) {
            std::cerr << "Mismatch n=" << n << " i=" << i << " err=" << err
                      << '\n';
            return 1;
          }
          worst = std::max(worst, err);
        }
        ++cases;
      }

  std::cout << cases << " RMSNorm cases passed; max absolute error " << worst
            << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}