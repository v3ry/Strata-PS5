#include "moe.hpp"
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

#include "router_ref.hpp"

using namespace strata::ps5;
int main(int argc, char **argv) try {
  if (argc != 2)
    return 2;
  std::mt19937 rng(71);
  std::uniform_real_distribution<float> random(-0.2f, 0.2f);
  Arena a(8 * 1024 * 1024);
  float *f = a.data;
  double worst = 0;
  auto verify = [&](double v, double ref) {
    double err = std::abs(v - ref);
    if (!(err < 1e-5))
      throw std::runtime_error("numeric mismatch: " + std::to_string(err));
    worst = std::max(worst, err);
  };
  for (auto n : {17u, 256u, 512u}) {
    const U k = n == 256 ? 8 : 10, d = n == 17 ? 67 : 32, h = n == 17 ? 73 : 29,
            t = 6;
    U offset = 0;
    auto alloc = [&](U count) {
      U start = offset;
      offset += count;
      return start;
    };
    MoE m{t,
          d,
          h,
          {alloc(n * t), alloc(k * t), alloc(k * t), n, k},
          alloc(t * d),
          alloc((n + 1) * 2 * h * d),
          alloc((n + 1) * d * h),
          alloc(t),
          alloc(t * (k + 1) * 2 * h),
          alloc(t * (k + 1) * h),
          alloc(t * (k + 1) * d),
          alloc(t * d)};
    if (offset > 8 * 1024 * 1024)
      return 3;
    for (U j = 0; j < offset; j++)
      f[j] = random(rng);
    for (U e = 0; e < n; e++) {
      f[e] = 1;
      f[n + e] = e % 5;
      f[2 * n + e] = 1000.f + float(e) / 16;
      f[3 * n + e] = -1000.f + float(e) / 16;
    }
    f[m.sharedGate] = -80;
    f[m.sharedGate + 1] = 80;
    m.run(a, argv[1]);
    for (U b = 0; b < t; b++) {
      int ids[15];
      float w[15];
      reference(f + n * b, n, k, ids, w);
      std::vector<double> out(d);
      for (U s = 0; s <= k; s++) {
        U e = n;
        double weight = 1 / (1 + std::exp(-double(f[m.sharedGate + b])));
        if (s < k) {
          std::memcpy(&e, f + m.route.ids + b * k + s, 4);
          if (e != U(ids[s]))
            throw std::runtime_error("wrong expert");
          weight = w[s];
          verify(f[m.route.weights + b * k + s], weight);
        }
        for (U i = 0; i < h; i++) {
          auto dot = [&](U r) {
            double v = 0;
            for (U c = 0; c < d; c++)
              v += double(f[m.x + b * d + c]) *
                   f[m.gateUp + (e * 2 * h + r) * d + c];
            return v;
          };
          double g = dot(i), act = g / (1 + std::exp(-g)) * dot(i + h);
          verify(f[m.scratchAct + (b * (k + 1) + s) * h + i], act);
          for (U j = 0; j < d; j++)
            out[j] += weight * act * f[m.down + (e * d + j) * h + i];
        }
      }
      for (U j = 0; j < d; j++)
        verify(f[m.out + b * d + j], out[j]);
    }
    std::cout << n << " experts, top " << k << ", " << t << " tokens OK\n";
  }
  std::cout << "MoE max error " << worst << "\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}