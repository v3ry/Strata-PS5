#include "gdn.hpp"
#include <cmath>
#include <random>
#include <vector>

#include "gdn_ref.hpp"
using namespace strata::ps5;
int main(int argc, char **argv) try {
  if (argc != 2)
    return 2;
  Arena a(2000000);
  auto f = a.data;
  std::mt19937 gen(231);
  std::uniform_real_distribution<float> rand(-1, 1);
  double worst = 0;
  auto verify = [&](double v, double ref) {
    double e = std::abs(v - ref);
    if (!(e < 2e-5))
      throw std::runtime_error("GDN error " + std::to_string(e));
    worst = std::max(e, worst);
  };
  for (unsigned d : {13u, 128u})
    for (unsigned grouped : {0u, 1u}) {
      unsigned hk = d == 13 ? 2 : 16, hv = hk * 3, c = (2 * hk + hv) * d,
               n = hv * d, off = 0;
      auto alloc = [&](unsigned size) {
        unsigned j = off;
        off += size;
        return j;
      };
      Gdn g{d,         hk,           hv,       grouped,      alloc(3 * c),
            alloc(c),  alloc(4 * c), alloc(c), alloc(d * n), alloc(hv),
            alloc(hv), alloc(n),     alloc(n), alloc(d),     alloc(n),
            1e-6f};
      if (off > 2000000)
        return 3;
      std::fill_n(f, off, 0);
      std::vector<double> state(d * n);
      std::vector<float> history(3 * c), kernel(4 * c), x(c), gate(hv),
          beta(hv), o, y;
      for (unsigned j = 0; j < c; j++)
        for (unsigned i = 0; i < 4; i++)
          kernel[i * c + j] = f[g.kernel + j * 4 + i] = rand(gen);
      for (unsigned j = 0; j < d; j++)
        f[g.weight + j] = rand(gen);
      for (int t = 0; t < 8; t++) {
        for (unsigned j = 0; j < c; j++)
          x[j] = f[g.x + j] = t ? rand(gen) : 0;
        for (unsigned j = 0; j < n; j++)
          f[g.z + j] = rand(gen);
        for (unsigned h = 0; h < hv; h++) {
          gate[h] = f[g.gate + h] = -std::abs(rand(gen));
          f[g.beta + h] = rand(gen) * 8;
          beta[h] = 1 / (1 + std::exp(-f[g.beta + h]));
        }
        g.run(a, argv[1]);
        ref_conv(history, x, kernel, c, 4, y);
        for (auto &v : y)
          v /= 1 + std::exp(-v);
        for (unsigned r = 0; r < 2 * hk; r++) {
          double sum = g.eps;
          for (unsigned j = 0; j < d; j++) {
            double v = y[r * d + j];
            sum += v * v;
          }
          for (unsigned j = 0; j < d; j++)
            y[r * d + j] /= std::sqrt(sum * (r < hk ? d : 1));
        }
        auto k = y.begin() + hk * d, v = k + hk * d;
        ref_step(state, {y.begin(), k}, {k, v}, {v, y.end()}, gate, beta, d, hk,
                 hv, o, !grouped, true);
        for (unsigned j = 0; j < c; j++)
          verify(f[g.qkv + j], y[j]);
        for (unsigned j = 0; j < 3 * c; j++)
          verify(f[g.history + j], history[j]);
        for (unsigned h = 0; h < hv; h++) {
          double sum = 0;
          for (unsigned j = 0; j < d; j++) {
            double val = o[h * d + j];
            sum += val * val;
            for (unsigned i = 0; i < d; i++)
              verify(f[g.state + i * n + h * d + j],
                     state[(i * d + j) * hv + h]);
          }
          for (unsigned j = 0; j < d; j++) {
            unsigned i = h * d + j;
            verify(f[g.raw + i], o[i]);
            verify(f[g.dst + i], o[i] / std::sqrt(sum / d + g.eps) *
                                     f[g.weight + j] /
                                     (1 + std::exp(-double(f[g.z + i]))));
          }
        }
      }
      std::cout << "GDN dim=" << d << " grouped=" << grouped << " 8 steps OK\n";
    }
  std::cout << "GDN max error " << worst << "\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
