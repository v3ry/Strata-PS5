#include "layer.hpp"
#include <strata/kernels/f16_bits.hpp>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

#include "gdn_ref.hpp"
#include "oracle.hpp"
#include "router_ref.hpp"
using namespace strata::ps5;
using Vec = std::vector<float>;
void exercise(char **argv, bool s2) {
  constexpr U d = 64, s = 32, hk = 2, hv = 6, n = 17, k = 10, h = 32,
              c = (2 * hk + hv) * s, v = hv * s;
  Layer l(d, s, hk, hv, n, k, h, false, s2);
  Arena a(l.words);
  auto f = a.data;
  auto &g = l.g;
  auto &m = l.m;
  std::mt19937 rng(254);
  std::uniform_real_distribution<float> rand(-0.15f, 0.15f);
  for (U i = 0; i < l.words; i++)
    f[i] = rand(rng);
  for (U i = 0; i < d; i++) {
    f[l.norm1 + i] += 1;
    f[l.norm2 + i] += 1;
  }
  for (U i = 0; i < s; i++)
    f[g.weight + i] += 1;
  for (U i = 0; i < hv; i++)
    f[l.coeff + i] = -0.5f;
  f[l.dt] = -30;
  f[l.dt + 1] = 30;
  Vec kernel(c * 4);
  for (U i = 0; i < c; i++)
    for (U j = 0; j < 4; j++)
      kernel[j * c + i] = f[g.kernel + 4 * i + j];
  if (s2) {
    auto init = [&](U w,U size) {
      auto codes = reinterpret_cast<unsigned char *>(f+w);
      for (U j=0;j<size/4;j++) codes[j]=rng();
      for (U j=0;j<size/64;j++) f[w+size/16+j]=.02f+std::abs(rand(rng))*.25f;
    };
    init(l.qkvW,c*d);
    init(l.zW,v*d);
    init(l.outW,d*v);
  }
  auto dot = [&](const Vec &x, U w, U rows) {
    Vec y(rows);
    if (s2 && (w==l.qkvW || w==l.zW || w==l.outW)) {
      using namespace strata::kernels;
      Vec decoded(x.size());
      for (U j=0;j<x.size();j+=32) {
        float peak=0;
        for (U i=j;i<j+32;i++) peak=std::max(peak,std::abs(x[i]));
        float scale=peak/127.f, stored=f32_from_f16(f16_from_f32(scale));
        for (U i=j;i<j+32;i++) decoded[i]=scale ? std::rint(double(x[i])/scale)*stored : 0;
      }
      auto codes=reinterpret_cast<unsigned char *>(f+w);
      for (U r=0;r<rows;r++) {
        double sum=0;
        for (U i=0;i<x.size();i++) {
          U j=r*x.size()+i;
          int weight=((codes[j/4]>>(2*(j%4)))&3)-1;
          sum+=weight*double(decoded[i])*f[w+rows*x.size()/16+j/64];
        }
        y[r]=sum;
      }
      return y;
    }
    for (U r = 0; r < rows; r++)
      y[r] = std::inner_product(x.begin(), x.end(), f + w + r * x.size(), 0.,
                                std::plus<double>(), std::multiplies<double>());
    return y;
  };
  auto norm = [&](Vec x, U w) {
    std::vector<double> tmp(x.begin(), x.end());
    ref_rms_norm(tmp, Vec(f + w, f + w + x.size()), g.eps);
    return Vec(tmp.begin(), tmp.end());
  };
  Vec history(c * 3), first;
  std::vector<double> state(s * v);
  double worst = 0;
  auto check = [&](float got, double expected) {
    double e = std::abs(got - expected);
    if (!(e < 5e-5))
      throw std::runtime_error("layer mismatch " + std::to_string(e));
    worst = std::max(worst, e);
  };
  l.reset(a);
  for (U t = 0; t < 12; t++) {
    Vec x(d);
    for (U i = 0; i < d; i++)
      x[i] = f[l.input + i] = rand(rng);
    if (!t)
      first = x;
    l.run(a, argv[1]);
    Vec pre = norm(x, l.norm1), qkv, z = dot(pre, l.zW, v),
        gate = dot(pre, l.alphaW, hv), beta = dot(pre, l.betaW, hv), o;
    for (U i = 0; i < hv; i++) {
      gate[i] =
          std::log1p(std::exp(double(gate[i]) + f[l.dt + i])) * f[l.coeff + i];
      check(f[g.gate + i], gate[i]);
      beta[i] = 1 / (1 + std::exp(-beta[i]));
    }
    ref_conv(history, dot(pre, l.qkvW, c), kernel, c, 4, qkv);
    for (auto &val : qkv)
      val /= 1 + std::exp(-val);
    for (U r = 0; r < 2 * hk; r++) {
      double sum = g.eps;
      for (U i = 0; i < s; i++) {
        double val = qkv[r * s + i];
        sum += val * val;
      }
      for (U i = 0; i < s; i++)
        qkv[r * s + i] /= std::sqrt(sum * (r < hk ? s : 1));
    }
    auto b = qkv.begin();
    ref_step(state, {b, b + s * hk}, {b + s * hk, b + 2 * s * hk},
             {b + 2 * s * hk, qkv.end()}, gate, beta, s, hk, hv, o, true, true);
    for (U r = 0; r < hv; r++) {
      auto start = o.begin() + r * s;
      Vec row = norm(Vec(start, start + s), g.weight);
      for (U j = 0; j < s; j++)
        o[r * s + j] = row[j] / (1 + std::exp(-z[r * s + j]));
    }
    Vec res = dot(o, l.outW, d);
    for (U i = 0; i < d; i++) {
      res[i] += x[i];
      check(f[l.residual + i], res[i]);
    }
    Vec in = norm(res, l.norm2), logits = dot(in, l.routerW, n);
    int ids[k];
    float w[k];
    reference(logits.data(), n, k, ids, w);
    for (U slot = 0; slot <= k; slot++) {
      U e = slot < k ? ids[slot] : n;
      if (slot < k) {
        U id;
        std::memcpy(&id, f + m.route.ids + slot, 4);
        if (id != e)
          throw std::runtime_error("routing mismatch");
      }
      double weight =
          slot < k ? w[slot] : 1 / (1 + std::exp(-dot(in, l.sharedW, 1)[0]));
      Vec gu = dot(in, m.gateUp + e * 2 * h * d, 2 * h), act(h);
      for (U i = 0; i < h; i++)
        act[i] = gu[i] / (1 + std::exp(-gu[i])) * gu[h + i];
      Vec out = dot(act, m.down + e * h * d, d);
      for (U i = 0; i < d; i++)
        res[i] += weight * out[i];
    }
    for (U i = 0; i < d; i++)
      check(f[l.output + i], res[i]);
    if (!t)
      first.insert(first.end(), f + l.output, f + l.output + d);
  }
  l.reset(a);
  std::copy_n(first.begin(), d, f + l.input);
  l.run(a, argv[1]);
  if (!std::equal(first.begin() + d, first.end(), f + l.output))
    throw std::runtime_error("state reset mismatch");
  std::cout << (s2 ? "S2/Q8 " : "FP32 ") << l.words << " words GDN+MoE block: 12 steps, exact reset replay, max error "
            << worst << "\n";
}
int main(int argc, char **argv) try {
  if (argc != 2) return 2;
  exercise(argv,false);
  exercise(argv,true);
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
