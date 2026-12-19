#pragma once
#include "../gdn/gdn.hpp"
#include "../moe/moe.hpp"
namespace strata::ps5 {
struct Norm {
  U width, src, w, dst;
  float eps;
};
struct Gate {
  U alpha, dt, coeff, dst, n;
};
struct Add {
  U x, y, dst, n;
};
// One decode token. All spans are non-overlapping and laid out in 32-bit words.
struct Layer {
  U words = 0;
  U alloc(uint64_t n) {
    if (n > UINT32_MAX - words)
      throw std::length_error("layer arena overflow");
    U base = words;
    words += n;
    return base;
  }
  U input, norm1, norm2, pre, proj, qkvW, zW, alphaW, betaW, alpha, dt, coeff,
      outW, routerW, sharedW, residual, output;
  Gdn g;
  MoE m;
  bool s2;
  U packed = 0;
  Layer(U d, U s, U hk, U hv, U n, U k, U h, bool grouped, bool useS2=false)
      : s2(useS2) {
    if (!d || d > 65535 || !s || s > 1024 || !hk || !hv || hv % hk ||
        hv > 1024 || !n || n > 512 || !k || k > 15 || k > n || !h || h > 32767)
      throw std::invalid_argument("invalid layer dimensions");
    U c = (2 * hk + hv) * s, v = hv * s;
    if (c > 65535)
      throw std::invalid_argument("too many projection rows");
    input = alloc(d);
    norm1 = alloc(d);
    norm2 = alloc(d);
    pre = alloc(d);
    proj = alloc(d);
    if (s2 && (d%64 || v%64))
      throw std::invalid_argument("S2 requires whole groups of 64");
    // Four packed code words followed (after all rows) by one scale per group.
    auto matrix = [&](uint64_t size) { return alloc(s2 ? size/64*5 : size); };
    if (s2) packed = alloc(std::max(d,v)/64*17);
    qkvW = matrix(c * d);
    zW = matrix(v * d);
    alphaW = alloc(hv * d);
    betaW = alloc(hv * d);
    alpha = alloc(hv);
    dt = alloc(hv);
    coeff = alloc(hv);
    outW = matrix(d * v);
    routerW = alloc(d * n);
    sharedW = alloc(d);
    residual = alloc(d);
    output = alloc(d);
    g = {s,         hk,           hv,       grouped,      alloc(3 * c),
         alloc(c),  alloc(4 * c), alloc(c), alloc(s * v), alloc(hv),
         alloc(hv), alloc(v),     alloc(v), alloc(s),     alloc(v),
         1e-6f};
    m = {1,
         d,
         h,
         {alloc(n), alloc(k), alloc(k), n, k},
         alloc(d),
         alloc(2ull * h * d * (n + 1)),
         alloc(1ull * h * d * (n + 1)),
         alloc(1),
         alloc(2 * h * (k + 1)),
         alloc(h * (k + 1)),
         alloc(d * (k + 1)),
         alloc(d)};
  }
  void reset(Arena &a) const {
    if (words > a.capacity())
      throw std::length_error("layer does not fit");
    std::fill_n(a.data + g.history, 3 * (2 * g.hk + g.hv) * g.dim, 0.f);
    std::fill_n(a.data + g.state, g.dim * g.dim * g.hv, 0.f);
  }
  void run(Arena &a, const std::string &dir) const {
    if (words > a.capacity())
      throw std::length_error("layer does not fit");
    auto linear = [&](U x, U w, U dst, U in, U out) {
      a.run(dir + "/project.comp.spv", Project{x, w, dst, 0, in, out, 0, 0, 0},
            out);
    };
    U d = m.width, s = g.dim, v = s * g.hv;
    a.run(dir + "/norm.spv", Norm{d, input, norm1, pre, g.eps}, 1);
    auto pack = [&](U src, U width) {
      struct Pack { U src, act; };
      if (s2) a.run(dir+"/q8.comp.spv", Pack{src,packed},width/64);
    };
    auto project = [&](U src, U w, U dst, U width, U rows) {
      if (!s2) return linear(src,w,dst,width,rows);
      struct Dot { U act, codes, scales, dst, groups; };
      a.run(dir+"/s2.comp.spv",Dot{packed,w,w+width/16*rows,dst,width/64},rows);
    };
    pack(pre,d);
    project(pre, qkvW, g.x, d, (2 * g.hk + g.hv) * s);
    project(pre, zW, g.z, d, v);
    linear(pre, alphaW, alpha, d, g.hv);
    linear(pre, betaW, g.beta, d, g.hv);
    a.run(dir + "/gate.comp.spv", Gate{alpha, dt, coeff, g.gate, g.hv},
          (g.hv + 63) / 64);
    g.run(a, dir);
    pack(g.dst,v);
    project(g.dst, outW, proj, v, d);
    a.run(dir + "/add.comp.spv", Add{input, proj, residual, d}, (d + 63) / 64);
    a.run(dir + "/norm.spv", Norm{d, residual, norm2, m.x, g.eps}, 1);
    linear(m.x, routerW, m.route.logits, d, m.route.experts);
    linear(m.x, sharedW, m.sharedGate, d, 1);
    m.run(a, dir);
    a.run(dir + "/add.comp.spv", Add{residual, m.out, output, d},
          (d + 63) / 64);
  }
};
} // namespace strata::ps5
