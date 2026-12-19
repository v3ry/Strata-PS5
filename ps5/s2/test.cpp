#include "../runtime.hpp"
#include <strata/kernels/f16_bits.hpp>
#include <cmath>
#include <cstring>
#include <random>
using U = uint32_t;
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::string dir = argv[1];
  std::mt19937 rng(132);
  constexpr U n_out = 64;
  for (U n_in : {64, 192, 2560, 4096}) {
    U groups = n_in / 64, act = n_in, cw = act + groups * 17,
      sw = cw + groups * 4 * n_out, dst = sw + groups * n_out;
    Arena a(dst + n_out);
    std::vector<uint8_t> codes(n_out * n_in / 4), h_act(groups * 68);
    std::vector<float> scales(n_out * groups);
    for (auto &v : codes) v = rng();
    for (auto &v : scales) v = (rng() % 101) * .0001f;
    memcpy(a.data + cw, codes.data(), codes.size());
    memcpy(a.data + sw, scales.data(), scales.size() * 4);
    for (U i = 0; i < n_in; i++)
      a.data[i] = i < 32 ? 0 : i < 64 ? (i == 32 ? 127.f : int(i)-48.5f)
                                      : std::uniform_real_distribution<float>(-3,3)(rng);
    for (U b = 0; b < n_in / 32; b++) {
      auto x = a.data + b * 32;
      float m = 0;
      for (U j=0;j<32;j++) m = std::max(m, std::abs(x[j]));
      float d = m / 127.f;
      auto bits = strata::kernels::f16_from_f32(d);
      memcpy(&h_act[b*34], &bits, 2);
      for (U j=0;j<32;j++) h_act[b*34+2+j] = d ? int(std::rint(double(x[j])/d)) : 0;
    }
    struct Pack { U src, act; };
    a.run(dir+"/q8.comp.spv", Pack{0,act}, groups);
    if (memcmp(a.data+act,h_act.data(),h_act.size())) throw std::runtime_error("Q8 bytes");
    struct Dot { U act, codes, scales, dst, groups; };
    a.run(dir+"/s2.comp.spv", Dot{act,cw,sw,dst,groups}, n_out);
#include "s2_ref.inc"
    float worst = 0;
    for (U i=0;i<n_out;i++) {
      float e = std::abs(ref[i]-a.data[dst+i]);
      if (!(e <= 2e-5f + 1e-5f*std::abs(ref[i]))) throw std::runtime_error("S2 GEMV");
      worst = std::max(worst,e);
    }
    std::cout << "S2 Q8 exact bytes, n=" << n_in << " max_abs=" << worst << '\n';
  }
}