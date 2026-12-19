#pragma once
#include "../runtime.hpp"
namespace strata::ps5 {
struct Gdn {
  uint32_t dim, hk, hv, grouped, history, x, kernel, qkv, state, gate, beta,
      raw, z, weight, dst;
  float eps;
  void run(Arena &a, const std::string &dir) const {
    if (!dim || dim > 1024 || !hk || !hv || hv > 1024 || hv % hk ||
        grouped > 1 || !(eps > 0))
      throw std::invalid_argument("invalid GDN geometry");
    a.run(dir + "/conv.comp.spv", *this, 2 * hk + hv);
    a.run(dir + "/step.comp.spv", *this, (dim + 63) / 64, hv);
    a.run(dir + "/out.comp.spv", *this, hv);
  }
};
} // namespace strata::ps5
