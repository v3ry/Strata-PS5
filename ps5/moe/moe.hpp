#pragma once
#include "../runtime.hpp"
namespace strata::ps5 {
using U = uint32_t;
struct Route {
  U logits, ids, weights, experts, k;
};
struct Project {
  U src, bank, dst, ids, inputs, outputs, k, experts, separateInputs;
};
struct Act {
  U src, dst, width;
};
struct Combine {
  U src, weights, gates, dst, width, k;
};
struct MoE {
  U tokens, width, hidden;
  Route route;
  U x, gateUp, down, sharedGate, scratchGU, scratchAct, scratchDown, out;
  void run(Arena &a, const std::string &dir) const {
    auto [logits, ids, weights, n, k] = route;
    if (!k || k > 15 || k > n || n > 512 || !tokens || !width || !hidden ||
        tokens > 65535 / (k + 1) || hidden > 32767 || width > 65535)
      throw std::invalid_argument("invalid MoE geometry");
    a.run(dir + "/route.comp.spv", route, tokens);
    a.run(dir + "/project.comp.spv",
          Project{x, gateUp, scratchGU, ids, width, 2 * hidden, k, n, 0},
          2 * hidden, tokens, k + 1);
    a.run(dir + "/swiglu.comp.spv", Act{scratchGU, scratchAct, hidden},
          (hidden + 63) / 64, tokens * (k + 1));
    a.run(dir + "/project.comp.spv",
          Project{scratchAct, down, scratchDown, ids, hidden, width, k, n, 1},
          width, tokens, k + 1);
    a.run(dir + "/combine.comp.spv",
          Combine{scratchDown, weights, sharedGate, out, width, k},
          (width + 63) / 64, tokens);
  }
};
} // namespace strata::ps5
