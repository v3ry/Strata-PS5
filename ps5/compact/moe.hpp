#pragma once
#include "../runtime.hpp"
#include <cstring>
#include <strata/q4lite/q4_file.hpp>
namespace strata::ps5 {
// Single-token Compact MLP. Offsets in words; one synchronous staging slot.
class CompactMoE {
  using U = uint32_t;
  static constexpr U xr = 2048, logits = xr + 2048, ids = logits + 256,
                     weights = ids + 8, sg = weights + 8, gu = sg + 1,
                     act = gu + 1024, ar = act + 512, outputs = ar + 512,
                     result = outputs + 9 * 2048, table = result + 2048,
                     bank = table + 512, slot = 2 * 1024 * 1024;
  Arena a{bank + slot / 4};
  q4lite::Q4File f;
  std::string dir, err;
  void tensor(const std::string &name, const std::string &fmt,
              std::vector<int64_t> shape, U bytes, U dst = bank) {
    const auto &t = f.man().trunk.at(name);
    if (t.fmt_str != fmt || t.shape != shape || t.bytes != bytes ||
        bytes > slot)
      throw std::runtime_error("unexpected layout: " + name);
    if (!f.read_tensor(t, 1, a.data + dst, err))
      throw std::runtime_error(err);
  }
  void project(U src, U base, U dst, U rows, U blocks, U code) {
    struct Args {
      U src, base, grid, dst, blocks, code, stride;
    };
    U stride = code == 16 ? 512 : q4lite::sk_bytes(code);
    a.run(dir + "/e8p.spv", Args{src, base, table, dst, blocks, code, stride},
          rows);
  }
  void rotate(U src, U dst, U scale, U groups) {
    struct Args {
      U src, dst, scale;
    };
    a.run(dir + "/fwht.spv", Args{src, dst, scale}, groups);
  }
  void activate(U scale) {
    struct Args {
      U src, dst, width;
    };
    a.run(dir + "/swiglu.spv", Args{gu, act, 512}, 8);
    rotate(act, ar, scale, 4);
  }

public:
  CompactMoE(const std::string &path, std::string shaders) : dir(shaders) {
    if (!f.open(path, err) || !f.validate_directory(err))
      throw std::runtime_error(err);
    const auto &c = f.cfg();
    if (c.D != 2048 || c.n_exp != 256 || c.top_k != 8 || c.I_moe != 512 ||
        c.I_shared != 512 || !c.norm_topk || f.man().n_moe != 40 ||
        f.man().n_experts_per_layer != 256)
      throw std::runtime_error("unsupported Compact geometry");
    tensor("sq.e8p_tables", "U8", {256, 8}, 2048, table);
  }
  const float *step(U layer, const float *x) {
    if (layer >= 40)
      throw std::out_of_range("layer");
    std::memcpy(a.data, x, 2048 * sizeof(float));
    auto prefix =
        "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    tensor(prefix + "gate.weight", "BF16", {256, 2048}, 256 * 4096);
    project(0, bank, logits, 256, 8, 16);
    tensor(prefix + "shared_expert_gate.weight", "BF16", {1, 2048}, 4096);
    project(0, bank, sg, 1, 8, 16);
    struct Route {
      U logits, ids, weights, n, k;
    };
    a.run(dir + "/route.spv", Route{logits, ids, weights, 256, 8}, 1);
    rotate(0, xr, 0, 16);
    for (U i = 0; i < 8; i++) {
      U id;
      std::memcpy(&id, a.data + ids + i, sizeof id);
      if (id >= 256)
        throw std::runtime_error("invalid route");
      const auto &e = f.expert(layer, id);
      U g = e.gu_code_id, d = e.dn_code_id;
      if (!((g == 1 && d == 1) || (g == 3 && d == 4) || (g == 4 && d == 4) ||
            (g == 7 && d == 7)) ||
          e.body_bytes > slot || e.dn_offset % 4 ||
          e.dn_offset < 1024 + 8192 * q4lite::sk_bytes(g) ||
          uint64_t(e.dn_offset) + 4096 * q4lite::sk_bytes(d) > e.body_bytes)
        throw std::runtime_error("unsupported expert layout");
      if (!f.reader().read_at(f.expert_file_offset(layer, id), a.data + bank,
                              e.body_bytes, err))
        throw std::runtime_error(err);
      // The first 512 halves divide the activation before the down transform.
      project(xr, bank + 256, gu, 1024, 8, g);
      activate(bank);
      project(ar, bank + e.dn_offset / 4, outputs + i * 2048, 2048, 2, d);
    }
    auto shared = prefix + "shared_expert.";
    tensor(shared + "gate_proj.weight", "S8_K", {512, 2048}, 4096 * 262);
    project(xr, bank, gu, 512, 8, 8);
    tensor(shared + "up_proj.weight", "S8_K", {512, 2048}, 4096 * 262);
    project(xr, bank, gu + 512, 512, 8, 8);
    activate(0);
    tensor(shared + "down_proj.weight", "S8_K", {2048, 512}, 4096 * 262);
    project(ar, bank, outputs + 8 * 2048, 2048, 2, 8);
    struct Combine {
      U src, weights, gate, dst, width, k;
    };
    a.run(dir + "/combine.spv", Combine{outputs, weights, sg, result, 2048, 8},
          32);
    return a.data + result;
  }
  void trace(std::ostream &out) const {
    out.write(reinterpret_cast<const char *>(a.data + ids), 16 * 4);
    out.write(reinterpret_cast<const char *>(a.data + outputs), 10 * 2048 * 4);
  }
};
} // namespace strata::ps5
