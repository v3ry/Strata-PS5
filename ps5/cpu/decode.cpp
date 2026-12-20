// CPU decoder for the PS5 test profile ps5_smol2_f32_v1 (SmolLM2-135M, FP32).
// Portable C++17: no Vulkan, no zstd, no Strata runtime. It reads the raw FP32
// weight section (section 1 of the container) and mirrors ps5/dense/main.cpp.
// Output format matches the Vulkan decoder: "token <id> logit <value>".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t D = 576, H = 1536, V = 49152, NL = 30;
constexpr size_t NH = 9, NKV = 3, HD = 64, HALF = HD / 2;
constexpr size_t QKV = D + 2 * NKV * HD, CTX = 128;
constexpr float EPS = 1e-5f;
constexpr double THETA = 1e5;
constexpr size_t EMBED = V * D;
constexpr size_t STRIDE = 2 * D + D * (QKV + D + 3 * H);
constexpr size_t WORDS = EMBED + D + NL * STRIDE;
constexpr uint32_t SECTION_WEIGHTS = 1;

struct Layer {
  const float *in_norm, *qkv, *o, *post_norm, *gate, *up, *down;
};

// Weight layout written by ps5/dense/pack.py (per layer, row-major [out][in]):
// input_norm, [q;k;v], o, post_norm, gate, up, down.
Layer layer_at(const float *p) {
  Layer l{};
  l.in_norm = p;
  p += D;
  l.qkv = p;
  p += QKV * D;
  l.o = p;
  p += D * D;
  l.post_norm = p;
  p += D;
  l.gate = p;
  p += H * D;
  l.up = p;
  p += H * D;
  l.down = p;
  return l;
}

std::vector<float> load_weights(const char *path) {
  const uint16_t one = 1;
  if (*reinterpret_cast<const uint8_t *>(&one) != 1)
    throw std::runtime_error("little-endian host required");
  std::unique_ptr<FILE, int (*)(FILE *)> f(std::fopen(path, "rb"), &std::fclose);
  if (!f)
    throw std::runtime_error("cannot open weights");
  unsigned char hdr[4096];
  if (std::fread(hdr, 1, sizeof hdr, f.get()) != sizeof hdr)
    throw std::runtime_error("short header");
  if (std::memcmp(hdr, "STRATA\0\1", 8) != 0)
    throw std::runtime_error("not a Strata container");
  uint16_t count;
  std::memcpy(&count, hdr + 14, 2);
  if (count > 63)
    throw std::runtime_error("bad section count");
  for (unsigned i = 0; i < count; i++) {
    const unsigned char *e = hdr + 16 + 64 * i;
    uint64_t off, len;
    uint32_t id;
    std::memcpy(&off, e, 8);
    std::memcpy(&len, e + 8, 8);
    std::memcpy(&id, e + 48, 4);
    if (id != SECTION_WEIGHTS)
      continue;
    if (len != WORDS * sizeof(float))
      throw std::runtime_error("unexpected weight section size");
    if (std::fseek(f.get(), static_cast<long>(off), SEEK_SET) != 0)
      throw std::runtime_error("seek failed");
    std::vector<float> w(WORDS);
    if (std::fread(w.data(), sizeof(float), WORDS, f.get()) != WORDS)
      throw std::runtime_error("short weight section");
    return w;
  }
  throw std::runtime_error("weight section not found");
}

void matvec(const float *W, const float *x, float *y, size_t rows, size_t cols) {
  for (size_t r = 0; r < rows; r++) {
    const float *row = W + r * cols;
    float acc = 0.f;
    for (size_t c = 0; c < cols; c++)
      acc += row[c] * x[c];
    y[r] = acc;
  }
}

void rmsnorm(const float *x, const float *w, float *y) {
  float ss = 0.f;
  for (size_t i = 0; i < D; i++)
    ss += x[i] * x[i];
  const float inv = 1.f / std::sqrt(ss / float(D) + EPS);
  for (size_t i = 0; i < D; i++)
    y[i] = x[i] * inv * w[i];
}

// Split-half NeoX rotary on the first HD dims of each head, as in the NumPy reference.
struct RopeTable {
  float cs[CTX][HALF], sn[CTX][HALF];
  RopeTable() {
    for (size_t p = 0; p < CTX; p++)
      for (size_t i = 0; i < HALF; i++) {
        const double inv = std::pow(THETA, -double(i) / double(HALF));
        const float ang = float(double(p) * inv);
        cs[p][i] = std::cos(ang);
        sn[p][i] = std::sin(ang);
      }
  }
};

void rope(float *v, size_t heads, size_t pos, const RopeTable &t) {
  for (size_t h = 0; h < heads; h++) {
    float *x = v + h * HD;
    for (size_t i = 0; i < HALF; i++) {
      const float u = x[i], w = x[i + HALF];
      const float c = t.cs[pos][i], s = t.sn[pos][i];
      x[i] = u * c - w * s;
      x[i + HALF] = u * s + w * c;
    }
  }
}

class Model {
public:
  explicit Model(const float *w)
      : embed_(w), final_norm_(w + EMBED), x_(D), y_(D), qkv_(QKV), z_(D),
        t_(D), g_(H), u_(H), act_(H), logits_(V), scores_(CTX),
        kc_(NL * CTX * NKV * HD), vc_(NL * CTX * NKV * HD) {
    const float *p = w + EMBED + D;
    for (size_t l = 0; l < NL; l++, p += STRIDE)
      layers_.push_back(layer_at(p));
  }

  // Processes token `id` at absolute position `pos`, updating the KV cache.
  void step(uint32_t id, size_t pos) {
    std::memcpy(x_.data(), embed_ + size_t(id) * D, D * sizeof(float));
    for (size_t l = 0; l < NL; l++) {
      const Layer &L = layers_[l];
      rmsnorm(x_.data(), L.in_norm, y_.data());
      matvec(L.qkv, y_.data(), qkv_.data(), QKV, D);
      float *q = qkv_.data(), *k = q + D, *v = k + NKV * HD;
      rope(q, NH, pos, rope_);
      rope(k, NKV, pos, rope_);
      float *kslot = slot(kc_, l, pos), *vslot = slot(vc_, l, pos);
      std::memcpy(kslot, k, NKV * HD * sizeof(float));
      std::memcpy(vslot, v, NKV * HD * sizeof(float));
      attend(l, pos, q);
      matvec(L.o, z_.data(), t_.data(), D, D);
      for (size_t i = 0; i < D; i++)
        x_[i] += t_[i];
      rmsnorm(x_.data(), L.post_norm, y_.data());
      matvec(L.gate, y_.data(), g_.data(), H, D);
      matvec(L.up, y_.data(), u_.data(), H, D);
      for (size_t i = 0; i < H; i++)
        act_[i] = g_[i] / (1.f + std::exp(-g_[i])) * u_[i];
      matvec(L.down, act_.data(), t_.data(), D, H);
      for (size_t i = 0; i < D; i++)
        x_[i] += t_[i];
    }
  }

  // Full-vocabulary logits for the most recent position (tied embeddings).
  const std::vector<float> &logits() {
    rmsnorm(x_.data(), final_norm_, y_.data());
    matvec(embed_, y_.data(), logits_.data(), V, D);
    return logits_;
  }

private:
  float *slot(std::vector<float> &cache, size_t l, size_t pos) {
    return cache.data() + (l * CTX + pos) * NKV * HD;
  }

  // Causal grouped-query attention; query head h reads KV head h / (NH / NKV).
  void attend(size_t l, size_t pos, const float *q) {
    const float scale = 1.f / 8.f; // 1 / sqrt(HD)
    const size_t group = NH / NKV;
    for (size_t h = 0; h < NH; h++) {
      const size_t kvh = h / group;
      const float *qh = q + h * HD;
      float maxs = -INFINITY;
      for (size_t t = 0; t <= pos; t++) {
        const float *kt = slot(kc_, l, t) + kvh * HD;
        float dot = 0.f;
        for (size_t d = 0; d < HD; d++)
          dot += qh[d] * kt[d];
        scores_[t] = dot * scale;
        if (scores_[t] > maxs)
          maxs = scores_[t];
      }
      float denom = 0.f;
      for (size_t t = 0; t <= pos; t++) {
        scores_[t] = std::exp(scores_[t] - maxs);
        denom += scores_[t];
      }
      float *out = z_.data() + h * HD;
      for (size_t d = 0; d < HD; d++)
        out[d] = 0.f;
      for (size_t t = 0; t <= pos; t++) {
        const float *vt = slot(vc_, l, t) + kvh * HD;
        const float p = scores_[t] / denom;
        for (size_t d = 0; d < HD; d++)
          out[d] += p * vt[d];
      }
    }
  }

  const float *embed_, *final_norm_;
  std::vector<Layer> layers_;
  RopeTable rope_;
  std::vector<float> x_, y_, qkv_, z_, t_, g_, u_, act_, logits_, scores_;
  std::vector<float> kc_, vc_;
};

[[maybe_unused]] uint32_t parse_u32(const char *s, size_t limit) {
  char *end = nullptr;
  const unsigned long v = std::strtoul(s, &end, 10);
  if (!*s || *end || v >= limit)
    throw std::invalid_argument("invalid number");
  return uint32_t(v);
}

} // namespace

// Greedy decoding: feeds the prompt `ids`, then emits up to `count` tokens and
// stops early on token 0. Writes "token <id> logit <value>" per emitted token.
// Shared by the host CLI below and the PS5 entry point (ps5/cpu/ps5_main.cpp).
// Reusable engine: weights are loaded once, then any number of prompts can be
// generated (the KV cache is rewritten from position 0 on every call).
// `on_token(id, logit)` is called per emitted token; returning false stops.
namespace {
class StrataEngine {
public:
  explicit StrataEngine(const char *weights_path)
      : weights_(load_weights(weights_path)), model_(weights_.data()) {}

  static constexpr size_t context() { return CTX; }
  static constexpr size_t vocab() { return V; }

  // Returns the number of tokens emitted. Throws on invalid input.
  template <class F>
  size_t generate(std::vector<uint32_t> ids, size_t count, F &&on_token) {
    if (ids.empty())
      throw std::invalid_argument("empty prompt");
    size_t remaining = count;
    if (!remaining || ids.size() + remaining - 1 > CTX)
      throw std::length_error("context");
    for (uint32_t t : ids)
      if (t >= V)
        throw std::invalid_argument("token out of range");

    size_t emitted = 0;
    for (size_t pos = 0;; pos++) {
      model_.step(ids[pos], pos);
      if (pos + 1 < ids.size())
        continue;
      const std::vector<float> &logits = model_.logits();
      for (float v : logits)
        if (!std::isfinite(v))
          throw std::runtime_error("nonfinite logits");
      const size_t id = size_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
      emitted++;
      const bool go = on_token(id, logits[id]);
      if (!go || !id || !--remaining)
        break;
      ids.push_back(uint32_t(id));
    }
    return emitted;
  }

private:
  std::vector<float> weights_;
  Model model_;
};

} // namespace

int strata_generate(const char *weights_path, size_t count,
                    std::vector<uint32_t> ids, FILE *out) try {
  StrataEngine engine(weights_path);
  engine.generate(std::move(ids), count, [out](size_t id, float logit) {
    std::fprintf(out, "token %zu logit %.9g\n", id, double(logit));
    std::fflush(out);
    return true;
  });
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}

#ifndef STRATA_PS5
// Same CLI as the Vulkan decoder so verify.py and generate.py run unchanged.
// SPV_DIR is accepted and ignored: this backend needs no shader modules.
int main(int argc, char **argv) try {
  if (argc < 5)
    throw std::invalid_argument("usage: decode SPV_DIR FILE COUNT TOKEN...");
  const size_t count = parse_u32(argv[3], 1u << 20);
  std::vector<uint32_t> ids;
  for (int i = 4; i < argc; i++)
    ids.push_back(parse_u32(argv[i], V));
  return strata_generate(argv[2], count, ids, stdout);
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
#endif