// PS5 payload entry point for the portable CPU decoder.
//
// elfldr starts payloads without arguments, so every path is fixed:
//   /data/strata/base.strata   converted .strata container (section 1 = FP32 weights)
//   /data/strata/prompt.txt    prompt token IDs, whitespace separated
//   /data/strata/out.txt       emitted "token <id> logit <value>" lines (also on stdout)
//
// Build (requires the PS5 Payload SDK toolchain, not run in CI):
//   prospero-clang++ -std=c++17 -O2 -DSTRATA_PS5 ps5/cpu/ps5_main.cpp -o strata.elf
#define STRATA_PS5 1
#include "decode.cpp"

#include <cstdio>
#include <vector>

namespace {

constexpr const char *kWeights = "/data/strata/base.strata";
constexpr const char *kPrompt = "/data/strata/prompt.txt";
constexpr const char *kOutput = "/data/strata/out.txt";
constexpr size_t kCount = 12;

int fail(const char *what) {
  std::fprintf(stderr, "strata: %s\n", what);
  std::fprintf(stdout, "strata: %s\n", what);
  return 1;
}

} // namespace

int main() {
  std::FILE *in = std::fopen(kPrompt, "r");
  if (!in)
    return fail("cannot open prompt file");
  std::vector<uint32_t> ids;
  unsigned v = 0;
  while (std::fscanf(in, "%u", &v) == 1) {
    if (v >= V) {
      std::fclose(in);
      return fail("prompt token out of range");
    }
    ids.push_back(uint32_t(v));
  }
  std::fclose(in);
  if (ids.empty())
    return fail("empty prompt");

  std::FILE *out = std::fopen(kOutput, "w");
  if (!out)
    return fail("cannot open output file");
  const int rc = strata_generate(kWeights, kCount, ids, out);
  std::fclose(out);
  return rc;
}
