// PS5 payload: CPU twin of the G4 GPU probe. Same Qwen2.5 3B Q4 container,
// same prompt {9707} and token counts, but every projection runs through
// fast::Pool on the CPU. Writes load / warmup / decode timing to
// /data/strata/cpu.log for the GPU-vs-CPU comparison.
//
// Build: see build_cpu.sh (PS5 Payload SDK, prospero-clang++).
#define STRATA_QWEN
#define STRATA_BITS 4
#define STRATA_PS5
#include "../cpu/decode.cpp"
#include <chrono>
#include <cstdio>

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  std::FILE *log = std::fopen("/data/strata/cpu.log", "w");
  if (!log) return 1;
  setbuf(log, nullptr);  // unbuffered: a crash must not lose progress lines
  std::fprintf(log, "Strata CPU Qwen 3B benchmark start\n");

  // 1) Load — guarded so bad_alloc / other std::exceptions are visible.
  double t0 = now_ms();
  StrataEngine *engine = nullptr;
  try {
    engine = new StrataEngine("/data/strata/qwen3b.strata");
  } catch (const std::exception &e) {
    std::fprintf(log, "load FAILED: %s\n", e.what());
    std::fclose(log);
    return 2;
  }
  double load_ms = now_ms() - t0;
  std::fprintf(log, "CPU load %.0f ms\n", load_ms);

  // 2) Warmup + parity (same reference as the GPU probe)
  std::vector<uint32_t> ref{3504, 8, 358}, got;
  double tw = now_ms();
  engine->generate(std::vector<uint32_t>{9707}, 3, [&](size_t id, float logit) {
    if (got.empty()) std::fprintf(log, "CPU warmup token0 %.0f ms\n", now_ms() - tw);
    std::fprintf(log, "CPU parity token=%zu logit=%.7f\n", id, logit);
    got.push_back(uint32_t(id));
    return true;
  }, true);
  double parity_ms = now_ms() - tw;
  bool parity = got == ref;

  // 3) Decode throughput
  const unsigned N = 32;
  unsigned emitted = 0;
  double td = now_ms();
  engine->generate(std::vector<uint32_t>{9707}, N, [&](size_t, float) { ++emitted; return true; }, true);
  double decode_ms = now_ms() - td;
  double tok_s = decode_ms > 0 ? emitted * 1000.0 / decode_ms : 0.0;
  std::fprintf(log, "CPU load %.0f ms | warmup+parity %.0f ms | decode %u tok in %.0f ms = %.2f tok/s | parity %s\n",
               load_ms, parity_ms, emitted, decode_ms, tok_s, parity ? "OK" : "FAIL");
  std::fprintf(log, "status %d\n", parity ? 0 : 1);
  delete engine;
  std::fclose(log);
  return parity ? 0 : 1;
}
