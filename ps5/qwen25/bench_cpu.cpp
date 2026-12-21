// CPU twin of the G4 GPU probe: same Qwen2.5 3B Q4 container, same prompt
// {9707} and the same token counts, but every projection runs through
// fast::Pool on the CPU. Reports load, warmup and decode throughput for a
// direct GPU-vs-CPU comparison.
//
// Build (host, no Vulkan needed):
//   g++ -std=c++17 -O2 -mavx2 -mfma ps5/qwen25/bench_cpu.cpp -o bench_cpu
// STRATA_THREADS defaults to 1; set it (e.g. -DSTRATA_THREADS=8) to match the
// target CPU's core count for a fuller CPU baseline.
#define STRATA_QWEN
#define STRATA_BITS 4
#define STRATA_PS5
#include "../cpu/decode.cpp"
#include <chrono>

static double now_ms(){
  return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc,const char **argv){
  if(argc<2){std::fprintf(stderr,"usage: bench_cpu FILE [N]\n");return 2;}
  const unsigned N = argc>=3 ? (unsigned)std::strtoul(argv[2],nullptr,10) : 32;
  double t0=now_ms();
  StrataEngine engine(argv[1]);
  double load_ms=now_ms()-t0;
  std::printf("CPU load %.0f ms\n",load_ms);

  std::vector<uint32_t> ref{3504,8,358}, got;
  double tw=now_ms();
  engine.generate(std::vector<uint32_t>{9707},3,[&](size_t id,float logit){
    if(got.empty()) std::printf("CPU warmup token0 %.0f ms\n",now_ms()-tw);
    std::printf("CPU parity token=%zu logit=%.7f\n",id,logit);
    got.push_back(uint32_t(id)); return true;
  },true);
  double parity_ms=now_ms()-tw;
  bool parity = got==ref;

  unsigned emitted=0;
  double td=now_ms();
  engine.generate(std::vector<uint32_t>{9707},N,[&](size_t,float){++emitted;return true;},true);
  double decode_ms=now_ms()-td;
  double tok_s = decode_ms>0 ? emitted*1000.0/decode_ms : 0.0;
  std::printf("CPU load %.0f ms | warmup+parity %.0f ms | decode %u tok in %.0f ms = %.2f tok/s | parity %s\n",
              load_ms, parity_ms, emitted, decode_ms, tok_s, parity?"OK":"FAIL");
  return parity?0:1;
}
