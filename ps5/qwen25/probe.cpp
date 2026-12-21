#ifndef STRATA_NATIVE_GPU
#define vk_icdGetInstanceProcAddr vkGetInstanceProcAddr
#endif
#include "probe.hpp"
#undef V
#undef CHECK
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#define STRATA_GPU_Q4
#define STRATA_QWEN
#define STRATA_BITS 4
#ifndef STRATA_PS5
#define STRATA_PS5
#endif
static const char *shader;
static unsigned calls;
static double g_copy=0, g_run=0, g_upload=0;
static unsigned g_dispatches=0, g_flushes=0, g_uploads=0;
static auto tick=[]{return std::chrono::steady_clock::now();};
// Resident weight pool: Qwen2.5-3B Q4 needs ~482M words (scales+weights); 512M words
// (~2 GiB) leaves headroom. The scratch region (activations) lives right after the
// weights. Each batched projection gets its own input+output slot so multiple
// dispatches can be recorded into one command buffer before a single flush.
constexpr unsigned WEIGHTS_WORDS = 512u<<20;
constexpr unsigned SCRATCH_WORDS = 512u<<10;  // 512K words = 2 MiB
constexpr unsigned SCRATCH = WEIGHTS_WORDS;   // scratch offset, in words
struct Pending {
  unsigned scales, weights, input, output, n;
  float *y; size_t i;
};
struct GpuPool {
  Arena arena{WEIGHTS_WORDS + SCRATCH_WORDS};
  std::unordered_map<const void*, unsigned> off;  // weights ptr -> scales offset (words)
  unsigned next=0;
  std::vector<Pending> pending;
  unsigned slot_next=SCRATCH;
  void begin(){ pending.clear(); slot_next=SCRATCH; }
  template<class Matrix>
  void operator()(const Matrix &m,const float *x,float *y,size_t rows,size_t cols) {
    if(cols!=2048 && cols!=11008) throw std::runtime_error("unexpected Q4 width");
    const unsigned limit=cols==2048?16384:2048;
    for(size_t i=0;i<rows;i+=limit){
      unsigned n=std::min<size_t>(rows-i,limit), b=n*cols/32;
      const void *wptr = m.q.data() + i*cols/2;   // this slice's packed weights
      unsigned s;
      auto it=off.find(wptr);
      if(it==off.end()){
        auto u1=tick();
        s=next;
        memcpy(arena.data+s,    m.f.data()+i*cols/32, b*4);   // scales
        memcpy(arena.data+s+b,  wptr,                 b*16);  // packed weights
        next=s+5*b;
        if(next>SCRATCH) throw std::runtime_error("weight pool overflow");
        off.emplace(wptr,s);
        g_upload += std::chrono::duration<double,std::milli>(tick()-u1).count();
        ++g_uploads;
      } else s=it->second;
      unsigned in=slot_next, out=slot_next+cols;
      slot_next=out+n;
      if(slot_next>WEIGHTS_WORDS+SCRATCH_WORDS) throw std::runtime_error("scratch overflow");
      auto t1=tick();
      memcpy(arena.data+in, x, cols*4);
      g_copy += std::chrono::duration<double,std::milli>(tick()-t1).count();
      pending.push_back({s, s+b, in, out, n, y, i});
    }
    ++calls;
  }
  void flush(){
    auto t1=tick();
    arena.begin(shader);
    for(auto &p: pending){
      struct Push {unsigned scales,weights,input,output;} pc{p.scales, p.weights, p.input, p.output};
      arena.dispatch(pc, p.n);
    }
    arena.flush();
    auto t2=tick();
    g_run += std::chrono::duration<double,std::milli>(t2-t1).count();
    ++g_flushes;
    for(auto &p: pending){
      auto t3=tick();
      memcpy(p.y+p.i, arena.data+p.output, p.n*4);
      g_copy += std::chrono::duration<double,std::milli>(tick()-t3).count();
    }
    g_dispatches += (unsigned)pending.size();
  }
};
#include "../cpu/decode.cpp"
static double now_ms(){
  return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int bench(int argc,const char **argv){
  if(argc<3) return 2;
  shader=argv[2]; calls=0;
  // 1) Chargement des poids + construction du moteur.
  double t0=now_ms();
  StrataEngine engine(argv[1]);
  double load_ms=now_ms()-t0;
  fprintf(logfile,"G4 load %.0f ms\n",load_ms); fflush(logfile);
  // 2) Chauffe + parite G3 (543 projections). Upload resident des poids ici.
  std::vector<uint32_t> ref{3504,8,358}, got;
  calls=0; g_copy=g_run=g_upload=0; g_dispatches=g_flushes=g_uploads=0;
  double tw=now_ms();
  engine.generate(std::vector<uint32_t>{9707},3,[&](size_t id,float logit){
    if(got.empty()) fprintf(logfile,"G4 warmup token0 %.0f ms (projections=%u)\n",now_ms()-tw,calls);
    fprintf(logfile,"G4 parity token=%zu logit=%.7f projections=%u\n",id,logit,calls); fflush(logfile);
    got.push_back(uint32_t(id)); return true;
  },true);
  double parity_ms=now_ms()-tw;
  bool parity = got==ref && calls==543;
  fprintf(logfile,"G4 weights upload %.0f ms (%u matrices)\n",g_upload,g_uploads); fflush(logfile);
  // 3) Decodage : 32 tokens + profil copy / gpu+sync / autre (poids deja residents).
  const unsigned N=32; unsigned emitted=0;
  calls=0; g_copy=g_run=g_upload=0; g_dispatches=g_flushes=g_uploads=0;
  double td=now_ms();
  engine.generate(std::vector<uint32_t>{9707},N,[&](size_t,float){++emitted;return true;},true);
  double decode_ms=now_ms()-td;
  double tok_s = decode_ms>0 ? emitted*1000.0/decode_ms : 0.0;
  fprintf(logfile,"G4 load %.0f ms | warmup+parity %.0f ms | decode %u tok in %.0f ms = %.2f tok/s (projections=%u)\n",
          load_ms, parity_ms, emitted, decode_ms, tok_s, calls); fflush(logfile);
  fprintf(logfile,"G4 profile: upload %.0f ms | copy %.0f ms | gpu+sync %.0f ms | other %.0f ms | dispatches=%u flushes=%u\n",
          g_upload, g_copy, g_run, decode_ms-g_copy-g_run, g_dispatches, g_flushes); fflush(logfile);
  return parity?0:1;
}
#ifndef STRATA_NATIVE_GPU
int main(int argc,const char **argv){logfile=stdout;return bench(argc,argv);}
#else
#include <unistd.h>
extern "C" int sceSystemServiceLoadExec(const char *, const char *const *);
extern "C" void catchReturnFromMain(int status) {
 if(logfile) fclose(logfile);
 sceSystemServiceLoadExec("exit", nullptr);
 _exit(status);
}
int main(){
 logfile=fopen("/data/strata/gpu.log","w"); if(!logfile)return 1;
 setbuf(logfile,nullptr);fprintf(logfile,"Strata GPU test 0.2.3 G4 start\n");
 const char* args[]={"probe","/data/strata/qwen3b.strata","/app0/q.spv"};
 try{int rc=bench(3,args);fprintf(logfile,"status %d\n",rc);return rc;}
 catch(const std::exception& e){fprintf(logfile,"error %s\n",e.what());return 2;}
}
#endif
