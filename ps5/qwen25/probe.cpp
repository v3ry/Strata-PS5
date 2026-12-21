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
#define STRATA_GPU_Q4
#define STRATA_QWEN
#define STRATA_BITS 4
#ifndef STRATA_PS5
#define STRATA_PS5
#endif
static const char *shader;
static unsigned calls;
struct GpuPool {
  Arena arena{8u<<20};
  template<class Matrix>
  void operator()(const Matrix &m,const float *x,float *y,size_t rows,size_t cols) {
    if(cols!=2048 && cols!=11008) throw std::runtime_error("unexpected Q4 width");
    const unsigned limit=cols==2048?16384:2048;
    for(size_t i=0;i<rows;i+=limit){
      unsigned n=std::min<size_t>(rows-i,limit), b=n*cols/32;
      struct Push {unsigned scales,weights,input,output;} pc{0,b,5*b,5*b+unsigned(cols)};
      memcpy(arena.data,m.f.data()+i*cols/32,b*4);
      memcpy(arena.data+b,m.q.data()+i*cols/2,b*16);
      memcpy(arena.data+pc.input,x,cols*4);
      arena.run(shader,pc,n);
      memcpy(y+i,arena.data+pc.output,n*4);
    }
    ++calls;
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
  // 2) Chauffe = premier token (compile shader + pipeline + premieres copies),
  //    puis parite G3 : 3 tokens egaux a la reference CPU, 543 projections.
  std::vector<uint32_t> ref{3504,8,358}, got;
  calls=0;
  double tw=now_ms();
  engine.generate(std::vector<uint32_t>{9707},3,[&](size_t id,float logit){
    if(got.empty()) fprintf(logfile,"G4 warmup token0 %.0f ms (projections=%u)\n",now_ms()-tw,calls);
    fprintf(logfile,"G4 parity token=%zu logit=%.7f projections=%u\n",id,logit,calls); fflush(logfile);
    got.push_back(uint32_t(id)); return true;
  },true);
  double parity_ms=now_ms()-tw;
  bool parity = got==ref && calls==543;
  // 3) Decodage synchronise : 32 tokens, debit en tokens/s.
  const unsigned N=32; unsigned emitted=0;
  calls=0;
  double td=now_ms();
  engine.generate(std::vector<uint32_t>{9707},N,[&](size_t,float){++emitted;return true;},true);
  double decode_ms=now_ms()-td;
  double tok_s = decode_ms>0 ? emitted*1000.0/decode_ms : 0.0;
  fprintf(logfile,"G4 load %.0f ms | warmup+parity %.0f ms | decode %u tok in %.0f ms = %.2f tok/s (projections=%u)\n",
          load_ms, parity_ms, emitted, decode_ms, tok_s, calls); fflush(logfile);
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
