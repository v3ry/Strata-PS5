#ifndef STRATA_NATIVE_GPU
#define vk_icdGetInstanceProcAddr vkGetInstanceProcAddr
#endif
#include "probe.hpp"
#undef V
#undef CHECK
#include <algorithm>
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
static int bench(int argc,const char **argv){
  if(argc<3) return 2;
  shader=argv[2]; calls=0;
  StrataEngine engine(argv[1]);
  unsigned tokens=0;
  engine.generate(std::vector<uint32_t>{9707},3,[&](size_t id,float logit){
    fprintf(logfile,"G3 token=%zu logit=%.7f projections=%u\n",id,logit,calls); fflush(logfile);
    ++tokens; return true;
  },true);
  return tokens==3 && calls==543?0:1;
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
 setbuf(logfile,nullptr);fprintf(logfile,"Strata GPU test 0.2.2 G3 start\n");
 const char* args[]={"probe","/data/strata/qwen3b.strata","/app0/q.spv"};
 try{int rc=bench(3,args);fprintf(logfile,"status %d\n",rc);return rc;}
 catch(const std::exception& e){fprintf(logfile,"error %s\n",e.what());return 2;}
}
#endif
