#include "probe.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <cstring>
static int bench(int argc,const char** argv){
 if(argc!=3)return 2;
 constexpr unsigned N=2048,B=N*N/32;
 struct Push{unsigned scales,packedW,x,y;} pc{0,B,5*B,5*B+N};
 Arena a(pc.y+N);
 std::ifstream f(argv[1],std::ios::binary);char magic[8];
 if(!f.read(magic,8)||memcmp(magic,"SQ25Q4V1",8))return 3;
 f.seekg(8ull+151936ull*N/32*20+3*N*4);
 if(!f.read((char*)a.data,20*B))return 4;
 auto x=a.data+pc.x,y=a.data+pc.y;auto w=(unsigned char*)(a.data+B);
 for(unsigned i=0;i<N;i++){x[i]=sin(i*0.13)+cos(i*0.017);y[i]=NAN;}
 a.run(argv[2],pc,N);
 double err=0;
 for(unsigned r=0;r<N;r++){
  double ref=0;
  for(unsigned j=0;j<N;j++){
   unsigned b=(r*N+j)/32;int q=(w[16*b+j%16]>>(j%32<16?0:4))&15;
   ref+=double(a.data[b])*(q-8)*x[j];
  }
  if(!std::isfinite(ref)||!std::isfinite(y[r]))return 5;
  err=std::max(err,std::abs(ref-y[r]));
 }
 fprintf(logfile,"max error %.9g\n",err);if(err>0.0001)return 6;
 auto t=std::chrono::steady_clock::now();
 for(int i=0;i<20;i++)a.run(argv[2],pc,N);
 fprintf(logfile,"dispatch+sync %.3f ms\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/20);
 return 0;
}
#include <unistd.h>
extern "C" int sceSystemServiceLoadExec(const char *, const char *const *);
extern "C" void catchReturnFromMain(int status) {
 if(logfile) fclose(logfile);
 sceSystemServiceLoadExec("exit", nullptr);
 _exit(status);
}
int main(){
 logfile=fopen("/data/strata/gpu.log","w"); if(!logfile)return 1;
 setbuf(logfile,nullptr);fprintf(logfile,"Strata GPU test 0.2.2 G2 start\n");
 const char* args[]={"probe","/data/strata/qwen3b.strata","/app0/q.spv"};
 try{int rc=bench(3,args);fprintf(logfile,"status %d\n",rc);return rc;}
 catch(const std::exception& e){fprintf(logfile,"error %s\n",e.what());return 2;}
}
