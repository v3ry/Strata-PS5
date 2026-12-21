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
// (~2 GiB) leaves headroom. Activations live in fixed slots right after the weights,
// and the KV cache (persistent across tokens) sits after the scratch region. The whole
// forward pass (norm, Q4 matvec, bias+rope, attention, silu, residual) runs as a chain
// of GPU dispatches separated by pipeline barriers, flushed once per token.
constexpr unsigned WEIGHTS_WORDS = 512u<<20;
constexpr unsigned SCRATCH_WORDS = 512u<<10;   // 512K words = 2 MiB
constexpr unsigned SCRATCH = WEIGHTS_WORDS;    // scratch offset, in words
// Fixed activation offsets (words) inside the scratch region.
constexpr unsigned SX = SCRATCH;               // x      (2048)
constexpr unsigned SY = SCRATCH + 2048;        // y      (2048)
constexpr unsigned SQ = SCRATCH + 4096;        // qkv    (2560)
constexpr unsigned SZ = SCRATCH + 6656;        // z      (2048)
constexpr unsigned ST = SCRATCH + 8704;        // t      (2048)
constexpr unsigned SG = SCRATCH + 10752;       // gate   (11008)
constexpr unsigned SU = SCRATCH + 21760;       // up     (11008)
constexpr unsigned SA = SCRATCH + 32768;       // act    (11008)
constexpr unsigned SL = SCRATCH + 43776;       // logits (151936)
constexpr unsigned SS = SCRATCH + 195712;      // attention scores (16*640)
constexpr unsigned PARAM_BASE = SCRATCH + 205952; // per-dispatch param slots (443*8 words)
// KV cache (persistent), placed in the weight pool after the uploaded weights
// (~482M words) but before WEIGHTS_WORDS, keeping the total buffer ~2.15 GB.
constexpr unsigned KV_WORDS = 2u*36u*2u*640u*128u;
constexpr unsigned KC = 500u<<20;                    // 500M words (after ~482M of weights)
constexpr unsigned VC = KC + 36u*2u*640u*128u;       // +5,898,240
constexpr unsigned TOTAL_WORDS = WEIGHTS_WORDS + SCRATCH_WORDS;

struct Push { unsigned op, off; };

struct GpuRunner {
  Arena arena{TOTAL_WORDS};
  std::unordered_map<const void*, unsigned> off;  // weights ptr -> scales offset (words)
  unsigned next=0;
  unsigned ndispatch=0;
  unsigned param_next=PARAM_BASE;

  void begin(){ ndispatch=0; param_next=PARAM_BASE; arena.begin(shader); }
  void flush(){
    auto t1=tick();
    arena.flush();
    g_run += std::chrono::duration<double,std::milli>(tick()-t1).count();
    ++g_flushes;
    g_dispatches += ndispatch;
  }
  void d(unsigned op, unsigned a, unsigned b, unsigned c, unsigned d_, unsigned e_, unsigned f_, unsigned g_, unsigned N){
    unsigned params[7] = {a,b,c,d_,e_,f_,g_};
    memcpy(arena.data + param_next, params, 7*4);
    Push pc{op, param_next};
    param_next += 8;
    arena.dispatch(pc, N);
    ++ndispatch;
  }
  void barrier(){ arena.barrier(); }
  unsigned upload_matrix(const void *wptr, const float *scales_ptr, unsigned b){
    auto it = off.find(wptr);
    if(it==off.end()){
      auto u1=tick();
      unsigned s=next;
      memcpy(arena.data+s,    scales_ptr, b*4);
      memcpy(arena.data+s+b,  wptr,       b*16);
      next=s+5*b;
      if(next>KC) throw std::runtime_error("weight pool overflow");
      off.emplace(wptr,s);
      g_upload += std::chrono::duration<double,std::milli>(tick()-u1).count();
      ++g_uploads;
      return s;
    }
    return it->second;
  }

  // Upload n floats into the weight pool, return the word offset.
  unsigned upload(const float *p, unsigned n){
    unsigned o=next;
    memcpy(arena.data+o, p, n*4);
    next += n;
    if(next>KC) throw std::runtime_error("pool overflow");
    return o;
  }
  void upload_to(unsigned o, const float *p, unsigned n){
    auto t1=tick();
    memcpy(arena.data+o, p, n*4);
    g_copy += std::chrono::duration<double,std::milli>(tick()-t1).count();
  }
  void read_from(unsigned o, float *dst, unsigned n){
    auto t1=tick();
    memcpy(dst, arena.data+o, n*4);
    g_copy += std::chrono::duration<double,std::milli>(tick()-t1).count();
  }

  template<class Matrix>
  void matvec(const Matrix &m, unsigned x, unsigned y, size_t rows, size_t cols) {
    if(cols!=2048 && cols!=11008) throw std::runtime_error("unexpected Q4 width");
    const unsigned limit = cols==2048 ? 65535 : 2048;
    for(size_t i=0;i<rows;i+=limit){
      unsigned n=std::min<size_t>(rows-i,limit), b=n*cols/32;
      unsigned s = upload_matrix(m.q.data()+i*cols/2, m.f.data()+i*cols/32, b);
      d(0, s, s+b, x, y+(unsigned)i, 0,0,0, n);
    }
    barrier();
    ++calls;
  }

  template<class Matrix>
  void gateup(const Matrix &gate, const Matrix &up, unsigned x, unsigned yg, unsigned yu, size_t rows, size_t cols){
    const unsigned b = (unsigned)(rows*cols/32);
    unsigned sg = upload_matrix(gate.q.data(), gate.f.data(), b);
    unsigned su = upload_matrix(up.q.data(), up.f.data(), b);
    d(6, sg, sg+b, su, su+b, x, yg, yu, 2*(unsigned)rows);
    barrier();
    calls += 2;
  }

  void rmsnorm(unsigned x, unsigned w, unsigned y){ d(1,x,w,y,0,0,0,0,1); barrier(); }
  void bias_rope(unsigned qkv, unsigned bias, unsigned kc, unsigned vc, unsigned pos, unsigned cs, unsigned sn){ d(2,qkv,bias,kc,vc,pos,cs,sn,1); barrier(); }
  void attention(unsigned q, unsigned kc, unsigned vc, unsigned z, unsigned pos, unsigned ss){ d(3,q,kc,vc,z,pos,ss,0,16); barrier(); }
  void silu(unsigned gate, unsigned up, unsigned act){ d(4,gate,up,act,0,0,0,0,172); barrier(); }
  void add(unsigned x, unsigned t){ d(5,x,t,0,0,0,0,0,32); barrier(); }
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
#include <sys/time.h>
extern "C" {
int sceNetInit();
int sceNetPoolCreate(const char*, int, int);
int sceNetPoolDestroy(int);
int sceSslInit(size_t);
int sceSslTerm(int);
int sceHttp2Init(int, int, size_t, int);
int sceHttp2Term(int);
int sceHttp2CreateTemplate(int, const char*, int, int);
int sceHttp2DeleteTemplate(int);
int sceHttp2CreateRequestWithURL(int, const char*, const char*, uint64_t);
int sceHttp2DeleteRequest(int);
int sceHttp2SendRequest(int, const void*, size_t);
int sceHttp2GetStatusCode(int, int*);
int sceHttp2ReadData(int, void*, size_t);
}
static int download_file(const char* url, const char* dest){
  int netMemId=-1, sslCtxId=-1, httpCtxId=-1, tmplId=-1, reqId=-1;
  int rc=0, status=-1, len=0;
  static char buf[0x100000]; /* 1 MiB read buffer */
  long long total=0;
  struct timeval t0,t1;
  FILE* f=fopen(dest,"wb"); if(!f) return -1;
  setvbuf(f,nullptr,_IOFBF,1024*1024);
  gettimeofday(&t0,nullptr);
  if(sceNetInit()){rc=-2;goto out;}
  if((netMemId=sceNetPoolCreate("http",1024*1024,0))<0){rc=-3;goto out;}
  if((sslCtxId=sceSslInit(1024*1024))<0){rc=-4;goto out;}
  if((httpCtxId=sceHttp2Init(netMemId,sslCtxId,4*1024*1024,1))<0){rc=-5;goto out;}
  if((tmplId=sceHttp2CreateTemplate(httpCtxId,"strata/1.0",3,1))<0){rc=-6;goto out;}
  if((reqId=sceHttp2CreateRequestWithURL(tmplId,"GET",url,0))<0){rc=-7;goto out;}
  if(sceHttp2SendRequest(reqId,nullptr,0)){rc=-8;goto out;}
  if(sceHttp2GetStatusCode(reqId,&status)){rc=-9;goto out;}
  if(status!=200){rc=status;goto out;}
  while((len=sceHttp2ReadData(reqId,buf,sizeof(buf)))>0){ fwrite(buf,1,(size_t)len,f); total+=len; }
  if(len<0) rc=-10;
  gettimeofday(&t1,nullptr);
  { double dt=(t1.tv_sec-t0.tv_sec)+(t1.tv_usec-t0.tv_usec)/1e6;
    fprintf(logfile,"download %lld bytes in %.2fs = %.1f MB/s\n", total, dt, dt>0? total/dt/1e6 : 0.0); }
out:
  fclose(f);
  if(reqId!=-1) sceHttp2DeleteRequest(reqId);
  if(tmplId!=-1) sceHttp2DeleteTemplate(tmplId);
  if(httpCtxId!=-1) sceHttp2Term(httpCtxId);
  if(sslCtxId!=-1) sceSslTerm(sslCtxId);
  if(netMemId!=-1) sceNetPoolDestroy(netMemId);
  return rc;
}
extern "C" int sceSystemServiceLoadExec(const char *, const char *const *);
extern "C" void catchReturnFromMain(int status) {
 if(logfile) fclose(logfile);
 sceSystemServiceLoadExec("exit", nullptr);
 _exit(status);
}
int main(){
 logfile=fopen("/data/strata/gpu.log","w"); if(!logfile)return 1;
 setbuf(logfile,nullptr);fprintf(logfile,"Strata GPU test 0.2.3 G4 start\n");
 if(access("/data/strata/qwen3b.strata",F_OK)!=0){
  fprintf(logfile,"downloading qwen3b.strata...\n");
  int drc=download_file("http://192.168.0.137:8001/qwen3b.strata","/data/strata/qwen3b.strata");
  fprintf(logfile,"download rc=%d\n",drc);
  if(drc!=0) return 3;
 }
 const char* args[]={"probe","/data/strata/qwen3b.strata","/app0/q.spv"};
 try{int rc=bench(3,args);fprintf(logfile,"status %d\\n",rc);return rc;}
 catch(const std::exception& e){fprintf(logfile,"error %s\\n",e.what());return 2;}
}
#endif
