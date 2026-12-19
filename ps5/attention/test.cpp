#include "attention.hpp"
#include "rope_ref.hpp"
#include <random>
#include <numeric>
using namespace strata::ps5;
using Vec=std::vector<double>;
void check(std::string dir,int d,int nq,int nk,int rot,int count) {
  Attention att(d,nq,nk,rot,count,10000,7);
  Arena a(att.words());
  auto in=a.data+att.input(), out=a.data+att.output();
  std::mt19937 rng(31);
  std::vector<Vec> keys, values;
  double worst=0;
  for(int t=0;t<count;t++) {
    for(int j=0;j<(nq+2*nk)*d;j++) in[j]=std::uniform_real_distribution<float>(-1,1)(rng);
    if(t==1) std::fill_n(in,(nq+nk)*d,12.f); // scores large enough to overflow naive exp
    att.step(a,dir);
    auto rotate=[&](int h) {
      Vec v(in+h*d,in+(h+1)*d);
      ref_rope_neox(v,t,rot,10000);
      return v;
    };
    for(int h=0;h<nk;h++) {
      keys.push_back(rotate(nq+h));
      auto v=in+(nq+nk+h)*d;
      values.emplace_back(v,v+d);
    }
    for(int h=0;h<nq;h++) {
      auto q=rotate(h);
      int kv=h/(nq/nk);
      Vec scores;
      for(int i=0;i<=t;i++) scores.push_back(std::inner_product(q.begin(),q.end(),keys[i*nk+kv].begin(),0.)/std::sqrt(d));
      double peak=*std::max_element(scores.begin(),scores.end()), total=0;
      Vec ref(d);
      for(int i=0;i<=t;i++) {
        double w=std::exp(scores[i]-peak);
        total+=w;
        for(int j=0;j<d;j++) ref[j]+=w*values[i*nk+kv][j];
      }
      for(int j=0;j<d;j++) {
        double e=std::abs(ref[j]/total-out[h*d+j]);
        if(!(e<5e-5)) throw std::runtime_error("attention mismatch: "+std::to_string(e));
        worst=std::max(worst,e);
      }
    }
  }
  try { att.step(a,dir); return void(throw std::runtime_error("context overrun")); }
  catch(const std::length_error &) {}
  att.reset();
  std::fill_n(in,(nq+2*nk)*d,0.f);
  att.step(a,dir);
  for(int j=0;j<nq*d;j++) if(out[j]!=0) throw std::runtime_error("stale KV");
  std::cout<<"GQA d="<<d<<" rot="<<rot<<" steps="<<count<<" max_abs="<<worst<<'\n';
}
int main(int argc,char **argv) {
  if(argc!=2) return 2;
  check(argv[1],13,6,2,8,33);
  check(argv[1],128,8,2,64,17);
  check(argv[1],256,4,1,256,12);
  check(argv[1],64,2,2,0,9);
}
