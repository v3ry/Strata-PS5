#include "../attention/attention.hpp"
#include <strata/artifact/strata_reader.hpp>
#include <algorithm>
#include <cstring>
using U = uint32_t;
constexpr U D=576, H=1536, V=49152, N=30, C=128, QKV=D+384;
constexpr U embedding=D*V, stride=2*D+D*(QKV+D+3*H);
struct Norm { U d,x,w,y; float eps; };
struct Mat { U x,w,y,ids,cols,rows,k,experts,separate; };
struct Add { U x,y,z,d; };
struct Swi { U x,y,h; };
int main(int argc,char **argv) try {
  if(argc<5) throw std::invalid_argument("decode SPV_DIR FILE COUNT TOKEN...");
  std::string dir=argv[1],err,arch;
  strata::artifact::StrataFileReader file;
  if(!file.open(argv[2],err)) throw std::runtime_error(err);
  auto sec=file.header().sections[1];
  std::vector<float> weights(embedding+D+N*stride);
  if(!file.manifest_top_string("arch",arch)||arch!="ps5_smol2_f32_v1" ||
     sec.byte_length!=weights.size()*4) throw std::runtime_error("unsupported dense profile");
  if(!file.read_at(sec.file_offset,weights.data(),sec.byte_length,err)) throw std::runtime_error(err);
  auto number=[](std::string s)->U {
    size_t i=0; auto v=std::stoul(s,&i);
    if(i!=s.size() || v>=V) throw std::invalid_argument("out of range");
    return U(v);
  };
  U count=number(argv[3]);
  std::vector<U> ids;
  for(int i=4;i<argc;i++) ids.push_back(number(argv[i]));
  if(!count || ids.size()+count-1>C) throw std::length_error("context");
  // Reuse one projection slot. Only the KV prefix persists per layer.
  constexpr U x=0,tmp=D,gu=tmp+D,act=gu+2*H,logits=act+H;
  U end=logits+V;
  std::vector<strata::ps5::Attention> layers;
  for(U i=0;i<N;i++) {
    layers.emplace_back(64,9,3,64,C,100000.f,end);
    end=layers.back().words();
  }
  Arena a(end+embedding);
  const float *w=nullptr;
  auto stage=[&](U n){ std::copy_n(w,n,a.data+end); w+=n; };
  auto norm=[&](){ stage(D); a.run(dir+"/norm.spv",Norm{D,x,end,tmp,1e-5f},1); };
  auto mat=[&](U src,U dst,U in,U out){
    stage(in*out);
    a.run(dir+"/project.comp.spv",Mat{src,end,dst,0,in,out,0,0,0},out);
  };
  auto residual=[&](){ a.run(dir+"/add.comp.spv",Add{x,tmp,x,D},D/64); };
  for(size_t pos=0;pos<ids.size();pos++) {
    std::copy_n(weights.data()+ids[pos]*D,D,a.data+x);
    w=weights.data()+embedding+D;
    for(auto &layer:layers) {
      norm(); mat(tmp,layer.input(),D,QKV);
      layer.step(a,dir);
      mat(layer.output(),tmp,D,D); residual();
      norm(); mat(tmp,gu,D,2*H);
      a.run(dir+"/swiglu.comp.spv",Swi{gu,act,H},H/64);
      mat(act,tmp,H,D); residual();
    }
    if(pos+1<ids.size()) continue;
    w=weights.data()+embedding; norm();
    w=weights.data(); mat(tmp,logits,D,V);
    auto first=a.data+logits;
    if(!std::all_of(first,first+V,[](float v){return std::isfinite(v);}))
      throw std::runtime_error("nonfinite logits");
    U id=std::max_element(first,first+V)-first;
    std::cout<<"token "<<id<<" logit "<<first[id]<<std::endl;
    if(!id || !--count) break;
    ids.push_back(id);
  }
  return 0;
} catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
