#include "experts.hpp"
#include <zstd.h>
#include <fstream>
#include <iostream>
using namespace strata::artifact;
using strata::ps5::Experts;

template<class F> void reject(F f) {
  try { f(); } catch (const std::exception &) { return; }
  throw std::runtime_error("invalid input accepted");
}
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  for (size_t p : {4096, 16384}) {
    std::vector<uint8_t> buf(5*p);
    memcpy(buf.data(), "STRATA\0\1\1\0\0\0\1\0\6\0", 16);
    StrataSectionEntry sec[6]{};
    for (unsigned i=0;i<6;i++) sec[i].section_id=i;
    const char manifest[] = R"({"arch":"test"})";
    size_t n = ZSTD_compress(buf.data()+p,p,manifest,sizeof(manifest)-1,1);
    if (ZSTD_isError(n)) return 1;
    sec[0].file_offset=p; sec[0].byte_length=n;
    sec[1].file_offset=2*p; sec[1].byte_length=p;
    sec[3].file_offset=3*p; sec[3].byte_length=p==4096?64:p;
    sec[4].file_offset=4*p; sec[4].byte_length=p;
    memcpy(buf.data()+(p==4096?16:32),sec,sizeof(sec));
    StrataExpertEntry e[2]{};
    e[0].expert_id=1; e[0].body_bytes=e[1].body_bytes=8;
    e[1].body_offset=p-8;
    memcpy(buf.data()+5*p-8,"abcdefgh",8);
    auto save=[&] {
      memcpy(buf.data()+3*p,e,sizeof(e));
      std::ofstream(argv[1],std::ios::binary).write((char*)buf.data(),buf.size());
    };
    save();
    {
      Experts src(argv[1]);
      char out[9]{};
      src.load(1,out,8);
      if (src.entries().size()!=2 || strcmp(out,"abcdefgh")) return 1;
      reject([&]{src.load(1,out,7);});
      reject([&]{src.load(2,out,8);});
    }
    for (uint64_t bad : {uint64_t(p-7),UINT64_MAX}) {
      e[1].body_offset=bad; save(); reject([&]{Experts src(argv[1]);});
    }
    e[1].body_offset=p-8; buf[p]=0; save(); reject([&]{Experts src(argv[1]);});
  }
  std::cout << "Native expert reads: 4K/16K, Zstd, slot and section bounds OK\n";
}
