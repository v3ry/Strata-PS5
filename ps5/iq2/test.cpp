#include "../runtime.hpp"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include <strata/quant/strata-quant-common.h>
#include <cmath>
#include <cstring>
#include <fstream>
using U = uint32_t;
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::string base = "../engine/tests/data/clean_p2/format-vectors/iq2_s";
  std::ifstream packed(base+".bin",std::ios::binary), golden(base+".expected.txt");
  constexpr U grid=82, input=grid+2048, dst=input+1024;
  Arena a(dst+4);
  static_assert(sizeof(iq2s_grid)==8192);
  memcpy(a.data+grid,iq2s_grid,sizeof(iq2s_grid));
  if (!packed.read(reinterpret_cast<char*>(a.data),328)) return 1;
  float ref[1024];
  for (auto &v : ref) if (!(golden>>v)) return 1;
  struct Params { U weights, table, x, out, blocks; };
  auto dot=[&](U blocks){
    a.run(std::string(argv[1])+"/iq2.comp.spv",Params{0,grid,input,dst,blocks},4/blocks);
  };
  for (U i=0;i<256;i++) {
    std::fill_n(a.data+input,256,0.f);
    a.data[input+i]=1;
    dot(1);
    for (U row=0;row<4;row++)
      if (a.data[dst+row]!=ref[256*row+i]) throw std::runtime_error("IQ2_S basis");
  }
  for (U i=0;i<1024;i++) a.data[input+i]=std::sin(float(i));
  for (U blocks : {1,2,4}) {
    dot(blocks);
    U width=256*blocks;
    for (U row=0;row<4/blocks;row++) {
      double expected=0, norm=0;
      for (U i=0;i<width;i++) {
        double term=double(ref[row*width+i])*a.data[input+i];
        expected+=term; norm+=std::abs(term);
      }
      if (!(std::abs(expected-a.data[dst+row])<=1e-6*norm))
        throw std::runtime_error("IQ2_S dot");
    }
  }
  std::cout << "IQ2_S: 1024 exact basis weights; 1/2/4-block GEMV OK\n";
}
