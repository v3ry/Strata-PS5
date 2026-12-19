#pragma once
#include "../runtime.hpp"
#include <cmath>
namespace strata::ps5 {
class Attention {
  using U = uint32_t;
  struct Params {
    U dim, nq, nk, rot, pos, src, q, keys, values, dst;
    float theta;
  } p{};
  U capacity, end;
public:
  Attention(U d, U nq, U nk, U rot, U context, float theta, U base=0)
      : capacity(context) {
    if (!d || d>256 || !nk || !nq || nq%nk || nq>32767 || rot>d || rot%2 ||
        !context || !std::isfinite(theta) || theta<=0)
      throw std::invalid_argument("invalid GQA shape");
    uint64_t cache=uint64_t(context)*nk*d;
    uint64_t words=base+uint64_t(3*nq+2*nk)*d+2*cache;
    if (words>UINT32_MAX) throw std::length_error("KV arena overflow");
    end=U(words);
    U q=base+(nq+2*nk)*d, keys=q+nq*d;
    p={d,nq,nk,rot,0,base,q,keys,keys+U(cache),end-nq*d,theta};
  }
  U words() const { return end; }
  U input() const { return p.src; }
  U output() const { return p.dst; }
  void reset() { p.pos=0; } // stale entries never enter the causal prefix
  void step(Arena &a, const std::string &dir) {
    if (p.pos>=capacity || a.capacity()<end) throw std::length_error("GQA capacity");
    a.run(dir+"/append.comp.spv",p,p.nq+p.nk);
    a.run(dir+"/gqa.comp.spv",p,p.nq);
    ++p.pos;
  }
};
}
