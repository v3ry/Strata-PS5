#include "../runtime.hpp"
#include "../artifact/experts.hpp"
#include <cmath>
using U=uint32_t;
int main(int argc,char **argv) try {
  if(argc!=4) return 2;
  strata::ps5::Experts experts(argv[1]);
  auto e=experts.entries().at(0);
  if(e.gu_code_id!=7 || e.dn_code_id!=7 || e.body_bytes!=868352 || e.dn_offset!=574464)
    throw std::runtime_error("unexpected expert layout");
  constexpr U table=2048, dst=table+512, bank=dst+2048;
  Arena a(bank+e.body_bytes/4);
  experts.trunk(0,a.data+table,2048);
  experts.load(0,a.data+bank,e.body_bytes);
  std::ofstream out(argv[3],std::ios::binary);
  for(U i=0;i<2048;i++) a.data[i]=(int(i%101)-50)/64.f;
  struct Args { U src,weights,grid,y,blocks,code,stride; };
  for(bool down : {false,true}) {
    U rows=down?2048:1024;
    a.run(argv[2],Args{0,bank+(down?e.dn_offset/4:256),table,dst,down?2u:8u,7u,70u},rows);
    out.write(reinterpret_cast<char*>(a.data+dst),rows*4);
  }
  out.close();
  return out?0:1;
} catch(const std::exception &e) {std::cerr<<e.what()<<'\n'; return 1;}
