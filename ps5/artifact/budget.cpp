// Header-only preflight. Count one resident file image, not separate CPU/GPU copies.
#include <strata/artifact/strata_layout.hpp>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace strata::artifact;
using Size = uint64_t;
Size number(std::string s) {
  Size n;
  auto end = s.data()+s.size();
  auto parsed = std::from_chars(s.data(),end,n);
  if (parsed.ec!=std::errc{} || parsed.ptr!=end)
    throw std::invalid_argument("expected unsigned decimal bytes/count");
  return n;
}
Size add(Size a, Size b) {
  if (a>UINT64_MAX-b) throw std::overflow_error("size overflow");
  return a+b;
}
Size mul(Size a, Size b) {
  if (b && a>UINT64_MAX/b) throw std::overflow_error("product overflow");
  return a*b;
}
int main(int argc,char **argv) try {
  if (argc!=8) throw std::invalid_argument("usage: budget FILE AVAILABLE CONTEXT KV_BYTES_PER_TOKEN STATE SCRATCH RESERVE (bytes)");
  Size available=number(argv[2]), context=number(argv[3]), stride=number(argv[4]);
  Size state=number(argv[5]), scratch=number(argv[6]), reserve=number(argv[7]);
  if (!available || !context) throw std::invalid_argument("empty budget or context");
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  auto length=f.tellg();
  uint8_t frame[STRATA_PAGE_SIZE];
  if (length<0 || !f.seekg(0).read(reinterpret_cast<char*>(frame),sizeof(frame)))
    throw std::runtime_error("missing or short header");
  StrataHeader h;
  std::string err;
  if (!strata_parse_header_frame(frame,sizeof(frame),length,h,err)) throw std::runtime_error(err);
  // The upstream legacy reader may defer truncation errors until section reads.
  auto probe=layout_detail::probe_table(frame,h.section_table_offset,h.page_size,length);
  if (!probe.strict()) throw std::runtime_error(probe.why);
  Size fixed=add(length,add(state,add(scratch,reserve)));
  Size kv=mul(context,stride), total=add(fixed,kv);
  std::cout<<"{\"page_bytes\":"<<h.page_size<<",\"profile\":"<<int(h.profile)
           <<",\"minor\":"<<(h.flags&255)<<",\"section_bytes\":[";
  for (int i=0;i<STRATA_NUM_SECTIONS;i++) std::cout<<(i?",":"")<<h.sections[i].byte_length;
  std::cout<<"],\"file_bytes\":"<<length<<",\"kv_bytes\":"<<kv
           <<",\"fixed_bytes\":"<<fixed<<",\"required_bytes\":"<<total
           <<",\"available_bytes\":"<<available<<",\"deficit_bytes\":"<<(total>available?total-available:0)
           <<",\"max_context_by_memory\":";
  if (!stride) std::cout<<"null";
  else std::cout<<(available>fixed?(available-fixed)/stride:0);
  std::cout<<",\"within_budget\":"<<(total<=available?"true":"false")<<"}\n";
  return total<=available?0:1;
} catch(const std::exception &e) {
  std::cerr<<e.what()<<'\n';
  return 2;
}
