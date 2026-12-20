#include "moe.hpp"
int main(int argc, char **argv) try {
  if (argc != 6)
    return 2;
  float x[2048];
  if (!std::ifstream(argv[3], std::ios::binary)
           .read(reinterpret_cast<char *>(x), sizeof x))
    return 2;
  strata::ps5::CompactMoE m(argv[1], argv[2]);
  m.step(std::stoi(argv[4]), x);
  std::ofstream out(argv[5], std::ios::binary);
  m.trace(out);
  out.close();
  return out ? 0 : 1;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
