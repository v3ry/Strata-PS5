#pragma once
#include <strata/artifact/strata_reader.hpp>
#include <stdexcept>

namespace strata::ps5 {
// Directory order is physical rank, not router id. No implicit codec conversion.
class Experts {
  artifact::StrataFileReader file;
public:
  explicit Experts(const std::string &path) {
    std::string err;
    if (!file.open(path, err)) throw std::runtime_error(err);
    if (file.is_vision_shard() || entries().empty())
      throw std::runtime_error("expected an MoE artifact");
    const auto length = file.header().sections[4].byte_length;
    for (const auto &e : entries()) {
      if (!e.body_bytes || e.body_offset > length || e.body_bytes > length - e.body_offset ||
          e.dn_offset > e.body_bytes)
        throw std::runtime_error("invalid expert range");
    }
  }
  const std::vector<artifact::StrataExpertEntry> &entries() const {
    return file.expert_directory();
  }
  void trunk(uint64_t offset, void *dst, size_t bytes) const {
    auto s = file.header().sections[1];
    if (!dst || offset > s.byte_length || bytes > s.byte_length - offset)
      throw std::length_error("trunk span");
    std::string err;
    if (!file.read_at(s.file_offset + offset, dst, bytes, err)) throw std::runtime_error(err);
  }
  void load(size_t rank, void *dst, size_t capacity) const {
    const auto &e = entries().at(rank);
    if (!dst || e.body_bytes > capacity) throw std::length_error("expert slot too small");
    std::string err;
    if (!file.read_at(file.header().sections[4].file_offset + e.body_offset,
                      dst, e.body_bytes, err)) throw std::runtime_error(err);
  }
};
} // namespace strata::ps5
