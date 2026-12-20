#pragma once
// Include after decode.cpp and the standard headers, inside the local namespace.
// ---- vocabulary -----------------------------------------------------------
struct Vocab {
  std::vector<uint32_t> offs;
  std::string body;
  bool load(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
      return false;
    char magic[4];
    uint32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && !std::memcmp(magic, "VOC1", 4) &&
              std::fread(&n, 4, 1, f) == 1 && n == V;
    if (ok) {
      offs.resize(size_t(n) + 1);
      ok = std::fread(offs.data(), 4, n + 1, f) == size_t(n) + 1 && offs[n] < (64u << 20) &&
           offs[0] == 0 && std::is_sorted(offs.begin(), offs.end());
    }
    if (ok) {
      body.resize(offs[n]);
      ok = std::fread(&body[0], 1, body.size(), f) == body.size();
    }
    std::fclose(f);
    return ok;
  }
  std::string piece(size_t id) const {
    if (id + 1 >= offs.size() || offs[id] > offs[id + 1])
      return "";
    return body.substr(offs[id], offs[id + 1] - offs[id]);
  }
};

struct Preset {
  std::string label;
  std::vector<uint32_t> ids;
};

std::vector<Preset> load_presets(const std::string &path) {
  std::vector<Preset> out;
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f)
    return out;
  char line[1024];
  while (std::fgets(line, sizeof line, f)) {
    char *tab = std::strchr(line, '\t');
    if (!tab)
      continue;
    *tab = 0;
    Preset p;
    p.label = line;
    for (char *s = tab + 1, *e; *s; s = e) {
      unsigned long v = std::strtoul(s, &e, 10);
      if (e == s || v >= V)
        break;
      p.ids.push_back(uint32_t(v));
    }
    if (!p.ids.empty())
      out.push_back(std::move(p));
  }
  std::fclose(f);
  return out;
}
