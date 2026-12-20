// Strata PS5 homebrew app: on-console text generation with a small Strata
// model, shown on the TV and driven by the DualSense. No web server, no GPU.
//
// Files (see ps5/cpu/app/README.md):
//   /data/strata/base.strata   converted SmolLM2 weights
//   /data/strata/vocab.bin     id -> bytes (gen_assets.py)
//   /data/strata/presets.txt   "label<TAB>ids" lines (gen_assets.py)
//   /data/strata/app.log       diagnostics
//
// Controls: D-pad up/down = choose prompt, Cross = generate, Square = stop,
//           L1/R1 = tokens -/+ 8, Circle = clear output, Options = quit.
#define STRATA_PS5 1  // drop the host CLI main()
#include "../decode.cpp"
#include "font.h"

#include <SDL2/SDL.h>

#include <atomic>
#include <cstdarg>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace {

constexpr const char *DIR = "/data/strata/";
constexpr int SCR_W = 1280, SCR_H = 720;
constexpr uint32_t BG = 0xff12161c, FG = 0xffe6e6e6, DIM = 0xff8a93a0,
                   ACC = 0xff5cc8ff, GOOD = 0xff7ee787, BAD = 0xffff7b72;

FILE *g_log = nullptr;
void logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void logf(const char *fmt, ...) {
  if (!g_log)
    return;
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(g_log, fmt, ap);
  va_end(ap);
  std::fputc('\n', g_log);
  std::fflush(g_log);
}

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
              std::fread(&n, 4, 1, f) == 1 && n > 0 && n <= V;
    if (ok) {
      offs.resize(size_t(n) + 1);
      ok = std::fread(offs.data(), 4, n + 1, f) == size_t(n) + 1 && offs[n] < (64u << 20);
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
      if (e == s)
        break;
      p.ids.push_back(uint32_t(v));
    }
    if (!p.ids.empty())
      out.push_back(std::move(p));
  }
  std::fclose(f);
  return out;
}

// ---- text rendering (embedded atlas, software) ----------------------------
struct Gfx {
  SDL_Renderer *r = nullptr;
  SDL_Texture *atlas = nullptr;

  bool init(SDL_Renderer *rr) {
    r = rr;
    std::vector<uint32_t> px(size_t(FONT_W) * FONT_H);
    for (size_t i = 0; i < px.size(); i++)
      px[i] = (uint32_t(FONT_ALPHA[i]) << 24) | 0x00ffffffu;
    atlas = SDL_CreateTexture(r, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STATIC, FONT_W, FONT_H);
    if (!atlas)
      return false;
    SDL_UpdateTexture(atlas, nullptr, px.data(), FONT_W * 4);
    SDL_SetTextureBlendMode(atlas, SDL_BLENDMODE_BLEND);
    return true;
  }
  void color(uint32_t c) { SDL_SetTextureColorMod(atlas, (c >> 16) & 255, (c >> 8) & 255, c & 255); }
  void glyph(int x, int y, int ch, float s) {
    if (ch < FONT_FIRST || ch > FONT_LAST)
      ch = '?';
    const int i = ch - FONT_FIRST;
    SDL_Rect src{(i % FONT_COLS) * FONT_CW, (i / FONT_COLS) * FONT_CH, FONT_CW, FONT_CH};
    SDL_Rect dst{x, y, int(FONT_CW * s), int(FONT_CH * s)};
    SDL_RenderCopy(r, atlas, &src, &dst);
  }
  void text(int x, int y, const std::string &t, uint32_t c, float s = 0.7f) {
    color(c);
    const int adv = int(FONT_CW * s);
    for (char ch : t) {
      glyph(x, y, (unsigned char)ch, s);
      x += adv;
    }
  }
  void fill(int x, int y, int w, int h, uint32_t c) {
    SDL_SetRenderDrawColor(r, (c >> 16) & 255, (c >> 8) & 255, c & 255, 255);
    SDL_Rect rc{x, y, w, h};
    SDL_RenderFillRect(r, &rc);
  }
};

// Word-wrap `s` to `cols` columns (hard-wraps long words, honours '\n').
std::vector<std::string> wrap(const std::string &s, size_t cols) {
  std::vector<std::string> lines(1);
  for (char ch : s) {
    if (ch == '\n') {
      lines.emplace_back();
      continue;
    }
    if (ch == '\t')
      ch = ' ';
    if (lines.back().size() >= cols) {
      const size_t sp = lines.back().rfind(' ');
      if (sp != std::string::npos && sp > cols / 2) {
        std::string rest = lines.back().substr(sp + 1);
        lines.back().resize(sp);
        lines.push_back(rest);
      } else {
        lines.emplace_back();
      }
    }
    lines.back().push_back(ch);
  }
  return lines;
}

// Keep only printable ASCII; map common UTF-8 punctuation, drop the rest.
std::string to_ascii(const std::string &s) {
  std::string o;
  for (size_t i = 0; i < s.size(); i++) {
    const unsigned char c = s[i];
    if (c == '\n' || (c >= 32 && c < 127))
      o.push_back(char(c));
    else if (c == 0xe2 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80) {
      const unsigned char d = s[i + 2];
      o.push_back(d == 0x98 || d == 0x99 ? '\'' : d == 0x9c || d == 0x9d ? '"' : '-');
      i += 2;
    } else if (c >= 0xc0) {
      o.push_back('?');
      while (i + 1 < s.size() && ((unsigned char)s[i + 1] & 0xc0) == 0x80)
        i++;
    }
  }
  return o;
}

// ---- generation worker ------------------------------------------------------
struct Shared {
  std::mutex m;
  std::string text;     // generated text so far
  size_t tokens = 0;
  double secs = 0;
  std::string status = "loading model...";
  std::atomic<bool> ready{false}, busy{false}, stop{false}, fail{false};
};

}  // namespace

int main() {
  g_log = std::fopen("/data/strata/app.log", "w");
  logf("strata app start");
  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_JOYSTICK | SDL_INIT_GAMECONTROLLER) != 0) {
    logf("SDL_Init failed: %s", SDL_GetError());
    return 1;
  }
  SDL_Window *win = SDL_CreateWindow("Strata", 0, 0, SCR_W, SCR_H, SDL_WINDOW_FULLSCREEN);
  SDL_Renderer *ren = win ? SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE) : nullptr;
  if (!ren) {
    logf("window/renderer failed: %s", SDL_GetError());
    return 1;
  }
  int rw = SCR_W, rh = SCR_H;
  SDL_GetRendererOutputSize(ren, &rw, &rh);
  SDL_RenderSetLogicalSize(ren, SCR_W, SCR_H);
  logf("renderer %dx%d", rw, rh);
  Gfx g;
  if (!g.init(ren)) {
    logf("atlas failed: %s", SDL_GetError());
    return 1;
  }

  Vocab vocab;
  const bool vocab_ok = vocab.load(std::string(DIR) + "vocab.bin");
  std::vector<Preset> presets = load_presets(std::string(DIR) + "presets.txt");
  logf("vocab=%d presets=%zu", int(vocab_ok), presets.size());

  Shared sh;
  std::unique_ptr<StrataEngine> engine;
  std::thread loader([&] {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      engine = std::make_unique<StrataEngine>((std::string(DIR) + "base.strata").c_str());
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard<std::mutex> lk(sh.m);
      sh.status = "model loaded in " + std::to_string(s).substr(0, 4) + "s - ready";
      logf("model loaded %.2fs", s);
      sh.ready = true;
    } catch (const std::exception &e) {
      std::lock_guard<std::mutex> lk(sh.m);
      sh.status = std::string("load failed: ") + e.what();
      logf("load failed: %s", e.what());
      sh.fail = true;
    }
  });

  std::thread worker;
  auto start_gen = [&](const Preset &p, size_t ntok) {
    if (worker.joinable())
      worker.join();
    {
      std::lock_guard<std::mutex> lk(sh.m);
      sh.text = to_ascii(p.label);
      sh.tokens = 0;
      sh.secs = 0;
      sh.status = "generating...";
    }
    sh.stop = false;
    sh.busy = true;
    worker = std::thread([&, p, ntok] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        engine->generate(p.ids, ntok, [&](size_t id, float) {
          const std::string piece = to_ascii(vocab.piece(id));
          const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::lock_guard<std::mutex> lk(sh.m);
          sh.text += piece;
          sh.tokens++;
          sh.secs = el;
          return !sh.stop.load();
        });
        std::lock_guard<std::mutex> lk(sh.m);
        sh.status = sh.stop ? "stopped" : "done";
      } catch (const std::exception &e) {
        std::lock_guard<std::mutex> lk(sh.m);
        sh.status = std::string("error: ") + e.what();
        logf("generate error: %s", e.what());
      }
      sh.busy = false;
    });
  };

  for (int i = 0; i < SDL_NumJoysticks(); i++)
    if (SDL_IsGameController(i))
      SDL_GameControllerOpen(i);

  size_t sel = 0, ntok = 48;
  bool quit = false;
  while (!quit) {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      if (e.type == SDL_QUIT)
        quit = true;
      if (e.type == SDL_CONTROLLERDEVICEADDED)
        SDL_GameControllerOpen(e.cdevice.which);
      if (e.type != SDL_CONTROLLERBUTTONDOWN)
        continue;
      switch (e.cbutton.button) {
      case SDL_CONTROLLER_BUTTON_DPAD_UP:
        if (sel > 0 && !sh.busy)
          sel--;
        break;
      case SDL_CONTROLLER_BUTTON_DPAD_DOWN:
        if (sel + 1 < presets.size() && !sh.busy)
          sel++;
        break;
      case SDL_CONTROLLER_BUTTON_LEFTSHOULDER:
        ntok = ntok > 8 ? ntok - 8 : 8;
        break;
      case SDL_CONTROLLER_BUTTON_RIGHTSHOULDER:
        ntok = std::min<size_t>(ntok + 8, 192);
        break;
      case SDL_CONTROLLER_BUTTON_A: // Cross
        if (sh.ready && !sh.busy && vocab_ok && sel < presets.size())
          start_gen(presets[sel], ntok);
        break;
      case SDL_CONTROLLER_BUTTON_X: // Square
        sh.stop = true;
        break;
      case SDL_CONTROLLER_BUTTON_B: // Circle
        if (!sh.busy) {
          std::lock_guard<std::mutex> lk(sh.m);
          sh.text.clear();
          sh.tokens = 0;
        }
        break;
      case SDL_CONTROLLER_BUTTON_START:
        quit = true;
        break;
      }
    }

    g.fill(0, 0, SCR_W, SCR_H, BG);
    g.text(32, 20, "STRATA  -  PS5 homebrew (CPU, SmolLM2-135M)", ACC, 0.9f);
    std::string status, text;
    size_t toks;
    double secs;
    {
      std::lock_guard<std::mutex> lk(sh.m);
      status = sh.status;
      text = sh.text;
      toks = sh.tokens;
      secs = sh.secs;
    }
    uint32_t sc = sh.fail ? BAD : (sh.ready ? GOOD : DIM);
    g.text(32, 70, status, sc, 0.65f);
    if (!vocab_ok)
      g.text(32, 100, "vocab.bin missing in /data/strata/", BAD, 0.65f);

    g.text(32, 140, "Prompts", DIM, 0.65f);
    for (size_t i = 0; i < presets.size(); i++) {
      const bool on = i == sel;
      g.text(32, 172 + int(i) * 30, (on ? "> " : "  ") + presets[i].label, on ? FG : DIM, 0.7f);
    }
    char info[128];
    std::snprintf(info, sizeof info, "tokens: %zu/%zu   speed: %.2f tok/s", toks, ntok,
                  secs > 0 ? double(toks) / secs : 0.0);
    g.text(32, 380, info, ACC, 0.65f);

    g.fill(32, 420, SCR_W - 64, 2, DIM);
    const auto lines = wrap(text, (SCR_W - 64) / int(FONT_CW * 0.7f));
    const int maxl = 8;
    const size_t from = lines.size() > size_t(maxl) ? lines.size() - maxl : 0;
    for (size_t i = from; i < lines.size(); i++)
      g.text(32, 436 + int(i - from) * 30, lines[i], FG, 0.7f);

    g.text(32, SCR_H - 36, "Up/Down prompt   X generate   Square stop   L1/R1 tokens   O clear   Options quit", DIM, 0.55f);
    SDL_RenderPresent(ren);
    SDL_Delay(33);
  }

  sh.stop = true;
  if (worker.joinable())
    worker.join();
  loader.join();
  logf("exit");
  SDL_Quit();
  return 0;
}
