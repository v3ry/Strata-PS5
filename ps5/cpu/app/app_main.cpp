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
#ifdef STRATA_NATIVE_PAD_ONLY
#include <SDL2/SDL.h>
struct SDL_VideoDevice;
extern "C" SDL_bool PS5_HasScreenKeyboardSupport(SDL_VideoDevice *) { return SDL_FALSE; }
extern "C" SDL_bool PS5_IsScreenKeyboardShown(SDL_VideoDevice *, SDL_Window *) { return SDL_FALSE; }
extern "C" void PS5_HideScreenKeyboard(SDL_VideoDevice *, SDL_Window *) {}
extern "C" void PS5_ShowScreenKeyboard(SDL_VideoDevice *, SDL_Window *) {}
// Native title uses DualSense only. Keep SDL's optional PS5 keyboard
// object out of the static link, including event pumping and teardown.
extern "C" int PS5_Keyboard_Init(void) { return 0; }
extern "C" int PS5_Keyboard_Open(void) { return 0; }
extern "C" int PS5_Keyboard_PumpEvents(void) { return 0; }
extern "C" int PS5_Keyboard_Close(void) { return 0; }
#endif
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

#ifdef STRATA_PREVIEW
constexpr const char *DIR = "./";
#else
constexpr const char *DIR = "/data/strata/";
#endif
constexpr int SCR_W = 1280, SCR_H = 720;
constexpr uint32_t BG = 0xff0d1016, FG = 0xffe6e6e6, DIM = 0xffa4aec0,
                   ACC = 0xff80e2cb, GOOD = 0xff7ee787, BAD = 0xffff7b72;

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

#include "assets.hpp"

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
  std::string status = "Chargement...";
  std::atomic<bool> ready{false}, busy{false}, stop{false}, fail{false};
};

}  // namespace

#ifdef STRATA_NATIVE_PAD_ONLY
#include <unistd.h>
extern "C" int __real_sceVideoOutOpen(int, int, int, void *);
extern "C" int __wrap_sceVideoOutOpen(int user, int bus, int index, void *param) {
  // Retry only the port acquisition, not SDL's other allocations.
  for (int attempt = 0; ; ++attempt) {
    const int rc = __real_sceVideoOutOpen(user, bus, index, param);
    if (attempt == 0 || rc >= 0 || attempt == 20)
      logf("D4: VideoOutOpen attempt=%d rc=0x%08x", attempt + 1, unsigned(rc));
    if (rc >= 0 || attempt == 20) return rc;
    usleep(250000);
  }
}
extern "C" int sceSystemServiceLoadExec(const char *, const char *const *);
extern "C" void catchReturnFromMain(int status) {
  // Ask the native shell to close this title instead of libc exit (SIGSYS).
  sceSystemServiceLoadExec("exit", nullptr);
  _exit(status);
}
#endif

int main() {
  g_log = std::fopen((std::string(DIR) + "native.log").c_str(), "w");
  logf("strata app start");
  logf("D4: SDL hints");
  SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
  logf("D4: video init");
  if (SDL_Init(SDL_INIT_VIDEO) != 0) {
    logf("SDL_Init failed: %s", SDL_GetError());
    return 1;
  }
  logf("D4: video OK, creating window");
  SDL_Window *win = SDL_CreateWindow("Strata", 0, 0, SCR_W, SCR_H, SDL_WINDOW_BORDERLESS);
  logf("D4: window=%d", win != nullptr);
  SDL_Renderer *ren = win ? SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE) : nullptr;
  if (ren) {
    logf("D4: renderer OK, controller init");
    if (SDL_InitSubSystem(SDL_INIT_JOYSTICK | SDL_INIT_GAMECONTROLLER) != 0)
      logf("controller init failed: %s", SDL_GetError());
    else logf("D4: controller init OK");
  }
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

#ifdef STRATA_QWEN
  const char *vf="qwen-vocab.bin", *pf="qwen-presets.txt", *mf="qwen3b.strata";
#else
  const char *vf="vocab.bin", *pf="presets.txt", *mf="base.strata";
#endif
  Vocab vocab;
  const bool vocab_ok = vocab.load(std::string(DIR) + vf);
  std::vector<Preset> presets = load_presets(std::string(DIR) + pf);
  logf("vocab=%d presets=%zu", int(vocab_ok), presets.size());

  Shared sh;
  std::unique_ptr<StrataEngine> engine;
  std::thread loader([&] {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      engine = std::make_unique<StrataEngine>((std::string(DIR) + mf).c_str());
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard<std::mutex> lk(sh.m);
      sh.status = "Pret en " + std::to_string(s).substr(0, 4) + " s";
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
      sh.text.clear();
      sh.tokens = 0;
      sh.secs = 0;
      sh.status = "Generation...";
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
        sh.status = sh.stop ? "Interrompu" : "Termine";
        logf("%zu tokens in %.3fs: %s", sh.tokens, sh.secs, sh.text.c_str());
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
  size_t active = 0, cap = ntok;
#ifdef STRATA_PREVIEW
  bool started = false;
#endif
  unsigned frames = 0;
  logf("controllers: %d; entering event loop", SDL_NumJoysticks());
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
        if (sel + 1 < std::min<size_t>(6, presets.size()) && !sh.busy)
          sel++;
        break;
      case SDL_CONTROLLER_BUTTON_LEFTSHOULDER:
        ntok = ntok > 8 ? ntok - 8 : 8;
        break;
      case SDL_CONTROLLER_BUTTON_RIGHTSHOULDER:
        ntok = std::min<size_t>(ntok + 8, 192);
        break;
      case SDL_CONTROLLER_BUTTON_A: // Cross
        if (sh.ready && !sh.busy && vocab_ok && sel < presets.size()) {
          active = sel;
          cap = ntok;
          start_gen(presets[active], cap);
        }
        break;
      case SDL_CONTROLLER_BUTTON_X: // Square
        sh.stop = true;
        break;
      case SDL_CONTROLLER_BUTTON_B: // Circle
        if (sh.ready && !sh.busy) {
          std::lock_guard<std::mutex> lk(sh.m);
          sh.text.clear();
          sh.tokens = 0;
          sh.secs = 0;
          sh.status = "Pret";
        }
        break;
      case SDL_CONTROLLER_BUTTON_START:
        quit = true;
        break;
      }
    }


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
    const bool busy = sh.busy.load();
    const bool valid = vocab_ok && !presets.empty();
    const bool error = sh.fail || !valid;
    static std::string prevText, prevStatus;
    static size_t prevSel = size_t(-1), prevLimit = 0, prevCount = 0;
    static unsigned prevState = 0;
    static uint32_t lastDraw = 0;
    const unsigned state = unsigned(busy) | unsigned(error)*2 | unsigned(sh.ready.load())*4;
    const uint32_t tick = SDL_GetTicks();
    if (prevSel == sel && prevLimit == ntok && prevCount == toks && prevState == state &&
        prevText == text && prevStatus == status && tick-lastDraw < 1000) {
      SDL_Delay(10);
      continue;
    }
    prevSel=sel; prevLimit=ntok; prevCount=toks; prevState=state;
    prevText=text; prevStatus=status; lastDraw=tick;
    g.fill(0, 0, SCR_W, SCR_H, BG);
    const uint32_t panel = 0xff161c26, line = 0xff303949;
    for (int i = 0; i < 3; ++i) g.fill(48 + 4*(2-i), 40 + i*9, 29, 5, ACC);
    g.text(100, 31, "STRATA", FG, 1.05f);
    g.text(250, 40, " /  Studio local", DIM, .64f);
#ifdef STRATA_PREVIEW
    g.text(840, 41, "APERCU LINUX  /  CPU", DIM, .57f);
#else
    g.text(840, 41, "PLAYSTATION 5  /  CPU", DIM, .57f);
#endif
    g.fill(1090, 48, 9, 9, error ? BAD : sh.ready ? GOOD : DIM);
    g.text(1110, 41, error ? "ERREUR" : busy ? "ACTIF" : sh.ready ? "PRET" : "CHARGEMENT", FG, .56f);
    g.fill(48, 91, 1184, 1, line);
    g.text(48, 115, "SmolLM2", FG, 1.45f);
    char mode[64];
    std::snprintf(mode, sizeof mode,
#ifdef STRATA_QWEN
"v0.2.1 / Qwen 3B / %s / %dT"
#else
"v0.2 / 135M / %s / %dT"
#endif
, STRATA_BITS==32?"FP32":STRATA_BITS==8?"Q8":"Q4", STRATA_THREADS);
    g.text(48, 173, mode, DIM, .63f);
    char rate[48], count[48];
    std::snprintf(rate, sizeof rate, "%.2f tok/s", secs > 0 ? toks / secs : 0.);
    std::snprintf(count, sizeof count, "%zu / %zu", toks, toks || busy ? cap : ntok);
    g.text(612, 125, "DEBIT MOYEN", DIM, .56f);
    g.text(612, 155, toks ? rate : "-- tok/s", ACC, .83f);
    g.text(850, 125, "TOKENS", DIM, .56f);
    g.text(850, 155, count, FG, .83f);
    g.text(1042, 125, "ETAT", DIM, .56f);
    g.text(1042, 155, error ? "Erreur" : status.substr(0, 15), error ? BAD : FG, .7f);
    g.fill(48, 223, 409, 385, panel);
    g.text(70, 241, "AMORCES", DIM, .60f);
    for (size_t i = 0; i < std::min<size_t>(6, presets.size()); ++i) {
      int y = 283 + int(i)*51;
      if (i == sel) {
        g.fill(59, y-5, 387, 44, 0xff203b3d);
        g.fill(59, y-5, 4, 44, ACC);
      }
      g.text(75, y+5, presets[i].label.substr(0,36), i == sel ? ACC : FG, .6f);
    }
    g.fill(473, 223, 759, 385, panel);
    g.text(501, 241, "GENERATION", ACC, .60f);
    g.text(501, 282, !valid ? "Verifier vocab.bin et presets.txt" : sh.fail ? status.substr(0,48) :
           toks ? "Suite du texte" : presets[busy ? active : sel].label.substr(0,48), error ? BAD : FG, .83f);
    g.fill(501, 332, 701, 1, line);
    if (!error && !busy && !toks)
      g.text(501, 365, sh.ready ? "Appuie sur X pour continuer le texte." : status, DIM, .72f);
    const auto lines = wrap(toks ? to_ascii(presets[active].label) + text : text, 53);
    const size_t from = lines.size() > 7 ? lines.size()-7 : 0;
    for (size_t i = from; i < lines.size(); ++i)
      g.text(501, 351 + int(i-from)*32, lines[i], FG, .76f);
    g.fill(473, 605, 759, 3, line);
    if (toks) g.fill(473, 605, int(759*toks/cap), 3, ACC);
    g.text(48, 649, "[X] Generer", ACC, .65f);
    g.text(216, 649, "Haut/Bas  Choisir     Carre  Stop     L1/R1  Limite: " + std::to_string(ntok) +
           "     O  Effacer     Options  Quitter", DIM, .62f);
#ifdef STRATA_PREVIEW
    if (error || (started && !busy && toks)) {
      SDL_Surface *frame = SDL_CreateRGBSurfaceWithFormat(0, SCR_W, SCR_H, 32, SDL_PIXELFORMAT_ARGB8888);
      if (!frame || SDL_RenderReadPixels(ren, nullptr, frame->format->format, frame->pixels, frame->pitch) ||
          SDL_SaveBMP(frame, "preview.bmp")) quit = true;
      SDL_FreeSurface(frame);
      quit = true;
    } else if (sh.ready && !started) {
      started = true;
      start_gen(presets[0], ntok);
    }
#endif
    if (!frames) logf("before first present");
    SDL_ClearError();
    SDL_RenderPresent(ren);
    ++frames;
    if (frames == 1 || frames == 60 || frames == 600)
      logf("present returned: %u, flags=%x, error=%s", frames, SDL_GetWindowFlags(win), SDL_GetError());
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