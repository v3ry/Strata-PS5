# Strata PS5 homebrew app (SmolLM2, CPU, SDL2)

On-console text generation with a converted Strata model, shown on the TV and
driven by the DualSense. No web server, no GPU, no llama.cpp.

Status: on PS5, the renderer initialized at 1280x720, six presets were read
and the model loaded in 3.50 s. TV visibility and controller input are separate
checks. Only preset completions are supported, not free-form chat.

## Build (host)
1. `gen_assets.py tokenizer.json DejaVuSansMono.ttf OUT` -> `font.h` (copy here),
   `vocab.bin`, `presets.txt` (copy to `/data/strata/`).
2. SDL: https://github.com/ps5-payload-dev/SDL (branch `release-2.30.x-ps5`, zlib,
   tested at `ee4c47dc0d617b3bc8f35108f9956baf228a1322`). Before building, run
   `git -C /path/to/SDL apply "$PWD/sdl-1080p.patch"` from this directory. This
   sizes the two video buffers rather than reserving 64 MiB. Configure SDL
   with `prospero-cmake -DSDL_AUDIO=OFF -DSDL_HAPTIC=OFF -DSDL_SENSOR=OFF
   -DSDL_OPENGL=OFF -DSDL_OPENGLES=OFF -DSDL_VULKAN=OFF -DSDL_SHARED=OFF -DSDL_STATIC=ON`
   (libsamplerate is not in the SDK, so audio stays off).
3. `PS5_PAYLOAD_SDK=... SDL_PS5=<SDL>/build-ps5 sh build_app.sh strata_ui01.elf`

## Console files
`/data/strata/{base.strata,vocab.bin,presets.txt}`; log in `/data/strata/ui01.log`.

## Controls
Up/Down prompt, Cross generate, Square stop, L1/R1 tokens -/+8, Circle clear, Options quit.

## Linux preview (not console performance)
Build with `g++ -std=c++17 -O2 -Wall -Wextra -Werror -DSTRATA_PREVIEW app_main.cpp -pthread -lSDL2 -o preview`.
Run `SDL_VIDEODRIVER=dummy /path/to/preview` from a directory containing the
three console data files. The renderer writes `preview.bmp` there.
