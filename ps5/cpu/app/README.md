# Strata PS5 homebrew app (SmolLM2, CPU, SDL2)

On-console text generation with a converted Strata model, shown on the TV and
driven by the DualSense. No web server, no GPU, no llama.cpp.

Status: builds; first console launch failed at SDL init (video direct memory
`EAGAIN`, see app.log). Not yet verified on screen.

## Build (host)
1. `gen_assets.py tokenizer.json DejaVuSansMono.ttf OUT` -> `font.h` (copy here),
   `vocab.bin`, `presets.txt` (copy to `/data/strata/`).
2. SDL: https://github.com/ps5-payload-dev/SDL (branch `release-2.30.x-ps5`, zlib),
   configured with `prospero-cmake -DSDL_AUDIO=OFF -DSDL_HAPTIC=OFF -DSDL_SENSOR=OFF
   -DSDL_OPENGL=OFF -DSDL_OPENGLES=OFF -DSDL_VULKAN=OFF -DSDL_SHARED=OFF -DSDL_STATIC=ON`
   (libsamplerate is not in the SDK, so audio stays off).
3. `PS5_PAYLOAD_SDK=... SDL_PS5=<SDL>/build-ps5 sh build_app.sh strata_app.elf`

## Console files
`/data/strata/{base.strata,vocab.bin,presets.txt}`; log in `/data/strata/app.log`.

## Controls
Up/Down prompt, Cross generate, Square stop, L1/R1 tokens -/+8, Circle clear, Options quit.
