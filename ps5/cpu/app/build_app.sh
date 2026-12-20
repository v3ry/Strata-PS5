#!/bin/sh
# Build the Strata PS5 homebrew app (SDL2, software renderer).
#
#   PS5_PAYLOAD_SDK=... SDL_PS5=/path/to/SDL/build-ps5 sh ps5/cpu/app/build_app.sh OUT_ELF
# SDL_PS5 is a build dir of https://github.com/ps5-payload-dev/SDL
# (branch release-2.30.x-ps5, zlib license), configured with
# prospero-cmake -DSDL_SHARED=OFF -DSDL_STATIC=ON.
set -eu
out=${1:?usage: build_app.sh OUT_ELF}
here=$(cd "$(dirname "$0")" && pwd)
: "${PS5_PAYLOAD_SDK:?set PS5_PAYLOAD_SDK}" "${SDL_PS5:?set SDL_PS5 to the SDL build dir}"
[ -f "$here/font.h" ] || { echo "font.h missing: run gen_assets.py first" >&2; exit 2; }
src=$(dirname "$SDL_PS5")
prospero-clang++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I"$src/include" -I"$SDL_PS5/include" -I"$SDL_PS5/include-config-release/SDL2" \
  "$here/app_main.cpp" -o "$out" \
  "$SDL_PS5/libSDL2.a" \
  -lSceVideoOut -lScePad -lSceUserService -lSceAudioOut -lSceSystemService -lSceKeyboard -lSceImeDialog
echo "built $out"
