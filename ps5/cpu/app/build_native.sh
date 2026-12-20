#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sdk=${PS5_PAYLOAD_SDK:?}; vulkan=${PS5_VULKAN:?}; sdl=${SDL_PS5:?}; out=${1:?absolute output directory}
native="$vulkan/tooling/native"; tool="$vulkan/build/runtime-shim/ps5-native-tool"
app="$out/STRT00002"
mkdir -p "$app/sce_sys" "$app/sce_module"
cc() { PS5_PAYLOAD_SDK="$sdk" sh "$vulkan/tooling/prospero-clang18" "$@"; }
cc -std=c++20 -O2 -fno-exceptions -fno-rtti -c "$native/app_crt.cpp" -o "$out/crt.o"
cc ${STRATA_QWEN:+-DSTRATA_QWEN} -DSTRATA_NATIVE_PAD_ONLY -std=c++17 -fexceptions -fcxx-exceptions -frtti -O3 -mavx2 -mfma -DSTRATA_BITS=${STRATA_BITS:-8} -DSTRATA_THREADS=${STRATA_THREADS:-4} -I"$sdl/../include" -I"$sdl/include" -I"$sdl/include-config-release/SDL2" -c app_main.cpp -o "$out/app.o"
source "$vulkan/tools/radv-link.sh"
cp "$sdl/libSDL2.a" "$out/libSDL2-pad.a"
ar d "$out/libSDL2-pad.a" SDL_ps5keyboard.c.o
radv_link_recipe "$vulkan" "$sdk" "$out/libSDL2-pad.a"
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr --wrap=sceVideoOutOpen "${radv_link_flags[@]}" --version-script "$native/app-symbols.map" --exclude-libs=ALL -e _start -o "$out/pie.elf" "$out/crt.o" "$out/app.o" "${radv_link_inputs[@]}" --as-needed "$sdk"/target/lib/*.so
"$tool" link --in "$out/pie.elf" --out "$out/eboot.elf" --stub-dir "$sdk/target/lib" --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
"$tool" self --inspect --file "$app/eboot.bin" >/dev/null
(cd "$vulkan/runtime" && sha256sum --check --strict --quiet libc.prx.sha256)
cp "$vulkan/runtime/libc.prx" "$app/sce_module/libc.prx"
python3 package_native.py "$app"