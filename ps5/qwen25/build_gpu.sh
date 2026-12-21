#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sdk=${PS5_PAYLOAD_SDK:?}; vulkan=${PS5_VULKAN:?};  out=${1:?absolute output directory}
native="$vulkan/tooling/native"; tool="$vulkan/build/runtime-shim/ps5-native-tool"
app="$out/STRT00003"
mkdir -p "$app/sce_sys" "$app/sce_module"
cc() { PS5_PAYLOAD_SDK="$sdk" sh "$vulkan/tooling/prospero-clang18" "$@"; }
cc -std=c++20 -O2 -fno-exceptions -fno-rtti -c "$native/app_crt.cpp" -o "$out/crt.o"
root=$vulkan; sdk_root=$sdk; work=$out; archive=${RADV_ARCHIVE:?}; module_sdk=0x02000009; companion_sdk=0x08050001; mkdir -p "$work/obj" "$work/stubs"; cp "$out/crt.o" "$work/obj/app_crt.o"; glslangValidator -V q4.comp -o "$app/q.spv"; cc -std=c++17 -fexceptions -fcxx-exceptions -frtti -O2 -I"$TMPDIR/vkdep/usr/include" -DSTRATA_NATIVE_GPU -c probe.cpp -o "$work/obj/radv_smoke.o"
# AGC comes from system modules; these host-link stubs only name the imports.
stub() {
    local library=$1 source=$2
    cc -std=c11 -O2 -fPIC -c "$root/$source" -o "$work/obj/${library}_stub.o"
    "$sdk_root/bin/prospero-lld" --shared -soname "${library}.prx" \
        -o "$work/stubs/${library}.so" "$work/obj/${library}_stub.o"
}
stub libSceAgc vendor/ps5/sdk/stubs/agc_canary_link_stub.c
stub libSceAgcDriver vendor/ps5/sdk/stubs/agc_driver_canary_link_stub.c

# shellcheck source=tools/radv-link.sh
source "$root/tools/radv-link.sh"
radv_link_recipe "$root" "$sdk_root" "$archive" || exit 2
link_pie(){
"$sdk_root/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" \
    --version-script "$native/app-symbols.map" --exclude-libs=ALL \
    "$@" -e _start -o "$work/llvm-pie.elf" \
    "$work/obj/app_crt.o"  "$work/obj/radv_smoke.o" \
    "$work/stubs/libSceAgc.so" "$work/stubs/libSceAgcDriver.so" \
    "${radv_link_inputs[@]}" \
    --as-needed "$sdk_root"/target/lib/*.so
 }
link_pie
nm -Du "$work/llvm-pie.elf" | awk '$1=="w"{print ".weak "$2; print ".hidden "$2; print ".set "$2",0"}' | as -o "$work/weak.o"
link_pie "$work/weak.o"
"$tool" link --in "$work/llvm-pie.elf" --out "$work/eboot.elf" \
    --stub-dir "$sdk_root/target/lib" --stub "$work/stubs/libSceAgc.so" \
    --stub "$work/stubs/libSceAgcDriver.so" --module-sdk "$module_sdk" \
    --companion-sdk "$companion_sdk" --file-name eboot.elf
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
"$tool" self --inspect --file "$app/eboot.bin" >/dev/null
(cd "$vulkan/runtime" && sha256sum --check --strict --quiet libc.prx.sha256)
cp "$vulkan/runtime/libc.prx" "$app/sce_module/libc.prx"
python3 package_gpu.py "$app"
