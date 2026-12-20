#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
for src in compact/fwht e8p/e8p moe/route moe/swiglu moe/combine; do
    out="$m/${src##*/}.spv"
    glslangValidator -V "ps5/$src.comp" -o "$out"
    spirv-val "$out"
done
${CXX:-c++} -std=c++17 -O2 ${CPPFLAGS:-} -Iengine/include -ffunction-sections -Wl,--gc-sections \
    ps5/compact/probe.cpp engine/src/q4lite/q4_file.cpp engine/src/artifact/strata_reader.cpp \
    -l:libzstd.so.1 -l:libvulkan.so.1 -o "$m/probe"
if [ "${1:-}" = --build-only ]; then exit 0; fi
python3 -B ps5/compact/test.py "$m/probe" "$m"
