#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
glslangValidator -V ps5/e8p/e8p.comp -o "$m/e8p.spv"
spirv-val "$m/e8p.spv"
${CXX:-c++} -std=c++17 -O2 ${CPPFLAGS:-} -Iengine/include ps5/e8p/probe.cpp engine/src/artifact/strata_reader.cpp -l:libzstd.so.1 -l:libvulkan.so.1 -o "$m/probe"
if [ "${1:-}" = --build-only ]; then exit 0; fi
python3 -B ps5/e8p/test.py "$m/probe" "$m/e8p.spv"
