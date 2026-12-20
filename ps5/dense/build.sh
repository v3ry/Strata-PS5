#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
b=${1:?absolute build directory required}
mkdir -p "$b"
for src in rms_norm.comp attention/*.comp moe/project.comp moe/swiglu.comp layer/add.comp; do
  name=${src##*/}
  if [ "$name" = rms_norm.comp ]; then name=norm; fi
  glslangValidator -V "$src" -o "$b/$name.spv"
  spirv-val "$b/$name.spv"
done
${CXX:-c++} -std=c++17 -O2 ${CPPFLAGS:-} -I../engine/include dense/main.cpp ../engine/src/artifact/strata_reader.cpp -l:libzstd.so.1 -l:libvulkan.so.1 -o "$b/decode"
