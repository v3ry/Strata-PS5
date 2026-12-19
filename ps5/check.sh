#!/bin/sh
set -eu
cd "$(dirname "$0")"
b=$(mktemp -d)
trap 'rm -rf "$b"' EXIT
glslangValidator -V rms_norm.comp -o "$b/norm.spv"
spirv-val "$b/norm.spv"
# Compile the original Strata double oracle, without the CUDA harness.
awk '/^double mul_add_plain\(/ || /^void ref_rms_norm\(/ {emit=1} emit {print} /^}/ {emit=0}' ../engine/src/kernels/qsa_parity.cpp > "$b/oracle.hpp"
${CXX:-c++} -std=c++17 -O2 -I"$b" ${CPPFLAGS:-} parity.cpp -o "$b/check" -l:libvulkan.so.1
"$b/check" "$b/norm.spv"
