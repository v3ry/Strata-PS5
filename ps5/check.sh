#!/bin/sh
set -eu
cd "$(dirname "$0")"
b=$(mktemp -d)
trap 'rm -rf "$b"' EXIT
${CXX:-c++} -std=c++17 -O2 -I../engine/include artifact/budget.cpp -o "$b/budget"
python3 artifact/test.py "$b/budget"
${CXX:-c++} -std=c++17 -O2 ${CPPFLAGS:-} -I../engine/include artifact/test.cpp ../engine/src/artifact/strata_reader.cpp -l:libzstd.so.1 -o "$b/experts"
"$b/experts" "$b/test.strata"
glslangValidator -V rms_norm.comp -o "$b/norm.spv"
spirv-val "$b/norm.spv"
# Compile the original Strata double oracle, without the CUDA harness.
awk '/^double mul_add_plain\(/ || /^void ref_rms_norm\(/ {emit=1} emit {print} /^}/ {emit=0}' ../engine/src/kernels/qsa_parity.cpp > "$b/oracle.hpp"
${CXX:-c++} -std=c++17 -O2 -I"$b" ${CPPFLAGS:-} parity.cpp -o "$b/check" -l:libvulkan.so.1
"$b/check" "$b/norm.spv"
awk '/^constexpr double RENORM_CLAMP/ {print} /^void reference\(/ {emit=1} emit {print} /^}/ {emit=0}' ../engine/src/kernels/router_top10_parity.cpp > "$b/router_ref.hpp"
awk '/^void ref_step\(/ || /^void ref_conv\(/ {emit=1} emit {print} /^}/ {emit=0}' ../engine/src/kernels/gdn_parity.cpp > "$b/gdn_ref.hpp"
awk '/auto act_val =/ {emit=1} /strata::kernels::s2_gemv_q8\(/ {emit=0} emit {print}' ../engine/src/kernels/s2_gemv_q8_parity.cpp > "$b/s2_ref.inc"
awk '/^void ref_rope_neox\(/ {emit=1} emit {print} /^}/ {emit=0}' ../engine/src/kernels/qsa_parity.cpp > "$b/rope_ref.hpp"
for suite in attention s2 iq2 moe gdn layer; do
    for src in "$suite"/*.comp; do
        out="$b/${src##*/}.spv"
        glslangValidator -V "$src" -o "$out"
        spirv-val "$out"
    done
    ${CXX:-c++} -std=c++17 -O2 -I"$b" -I../engine/include ${CPPFLAGS:-} "$suite/test.cpp" -o "$b/$suite" -l:libvulkan.so.1
    "$b/$suite" "$b"
done
# Portable CPU decoder for PS5 (no Vulkan, no zstd): warnings are errors.
${CXX:-c++} -std=c++17 -O2 -Wall -Wextra -Werror cpu/decode.cpp -o "$b/cpu_decode"
python3 cpu/test.py "$b/cpu_decode"
sh dense/build.sh "$b/dense"
sh e8p/check.sh --build-only
sh compact/check.sh --build-only
