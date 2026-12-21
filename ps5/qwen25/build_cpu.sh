#!/usr/bin/env bash
# Build the CPU twin benchmark (bench_cpu_ps5.cpp) as a RAW ELF payload for
# elfldr, the same way ps5/cpu/build_ps5.sh builds strata.elf. Unlike
# build_gpu.sh this produces a plain PIE ELF (no SELF, no RADV, no Vulkan),
# launched via Prospero Manager POST /api/payloads/launch.
#
# Toolchain env (same llvm-18 install as build_gpu.sh):
#   R=/home/hermes/.hermes/cache/scratch/llvm18/root/usr/lib/llvm-18
#   P=/home/hermes/.hermes/cache/scratch/llvm18/root
#   export LD_LIBRARY_PATH="$R/lib:$P/usr/lib/x86_64-linux-gnu"
#   export PATH="$R/bin:$HOME/.local/bin:$PATH"
#   export LLVM_CONFIG="$R/bin/llvm-config"
#   export PS5_PAYLOAD_SDK=/home/hermes/.hermes/cache/scratch/nativesdk
#   export PS5_CLANG="$R/bin/clang"
#
# Run with `bash build_cpu.sh <out.elf>` (NEVER `sh`: uses bash builtins).
set -euo pipefail
cd "$(dirname "$0")"
: "${PS5_PAYLOAD_SDK:?set PS5_PAYLOAD_SDK}"
: "${PS5_CLANG:?set PS5_CLANG to the clang executable}"
out=${1:?absolute output ELF path}
sdk="$PS5_PAYLOAD_SDK"
bindir="$(dirname "$PS5_CLANG")"
cxx="$bindir/clang++"

# Replay of the SDK's (broken) prospero-clang++ wrapper: -target, sysroot,
# C++ runtime and kernel link lines, using the real clang++ instead.
"$cxx" \
  -std=c++17 -O2 -mavx2 -mfma \
  -target x86_64-sie-ps5 \
  -fvisibility-nodllstorageclass=default \
  -isysroot "$sdk" \
  -stdlib++-isystem "$sdk/target/include/c++/v1" \
  -L "$sdk/target/lib" -L "$sdk/target/user/homebrew/lib" \
  -fno-stack-protector -fno-plt -femulated-tls \
  -fdenormal-fp-math=ieee -frtti -fexceptions \
  -lunwind -lc++abi -lc++ -lc \
  bench_cpu_ps5.cpp -o "$out" \
  --sysroot "$sdk" \
  "$sdk/target/lib/crt1.o" -lkernel_web -lSceLibcInternal -lSceNet
echo "built $out"
