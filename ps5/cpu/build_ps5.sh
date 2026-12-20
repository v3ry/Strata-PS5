#!/bin/sh
# Build the PS5 payload for the portable CPU decoder.
#
# Requires the PS5 Payload SDK (prospero-clang++) and LLVM 18 or newer with
# llvm-config on PATH. Set PS5_PAYLOAD_SDK to the SDK root. Not run in CI:
# the SDK toolchain is not installed on the CI image.
#
#   PS5_PAYLOAD_SDK=/path/to/ps5-payload-sdk sh ps5/cpu/build_ps5.sh OUT_ELF
set -eu

out=${1:?usage: build_ps5.sh OUT_ELF}
here=$(cd "$(dirname "$0")" && pwd)

if [ -z "${PS5_PAYLOAD_SDK:-}" ] || [ ! -d "$PS5_PAYLOAD_SDK" ]; then
  echo "build_ps5.sh: PS5_PAYLOAD_SDK is not set to an SDK directory" >&2
  exit 2
fi
if ! command -v prospero-clang++ >/dev/null 2>&1; then
  echo "build_ps5.sh: prospero-clang++ not found; add \$PS5_PAYLOAD_SDK/bin to PATH" >&2
  exit 2
fi

prospero-clang++ -std=c++17 -O2 -Wall -Wextra -Werror \
  "$here/ps5_main.cpp" -o "$out"
echo "built $out"
file "$out" 2>/dev/null || true
