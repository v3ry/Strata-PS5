# Strata PS5 — Vulkan operator tests

Target: standalone inference with the Strata engine, not llama.cpp. No console binary or model execution yet.

Run `sh ps5/check.sh` from the repository root on Linux with a C++17 compiler, libvulkan-dev, glslang-tools, spirv-tools and a Vulkan ICD (Mesa software rendering works). The harness selects the first physical device and requires host-coherent memory. It does not depend on PS5LM.

`rms_norm.comp` ports the FP32 contract in `engine/src/hy4flash_gguf/own/rms_norm.cu`, not its CUDA reduction order. Dispatch one group per row. Binding 0 is a float arena; push constants are column count, source offset, weight offset (UINT32_MAX when absent), destination offset, and epsilon. Offsets count floats. Rows must be contiguous, with disjoint or exactly identical source and destination and separate weights. The caller must enforce positive dimensions, valid bounds and 32-bit indexing.

The host test builds the double reference directly from `engine/src/kernels/qsa_parity.cpp`. Absolute error must not exceed 1e-5. Tests include zero and near-zero rows, non-aligned widths, optional weights and in-place writes. This is not a Qwen model compatibility test. The next integration gate is a quantized projection matching a specific Strata artifact, then a full layer compared against Strata before console testing.
