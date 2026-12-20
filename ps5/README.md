# Strata PS5 — Vulkan operator tests

Target: standalone inference with the Strata engine, not llama.cpp. No console binary or model execution yet.

Run `sh ps5/check.sh` from the repository root on Linux with a C++17 compiler, libzstd-dev, libvulkan-dev, glslang-tools, spirv-tools and a Vulkan ICD (Mesa software rendering works). The harness selects the first physical device and requires host-coherent memory. It does not depend on PS5LM.

`rms_norm.comp` ports the FP32 contract in `engine/src/hy4flash_gguf/own/rms_norm.cu`, not its CUDA reduction order. Dispatch one group per row. Binding 0 is a float arena; push constants are column count, source offset, weight offset (UINT32_MAX when absent), destination offset, and epsilon. Offsets count floats. Rows must be contiguous, with disjoint or exactly identical source and destination and separate weights. The caller must enforce positive dimensions, valid bounds and 32-bit indexing.

The RMSNorm test builds the double reference directly from `engine/src/kernels/qsa_parity.cpp`. Absolute error must not exceed 1e-5. Tests include zero and near-zero rows, non-aligned widths, optional weights and in-place writes.

## Reproduce the full suite

```sh
sudo apt-get install g++ python3 libzstd-dev libvulkan-dev mesa-vulkan-drivers glslang-tools spirv-tools vulkan-validationlayers
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation sh ps5/check.sh
```

The script builds temporary executables, compiles GLSL to SPIR-V, validates each module and dispatches it. CPU references include functions extracted from the upstream parity sources at build time. Changes to those function signatures may require adjusting `check.sh`. No model download is needed.

| Directory | Coverage | Limit |
|---|---|---|
| `attention` | Partial NeoX rotary, KV append, online causal grouped-query attention, reset and capacity | Dense attention, not sparse QSA; tested separately from the recurrent block |
| `s2` | Packed S2 matrix-vector products with Q8_0 activations, byte comparison against the CPU packer | Groups of 64, finite test inputs; not IQ2_S |
| `iq2` | IQ2_S × FP32 using Strata’s codebook; all 1,024 upstream reference weights via basis vectors, then 1/2/4 blocks per row | Raw 82-byte blocks only, not a full quantized MoE layer |
| `moe` | Top-k routing, SwiGLU, gated shared expert and weighted sum | FP32 experts |
| `gdn` | Four-tap convolution and recurrent updates with grouped and modulo head mapping | One sequence at a time |
| `layer` | Recurrent GDN + MoE decode block with FP32 or S2/Q8 projections, residuals and exact reset replay | Small deterministic weights, not a checkpoint |

The shared Vulkan arena uses host-coherent memory and synchronous dispatches with cached pipelines. This is a correctness harness; its timings do not predict console throughput. A full model needs a weight loader, supported tensor encodings, a multi-layer scheduler with memory partitioning, tokenizer and output sampling. Console builds and on-device parity are still outstanding.

## Expert staging

`artifact/experts.hpp` uses the upstream Zstd manifest and directory reader on trusted files. It validates body ranges against section 4 and reads a physical directory index into a caller-sized slot without loading the entire weight section. The 4/16 KiB tests use synthetic containers. Routing by logical expert ID, codec selection and binding these bodies to the compute pipeline are not implemented yet.

## Native artifact preflight

```sh
c++ -std=c++17 -O2 -Iengine/include ps5/artifact/budget.cpp -o strata-budget
./strata-budget FILE AVAILABLE CONTEXT KV_BYTES_PER_TOKEN STATE SCRATCH RESERVE
```

Supply decimal bytes except for `CONTEXT` (tokens). The tool checks the native 4 or 16 KiB header and section layout using Strata's format definitions. It does not read or authenticate tensor contents. It budgets one resident file copy plus `CONTEXT * KV_BYTES_PER_TOKEN + STATE + SCRATCH + RESERVE`. For uniform FP32 key/value caches use `2 * 4 * head_dim * kv_heads * attention_layers` bytes per token. Count fixed recurrent buffers in `STATE`, temporary allocations in `SCRATCH` and driver headroom in `RESERVE`. Use measured application memory for `AVAILABLE`, not total system RAM. Exit status: 0 within the supplied budget, 1 over budget, 2 invalid input. A fit is not a guarantee of successful allocation or model support.
