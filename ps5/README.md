# Strata PS5 — Vulkan inference prototype

Target: standalone inference with the Strata engine, not llama.cpp. Linux host only; no console binary yet.

## Trained weights (opt-in, from repository root)

Install the Vulkan dependencies below first. Use a fresh Python 3.11+ virtual environment and a local filesystem supporting sparse files.

```sh
python -m pip install numpy zstandard requests tokenizers==0.22.2
m=$(mktemp -d)
rev=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
for file in model.safetensors tokenizer.json; do
  curl -fsSL "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$rev/$file" -o "$m/$file"
done
sh ps5/dense/build.sh "$m"
python ps5/dense/pack.py "$m/model.safetensors" "$m/base.strata"
python ps5/dense/generate.py "$m" "$m/base.strata" "$m/tokenizer.json" 12 'Once upon a time'
OPENBLAS_NUM_THREADS=2 python ps5/dense/verify.py "$m" "$m/base.strata" "$m/model.safetensors"
```

The converter checks the checkpoint digest. `ps5_smol2_f32_v1` is an experimental FP32 profile inside the Strata container, not an upstream model release. The native reader feeds the Vulkan decoder through 30 layers with cached attention and greedy selection (128-token context). Python handles text tokenization. The independent NumPy check recomputes full prefixes from the original weights and checks token IDs and winning logits. Observed: `Once upon a time, there was a little girl named Lily. She lived in`.

Separately, `sh ps5/e8p/check.sh` fetches byte ranges of the official Qwen4 Compact artifact at a pinned revision. It uses a temporary sparse file (11.49 GB logical size) to compare raw S2_E8P gate/up and down projections of the first expert against the upstream Python decoder and NumPy. It does not run the transforms, routing or full Qwen4 generation.

## Operator tests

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

The shared Vulkan arena uses host-coherent memory and synchronous dispatches with cached pipelines. This is a correctness harness; its timings do not predict console throughput. Full Qwen4 needs architecture-specific layer scheduling, tensor decoding and memory partitioning. Console builds and on-device parity are still outstanding.

## Expert staging

`artifact/experts.hpp` uses the upstream Zstd manifest and directory reader on trusted files. It validates body ranges against section 4 and reads a physical directory index into a caller-sized slot without loading the entire weight section. The 4/16 KiB tests use synthetic containers. The E8P probe binds a fixed physical entry. For logical routing use the Compact test below.

## Qwen4 Compact routed MLP

Run `sh ps5/compact/check.sh` with NumPy, requests and zstandard installed on a sparse-file capable filesystem. The offline suite only builds the probe and validates its shaders. The opt-in network test reads pinned ranges from the official Compact checkpoint and uses upstream Q4File for the manifest, directory and weight reads. No checkpoint is bundled.

`CompactMoE::step` takes one 2048-float MLP input, routes BF16 logits to eight of 256 experts, stages one expert at a time in a reusable 2 MiB slot, and combines their outputs with a sigmoid-gated S8_K shared expert. Its returned pointer is valid until the next step or destruction. The test compares IDs, normalized weights, nine vectors and the final sum with NumPy using the upstream Python decoder. Independent seeded inputs at layers 0 and 20 exercise S1.5, S2_E8P, S3_K/S4_K and S4_K. This is not a full decoder: no residual, attention, recurrence or PLE is applied by this MLP test.

## Native artifact preflight

```sh
c++ -std=c++17 -O2 -Iengine/include ps5/artifact/budget.cpp -o strata-budget
./strata-budget FILE AVAILABLE CONTEXT KV_BYTES_PER_TOKEN STATE SCRATCH RESERVE
```

Supply decimal bytes except for `CONTEXT` (tokens). The tool checks the native 4 or 16 KiB header and section layout using Strata's format definitions. It does not read or authenticate tensor contents. It budgets one resident file copy plus `CONTEXT * KV_BYTES_PER_TOKEN + STATE + SCRATCH + RESERVE`. For uniform FP32 key/value caches use `2 * 4 * head_dim * kv_heads * attention_layers` bytes per token. Count fixed recurrent buffers in `STATE`, temporary allocations in `SCRATCH` and driver headroom in `RESERVE`. Use measured application memory for `AVAILABLE`, not total system RAM. Exit status: 0 within the supplied budget, 1 over budget, 2 invalid input. A fit is not a guarantee of successful allocation or model support.
