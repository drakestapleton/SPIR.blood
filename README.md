<p align="center">
  <img src="media/brand/banner.webp" alt="SPIR.blood: an electrified blood drop with a blue Omega core. LLM kernels in SPIR-V, compiled by Omega." width="100%">
</p>
<p align="center">
  <img src="media/brand/badge-license.png" alt="License: MIT" height="28">
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#whats-in-it"><img src="media/brand/badge-gpu.png" alt="SPIR-V: Vulkan and OpenCL" height="28"></a>
  <img src="media/brand/badge-api.png" alt="Stage: early" height="28">
  <a href="#the-checks"><img src="media/brand/badge-coldstart.png" alt="spirv-val: pass" height="28"></a>
  <a href="#up-next"><img src="media/brand/badge-decode.png" alt="Next: first GPU run" height="28"></a>
</p>

# SPIR.blood: LLM kernels in SPIR-V, compiled by Omega

SPIR-V is the kernel format that OpenCL and Vulkan drivers load. Omega writes it straight from Omega source. This is the early stage: a Llama runtime with an HTTP server works end to end on software Vulkan, and the first GPU run is next.

<img src="media/brand/header-serve.png" alt="" width="100%">

## Run a Llama model on Vulkan

On Linux x86-64 with a Vulkan driver and `libvulkan.so.1` (Mesa's llvmpipe is enough), and an [omega-mv](https://github.com/drakestapleton/omega-mv) checkout that has the x86-64 library calls (branch `atlas/x86-dllimport`) beside this folder:

```sh
./build.sh                                                  # builds the compiler, then the runtime
build/spir-blood MODEL_DIR --ids 1,2,3 --n 16               # token numbers in, token numbers out
build/spir-blood MODEL_DIR --serve 8080                     # HTTP on 127.0.0.1
curl -s localhost:8080/v1/completions -d '{"prompt": [1, 2, 3], "max_tokens": 16}'
```

`MODEL_DIR` holds `config.json` and safetensors files in F32, F16 or BF16. The runtime reads plain Llama models: grouped key heads, tied or separate output weights, split files. Options: `--ctx N`, `--device N`, `--staging`. Generation is greedy and handles one request at a time. Text prompts use `tokenizer.json` with a longest-match encoder; send token numbers when you want your own tokenizer's exact split.

The host program is Omega too: it calls `libvulkan.so.1` directly and writes its 15 SPIR-V kernels in memory at start.

## Emit the tile kernels

With `spirv-val` from SPIRV-Tools:

```sh
git clone https://github.com/drakestapleton/omega-mv && cd omega-mv
git checkout ded69d01   # Omega 2.1.7
{ printf 'target x86linux\nom2\n'; cat $(cat gpu/tile/compiler.units) gpu/tile/tilec.om; } \
  | seed/out/omc-x86_64 > tilec && chmod +x tilec
./tilec emit-spv --chips seed/ng/target/chips.tsv --chip spirv-vulkan \
  --op sdpa_tile --out sdpa.spv --cert sdpa.cert
spirv-val --target-env opencl2.2 sdpa.spv
```

CUDA-style elementwise kernels compile to SPIR-V too:

```sh
seed/out/omc-x86_64 --mode cuda --target spirv --out vecadd.spv < examples/uncol/vecadd.cu
```

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The checks

| Check, 2026-12-31 with Omega 2.1.7 | Result |
|---|---|
| OpenCL LLM kernels, official validator | **6 of 6** pass |
| The same six run in Omega's software executor | **6 of 6** bit exact to the reference |
| Math kernels in OpenCL and Vulkan form, software executor | **14 of 14** bit exact |
| Planted faults | **3 of 3** caught |
| Tile kernels emitted as SPIR-V and validated | **3** (attention, rotary position, 4-bit matrix-vector) |
| CUDA-style kernel compiled to SPIR-V and validated | **pass** |

On software Vulkan (Mesa llvmpipe, LLVM 20.1.2), called from Omega. Run them with `checks/run.sh`:

| Check, 2026-12-31 | Result |
|---|---|
| Float kernels against NumPy, every output bit | **7 of 7** exact, 7 planted faults found |
| LLM tile kernels against NumPy, every output bit | **8 of 8** exact |
| Llama forward pass, small synthetic models (F32, F16, BF16), every logit bit | **5 of 5** exact |
| The same logits against a float64 Llama | within **7e-7** of the largest logit |
| 135M-weight synthetic model, 30 layers, 4 tokens | exact, within **4e-6** of float64 |
| HTTP server | **16 of 16** checks |
| Khronos validation layer | clean |

The models here carry random weights. A trained checkpoint and a physical GPU come next.

The compiler's SPIR-V also [matched 129 of 129 cases on a CPU OpenCL driver](https://github.com/drakestapleton/omega-mv/tree/main/evidence/IRSPIRV/20261026-4ad014ed3) (PoCL, 2026-10-26, earlier Omega build).

<img src="media/brand/header-models.png" alt="" width="100%">

## What's in it

| Kernel | What it does in a model |
|---|---|
| `fp8_gemv` | FP8 matrix-vector |
| `mxfp4_gemv` | packed 4-bit matrix-vector |
| `rope_f32` | rotary position encoding |
| `sdpa_tile` | attention |
| `gdn_step` | gated delta recurrence |
| `xmx_dpas_bf16` | matrix multiply using an Intel SPIR-V extension |
| `gemm16`, `rmsnorm`, `vadd` and friends | matrix and vector math, for OpenCL and Vulkan |

<img src="media/brand/header-how.png" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  S["Omega source"] --> O(["omc<br/>Omega compiler"])
  O --> V["SPIR-V"]
  V --> C["OpenCL driver"]
  V --> K["Vulkan driver"]
  C --> G["GPU"]
  K --> G
```

<img src="media/brand/header-more.png" alt="" width="100%">

## Up next

1. First run on a physical GPU, through Vulkan and OpenCL.
2. A trained Llama checkpoint, compared with its reference logits.
3. Batched prompts, several requests at once, sampling and streaming.
4. FP8 and 4-bit weights through the tile kernels.
5. Update the live OpenCL runner to the 2.1.7 program layout.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). SPIR-V, OpenCL and Vulkan are trademarks of The Khronos Group Inc. SPIR.blood is an independent project by Drake Stapleton.
