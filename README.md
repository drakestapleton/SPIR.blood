<p align="center">
  <img src="media/brand/banner.webp" alt="SPIR.blood: an electrified blood drop with a blue Omega core. LLM kernels in SPIR-V, compiled by Omega." width="100%">
</p>
<p align="center">
  <img src="media/brand/badge-license.png" alt="License: MIT" height="28">
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#whats-in-it"><img src="media/brand/badge-gpu.png" alt="SPIR-V: Vulkan and OpenCL" height="28"></a>
  <img src="media/brand/badge-api.png" alt="Stage: early" height="28">
  <a href="#the-checks"><img src="media/brand/badge-coldstart.png" alt="spirv-val: pass" height="28"></a>
  <a href="#up-next"><img src="media/brand/badge-decode.png" alt="Next: OpenCL GPU run" height="28"></a>
</p>

# SPIR.blood: LLM kernels in SPIR-V, compiled by Omega

SPIR-V is the kernel format that OpenCL and Vulkan drivers load. Omega writes it straight from Omegese source. With it, a small Llama model runs on a real GPU through Vulkan and answers over HTTP. This is the early stage: one request at a time, and the first OpenCL run on a GPU is next.

<img src="media/brand/header-serve.png" alt="" width="100%">

## Run a model on your GPU

On Linux, x86-64 or 64-bit Arm, with a Vulkan driver. Mesa's CPU driver works too.

```sh
git clone https://github.com/drakestapleton/SPIR.blood && cd SPIR.blood
sh build.sh                       # builds everything; fetches the Omega compiler once
MODEL=$(sh get-model.sh)          # SmolLM2-135M-Instruct, 269 MB
out/spir-blood $MODEL --chat "What is the capital of France?" --n 48
```

It answers `The capital of France is Paris.` To serve it over HTTP on your own machine:

```sh
out/spir-blood $MODEL --serve 8080 &
curl -s localhost:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 48}'
```

The program is Omega from end to end. It calls `libvulkan.so.1` itself and writes its 15 SPIR-V kernels in memory at start.

- **Models:** plain Llama in safetensors files, F32, F16 or BF16.
- **Text:** the SmolLM2 tokenizer and chat format. For other Llama models, send token numbers with `--ids 1,2,3` or `"prompt": [1, 2, 3]`.
- **Server:** `/v1/chat/completions` and `/v1/completions`. Greedy answers, no streaming yet.
- **Options:** `--ctx N`, `--device N`, `--logits FILE`.

## Check it

```sh
sh check.sh    # needs spirv-val and NumPy for the full set
```

Run one kernel on your own GPU:

```sh
python3 check/vulkan_run.py --list
out/conform in gemm16 a.bin b.bin
python3 check/vulkan_run.py --device 0 out/modules/gemm16.vk.spv 1048576 1048576 c.bin a.bin b.bin
out/conform check gemm16 c.bin
```

On the RX 7900 XT the Vulkan runner prefers coherent mapped VRAM. Set
`SPIR_LOCAL=0` to restore first-compatible allocation. `SPIR_RDNA3=1 sh build.sh`
also builds `out/modules/gemm16x4.vk.spv` with glslc and spirv-val. This optional
GLSL kernel uses the same FP32 buffers but dispatches 262144 work items instead
of 1048576 (four columns per invocation). The Omega modules are unchanged.
Run `bash check/bench-rdna.sh` to compare against the original outputs and time
51 warmed submissions per variant. Timings include queue wait, not transfers,
compilation or model inference.

CUDA-style elementwise kernels compile to SPIR-V too:

```sh
$(sh get-omc.sh) --mode cuda --target spirv --out vecadd.spv < omega/examples/uncol/vecadd.cu
```

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The checks

The model runtime, 2027-01-01 (UTC), on an NVIDIA GB10 GPU through Vulkan:

| Check | Result |
|---|---|
| SmolLM2-135M-Instruct, whole answers against llama.cpp | **6 of 6** word for word |
| Its next-token scores against a separate NumPy model in float64 | within **2e-6** |
| Its tokenizer against Hugging Face's | **216 of 216** texts |
| Small random models (F32, F16, BF16) against a float64 Llama | **5 of 5**, same tokens |
| LLM tile kernels | **7 of 8** bit exact, `sdpa_tile` within 1.4e-7 |
| HTTP server, good and bad requests | **24 of 24** |
| Planted faults | all caught |

On Mesa's CPU driver the 8 tile kernels, the 7 math kernels and the 5 small models are exact to the last bit. The x86-64 build ran under emulation, tokenizer only: **216 of 216**. Speed isn't published yet, because other jobs shared the GPU.

The kernels on their own:

| Check, 2026-12-31 with Omega 2.1.7 | Result |
|---|---|
| OpenCL LLM kernels, official validator | **6 of 6** pass |
| The same six run in Omega's software executor | **6 of 6** bit exact to the reference |
| Math kernels in OpenCL and Vulkan form, software executor | **14 of 14** bit exact |
| Math kernels on a real GPU through Vulkan (NVIDIA GB10) | **6 of 7** bit exact, `rmsnorm` within 4 units in the last place |
| Math kernels on the Vulkan CPU driver (llvmpipe) | **7 of 7** bit exact |
| Live OpenCL runner, against a software test driver, on Arm and x86-64 | **6 of 6** bit exact |
| Planted faults, in software and on the GPU | all caught |
| Tile kernels emitted as SPIR-V and validated | **3** (attention, rotary position, 4-bit matrix-vector) |
| CUDA-style kernel compiled to SPIR-V and validated | **pass** |

Vulkan lets each GPU round division and square root a little differently, and `rmsnorm` uses both. The OpenCL test driver ([check/test_driver.c](check/test_driver.c)) runs each kernel in software, so that row proves the runner and not a GPU. Its x86-64 run was under emulation.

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
  S["Omegese source"] --> O(["omc<br/>Omega compiler"])
  O --> V["SPIR-V"]
  V --> C["OpenCL driver"]
  V --> K["Vulkan driver"]
  C --> G["GPU"]
  K --> G
```

<img src="media/brand/header-more.png" alt="" width="100%">

## Up next

1. First run on a physical GPU through an OpenCL driver that accepts SPIR-V.
2. Speed numbers from a quiet GPU.
3. The model runtime on a physical x86-64 PC.
4. Streaming, sampling and several requests at once.
5. FP8 and 4-bit weights through the tile kernels.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). SPIR-V, OpenCL and Vulkan are trademarks of The Khronos Group Inc. SPIR.blood is an independent project by Drake Stapleton.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/hub/head-spir-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/hub/head-spir.webp"><img src="media/hub/head-spir.webp" width="100%" alt="SPIR.blood: LLM kernels in SPIR-V, compiled by Omega. Its drop hops on a chip."></picture></p>

<p align="center"><a href="https://github.com/drakestapleton/cuda.blood">CUDA</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/AMD.blood">AMD</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Intel.blood">Intel</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Apple.blood">Apple</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/ARM.blood">ARM</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/x86.blood">x86</a> &nbsp;·&nbsp; <b>SPIR</b> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/WebGPU.blood">WebGPU</a><br><a href="https://github.com/drakestapleton">All my projects</a></p>
