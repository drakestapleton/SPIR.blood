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

SPIR-V is the kernel format that OpenCL and Vulkan drivers load. Omega writes it straight from Omega source. This is the early stage: the kernels are built and checked in software, and the first GPU run is next.

<img src="media/brand/header-serve.png" alt="" width="100%">

## Build it

On Linux x86-64, with `spirv-val` from SPIRV-Tools:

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

1. First run on a physical GPU through an OpenCL driver.
2. Update the live OpenCL runner to the 2.1.7 program layout.
3. Build the serving endpoint on top.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). SPIR-V, OpenCL and Vulkan are trademarks of The Khronos Group Inc. SPIR.blood is an independent project by Drake Stapleton.
