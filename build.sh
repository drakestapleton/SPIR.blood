#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Builds the Llama runtime, the SPIR-V tools, every kernel and the live OpenCL runner into out/.
#   sh build.sh                     for this Linux machine
#   TARGET=x86linux sh build.sh     for an x86-64 PC (or a64linux for 64-bit Arm)
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd); cd "$ROOT"
OMC=$(sh get-omc.sh); T=${TARGET:-a64linux}; [ -n "${TARGET:-}" ] || [ "$(uname -m)" != x86_64 ] || T=x86linux
OUT=${OUT:-out}; mkdir -p "$OUT"; S=omega/gpu/spirv; X=omega/gpu/intel/xe
om() { # name files...
  name=$1; shift
  { printf "target %s\nom2\n" "$T"; cat "$@" | grep -vxE "om2|target [a-z0-9]+"; } | "$OMC" > "$OUT/$name.part" 2> "$OUT/err" \
    && [ -s "$OUT/$name.part" ] && [ ! -s "$OUT/err" ] || { echo "FAIL build $name: $(head -3 "$OUT/err")" >&2; exit 1; }
  chmod +x "$OUT/$name.part"; mv "$OUT/$name.part" "$OUT/$name"; echo "built $name ($(wc -c < "$OUT/$name" | tr -d " ") bytes)"
}
tile() { (cd omega && cat $(cat gpu/tile/compiler.units) gpu/tile/tilec.om) > "$OUT/tile.src"; om tilec "$OUT/tile.src"; rm "$OUT/tile.src"; }
opencl() { # the live OpenCL runner, linked to the system libOpenCL.so.1
  TT=$T; T=$HOSTT; om icd_link "$S/icd_link.om"; T=$TT
  om opencl.raw "$S/icd_slot.om" omega/seed/build/common.om "$S/opencl.om" "$S/opencl_main.om"
  "$OUT/icd_link" < "$OUT/opencl.raw" > "$OUT/opencl-run"; chmod +x "$OUT/opencl-run"; rm "$OUT/opencl.raw"; echo "linked opencl-run for $T"
}
runtime() { # the Llama runtime and its check tools, which call the system libvulkan.so.1
  OMC=$(OMC=$OMC sh get-omc-lib.sh); E=omega/om/gpu/engine; G=omega/gpu/tile; N=omega/seed/ng/target
  om spir-blood src/vk.om src/kern.om $E/config.om $E/safetensors.om src/llama.om src/gen.om src/unicode.om src/tok.om src/server.om src/main.om
  om vkrun src/vk.om src/vkrun.om
  om kerndump src/kern.om src/kerndump.om
  om tilevk $G/sha256_dyn.om $N/target_desc.om $N/chips_tsv.om $N/regalloc.om $G/ir.om $G/budget.om $G/emit_spv.om src/tilevk.om
}
HOSTT=a64linux; [ "$(uname -m)" != x86_64 ] || HOSTT=x86linux
for u in emit val run conform llm_emit llm_conform llm_run verify; do om $u "$S/$u.om"; done
om kit omega/seed/build/common.om "$S/kit.om"
tile; opencl; runtime
if [ "$T" = "$HOSTT" ]; then
  mkdir -p "$OUT/modules"
  for k in vadd vmul vsub vmax fsum16 rmsnorm gemm16; do for e in cl vk; do "$OUT/emit" $k $e > "$OUT/modules/$k.$e.spv"; done; done
  for k in fp8_gemv mxfp4_gemv rope_f32 sdpa_tile xmx_dpas_bf16 gdn_step; do "$OUT/llm_emit" $k > "$OUT/modules/$k.cl.spv"; done
  echo "wrote $(ls "$OUT/modules" | wc -l | tr -d ' ') SPIR-V modules"
  if [ "${SPIR_RDNA3:-0}" = 1 ]; then
    glslc -O --target-env=vulkan1.1 check/gemm16.comp -o "$OUT/modules/gemm16x4.vk.spv"
    spirv-val --target-env vulkan1.1 "$OUT/modules/gemm16x4.vk.spv"
  fi
fi
rm -f "$OUT/err"
