#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Builds everything for this machine and checks it. Ends with SPIR_BLOOD_CHECK PASS.
# Runs the Vulkan kernels on every device the Vulkan driver lists. SPIR_GPU=0 skips that part.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd); cd "$ROOT"
T=$(mktemp -d); trap 'rc=$?; wait; rm -rf "$T"; exit $rc' EXIT; trap 'exit 130' INT TERM
N=0; ok() { N=$((N + 1)); echo "PASS $*"; }; no() { echo "SPIR_BLOOD_CHECK FAIL $*" >&2; exit 1; }; skip() { echo "NOT_RUN $*"; }
OMC=$(sh get-omc.sh); case "$OMC" in /*) ;; *) OMC=$ROOT/$OMC ;; esac; export OMC; B=$T/b
sha256sum --quiet -c SOURCES.sha256 || no "omega/ differs from SOURCES.sha256"
ok "source matches SOURCES.sha256, $(wc -l < SOURCES.sha256 | tr -d ' ') files"
OUT=$B sh build.sh > "$T/log" 2>&1 || no "$(tail -3 "$T/log")"
ok "everything builds: $(tail -1 "$T/log")"
if command -v spirv-val >/dev/null 2>&1; then
  for f in "$B"/modules/*.spv; do case "$f" in *.vk.spv) e=vulkan1.1 ;; *) e=opencl2.2 ;; esac; spirv-val --target-env $e "$f" > "$T/o" 2>&1 || no "$(basename "$f"): $(head -1 "$T/o")"; done
  n=$(ls "$B/modules" | wc -l | tr -d ' ')
  for k in sdpa_tile rope_f32 mxfp4_gemv; do (cd omega && "$B/tilec" emit-spv --chips seed/ng/target/chips.tsv --chip spirv-vulkan --op $k --out "$T/t.spv" --cert "$T/t.cert") > "$T/o" 2>&1 || no "tile $k: $(tail -1 "$T/o")"; spirv-val --target-env opencl2.2 "$T/t.spv" || no "tile $k"; n=$((n + 1)); done
  "$OMC" --mode cuda --target spirv --out "$T/v.spv" < omega/examples/uncol/vecadd.cu; spirv-val --target-env opencl2.2 "$T/v.spv" || no "vecadd.cu"
  ok "the official validator accepts $((n + 1)) modules"
else skip "official validator, spirv-val is not installed"; fi
# The two source gates run side by side, each in its own copy.
for g in g1 g2; do mkdir "$T/$g"; cp -r omega/. "$T/$g/"; mkdir -p "$T/$g/seed/out"; cp "$OMC" "$T/$g/seed/out/omc"; cp "$OMC" "$T/$g/seed/out/omc-x86_64"; done
(cd "$T/g1" && sh gpu/spirv/llm-gate.sh --omega) > "$T/ga" 2>&1 & pa=$!
(cd "$T/g2" && sh gpu/spirv/check.sh) > "$T/gb" 2>&1 & pb=$!
# The live OpenCL runner, against check/test_driver.c: a stand-in driver that runs each kernel in software.
if command -v "${CC:-cc}" >/dev/null 2>&1; then
  mkdir -p "$T/drv" "$T/kit"; "${CC:-cc}" -D_GNU_SOURCE -O2 -shared -fPIC -Wl,-soname,libOpenCL.so.1 -o "$T/drv/libOpenCL.so.1" check/test_driver.c
  cp "$B"/llm_* "$B/verify" "$B/kit" "$T/kit/"; (cd omega && "$T/kit/kit" "$T/kit" prepare) > "$T/o" 2>&1 || no "prepare: $(tail -1 "$T/o")"
  run() { (cd omega && SPIR_EXECUTOR=$B/llm_run SPIR_WORK=$T LD_LIBRARY_PATH=$T/drv "$B/opencl-run" "$T/kit" intel-xmx 0 0) > "$T/o" 2>&1; }
  run && grep -q '^OPENCL PASS' "$T/o" || no "live runner: $(tail -2 "$T/o")"
  ok "live OpenCL runner, $(grep -c '^kernel=' "$T/o") kernels through a software test driver (not a GPU)"
  if SPIR_FAULT=1 run; then no "the live runner accepted a wrong result"; fi
  grep -q 'FAIL result comparison' "$T/o" || no "unexpected failure: $(tail -1 "$T/o")"
  ok "control: one flipped result bit makes the live runner fail"
else skip "live runner check, no C compiler for the test driver"; fi
# Real devices, through Vulkan.
GPU=NOT_RUN
if [ "${SPIR_GPU:-1}" = 1 ] && command -v python3 >/dev/null 2>&1 && python3 -I check/vulkan_run.py --list > "$T/devs" 2>/dev/null && [ -s "$T/devs" ]; then
  prep() { k=$1; i="$T/$k.0 $T/$k.1"; [ $k != fsum16 ] || i=$T/$k.0; "$B/conform" in $k $i > /dev/null && "$B/conform" ref $k "$T/$k.ref" > /dev/null; }
  ps=; for k in vadd vmul vsub vmax fsum16 rmsnorm gemm16; do prep $k & ps="$ps $!"; done; for p in $ps; do wait $p || no "reference inputs"; done
  "$B/emit" gemm16 vk mutant > "$T/m.spv"
  while IFS='	' read -r d name kind; do
    set --
    for k in vadd vmul vsub vmax fsum16 rmsnorm gemm16; do
      w=1048576; o=1048576; case $k in fsum16) w=65536; o=65536 ;; rmsnorm) w=65536 ;; esac
      set -- "$@" "$B/modules/$k.vk.spv" $w $o "$T/$k.got" "$T/$k.0"; [ $k = fsum16 ] || set -- "$@" "$T/$k.1"; set -- "$@" --
    done
    rc=0; python3 -I check/vulkan_run.py --device "$d" "$@" "$T/m.spv" 1048576 1048576 "$T/m.got" "$T/gemm16.0" "$T/gemm16.1" > "$T/o" 2>&1 || rc=$?
    if [ $rc -eq 75 ]; then skip "$name ($kind): $(tail -1 "$T/o")"; continue; fi
    [ $rc -eq 0 ] || no "$name: $(tail -1 "$T/o")"
    exact=0; near=
    for k in vadd vmul vsub vmax fsum16 rmsnorm gemm16; do
      if cmp -s "$T/$k.got" "$T/$k.ref"; then exact=$((exact + 1)); else
        far=$(python3 -I check/vulkan_run.py --distance "$T/$k.got" "$T/$k.ref"); [ $k = rmsnorm ] && [ "$far" -le 8 ] || no "$k on $name is wrong, distance $far"
        near=", $k within $far units in the last place"; fi
    done
    if cmp -s "$T/m.got" "$T/gemm16.ref"; then no "a planted fault passed on $name"; fi
    ok "$name ($kind): $exact kernels bit exact$near, planted fault caught"
    case "$kind" in *GPU) GPU=PASS ;; esac
  done < "$T/devs"
else skip "Vulkan devices"; fi
ra=0; wait $pa || ra=$?; rb=0; wait $pb || rb=$?
[ $ra -eq 0 ] && grep -q 'GATE PASS' "$T/ga" || no "LLM kernel gate: $(tail -2 "$T/ga")"
ok "LLM kernel gate, $(grep -c 'PASS software sweep' "$T/ga") kernels bit exact, every planted fault caught"
[ $rb -eq 0 ] && grep -q 'SPIRV-CHECK PASS' "$T/gb" || no "math kernel gate: $(tail -2 "$T/gb")"
ok "math kernel gate, $(grep -c 'wrong=0' "$T/gb") kernel forms bit exact, planted faults caught"
echo "SPIR_BLOOD_CHECK PASS checks=$N vulkan_gpu=$GPU opencl_gpu=NOT_RUN"
