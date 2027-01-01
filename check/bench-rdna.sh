#!/bin/bash
# SPDX-License-Identifier: MIT
# Run after build.sh. Times warm dispatch and wait, not buffer upload/readback.
set -euo pipefail
cd "$(dirname "$0")/.."
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
export SPIR_BENCH=1
python3 -I check/vulkan_run.py --list
test -s out/modules/gemm16x4.vk.spv || { echo 'Build first: SPIR_RDNA3=1 sh build.sh' >&2; exit 1; }
for k in vadd rmsnorm gemm16; do
    out/conform in "$k" "$t/a" "$t/b"
    out/conform ref "$k" "$t/ref"
    work=1048576
    if [[ $k == rmsnorm ]]; then work=65536; fi
    for mode in host local vector; do
        module=out/modules/$k.vk.spv
        export SPIR_LOCAL=1
        if [[ $mode == host ]]; then SPIR_LOCAL=0; fi
        if [[ $mode == vector ]]; then
            [[ $k == gemm16 ]] || continue
            module=out/modules/gemm16x4.vk.spv
            work=262144
        fi
        python3 -I check/vulkan_run.py "$module" "$work" 1048576 "$t/$mode" "$t/a" "$t/b"
        if [[ $k == rmsnorm ]]; then
            ulp=$(python3 -I check/vulkan_run.py --distance "$t/ref" "$t/$mode")
            test "$ulp" -le 8
        else
            cmp "$t/ref" "$t/$mode"
        fi
        cmp "$t/host" "$t/$mode"
    done
    printf '%s PASS\n' "$k"
done
