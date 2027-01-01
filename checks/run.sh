#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
# checks/run.sh: every check, on the Vulkan device the loader offers first. Needs ./build.sh, python3 with NumPy and
# spirv-val. Arguments go to checks/llama.py: --tolerant for drivers that round in their own way, --large for a
# 135 million weight model. With the Khronos validation layer installed, the runtime also runs under it.
set -eu
cd "$(dirname "$0")/.."
W=$(mktemp -d "${TMPDIR:-/tmp}/spirblood.XXXXXX")
trap 'rm -rf "$W"' EXIT
k=0
while [ "$k" -lt 15 ]; do
  build/kerndump "$k" > "$W/k.spv"; spirv-val --target-env vulkan1.1 "$W/k.spv"; k=$((k + 1))
done
echo "PASS spirv-val: 15 of 15 Llama kernels"
python3 checks/kernels.py build/vkrun build/emit "$W"
python3 checks/tiles.py build/vkrun build/tilevk build/chips.tsv "$W"
python3 checks/llama.py build/spir-blood "$W" "$@"
case " $* " in *" --large "*) python3 checks/llama.py build/spir-blood "$W" ;; esac
python3 checks/server.py build/spir-blood "$W/m3"
if ls /usr/share/vulkan/explicit_layer.d/*khronos_validation* > /dev/null 2>&1; then
  for s in "" --staging; do
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation build/spir-blood "$W/m1" --ids 1,2,3 --n 4 $s > "$W/v" 2>&1
    if grep -q "VUID\|Validation" "$W/v"; then cut -c1-400 "$W/v"; echo "FAIL validation layer"; exit 1; fi
  done
  echo "PASS validation layer: clean, direct and staged upload"
else
  echo "NOT_RUN validation layer: not installed"
fi
echo "ALL CHECKS PASS"
