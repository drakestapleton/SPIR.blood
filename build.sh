#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
# build.sh: build the runtime and its check tools into build/ on Linux x86-64.
#   OMEGA_MV=/path/to/omega-mv ./build.sh      (default: ../omega-mv)
# The Omega checkout must hold seed/omc/uni/uni_import.om, the library calls for x86-64 programs. The compiler
# builds itself from that source first and must reproduce itself byte for byte.
set -eu
cd "$(dirname "$0")"
O=${OMEGA_MV:-../omega-mv}
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "build.sh: needs Linux x86-64" >&2; exit 3; }
[ -f "$O/seed/omc/uni/uni_import.om" ] || { echo "build.sh: $O has no x86-64 library calls (seed/omc/uni/uni_import.om)" >&2; exit 3; }
mkdir -p build
SEED="$O/seed/out/omc-x86_64"
stage() { "$1" --target x86linux --out "$2.new" < build/omc.src; chmod +x "$2.new"; mv "$2.new" "$2"; }
"$SEED" --target x86linux --out build/compose < "$O/seed/omc/uni/omc_compose.om"; chmod +x build/compose
B=$PWD
(cd "$O" && "$B/build/compose" --manifest seed/omc/uni/omc-uni.units --target x86linux --out "$B/build/omc.src")
stage "$SEED" build/omc1
stage build/omc1 build/omc2
stage build/omc2 build/omc
cmp build/omc2 build/omc || { echo "build.sh: the compiler does not reproduce itself" >&2; exit 1; }
rm -f build/omc.src build/omc1 build/omc2 build/compose

# unit NAME FILES...: compile one program from its units
unit() {
  n=$1; shift
  { printf 'target x86linux\nom2\n'; cat "$@"; } > "build/$n.om"
  build/omc < "build/$n.om" > "build/$n.new" || { echo "build.sh: $n (lines refer to build/$n.om)" >&2; exit 1; }
  rm "build/$n.om"; chmod +x "build/$n.new"; mv "build/$n.new" "build/$n"
}
unit spir-blood src/vk.om src/kern.om "$O/om/gpu/engine/config.om" "$O/om/gpu/engine/safetensors.om" src/llama.om src/gen.om \
  "$O/om/gpu/q36/serve/tokenizer.om" src/server.om src/main.om
unit vkrun src/vk.om src/vkrun.om
unit kerndump src/kern.om src/kerndump.om
T="$O/seed/ng/target"; G="$O/gpu/tile"
unit tilevk "$G/sha256_dyn.om" "$T/target_desc.om" "$T/chips_tsv.om" "$T/regalloc.om" "$G/ir.om" "$G/budget.om" "$G/emit_spv.om" src/tilevk.om
build/omc --target x86linux --out build/emit < "$O/gpu/spirv/emit.om"; chmod +x build/emit
cp "$T/chips.tsv" build/chips.tsv
ls -l build
