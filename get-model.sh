#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Prints the folder of SmolLM2-135M-Instruct, downloading it once into models/ (269 MB) and checking every SHA-256.
# The model is by Hugging Face, Apache License 2.0. Set MODELS to keep it somewhere else.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd); D=${MODELS:-$ROOT/models}/SmolLM2-135M-Instruct
URL=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac
mkdir -p "$D"
while read -r want name; do
  [ ! -f "$D/$name" ] || continue
  curl -fL --progress-bar -o "$D/$name.part" "$URL/$name" >&2
  [ "$(sha256sum "$D/$name.part" | cut -d' ' -f1)" = "$want" ] || { rm -f "$D/$name.part"; echo "$name does not match its SHA-256" >&2; exit 1; }
  mv "$D/$name.part" "$D/$name"
done <<'LIST'
8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a config.json
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c tokenizer.json
4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df tokenizer_config.json
5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c model.safetensors
LIST
echo "$D"
