#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Prints the path of an Omega compiler that can call shared libraries, which the released 2.1.7 cannot.
# Uses $OMC_LIB if it is set. Otherwise it fetches the compiler's source once (about 700 files of omega-mv at
# a pinned commit), lets the released compiler build it, and checks that it rebuilds itself and its SHA-256.
set -eu
[ -z "${OMC_LIB:-}" ] || { echo "$OMC_LIB"; exit 0; }
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PIN=aea40c1855d62fdf6ed9835f087e2c182232f3b5
case "$(uname -s)-$(uname -m)" in
  Linux-aarch64) T=a64linux; WANT=70b4e6d60362dc3c1680ae78cd4253fb592b0600f63edb22b70c3c5d88e2613d ;;
  Linux-x86_64)  T=x86linux; WANT=2bfa7fe1e81b41dc35eb93a397287f825c3ac209e039fd844deaf4d4456953f0 ;;
  *) echo "the runtime needs Linux on x86-64 or 64-bit Arm" >&2; exit 2 ;;
esac
sum() { sha256sum "$1" | cut -d' ' -f1; }
OUT=$ROOT/tools/omc-lib
if [ ! -x "$OUT" ] || [ "$(sum "$OUT")" != "$WANT" ]; then
  FIRST=$(sh "$ROOT/get-omc.sh"); mkdir -p "$ROOT/tools"
  W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; trap 'exit 130' INT TERM
  M=seed/omc/uni/omc-uni.units; C=seed/omc/uni/omc_compose.om; cd "$W"
  git init -q s; cd s
  git remote add origin "${OMEGA_MV:-https://github.com/drakestapleton/omega-mv}"
  git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none
  git fetch -q --depth 1 --filter=blob:none origin "$PIN"
  git sparse-checkout set --no-cone "/$M" "/$C"; git checkout -q FETCH_HEAD
  { printf '/%s\n/%s\n' "$M" "$C"; grep -v '^#' "$M" | sed -n 's/^[^ ]* \([^ ]*\).*/\/\1/p'; } | git sparse-checkout set --no-cone --stdin
  make() { "$1" --target $T --out "$2" < "$3"; chmod +x "$2"; }
  make "$FIRST" "$W/compose" "$C"
  "$W/compose" --manifest "$M" --target $T --out "$W/src"
  make "$FIRST" "$W/1" "$W/src"; make "$W/1" "$W/2" "$W/src"; make "$W/2" "$W/3" "$W/src"
  cmp -s "$W/2" "$W/3" || { echo "the compiler does not rebuild itself" >&2; exit 1; }
  [ "$(sum "$W/3")" = "$WANT" ] || { echo "the built compiler does not match its SHA-256" >&2; exit 1; }
  cp "$W/3" "$OUT.part"; mv "$OUT.part" "$OUT"
fi
echo "$OUT"
