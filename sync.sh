#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Regenerates omega/ from an omega-mv checkout: sh sync.sh /path/to/omega-mv
# sources.txt names the paths, and patches/ holds fixes that omega-mv main does not have yet. Nothing under omega/ is edited by hand.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PIN=46ba4cbbbb327b9c0b52710c3a5abb672e2cecad
SRC=${1:?give the path of an omega-mv checkout}
rm -rf "$ROOT/omega"; mkdir -p "$ROOT/omega"
git -C "$SRC" archive "$PIN" -- $(grep -v '^#' "$ROOT/sources.txt") | tar -x -C "$ROOT/omega"
for p in "$ROOT"/patches/*.patch; do [ -f "$p" ] && patch -s -p1 -d "$ROOT/omega" < "$p"; done
cd "$ROOT" && find omega -type f | LC_ALL=C sort | xargs sha256sum > SOURCES.sha256
echo "$(wc -l < SOURCES.sha256) files from omega-mv $PIN"
