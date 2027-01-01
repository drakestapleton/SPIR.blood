#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Run Omega's Vulkan float kernels through the Omega host and compare every output bit with NumPy.

usage: kernels.py VKRUN EMIT WORKDIR
"""
import subprocess, sys, os
import numpy as np

vkrun, emit, work = sys.argv[1:4]
rng = np.random.default_rng(7)
f = np.float32
n = 65536


def rnd(*s):
    return (rng.standard_normal(s) * np.exp2(rng.integers(-6, 7, s))).astype(f)


def fsum(x):
    s = x[:, 0].copy()
    for k in range(1, 16):
        s = s + x[:, k]
    return s


def gemm(a, b):
    a, b = a.reshape(-1, 16, 16), b.reshape(-1, 16, 16)
    c = np.zeros_like(a)
    for k in range(16):
        c = c + a[:, :, k:k + 1] * b[:, k:k + 1, :]
    return c.ravel()


def rmsnorm(x, w):
    ss = x[:, 0] * x[:, 0]
    for k in range(1, 16):
        ss = ss + x[:, k] * x[:, k]
    eps = np.frombuffer(np.uint32(0x358637BD).tobytes(), f)[0]
    return ((x * (f(1) / np.sqrt(ss * f(0.0625) + eps))[:, None]) * w).ravel()


a, b = rnd(n), rnd(n)
x = rnd(n // 16, 16)
w = rnd(16)
cases = {
    "vadd": ([a, b], a + b, n // 64),
    "vmul": ([a, b], a * b, n // 64),
    "vsub": ([a, b], a - b, n // 64),
    "vmax": ([a, b], np.where(a > b, a, b), n // 64),
    "fsum16": ([x], fsum(x), n // 1024),
    "gemm16": ([a, b], gemm(a, b), n // 64),
    "rmsnorm": ([x, w], rmsnorm(x, w), n // 1024),
}
bad = 0


def run(spv, ins, want, groups):
    names = []
    for i, v in enumerate(ins):
        names.append(os.path.join(work, f"in{i}"))
        v.tofile(names[-1])
    out = os.path.join(work, "out")
    subprocess.run([vkrun, spv, str(groups), f"{len(ins)}:{want.nbytes}", out] + names, check=True,
                   stderr=subprocess.DEVNULL)
    return np.fromfile(out, np.uint32), want.view(np.uint32)


for name, (ins, want, groups) in cases.items():
    for mutant in (False, True):
        spv = os.path.join(work, name + ".spv")
        with open(spv, "wb") as h:
            subprocess.run([emit, name, "vk"] + (["mutant"] if mutant else []), stdout=h, check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", spv], check=True)
        got, ref = run(spv, ins, want, groups)
        diff = int((got != ref).sum())
        ok = diff > 0 if mutant else diff == 0
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name:8s} {'planted fault found' if mutant else 'bit exact'}: "
              f"{ref.size} values, {diff} differ")
sys.exit(bad != 0)
