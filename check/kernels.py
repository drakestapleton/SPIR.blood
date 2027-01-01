#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Run Omega's Vulkan float kernels through the Omega host and compare every output bit with NumPy.

usage: kernels.py VKRUN EMIT WORKDIR [--tolerant]
--tolerant is for GPUs: Vulkan lets a device round a division and a square root its own way, so rmsnorm may be off by
up to 8 units in the last place. Every other kernel stays bit exact. The planted rmsnorm fault adds in another order,
which is no bigger than that rounding, so there the control nudges one weight by 32 units instead.
"""
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from client import tool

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
tolerant = "--tolerant" in sys.argv


def order(x):
    v = x.view(np.int32).astype(np.int64)
    return np.where(v < 0, -(v & 0x7FFFFFFF), v)


def run(job):
    name, fault = job
    ins, want, groups = cases[name]
    d = os.path.join(work, f"{name}-{fault}")
    nudge = fault and tolerant and name == "rmsnorm"
    if nudge:
        ins = [ins[0], ins[1].copy()]
        ins[1].view(np.uint32)[5] += 32
    os.makedirs(d, exist_ok=True)
    spv, out = os.path.join(d, "k.spv"), os.path.join(d, "out")
    with open(spv, "wb") as h:
        subprocess.run([emit, name, "vk"] + ["mutant"] * (fault and not nudge), stdout=h, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.1", spv], check=True)
    files = []
    for i, v in enumerate(ins):
        files.append(os.path.join(d, f"in{i}"))
        v.tofile(files[-1])
    tool([vkrun, spv, str(groups), f"{len(ins)}:{want.nbytes}", out] + files, stderr=subprocess.DEVNULL)
    got = np.fromfile(out, f)
    diff = int((got.view(np.uint32) != want.view(np.uint32)).sum())
    far = int(np.abs(order(got) - order(want)).max())
    right = diff == 0 or (tolerant and name == "rmsnorm" and far <= 8)
    ok = not right if fault else right
    how = f"planted fault {'found' if ok else 'MISSED'}, {diff} differ" if fault else f"{diff} differ" + (f", by at most {far} units in the last place" if diff else "")
    return ok, f"{'PASS' if ok else 'FAIL'} {name:8s} {want.size} values, {how}"


with ThreadPoolExecutor(2) as p:
    done = list(p.map(run, [(name, fault) for name in cases for fault in (False, True)]))
print("\n".join(line for _, line in done))
sys.exit(not all(ok for ok, _ in done))
