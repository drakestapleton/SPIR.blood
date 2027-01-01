#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Run Omega's eight Vulkan LLM tile kernels through the Omega host; compare every output bit with NumPy.

usage: tiles.py VKRUN TILEVK CHIPS.tsv WORKDIR [--tolerant]
--tolerant is for GPUs: Vulkan lets a device round a division its own way, so sdpa_tile may differ by up to 2e-6 of
its largest value. Every other kernel stays bit exact. Each kernel also runs with a planted fault that must be found.
The references below follow the layout and operation order of omega-mv gpu/tile/emit_spv.om.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from client import tool

vkrun, tilevk, chips, work = sys.argv[1:5]
f, u = np.float32, np.uint32
rng = np.random.default_rng(11)
N = 4096


def bits(x):
    return np.asarray(x, u).view(f)


def norm(*s):
    return rng.standard_normal(s).astype(f)


def chain(p):
    """left to right sum over the last axis"""
    a = p[..., 0].copy()
    for k in range(1, p.shape[-1]):
        a = a + p[..., k]
    return a


def fp8(b):
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    n = bits((s << 31) | ((e + 120) << 23) | (m << 20))
    sub = np.where(s == 1, -1, 1).astype(f) * (m.astype(f) * bits(0x3B000000))
    r = np.where(e == 0, sub, n).astype(f)
    return np.where((b & 127) == 127, f(np.nan), r).astype(f)


def nib(q):
    return np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], f)[q]


def nibbles(w):
    return np.stack([(w[..., i // 8] >> (4 * (i % 8))) & 15 for i in range(16)], -1)


def t_fp8():
    w = rng.integers(0, 2**32, (N, 5), u)
    by = w[:, :4].copy().view(np.uint8).reshape(N, 16)
    by[(by & 127) == 127] = 0
    w[:, :4] = by.view(u)
    w[:, 4] = (norm(N) * 2).view(u)
    x = norm(N, 16)
    return [w, x], chain(fp8(by.astype(u)) * x) * w[:, 4].view(f), N


def scales(*s):
    return rng.integers(110, 140, s).astype(u)


def t_mxfp4():
    w = rng.integers(0, 2**32, (N, 3), u)
    w[:, 2] = scales(N)
    x = norm(N, 16)
    return [w, x], chain(nib(nibbles(w)) * x) * bits(w[:, 2] << 23), N


def t_rope():
    x, cs = norm(N, 2), norm(N, 2)
    c, s = cs[:, 0], cs[:, 1]
    return [x, cs], np.stack([x[:, 0] * c - x[:, 1] * s, x[:, 0] * s + x[:, 1] * c], 1), N


def t_sdpa():
    q, k, v, m = norm(N, 4), norm(N, 4, 4), norm(N, 4, 4), np.zeros((N, 4), f)
    m[rng.random((N, 4)) < .3] = -np.inf
    m[:7] = -np.inf
    s = chain(q[:, None, :] * k) * f(.5) + m
    a = np.where(s[:, 0] > s[:, 1], s[:, 0], s[:, 1])
    b = np.where(s[:, 2] > s[:, 3], s[:, 2], s[:, 3])
    mx = np.where(a > b, a, b)
    empty = mx == -np.inf
    d = s - np.where(empty, f(0), mx)[:, None]
    with np.errstate(all="ignore"):
        w = np.where(d < -16, f(0), f(1) / ((f(1) - d) + f(.5) * (d * d)))
        inv = f(1) / np.where(empty, f(1), chain(w))
        o = np.where(empty[:, None], f(0), chain(w[:, None, :] * v.transpose(0, 2, 1)) * inv[:, None])
    return [np.concatenate([q, k.reshape(N, 16), v.reshape(N, 16)], 1), m], o.astype(f), N


def t_xmx():
    t = 64
    a = (norm(t, 8, 16).view(u) >> 16).astype(u)
    b = (norm(t, 16, 16).view(u) >> 16).astype(u)
    c = norm(t, 8, 16)
    aw = a[:, :, 0::2] | (a[:, :, 1::2] << 16)
    bw = b[:, :, 0::2] | (b[:, :, 1::2] << 16)
    af, bf = bits(a << 16), bits(b << 16)
    o = c.copy()
    for k in range(0, 16, 2):
        o = o + af[:, :, k:k + 1] * bf[:, k:k + 1, :]
        o = o + af[:, :, k + 1:k + 2] * bf[:, k + 1:k + 2, :]
    return [aw, bw, c], o, t * 128


def t_gdn():
    s, p = norm(N, 4, 4), norm(N, 16)
    q, k, v, g, b = p[:, 0:4], p[:, 4:8], p[:, 8:12], p[:, 12], p[:, 13]
    gs = g[:, None, None] * s
    d = b[:, None] * (v - chain((gs * k[:, :, None]).transpose(0, 2, 1)))
    sn = gs + k[:, :, None] * d[:, None, :]
    y = chain((sn * q[:, :, None]).transpose(0, 2, 1))
    return [s, p], np.concatenate([sn.reshape(N, 16), y], 1), N


def experts(w, x, g):
    o = [(chain(nib(nibbles(w[:, 3 * e:])) * x) * bits(w[:, 3 * e + 2] << 23)) * g[:, e] for e in (0, 1)]
    return o[0] + o[1]


def moe_in():
    w = rng.integers(0, 2**32, (N, 6), u)
    w[:, 2], w[:, 5] = scales(N), scales(N)
    return w, norm(N, 18)


def t_moe():
    w, x = moe_in()
    return [w, x], experts(w, x[:, :16], x[:, 16:]), N


def t_rms():
    w, x = moe_in()
    ms = chain(x[:, :16] * x[:, :16]) * f(.0625) + bits(0x358637BD)
    y = bits(np.uint32(0x5F3759E0) + ((ms.view(u) >> 1) ^ np.uint32(0xFFFFFFFF)))
    h = f(.5) * ms
    for _ in range(4):
        y = y * (f(1.5) - h * (y * y))
    return [w, x], experts(w, x[:, :16] * y[:, None], x[:, 16:]), N


tolerant = "--tolerant" in sys.argv


def run(job):
    i, name, ins, want, items, fault = job
    d = os.path.join(work, f"{name}-{fault}")
    os.makedirs(d, exist_ok=True)
    spv, out = os.path.join(d, "k.spv"), os.path.join(d, "out")
    subprocess.run([tilevk, chips, str(i), spv] + ["1"] * fault, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    files = []
    for j, v in enumerate(ins):
        files.append(os.path.join(d, f"in{j}"))
        np.ascontiguousarray(v).tofile(files[-1])
    tool([vkrun, spv, str((items + 63) // 64), f"2:{want.nbytes}", out] + files, stderr=subprocess.DEVNULL)
    got, ref = np.fromfile(out, f), want.ravel()
    diff = int((got.view(u) != ref.view(u)).sum())
    with np.errstate(all="ignore"):
        gap = float(np.abs(got.astype(float) - ref).max() / np.abs(ref).max()) if diff else 0.0
    right = diff == 0 or (tolerant and name == "sdpa_tile" and gap < 2e-6)
    ok = not right if fault else right and np.count_nonzero(ref) > ref.size // 4
    how = f"planted fault {'found' if ok else 'MISSED'}, {diff} differ" if fault else f"{diff} differ" + (f", by at most {gap:.1e} of the largest" if diff else "")
    return ok, f"{'PASS' if ok else 'FAIL'} {name:18s} {ref.size} values, {how}"


jobs = []
for i, (name, fn) in enumerate([("fp8_gemv", t_fp8), ("mxfp4_gemv", t_mxfp4), ("rope_f32", t_rope),
                                ("sdpa_tile", t_sdpa), ("xmx_dpas_bf16", t_xmx), ("gdn_step", t_gdn),
                                ("mxfp4_moe_gemm", t_moe), ("rmsnorm_mxfp4_moe", t_rms)], 1):
    with np.errstate(over="ignore"):
        ins, want, items = fn()
    jobs += [(i, name, ins, np.ascontiguousarray(want.astype(f)), items, fault) for fault in (False, True)]
with ThreadPoolExecutor(2) as p:
    done = list(p.map(run, jobs))
print("\n".join(line for _, line in done))
sys.exit(not all(ok for ok, _ in done))
