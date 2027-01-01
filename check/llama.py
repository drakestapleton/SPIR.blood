#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Check the Llama runtime against NumPy on small synthetic models.

usage: llama.py SPIR_BLOOD WORKDIR [--tolerant] [--large]
  --tolerant  judge by the textbook reference alone (for drivers that round in their own way)
  --large     add a 135 million weight model (540 MB of synthetic weights in memory, 270 MB on disk)

Two references per model:
  exact     binary32 in the order the kernels use; logits must match bit for bit on a driver that rounds like IEEE 754
  textbook  a plain float64 Llama written from the model's definition; logits must agree within a small tolerance
"""
import json, math, os, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

exe, work = sys.argv[1:3]
f = np.float32


def write_model(d, cfg, tensors, kind, files=1):
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    names = list(tensors)
    index = {}
    for k in range(files):
        part = names[k::files]
        fn = "model.safetensors" if files == 1 else f"model-{k + 1:05d}-of-{files:05d}.safetensors"
        head, blob = {"__metadata__": {"format": "pt"}}, []
        at = 0
        for n in part:
            a = tensors[n]
            if kind == "F32":
                b = a.astype("<f4").tobytes()
            elif kind == "F16":
                b = a.astype("<f2").tobytes()
            else:
                b = (a.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
            head[n] = {"dtype": kind, "shape": list(a.shape), "data_offsets": [at, at + len(b)]}
            at += len(b)
            blob.append(b)
            index[n] = fn
        h = json.dumps(head, separators=(",", ":")).encode()
        h += b" " * (-len(h) % 8)
        with open(os.path.join(d, fn), "wb") as o:
            o.write(struct.pack("<Q", len(h)) + h + b"".join(blob))
    if files > 1:
        json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(d, "model.safetensors.index.json"), "w"), indent=1)


def make(seed, dim, ffn, layers, heads, kv, hd, vocab, tie, theta, eps, kind):
    r = np.random.default_rng(seed)

    def w(*s, sd):
        a = (r.standard_normal(s) * sd).astype(f)
        if kind == "F16":
            a = a.astype(np.float16).astype(f)
        if kind == "BF16":
            a = (a.view(np.uint32) & np.uint32(0xFFFF0000)).view(f)
        return a

    t = {"model.embed_tokens.weight": w(vocab, dim, sd=1)}
    for l in range(layers):
        p = f"model.layers.{l}."
        t[p + "input_layernorm.weight"] = np.abs(w(dim, sd=1))
        t[p + "self_attn.q_proj.weight"] = w(heads * hd, dim, sd=dim ** -.5)
        t[p + "self_attn.k_proj.weight"] = w(kv * hd, dim, sd=dim ** -.5)
        t[p + "self_attn.v_proj.weight"] = w(kv * hd, dim, sd=dim ** -.5)
        t[p + "self_attn.o_proj.weight"] = w(dim, heads * hd, sd=dim ** -.5)
        t[p + "post_attention_layernorm.weight"] = np.abs(w(dim, sd=1))
        t[p + "mlp.gate_proj.weight"] = w(ffn, dim, sd=dim ** -.5)
        t[p + "mlp.up_proj.weight"] = w(ffn, dim, sd=dim ** -.5)
        t[p + "mlp.down_proj.weight"] = w(dim, ffn, sd=dim ** -.5)
    t["model.norm.weight"] = np.abs(w(dim, sd=1))
    if not tie:
        t["lm_head.weight"] = w(vocab, dim, sd=dim ** -.5)
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": dim, "intermediate_size": ffn,
           "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
           "vocab_size": vocab, "max_position_embeddings": 512, "rms_norm_eps": eps, "rope_theta": theta,
           "rope_scaling": None, "tie_word_embeddings": tie, "hidden_act": "silu", "torch_dtype": kind}
    return cfg, t


def seqsum(p):
    """left to right sum of the last axis, starting from zero"""
    a = np.zeros(p.shape[:-1], f)
    for k in range(p.shape[-1]):
        a = a + p[..., k]
    return a


def lanes(v):
    """sum in 64 interleaved lanes, then the lanes in order: what one workgroup does"""
    a = np.zeros(64, f)
    for row in np.concatenate([v, np.zeros(-len(v) % 64, f)]).reshape(-1, 64):
        a = a + row
    return seqsum(a)


def c(h):
    return np.uint32(h).view(f)


def expf(x):
    x = np.minimum(np.maximum(x, c(0xC2AE0000)), c(0x42B00000))
    n = np.floor(x * c(0x3FB8AA3B) + f(.5))
    r = (x - n * c(0x3F318000)) - n * c(0xB95E8083)
    z = r * r
    y = c(0x39506967)
    for k in (0x3AB743CE, 0x3C088908, 0x3D2AA9C1, 0x3E2AAAAA, 0x3F000000):
        y = y * r + c(k)
    y = (y * z + r) + f(1)
    return y * ((n.astype(np.int32) + 127) << 23).astype(np.uint32).view(f)


class Exact:
    def __init__(s, cfg, t):
        s.c, s.t = cfg, {k.removeprefix("model."): v for k, v in t.items()}
        s.kv = [([], []) for _ in range(cfg["num_hidden_layers"])]

    def mat(s, n, x):
        return seqsum(s.t[n + ".weight"] * x)

    def norm(s, n, x):
        ms = lanes(x * x) / f(len(x)) + f(s.c["rms_norm_eps"])
        return x * (f(1) / np.sqrt(ms)) * s.t[n + ".weight"]

    def rope(s, v, pos):
        hd = v.shape[1]
        a = [float(f(pos) * f(1 / float(s.c["rope_theta"]) ** (2 * i / hd))) for i in range(hd // 2)]
        cs, sn = np.array([math.cos(z) for z in a], f), np.array([math.sin(z) for z in a], f)
        x0, x1 = v[:, :hd // 2], v[:, hd // 2:]
        return np.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], 1)

    def step(s, tok, pos):
        g = s.c
        H, K, D = g["num_attention_heads"], g["num_key_value_heads"], g["head_dim"]
        x = s.t["embed_tokens.weight"][tok]
        for l in range(g["num_hidden_layers"]):
            p = f"layers.{l}."
            h = s.norm(p + "input_layernorm", x)
            q = s.rope(s.mat(p + "self_attn.q_proj", h).reshape(H, D), pos)
            s.kv[l][0].append(s.rope(s.mat(p + "self_attn.k_proj", h).reshape(K, D), pos))
            s.kv[l][1].append(s.mat(p + "self_attn.v_proj", h).reshape(K, D))
            k, v = (np.stack(z).transpose(1, 0, 2).repeat(H // K, 0) for z in s.kv[l])
            sc = seqsum(q[:, None, :] * k) * f(1 / math.sqrt(D))
            e = expf(sc - sc.max(1, keepdims=True))
            w = np.stack([r / lanes(r) for r in e])
            a = seqsum((w[:, :, None] * v).transpose(0, 2, 1))
            x = x + s.mat(p + "self_attn.o_proj", a.ravel())
            h = s.norm(p + "post_attention_layernorm", x)
            u = s.mat(p + "mlp.gate_proj", h)
            x = x + s.mat(p + "mlp.down_proj", u / (f(1) + expf(-u)) * s.mat(p + "mlp.up_proj", h))
        h = s.norm("norm", x)
        return s.mat("lm_head" if "lm_head.weight" in s.t else "embed_tokens", h)


def textbook(cfg, t, toks):
    """whole sequence at once, float64, causal mask"""
    t = {k.removeprefix("model."): v.astype(np.float64) for k, v in t.items()}
    H, K, D, T = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], len(toks)
    ang = np.outer(np.arange(T), cfg["rope_theta"] ** (-np.arange(0, D, 2) / D))
    rot = np.exp(1j * ang)

    def rope(v):
        z = (v[..., :D // 2] + 1j * v[..., D // 2:]) * rot
        return np.concatenate([z.real, z.imag], -1)

    def norm(n, x):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + cfg["rms_norm_eps"]) * t[n + ".weight"]

    x = t["embed_tokens.weight"][toks]
    for l in range(cfg["num_hidden_layers"]):
        p = f"layers.{l}."
        h = norm(p + "input_layernorm", x)
        q, k, v = ((h @ t[p + f"self_attn.{n}_proj.weight"].T).reshape(T, -1, D).transpose(1, 0, 2) for n in "qkv")
        q, k, v = rope(q), np.repeat(rope(k), H // K, 0), np.repeat(v, H // K, 0)
        s = q @ k.transpose(0, 2, 1) / math.sqrt(D)
        s = np.where(np.tri(T, dtype=bool), s, -np.inf)
        w = np.exp(s - s.max(-1, keepdims=True))
        a = (w / w.sum(-1, keepdims=True)) @ v
        x = x + a.transpose(1, 0, 2).reshape(T, -1) @ t[p + "self_attn.o_proj.weight"].T
        h = norm(p + "post_attention_layernorm", x)
        u = h @ t[p + "mlp.gate_proj.weight"].T
        x = x + (u / (1 + np.exp(-u)) * (h @ t[p + "mlp.up_proj.weight"].T)) @ t[p + "mlp.down_proj.weight"].T
    return norm("norm", x) @ t.get("lm_head.weight", t["embed_tokens.weight"]).T


def run(d, ids, n, *extra):
    lg = os.path.join(d, "logits" + "".join(extra[:1]) + ".bin")
    o = subprocess.run([exe, d, "--ids", ",".join(map(str, ids)), "--n", str(n), "--logits", lg, *extra],
                       capture_output=True, text=True)
    if o.returncode == 75:
        raise SystemExit(75)
    if o.returncode:
        raise SystemExit(f"FAIL exit {o.returncode}: {o.stderr}")
    return [int(v) for v in o.stdout.split()], np.fromfile(lg, np.uint32), o.stderr


bad = 0
strict = "--tolerant" not in sys.argv
cases = [
    # name, seed, dim, ffn, layers, heads, kv, hd, vocab, tie, theta, eps, kind, files, extra
    ("f32 grouped heads", 1, 64, 176, 3, 4, 2, 16, 320, False, 10000.0, 1e-5, "F32", 1, []),
    ("f16 two files", 2, 96, 250, 2, 6, 3, 16, 300, False, 500000.0, 1e-5, "F16", 2, []),
    ("bf16 tied, one key head", 3, 128, 344, 2, 4, 1, 32, 512, True, 10000.0, 1e-6, "BF16", 1, []),
    ("bf16 through staging", 3, 128, 344, 2, 4, 1, 32, 512, True, 10000.0, 1e-6, "BF16", 1, ["--staging"]),
    ("f32 wide heads, 100 tokens", 4, 70, 130, 2, 5, 5, 20, 257, False, 10000.0, 1e-5, "F32", 1, ["--ctx", "128"]),
]
if "--large" in sys.argv:
    cases = [("bf16 135M weights, 30 layers", 5, 576, 1536, 30, 9, 3, 64, 49152, True, 10000.0, 1e-5, "BF16", 1, [])]
ready = []
pool = ThreadPoolExecutor(2)
for name, seed, dim, ffn, layers, heads, kv, hd, vocab, tie, theta, eps, kind, files, extra in cases:
    cfg, t = make(seed, dim, ffn, layers, heads, kv, hd, vocab, tie, theta, eps, kind)
    d = os.path.join(work, f"m{seed}")
    if not extra or extra[0] != "--staging":
        write_model(d, cfg, t, kind, files)
    ids = [int(v) for v in np.random.default_rng(seed).integers(0, vocab, 9 if "100" not in name else 70)]
    n = 30 if "100" in name else 4 if "135M" in name else 24
    ready.append((name, vocab, cfg, t, ids, n, pool.submit(run, d, ids, n, *extra)))
for name, vocab, cfg, t, ids, n, job in ready:
    got, lg, err = job.result()
    lg = lg.reshape(-1, vocab)
    m = Exact(cfg, t)
    want, ref, pos = [], [], 0
    for pos, tok in enumerate(ids):
        y = m.step(tok, pos)
    for k in range(n):
        ref.append(y)
        want.append(int(y.argmax()))
        if k + 1 < n:
            y = m.step(want[-1], len(ids) + k)
    ref = np.stack(ref)
    differ = int((ref.view(np.uint32) != lg).sum())
    gf = lg.view(f)
    tb = textbook(cfg, t, ids + got[:-1])[len(ids) - 1:]
    worst = float(np.abs(tb - gf).max() / np.abs(tb).max())
    ok = (differ == 0 and got == want if strict else True) and worst < 2e-5 and [int(v) for v in tb.argmax(1)] == got
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: {len(got)} tokens, {differ} of {lg.size} logits differ from exact, "
          f"worst relative gap to textbook {worst:.1e}")
print(err.strip())
# negative control: one changed weight must change the logits
cfg, t = make(1, 64, 176, 1, 4, 2, 16, 320, False, 10000.0, 1e-5, "F32")
d = os.path.join(work, "neg")
write_model(d, cfg, t, "F32")
a = run(d, [1, 2, 3], 2)[1]
t["model.layers.0.self_attn.k_proj.weight"][3, 5] += f(.5)
write_model(d, cfg, t, "F32")
same = np.array_equal(a, run(d, [1, 2, 3], 2)[1])
bad += same
print("FAIL" if same else "PASS", "negative control: one changed key weight changes the logits")
# refusals: each of these asks for something this runtime does not compute
for what, edit in (("rope scaling", {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}), ("experts", {"num_experts": 4}),
                   ("wrong shape", {"intermediate_size": 180})):
    json.dump({**cfg, **edit}, open(os.path.join(d, "config.json"), "w"))
    r = subprocess.run([exe, d, "--ids", "1"], capture_output=True, text=True)
    bad += r.returncode != 4
    print("PASS" if r.returncode == 4 else "FAIL", "refusal:", what, "-", r.stderr.strip().splitlines()[-1][:90])
sys.exit(bad != 0)
