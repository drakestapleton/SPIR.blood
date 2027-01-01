#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Check the runtime with a trained model, SmolLM2-135M-Instruct, on the Vulkan device it picks.

usage: model.py SPIR_BLOOD MODEL_DIR WORKDIR [DEVICE]

  tokens   216 texts split exactly as Hugging Face tokenizers splits them (check/tokens.jsonl)
  answers  six chat answers, word for word what llama.cpp 55070e61 wrote from the same weights (check/answers.jsonl)
  scores   next-token scores against a separate float64 NumPy model; the same test must catch one changed tensor
"""
import json, os, shutil, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import Server, tool

exe, model, work = sys.argv[1:4]
dev = ["--device", sys.argv[4]] if len(sys.argv) > 4 else []
here = os.path.dirname(os.path.abspath(__file__))
bad = 0
LIMIT = 1e-4


def check(ok, what):
    global bad
    bad += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def rows(name):
    return [json.loads(l) for l in open(os.path.join(here, name), encoding="utf-8")]


def split(text):
    r = subprocess.run([exe.encode(), model.encode(), b"--tokens", text.encode("utf-8", "surrogatepass")], capture_output=True)
    return [int(v) for v in r.stdout.split()]


def weights(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    w = {}
    for k, t in head.items():
        if k == "__metadata__":
            continue
        a, b = t["data_offsets"]
        raw = np.frombuffer(data, {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[t["dtype"]], offset=a, count=(b - a) // (4 if t["dtype"] == "F32" else 2))
        if t["dtype"] == "BF16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        w[k.removeprefix("model.")] = raw.astype(np.float64).reshape(t["shape"])
    return w


def reference(c, w, ids):
    """next-token scores after ids, in float64, written from the model's definition"""
    d, H, K = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    hd, n = d // H, len(ids)
    norm = lambda x, s: x / np.sqrt((x * x).mean(-1, keepdims=True) + c["rms_norm_eps"]) * s
    ang = np.outer(np.arange(n), c["rope_theta"] ** (-np.arange(0, hd, 2) / hd))
    turn = np.exp(1j * ang)[:, None]

    def rope(x):
        z = (x[..., :hd // 2] + 1j * x[..., hd // 2:]) * turn
        return np.concatenate([z.real, z.imag], -1)

    h = w["embed_tokens.weight"][ids]
    mask = np.triu(np.full((n, n), -np.inf), 1)
    for l in range(c["num_hidden_layers"]):
        m = lambda s: w[f"layers.{l}.{s}.weight"]
        x = norm(h, m("input_layernorm"))
        q = rope((x @ m("self_attn.q_proj").T).reshape(n, H, hd))
        k = rope((x @ m("self_attn.k_proj").T).reshape(n, K, hd))
        v = (x @ m("self_attn.v_proj").T).reshape(n, K, hd)
        k, v = np.repeat(k, H // K, 1), np.repeat(v, H // K, 1)
        a = np.einsum("phd,qhd->hpq", q, k) / np.sqrt(hd) + mask
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        h = h + np.einsum("hpq,qhd->phd", a, v).reshape(n, d) @ m("self_attn.o_proj").T
        x = norm(h, m("post_attention_layernorm"))
        u = x @ m("mlp.gate_proj").T
        h = h + (u / (1 + np.exp(-u)) * (x @ m("mlp.up_proj").T)) @ m("mlp.down_proj").T
    return w.get("lm_head.weight", w["embed_tokens.weight"]) @ norm(h[-1], w["norm.weight"])


def scores(d, ids, out):
    tool([exe, d, "--ids", ",".join(map(str, ids)), "--n", "1", "--logits", out, *dev], capture_output=True)
    return np.fromfile(out, "<f4").astype(np.float64)


def spread(a, b):
    return float((a - b).std() / b.std())


def damaged(d):
    """a copy of the model with one tensor halved"""
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copyfile(os.path.join(model, "config.json"), os.path.join(d, "config.json"))
    b = bytearray(open(os.path.join(model, "model.safetensors"), "rb").read())
    n = struct.unpack_from("<Q", b)[0]
    t = json.loads(bytes(b[8:8 + n]))["model.layers.7.mlp.down_proj.weight"]
    x, y = t["data_offsets"]
    v = np.frombuffer(b, "<u2", (y - x) // 2, 8 + n + x)
    v[(v & 0x7F80) != 0] -= 0x80
    open(os.path.join(d, "model.safetensors"), "wb").write(b)
    return d


def main():
    cases = rows("tokens.jsonl")
    with ThreadPoolExecutor(8) as p:
        wrong = [t for (t, want), got in zip(cases, p.map(split, [t for t, _ in cases])) if got != want]
    check(not wrong, f"tokens: {len(cases) - len(wrong)} of {len(cases)} texts split exactly" + (f", first wrong {wrong[0]!r}" if wrong else ""))
    ids = split("The capital of France is Paris, and the capital of Japan is")
    with ThreadPoolExecutor(2) as p:
        ref = p.submit(reference, json.load(open(os.path.join(model, "config.json"))), weights(os.path.join(model, "model.safetensors")), ids)
        good = p.submit(scores, model, ids, os.path.join(work, "good.bin"))
        hurt = p.submit(lambda: scores(damaged(os.path.join(work, "damaged")), ids, os.path.join(work, "hurt.bin")))
        r, g, b = ref.result(), good.result(), hurt.result()
    shutil.rmtree(os.path.join(work, "damaged"))
    check(len(g) == len(r) and spread(g, r) < LIMIT and g.argmax() == r.argmax(), f"scores: within {spread(g, r):.1e} of NumPy in float64 (limit {LIMIT})")
    check(spread(b, r) > LIMIT, f"control: one changed tensor of 272 moves the scores by {spread(b, r):.1e} and is caught")
    part = rows("answers.jsonl")
    with ThreadPoolExecutor(2) as p:
        servers = list(p.map(lambda _: Server(exe, model, dev), range(2)))
        ask = lambda i: servers[i % 2].post({"messages": [{"role": "user", "content": part[i][0]}], "max_tokens": 48}, "/v1/chat/completions")
        answers = list(p.map(lambda k: [ask(k), ask(k + 2), ask(k + 4)], range(2)))
    s, same = servers[0], 0
    for i, (q, want) in enumerate(part):
        st, a = answers[i % 2][i // 2]
        got = a["choices"][0]["message"]["content"] if st == 200 else str(a)
        same += got == want
        if got != want:
            print(f"  {q}\n   got  {got!r}\n   want {want!r}")
    check(same == 6, f"answers: {same} of 6 word for word what llama.cpp wrote")
    for x in servers:
        x.stop()
    print(f"MODEL_CHECK {'FAIL' if bad else 'PASS'} device={s.device}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
