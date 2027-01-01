#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Check the HTTP server on a small synthetic model made by checks/llama.py.

usage: server.py SPIR_BLOOD MODEL_DIR      (MODEL_DIR: a model with at least 300 tokens, for example WORKDIR/m3)
"""
import json, os, shutil, socket, subprocess, sys, urllib.request
from client import Server

exe, src = sys.argv[1:3]
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print(("PASS " if ok else "FAIL ") + what)


def byte_map():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    m, n = {}, 0
    for b in range(256):
        if b in keep:
            m[b] = chr(b)
        else:
            m[b] = chr(256 + n)
            n += 1
    return m


def cli(d, ids, n):
    o = subprocess.run([exe, d, "--ids", ",".join(map(str, ids)), "--n", str(n)], capture_output=True, text=True, check=True)
    return [int(v) for v in o.stdout.split()]


s = Server(exe, src)
ids = [5, 17, 200, 33]
st, r = s.post({"prompt": ids, "max_tokens": 12})
check(st == 200 and r["choices"][0]["tokens"] == cli(src, ids, 12), "token prompt: same tokens as the command line")
check(r["usage"] == {"prompt_tokens": 4, "completion_tokens": 12, "total_tokens": 16}, "usage counts")
check(s.post({"prompt": ids, "max_tokens": 12})[1] == r, "the same request again gives the same answer")
st, r = s.post({"max_tokens": 6, "metadata": {"prompt": "not this one"}, "prompt": "h\u00e9\n\"x\""})
check(st == 200 and r["choices"][0]["tokens"] == cli(src, list("hé\n\"x\"".encode()), 6), "text prompt as bytes, escapes, nested key passed over")
with urllib.request.urlopen(f"http://127.0.0.1:{s.port}/health") as h:
    check(json.loads(h.read()) == {"status": "ok"}, "health")
b = json.dumps({"prompt": ids, "max_tokens": 3}).encode()
o = s.raw([b"POST /v1/comple", b"tions HTTP/1.1\r\nHost: x\r\nCONTENT-LENGTH: " + str(len(b)).encode() + b"\r\n\r", b"\n" + b[:7], b[7:]])
check(json.loads(o.split(b"\r\n\r\n", 1)[1])["choices"][0]["tokens"] == cli(src, ids, 3), "a request that arrives in pieces")
check(s.post(b"nonsense")[0] == 400, "no prompt: 400")
check(s.post({"prompt": ""})[0] == 400, "empty prompt: 400")
check(s.post({"prompt": [1, 2, 999999]})[0] == 400, "token outside the vocabulary: 400")
check(s.post({"prompt": [1] * 600})[0] == 400, "prompt longer than the context: 400")
check(s.post({"prompt": ids, "stream": True})[0] == 400, "stream asked for: 400")
check(s.raw([b"GET /x HTTP/1.1\r\n\r\n"]).startswith(b"HTTP/1.1 404"), "unknown path: 404")
with socket.create_connection(("127.0.0.1", s.port)) as c:
    c.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
check(s.post({"prompt": ids, "max_tokens": 2})[0] == 200, "still answering after a client left early")
check(s.post({"messages": [{"role": "user", "content": "x"}]}, "/v1/chat/completions")[0] == 400, "chat without a chat template: 400")
s.stop()


def with_tokenizer(name, pre, merges, template=None):
    d = src.rstrip("/") + name
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(src, d)
    m = byte_map()
    vocab = {m[b]: b for b in range(256)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    added = [{"id": len(vocab) + i, "content": c} for i, c in enumerate(["<|im_start|>", "<|im_end|>"])]
    json.dump({"version": "1.0", "added_tokens": added, "normalizer": None, "pre_tokenizer": pre,
               "model": {"type": "BPE", "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}},
              open(os.path.join(d, "tokenizer.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"chat_template": template}, open(os.path.join(d, "tokenizer_config.json"), "w"), ensure_ascii=False)
    return d, vocab, [a["id"] for a in added]


RULE = {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": True},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}]}
CHAT = ("{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI "
        "assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content']"
        " + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
# "l l" has the lowest rank, so "hello" becomes he + ll + o and never uses "hel"
MERGES = [("l", "l"), ("h", "e"), ("he", "l"), ("o", "r"), ("\u0120", "w"), ("\u0120w", "or")]
d, vocab, mark = with_tokenizer("-tok", RULE, MERGES, CHAT)
s = Server(exe, d)
st, r = s.post({"prompt": "hello world 42", "max_tokens": 8})
ids = [vocab[k] for k in ["he", "ll", "o", "\u0120wor", "l", "d", "\u0120", "4", "2"]]
want = cli(d, ids, 8)
check(st == 200 and r["choices"][0]["tokens"] == want and r["usage"]["prompt_tokens"] == 9, "tokenizer.json: pairs merge lowest rank first")
back = {v: bytes({c: b for b, c in byte_map().items()}[c] for c in k) for k, v in vocab.items()}
text = b"".join(back.get(t, b"") for t in want).decode("utf-8", "replace")
check(r["choices"][0]["text"].replace("\ufffd", "") == text.replace("\ufffd", ""), "tokenizer.json: decoded text")
st, r = s.post(b'{"prompt":"\\u0068ello\\u00e9 \\ud83c\\udf89","max_tokens":1}')
check(r["usage"]["prompt_tokens"] == 10, "escaped characters reach the encoder")
b = lambda x: [vocab[k] for k in x]
say = lambda role, body: [mark[0], *b(role), 10, *b(body), mark[1], 10]
st, r = s.post({"max_tokens": 5, "messages": [{"role": "system", "content": "x"}, {"content": "\"", "role": "user"}]}, "/v1/chat/completions")
want = cli(d, say("system", "x") + say("user", '"') + [mark[0], *b("assistant"), 10], 5)
check(st == 200 and r["choices"][0]["tokens"] == want and r["choices"][0]["message"]["role"] == "assistant", "chat: the model's own template")
for what, body in {"messages as text": "x", "no content": [{"role": "user"}], "content in parts": [{"role": "user", "content": []}], "no messages": []}.items():
    check(s.post({"messages": body}, "/v1/chat/completions")[0] == 400, f"chat, {what}: 400")
s.stop()
d, _, _ = with_tokenizer("-other", {"type": "Whitespace"}, MERGES, CHAT)
s = Server(exe, d)
check(s.post({"prompt": "hello"})[0] == 400, "a tokenizer with another rule: text is refused")
check(s.post({"prompt": [1, 2], "max_tokens": 2})[0] == 200, "a tokenizer with another rule: token numbers still work")
s.stop()
sys.exit(bad != 0)
