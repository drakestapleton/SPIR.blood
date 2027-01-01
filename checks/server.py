#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Check the HTTP server on a small synthetic model made by checks/llama.py.

usage: server.py SPIR_BLOOD MODEL_DIR      (MODEL_DIR: a model with at least 300 tokens, for example WORKDIR/m3)
"""
import json, os, shutil, socket, subprocess, sys, time, urllib.request, urllib.error

exe, src = sys.argv[1:3]
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print(("PASS " if ok else "FAIL ") + what)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


class Server:
    def __init__(s, d):
        s.port = free_port()
        s.p = subprocess.Popen([exe, d, "--serve", str(s.port)], stderr=subprocess.PIPE)
        for line in s.p.stderr:
            if b"listening" in line:
                break

    def raw(s, parts, pause=0.05):
        with socket.create_connection(("127.0.0.1", s.port), 30) as c:
            for p in parts:
                c.sendall(p)
                time.sleep(pause)
            out = b""
            while True:
                g = c.recv(65536)
                if not g:
                    return out
                out += g

    def post(s, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{s.port}/v1/completions", data)
        try:
            with urllib.request.urlopen(r, timeout=60) as h:
                return h.status, json.loads(h.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def stop(s):
        s.p.terminate()
        s.p.wait()


def cli(d, ids, n):
    o = subprocess.run([exe, d, "--ids", ",".join(map(str, ids)), "--n", str(n)], capture_output=True, text=True, check=True)
    return [int(v) for v in o.stdout.split()]


s = Server(src)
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
s.stop()

d = src.rstrip("/") + "-tok"
shutil.rmtree(d, ignore_errors=True)
shutil.copytree(src, d)
m = byte_map()
vocab = {m[b]: b for b in range(256)}
for i, w in enumerate(["hel", "hello", " wor", " world", "é", "日本"]):
    vocab["".join(m[c] for c in w.encode())] = 256 + i
json.dump({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}},
          open(os.path.join(d, "tokenizer.json"), "w"), ensure_ascii=False)
s = Server(d)
st, r = s.post({"prompt": "hello world é日本!", "max_tokens": 8})
want = cli(d, [257, 259, 32, 260, 261, 33], 8)
check(st == 200 and r["choices"][0]["tokens"] == want and r["usage"]["prompt_tokens"] == 6, "tokenizer.json: longest match encoding")
back = {v: bytes({c: b for b, c in m.items()}[c] for c in k) for k, v in vocab.items()}
text = b"".join(back.get(t, b"") for t in want).decode("utf-8", "replace")
got = r["choices"][0]["text"]
check(got.replace("\ufffd", "") == text.replace("\ufffd", ""), "tokenizer.json: decoded text")
st2, r2 = s.post(b'{"prompt":"\\u0068ello\\u00e9 \\u65e5\\u672c","max_tokens":1}')
check(r2["usage"]["prompt_tokens"] == 4, "escaped characters reach the encoder")
s.stop()
sys.exit(bad != 0)
