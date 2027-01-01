# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
"""Start spir-blood as a server and talk to it."""
import atexit, json, socket, subprocess, time, urllib.request, urllib.error


def tool(args, **kw):
    """Run a program that must succeed. Exit 75 means the GPU driver would not open: not run, which is no verdict."""
    r = subprocess.run(args, **kw)
    if r.returncode == 75:
        raise SystemExit(75)
    r.check_returncode()
    return r


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(s, exe, d, extra=()):
        s.port = free_port()
        s.p = subprocess.Popen([exe, d, "--serve", str(s.port), *extra], stderr=subprocess.PIPE)
        atexit.register(s.p.kill)  # also when a check stops with an error
        s.device = ""
        for line in s.p.stderr:
            if line.startswith(b"device: "):
                s.device = line[8:].decode().strip()
            if b"listening" in line:
                return
        raise SystemExit(75 if s.p.wait() == 75 else "FAIL the server did not start")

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

    def post(s, body, path="/v1/completions"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", data)
        try:
            with urllib.request.urlopen(r, timeout=900) as h:
                return h.status, json.loads(h.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def stop(s):
        s.p.terminate()
        s.p.wait()
