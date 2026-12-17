"""A stand-in for ``llama-server``: a script answering what the engine asks of the real one.

``--version`` and ``--list-devices`` print and exit; otherwise it serves ``/health``,
``/v1/models`` (the ``--alias``), ``/props`` (the ``-c`` it was given) and a one-token
``/v1/chat/completions`` on ``--port``, like llama.cpp does, so the engine's lifecycle is
tested without a model or a download. ``FAKE_LLAMA_ANSWER_FILE`` names a file holding
``error`` (a 500 "Compute error.", the GPU out of memory) or ``hang`` (no answer).
"""

import functools
import os
import stat
import sys
from pathlib import Path

from domyn.agents.llm.engines.server import port_is_free

SCRIPT = """#!{python}
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
if "--version" in args:
    print("version: 1.1.1 (build {build}, commit fake)")
    sys.exit(0)
if "--list-devices" in args:
    print("Available devices:")
    print("  MTL0: Fake GPU ({memory} MiB, {memory} MiB free)")
    print("  BLAS: Accelerate (0 MiB, 0 MiB free)")
    sys.exit(0)
if "--crash" in args:
    sys.exit(3)


def option(name, default=None):
    return args[args.index(name) + 1] if name in args else default


port = int(option("--port"))
alias = option("--alias", "model")
context = int(option("-c", "4096"))
# Read on every request, so a test can break a server that is already running.
answer_file = os.environ.get("FAKE_LLAMA_ANSWER_FILE")


def answer_mode():
    if answer_file and os.path.exists(answer_file):
        with open(answer_file) as f:
            return f.read().strip()
    return "ok"


if answer_mode() == "error":
    print("E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {{"status": "ok"}})
        elif self.path == "/v1/models":
            self._send(200, {{"data": [{{"id": alias}}]}})
        elif self.path == "/props":
            self._send(200, {{"default_generation_settings": {{"n_ctx": context}}, "is_sleeping": False}})
        else:
            self._send(404, {{}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if self.path != "/v1/chat/completions":
            self._send(404, {{}})
            return
        mode = answer_mode()
        if mode == "error":
            self._send(500, {{"error": {{"code": 500, "message": "Compute error.", "type": "server_error"}}}})
        elif mode == "hang":
            time.sleep(30)
        else:
            message = {{"role": "assistant", "content": "h"}}
            self._send(200, {{"choices": [{{"index": 0, "message": message, "finish_reason": "length"}}]}})


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def write_fake_llama(path: Path, *, build: int = 13304, memory_mib: int = 20000) -> Path:
    """Write the script at ``path`` (a ``llama-server`` file) and make it executable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        SCRIPT.format(python=sys.executable, build=build, memory=memory_mib), encoding="utf-8"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


PORT_BLOCK = 20
PORT_FLOOR = 20000
PORT_CEILING = 32000
"""Below Linux's ephemeral ports (32768 and up) and Windows' and macOS's dynamic ones (49152
and up), where a system hands out ports to whatever asks, and above where a developer's
own server lives (19000-19099)."""


@functools.cache
def free_port_range(width: int = PORT_BLOCK) -> range:
    """Ports a test may start servers on: no other test worker, and not a real server in
    19000-19099, will use them, and the system lets a program bind every one of them.

    A block of ``PORT_BLOCK`` per worker (from its process id), so two workers' ranges do not
    overlap. A block that cannot be bound is passed over for another a long step away, not
    the next one, which a neighbouring worker may have: Windows reserves ranges of ports
    (Hyper-V, WinNAT) and refuses a bind there with WinError 10013, which is how the engine
    sees it too, as a port taken. The answer is kept: asked again, a test must get the ports
    it was given, even once one of its own servers is on them.
    """
    width = min(width, PORT_BLOCK)
    blocks = (PORT_CEILING - PORT_FLOOR) // PORT_BLOCK
    first = os.getpid() % blocks
    for step in range(blocks):
        start = PORT_FLOOR + ((first + step * 97) % blocks) * PORT_BLOCK
        candidate = range(start, start + width)
        if all(port_is_free(port) for port in candidate):
            return candidate
    raise RuntimeError(f"no block of {width} free ports between {PORT_FLOOR} and {PORT_CEILING}")
