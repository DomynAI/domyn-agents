"""A stand-in for ``llama-server``: a script answering what the engine asks of the real one.

``--version`` and ``--list-devices`` print and exit; otherwise it serves ``/health``,
``/v1/models`` (the ``--alias``) and ``/props`` (the ``-c`` it was given) on ``--port``,
like llama.cpp does, so the engine's lifecycle is tested without a model or a download.
"""

import os
import stat
import sys
from pathlib import Path

SCRIPT = """#!{python}
import json
import sys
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


def free_port_range(width: int = 20) -> range:
    """Ports no other test worker, and not a real server in 19000-19099, will use."""
    base = 30000 + (os.getpid() % 3000) * 10
    return range(base, base + width)
