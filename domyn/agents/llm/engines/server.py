"""The llama.cpp server as a process: where it lives, whether it is up, starting and stopping it.

One server per machine, shared by every session and every project, left running when a
session ends. What ties a later session to it is a small state file under
``~/.domyn/engines/``; a lock file makes two sessions that start together load the model
once. Nothing here knows about downloads or about how much memory there is.
"""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import httpx
import psutil

from domyn.agents.core.user_agent import with_user_agent
from domyn.agents.llm.engines.errors import LocalEngineError
from domyn.agents.logger import get_logger

PORT_RANGE = range(19000, 19100)
"""Where a server is started: the first free port. Ours by convention, so a search for a
running server probes these and no others."""

IDLE_SECONDS = 900
"""After this long idle the server unloads the model and the KV cache (llama.cpp's
``--sleep-idle-seconds``); the process stays and the next request reloads it."""

HEALTH_TIMEOUT_SECONDS = 180.0
STOP_GRACE_SECONDS = 10.0
CHECK_TIMEOUT_SECONDS = 120.0
"""How long the one-token check may take: a sleeping server reloads its model first."""


class ServerError(LocalEngineError):
    """The server could not be started or reached. The message is for the person."""


class ServerBusyError(ServerError):
    """The server did not answer the check in time. It has one slot, so a long answer to
    another session keeps a healthy server from answering: this is not proof it is broken."""


def default_engines_dir() -> Path:
    # Looked up when asked, not bound at import, so tests can point it elsewhere. The real
    # `~/.domyn`, never the active project's folder: one server and one install per
    # machine, whichever project a session runs.
    return Path.home() / ".domyn" / "engines"


@dataclass(frozen=True)
class ServerState:
    pid: int
    port: int
    alias: str
    build: int
    quant: str
    context: int
    variant: str
    model_path: str
    idle_seconds: int
    started_at: float
    process_started: float
    """When the process ``pid`` names started, as the operating system says (``psutil``'s
    ``create_time``): what tells the server from a later process given the same pid."""
    process_start_ticks: int | None = None
    """On Linux, field 22 of ``/proc/<pid>/stat``: the start time in clock ticks since
    boot. Unlike ``create_time`` it does not move when the system clock is set."""
    boot_id: str | None = None
    """On Linux, ``/proc/sys/kernel/random/boot_id`` when the server started, so a
    record from before a reboot never matches a process with the same ticks."""

    @property
    def process_identity(self) -> tuple[int, str] | None:
        if self.process_start_ticks is None or self.boot_id is None:
            return None
        return (self.process_start_ticks, self.boot_id)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"


def state_path(engines_dir: Path, alias: str) -> Path:
    return engines_dir / f"{alias}.json"


def log_path(engines_dir: Path, alias: str) -> Path:
    return engines_dir / f"{alias}.log"


def read_state(path: Path) -> ServerState | None:
    """The recorded server, or ``None`` for a missing, unreadable or foreign file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ServerState(**raw)
    except (OSError, ValueError, TypeError):
        return None


def write_state(path: Path, state: ServerState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
    os.replace(scratch, path)


def remove_state(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


_children: dict[int, subprocess.Popen[bytes]] = {}
"""The servers this process started. A child that exited stays a zombie until it is
waited for, and a zombie still answers ``kill(pid, 0)``: asking the ``Popen`` is the
only way to tell a server we started has gone."""


_exit_codes: dict[int, int] = {}
"""How each server this process started ended, kept when it is noticed: a start that
fails says why from its exit code where the process printed nothing (Windows, for a
library it could not load)."""


def exit_code(pid: int) -> int | None:
    """The exit code of a server this process started and saw end, else ``None``."""
    return _exit_codes.get(pid)


START_TIME_TOLERANCE = 1.0
"""How far, in seconds, a process's start time may be from the recorded one and still be
the same process. Linux derives it from the boot time, which a clock step can move a
little; a later process given the same pid cannot start within a second of one that still
held it."""


def _owner(process: psutil.Process) -> int | str:
    """Who runs ``process``: its real uid on POSIX, its user name on Windows."""
    if sys.platform == "win32":  # pragma: no cover - Windows only
        return process.username()
    return process.uids().real


def process_started(pid: int) -> float | None:
    """When ``pid`` started (``psutil``'s ``create_time``), or ``None`` if it cannot be read."""
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def process_identity(pid: int) -> tuple[int, str] | None:
    """A clock-proof identity for ``pid`` on Linux, or ``None`` elsewhere/unreadable.

    Field 22 of ``/proc/<pid>/stat`` counts clock ticks since boot, so setting the
    system clock cannot move it the way it moves ``create_time`` (which adds the
    boot wall-clock time). The boot id keeps a pre-reboot record from matching.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        # comm (field 2) is parenthesised and may contain spaces or parentheses;
        # fields after it start at field 3, so field 22 is index 19 of the rest.
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None
    return (ticks, boot_id) if boot_id else None


def pid_alive(
    pid: int, started: float | None = None, identity: tuple[int, str] | None = None
) -> bool:
    """Whether ``pid`` is a running process of this user's, and, given ``started``, the one
    that started then.

    Another user's process counts as not alive: no server of ours runs under another user,
    and the state file outlives a reboot, after which its pid can name anyone's process. The
    owner is compared, never inferred from being allowed to signal or open it, which root,
    an elevated administrator or ``SYSTEM`` always is. ``started`` tells the recorded server
    from a later process of this user's given the same pid, which Windows does quickly."""
    if pid <= 0:
        return False
    child = _children.get(pid)
    if child is not None:
        code = child.poll()
        if code is not None:
            _exit_codes[pid] = code
            del _children[pid]
            return False
        if started is None and identity is None:
            return True
    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return False
        if _owner(process) != _owner(psutil.Process()):
            return False
        if identity is not None:
            return process_identity(pid) == identity
        return started is None or abs(process.create_time() - started) <= START_TIME_TOLERANCE
    except psutil.Error:
        return False


@contextlib.contextmanager
def file_lock(path: Path, timeout: float = 1800.0) -> Iterator[None]:
    """An exclusive lock on ``path`` that the operating system drops if the process dies.

    ``fcntl`` on POSIX, ``msvcrt`` on Windows. Waits up to ``timeout`` seconds: whoever
    holds it may be downloading the model.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        _acquire(handle, path, timeout)
        try:
            yield
        finally:
            _release(handle)


def _acquire(handle: BinaryIO, path: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            if sys.platform == "win32":  # pragma: no cover - Windows only
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise ServerError(
                    f"another domyn is starting Domyn Edge and did not finish ({path})"
                ) from None
            time.sleep(0.2)


def _release(handle: BinaryIO) -> None:
    try:
        if sys.platform == "win32":  # pragma: no cover - Windows only
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def port_is_free(port: int) -> bool:
    """Whether ``port`` can be bound on the loopback now.

    Decided by binding it, so a port Windows reserves (which refuses with a permission
    error) counts as taken like one another program holds."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if sys.platform != "win32":
            # As the server itself binds: a port its predecessor just released is in
            # TIME_WAIT for up to a minute, and is free. On Windows the option means
            # "share the port with a live listener", which is the opposite of the question.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def pick_port(ports: range = PORT_RANGE, *, skip: frozenset[int] = frozenset()) -> int:
    for port in ports:
        if port not in skip and port_is_free(port):
            return port
    raise ServerError(
        f"no free port between {ports.start} and {ports.stop - 1}: stop whatever uses them, "
        "or `domyn engine stop` if it is a server of ours"
    )


def _client(timeout: float = 3.0) -> httpx.Client:
    # trust_env off: a proxy variable must never route a loopback request elsewhere.
    return httpx.Client(timeout=timeout, trust_env=False, headers=with_user_agent())


@dataclass(frozen=True)
class Probe:
    alias: str
    sleeping: bool


def probe(port: int, timeout: float = 3.0) -> Probe | None:
    """What answers on ``port`` if it is a llama.cpp server, else ``None``.

    Asks only for ``/v1/models`` and ``/props``: neither wakes a sleeping server or
    resets its idle timer."""
    base = f"http://127.0.0.1:{port}"
    try:
        with _client(timeout) as client:
            listing = client.get(f"{base}/v1/models")
            if listing.status_code != 200:
                return None
            data = listing.json().get("data") or []
            alias = str(data[0].get("id")) if data else ""
            sleeping = False
            props = client.get(f"{base}/props")
            if props.status_code == 200:
                sleeping = bool(props.json().get("is_sleeping"))
    except (httpx.HTTPError, ValueError, AttributeError, IndexError):
        return None
    return Probe(alias=alias, sleeping=sleeping)


def healthy(port: int, timeout: float = 3.0) -> bool:
    try:
        with _client(timeout) as client:
            return client.get(f"http://127.0.0.1:{port}/health").status_code == 200
    except httpx.HTTPError:
        return False


def find_running(alias: str, ports: range = PORT_RANGE) -> int | None:
    """The port of a server with ``alias`` among ``ports``, when the state file is lost.

    Only ports something listens on are asked, and only ours."""
    for port in ports:
        if port_is_free(port):
            continue
        found = probe(port, timeout=1.0)
        if found is not None and found.alias == alias:
            return port
    return None


def spawn(command: list[str], log: Path, env: dict[str, str] | None = None) -> int:
    """Start ``command`` detached from this process and return its pid.

    It must outlive the session, the terminal and Ctrl-C: a new session on POSIX, a
    detached process in its own group on Windows. Its output goes to ``log``, truncated.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    creationflags = 0
    new_session = False
    if sys.platform == "win32":  # pragma: no cover - Windows only
        creationflags = sum(
            getattr(subprocess, flag, 0)
            for flag in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW")
        )
    else:
        new_session = True
    with open(log, "wb") as out:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                close_fds=True,
                creationflags=creationflags,
                start_new_session=new_session,
            )
        except OSError as exc:
            raise ServerError(f"could not start {command[0]} ({type(exc).__name__})") from exc
    _children[process.pid] = process
    return int(process.pid)


def log_tail(log: Path, lines: int = 4) -> str:
    """The last non-empty lines of a server's log, for an error message: what it said as it died."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    last = [line.strip() for line in text.splitlines() if line.strip()][-lines:]
    return " | ".join(line[:300] for line in last)


STATUS_DLL_NOT_FOUND = 0xC0000135
"""The exit code Windows gives a program that needs a DLL it cannot find. It prints
nothing: the process just ends, so the code is all there is to read."""


def explain_start_failure(output: str, exit_code: int | None = None) -> str:
    """What to do about a start failure whose output or exit code is known to mean something."""
    if exit_code is not None and exit_code & 0xFFFFFFFF == STATUS_DLL_NOT_FOUND:
        return (
            " Windows could not load a library llama.cpp needs: install the Microsoft Visual "
            "C++ Redistributable (https://aka.ms/vs/17/release/vc_redist.x64.exe, or "
            "vc_redist.arm64.exe on an ARM machine) and run again."
        )
    if "libgomp" in output:
        return (
            " llama.cpp needs the OpenMP runtime: `apt install libgomp1` (Debian, Ubuntu) "
            "or `dnf install libgomp` (Fedora)."
        )
    if "GLIBC" in output or "libstdc++" in output:
        return " This system's C library is older than the llama.cpp build needs."
    if "Insufficient Memory" in output or "OutOfMemory" in output or "out of memory" in output:
        return " The GPU ran out of memory loading the model: close other programs and run again."
    return ""


def wait_until_healthy(
    port: int, pid: int, log: Path, timeout: float = HEALTH_TIMEOUT_SECONDS
) -> None:
    """Wait for ``/health`` to answer, or say why the server never did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if healthy(port, timeout=2.0):
            return
        if not pid_alive(pid):
            tail = log_tail(log)
            raise ServerError(
                f"the server exited while starting"
                f"{': ' + tail if tail else ''}."
                f"{explain_start_failure(tail, exit_code(pid))} Its log is {log}"
            )
        time.sleep(0.5)
    raise ServerError(f"the server did not become ready in {timeout:g} s; its log is {log}")


def check_answers(port: int, alias: str, log: Path, timeout: float = CHECK_TIMEOUT_SECONDS) -> None:
    """Send the server one real request, a one-token chat completion, or say why it failed.

    ``/health`` is not enough: llama.cpp answers it, and says "model loaded", even when the
    GPU ran out of memory while loading, and then fails every request with "Compute error.".
    A chat completion goes through the chat template and a decode, as a session's would.
    Raises ``ServerBusyError`` when no answer came in ``timeout`` and ``ServerError`` for
    any other failure, with the server's own message and a hint read from its log."""
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }
    try:
        with _client(timeout) as client:
            response = client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload)
    except httpx.TimeoutException as exc:
        raise ServerBusyError(
            f"the server did not answer a test request in {timeout:g} s; its log is {log}"
        ) from exc
    except httpx.HTTPError as exc:
        reason = type(exc).__name__
    else:
        try:
            body = response.json()
        except ValueError:
            body = None
        choices = body.get("choices") if isinstance(body, dict) else None
        if response.status_code == 200 and isinstance(choices, list) and choices:
            return
        error = body.get("error") if isinstance(body, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        reason = str(message) if message else f"HTTP {response.status_code}"
    get_logger().warning(f"engine: the server on port {port} failed a test request: {reason}")
    try:
        output = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        output = ""
    raise ServerError(
        f"the server could not answer a test request ({reason}).{explain_start_failure(output)} "
        f"Its log is {log}"
    )


def terminate(pid: int, grace: float = STOP_GRACE_SECONDS) -> bool:
    """Stop the process: ask, wait up to ``grace`` seconds, then kill. Whether it was running."""
    if not pid_alive(pid):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    get_logger().warning("the engine did not stop when asked and was killed")
    return True
