"""Background commands under every shell they meet.

``processes.py`` writes shell, not Python: the wrapper, the launch, the reports,
``/ps`` and ``/stop`` are text that whatever ``sh`` the machine has must read the
same way. ``test_processes.py`` runs it on the machine the tests run on, which
in CI is Ubuntu, macOS for a developer and Git Bash on the Windows job. That
missed Alpine three times over, each a hang rather than an error:

- no ``bash`` unless installed, and the wrapper was started with it: nothing ran,
  no exit file was ever written, and every command looked like it was running;
- BusyBox's ``ps`` has no ``-p``, so the process group was never recorded and
  ``/stop`` reported "stopped" while killing nothing;
- in a container the wrapper ends a zombie under a PID 1 that does not reap it
  (the CLI itself, or ``tail``), ``kill -0`` succeeds on a zombie, and ``/ps``
  listed every finished command as running for ever.

So the same scenarios run here on this machine and in containers whose shells
differ: Debian (bash, dash as ``sh``), Alpine with BusyBox alone, Alpine with
bash, and the bare BusyBox image. PowerShell is not among them because it never
runs a command: on Windows commands go to Git Bash, which "this machine" covers
on the Windows job.

The containers' PID 1 is ``tail``, which reaps nothing, as a CLI running inside
Docker does not. They need a Docker with a Linux engine and are skipped without
one; in CI (``CI`` set), an image that cannot be pulled fails the test instead,
so the coverage cannot disappear quietly.
"""

# No `from __future__ import annotations`: this reaches the tool modules, which
# need real annotations at construction time.
import asyncio
import os
import shutil
import subprocess
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from domyn.agents.tools.builtin import Workspace, build_backend, processes

# --------------------------------------------------------------------------- #
# Where the shell runs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Image:
    name: str
    has_bash: bool
    """What the image is chosen for, checked by a test so that an image that
    changes under its tag cannot quietly stop testing what it is here for."""


IMAGES = {
    "debian-bash-dash": Image("debian:bookworm-slim", has_bash=True),
    "alpine-busybox": Image("alpine:3.20", has_bash=False),
    "alpine-bash": Image("bash:5.2", has_bash=True),
    "busybox": Image("busybox:1.36", has_bash=False),
}

THIS_MACHINE = "this-machine"

Run = Callable[[str], Awaitable[str]]


def _docker_problem() -> str | None:
    """Why the containers cannot run here, or None when they can."""
    if shutil.which("docker") is None:
        return "docker is not installed"
    try:
        engine = subprocess.run(
            ["docker", "info", "--format", "{{.OSType}}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "docker does not answer"
    if engine.returncode != 0:
        return "docker is not running"
    # The Windows runners have Docker with Windows containers only.
    if engine.stdout.strip() != "linux":
        return f"docker runs {engine.stdout.strip() or 'unknown'} containers, not Linux ones"
    return None


def _start_container(image: Image) -> str:
    pulled = subprocess.run(
        ["docker", "pull", "-q", image.name], capture_output=True, text=True, timeout=300
    )
    if pulled.returncode != 0:
        reason = f"cannot pull {image.name}: {pulled.stderr.strip()[-300:]}"
        if os.environ.get("CI"):
            pytest.fail(reason)
        pytest.skip(reason)
    name = f"domyn-shell-test-{uuid.uuid4().hex[:12]}"
    # No --init: the point is a PID 1 that reaps nothing.
    command = ["docker", "run", "-d", "--rm", "--name", name, "-w", "/work", image.name]
    started = subprocess.run(
        [*command, "tail", "-f", "/dev/null"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if started.returncode != 0:
        pytest.fail(f"cannot start {image.name}: {started.stderr.strip()[-300:]}")
    return name


def _in_container(name: str) -> Run:
    async def run(script: str) -> str:
        process = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            name,
            "sh",
            "-c",
            script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(process.communicate(), timeout=120)
        return out.decode("utf-8", "replace")

    return run


@pytest.fixture(scope="module")
def _containers() -> Iterator[dict[str, str]]:
    """One container per image for the whole module, started when first asked."""
    started: dict[str, str] = {}
    yield started
    for name in started.values():
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


@pytest.fixture(params=[THIS_MACHINE, *IMAGES])
def shell(request: pytest.FixtureRequest, tmp_path: Path, _containers: dict[str, str]) -> Run:
    """Runs one shell script where the parameter says, and returns its stdout."""
    where = request.param
    if where == THIS_MACHINE:
        backend = build_backend("local", Workspace.at(tmp_path), isolate_environment=False)

        async def run(script: str) -> str:
            return (await backend.run(script, timeout=120)).stdout

        return run

    problem = _docker_problem()
    if problem:
        pytest.skip(problem)
    if where not in _containers:
        _containers[where] = _start_container(IMAGES[where])
    return _in_container(_containers[where])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _record(command: str) -> processes.ProcessRecord:
    # A conversation of its own per test: a container is shared by the module.
    return processes.new_record(command, conversation=uuid.uuid4().hex[:8])


async def _launch(
    run: Run, record: processes.ProcessRecord, **kw: object
) -> processes.ProcessState:
    out = await run(processes.build_launch(record, **kw))  # type: ignore[arg-type]
    return processes.parse_report(out, record, from_cursor=False)


async def _probe(run: Run, record: processes.ProcessRecord) -> processes.ProcessState:
    return processes.parse_report(
        await run(processes.build_probe(record)), record, from_cursor=True
    )


async def _until(condition: Callable[[], Awaitable[bool]], timeout: float = 30.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await condition():
            return True
        await asyncio.sleep(0.2)
    return await condition()


async def _finished(run: Run, record: processes.ProcessRecord) -> bool:
    return not (await _probe(run, record)).running


async def _wrapper_gone(run: Run, record: processes.ProcessRecord) -> bool:
    """The wrapper has left, its last compaction included: a reaped pid is gone,
    a zombie's state says Z."""
    out = await run(
        f"P=$(cat {record.dir}/run.pid); "
        f"if {processes._alive('$P')}; then echo alive; else echo gone; fi"
    )
    return out.strip() == "gone"


# --------------------------------------------------------------------------- #
# The scenarios
# --------------------------------------------------------------------------- #

pytestmark = pytest.mark.asyncio


async def test_the_image_has_the_shell_it_is_chosen_for(
    shell: Run, request: pytest.FixtureRequest
) -> None:
    where = request.node.callspec.params["shell"]
    if where == THIS_MACHINE:
        pytest.skip("this machine is whatever it is")
    found = (await shell("command -v bash || echo none")).strip()
    assert (found != "none") is IMAGES[where].has_bash, found


async def test_a_command_reports_its_output_and_exit_code(shell: Run) -> None:
    record = _record("echo out; echo err >&2; exit 3")
    state = await _launch(shell, record, yield_s=10)
    assert not state.running, "the command never finished: did the wrapper start?"
    assert state.exit_code == 3
    assert state.out.strip() == "out"
    assert state.err.strip() == "err"


async def test_input_reaches_the_command(shell: Run) -> None:
    record = _record("read -r line; echo got-$line")
    state = await _launch(shell, record, yield_s=10, stdin="ciao\n")
    assert state.exit_code == 0
    assert state.out.strip() == "got-ciao"


async def test_a_command_that_finished_is_not_listed_as_running(shell: Run) -> None:
    """``/ps`` after a command ended on its own, its wrapper possibly a zombie."""
    record = _record("sleep 1; echo done")
    state = await _launch(shell, record, yield_s=0.2)
    assert state.running
    assert await _until(lambda: _finished(shell, record)), "it never finished"
    assert await _until(lambda: _wrapper_gone(shell, record)), "the wrapper never left"

    swept = processes.parse_sweep(await shell(processes.build_sweep([record])))
    assert swept[record.handle]["running"] is False
    assert swept[record.handle]["exit_code"] == 0

    found = processes.parse_discover(await shell(processes.build_discover(record.conversation)))
    assert found[record.handle]["running"] is False

    stopped = await shell(processes.build_kill(record, grace=0))
    assert "not running" in stopped, "a finished command was reported stopped"
    assert not (await _probe(shell, record)).killed


async def test_a_running_command_is_found_and_stopped_with_its_children(shell: Run) -> None:
    record = _record("( while true; do echo tick; sleep 0.2; done ) & wait")
    state = await _launch(shell, record, yield_s=1)
    assert state.running

    group = (await shell(f"cat {record.dir}/run.pgid")).strip()
    assert group.isdigit(), f"no process group recorded: {group!r}"

    found = processes.parse_discover(await shell(processes.build_discover(record.conversation)))
    assert found[record.handle]["running"] is True
    assert "tick" in found[record.handle]["command"]

    assert "stopped" in await shell(processes.build_kill(record, grace=0))
    assert await _until(lambda: _finished(shell, record))
    stopped = await _probe(shell, record)
    assert stopped.killed

    # Nothing of the group is left writing: the subshell was a child of the
    # command, not the process the pid names.
    await asyncio.sleep(1)
    assert (await _probe(shell, record)).out_bytes == stopped.out_bytes, "a child survived"


async def test_the_lifetime_limit_stops_it(shell: Run) -> None:
    record = _record("while true; do echo tick; sleep 0.2; done")
    state = await _launch(shell, record, yield_s=0.2, max_lifetime=1, grace=0)
    assert state.running
    assert await _until(lambda: _finished(shell, record)), "the watchdog never fired"
    assert (await _probe(shell, record)).killed_by_lifetime


async def test_a_noisy_log_is_kept_under_its_cap(
    shell: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compactor is the most shell-heavy part: ``head -c``, ``tail -c +N``,
    ``seq``, ``wc -c`` and ``mkdir`` as a lock, all in BusyBox flavours here."""
    monkeypatch.setattr(processes, "LOG_COMPACT_AT", 20_000)
    monkeypatch.setattr(processes, "LOG_HEAD_BYTES", 2_000)
    monkeypatch.setattr(processes, "LOG_TAIL_BYTES", 5_000)
    record = _record("i=0; while [ $i -lt 20000 ]; do echo line-$i; i=$((i+1)); done")
    await _launch(shell, record, yield_s=0.2)
    assert await _until(lambda: _finished(shell, record), timeout=60)
    assert await _until(lambda: _wrapper_gone(shell, record), timeout=60)

    size, cut, last = (
        await shell(
            f"wc -c < {record.dir}/out.log | tr -d ' '; "
            f"cat {record.dir}/out.log.cut; tail -n 1 {record.dir}/out.log"
        )
    ).split()
    assert int(size) <= 20_000, f"{size} bytes kept"
    assert int(cut) > 0
    assert last == "line-19999", "the end of the log was lost"


async def test_a_command_whose_wrapper_has_not_started_yet_is_not_finished(shell: Run) -> None:
    """A launch returns before the wrapper writes its first line, `run.pid`. On a slow
    machine (Git Bash on a loaded Windows runner) a look in that gap found no pid and
    no exit file and called the command finished, with no exit code: a test read the
    log before the command had run."""
    record = _record("true")
    now = (await shell("echo ${EPOCHSECONDS:-$(date +%s)}")).strip()
    await shell(
        f"mkdir -p {record.dir} && echo {now} > {record.dir}/run.started && "
        f": > {record.dir}/out.log && : > {record.dir}/err.log"
    )
    state = await _probe(shell, record)
    assert state.running and state.exit_code is None

    # Bounded: a wrapper that never starts must not look alive for ever.
    await shell(f"echo 1 > {record.dir}/run.started")
    assert not (await _probe(shell, record)).running


async def test_a_sweep_counts_a_command_that_is_still_starting(shell: Run) -> None:
    record = _record("true")
    now = (await shell("echo ${EPOCHSECONDS:-$(date +%s)}")).strip()
    await shell(f"mkdir -p {record.dir} && echo {now} > {record.dir}/run.started")
    out = await shell(processes.build_sweep([record]))
    assert out.split()[1] == "1", out


async def test_an_empty_pid_is_never_alive(shell: Run) -> None:
    """bash refuses `kill -0 ""`; busybox reads it as pid 0, its own process group, and
    succeeds, so a command with no pid file looked alive there for ever."""
    out = await shell(f"P=; if {processes._alive('$P')}; then echo alive; else echo dead; fi")
    assert out.strip() == "dead"
