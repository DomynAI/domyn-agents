"""Fixtures for the whole suite."""

import contextlib
import os
import shlex
import signal
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from domyn.agents.llm import context_window

# A stand-in for the platform, so tests need no ``domyn-platform-sdk``: the ``platform`` fixture.
pytest_plugins = ["tests.fake_platform"]

# Where a background command started by the built-in tools keeps its pid and
# group (`tools/builtin/processes.py`), relative to the workspace it ran in.
_PROCESS_FILES = ".domyn/processes/*/*/run.pgid"
# The same, under a state folder a caller named (`LocalBackend(state_dir=...)`). It
# also matches the first pattern's files: stopping a group twice is a no-op.
_STATE_PROCESS_FILES = "processes/*/*/run.pgid"


def _stop_background_commands(root: Path, pattern: str) -> int:
    """Kill the process group of every background command still running under
    ``root``; return how many were stopped.

    A background command outlives the call that started it by design, for up to
    a day (``DEFAULT_MAX_LIFETIME_S``), so every test that starts one and does not
    stop it leaves it running: one run of ``tests/tools`` left about two hundred,
    which then slowed the timing tests of the next run. The pid is checked alive
    and still in the recorded group first, as ``build_kill`` does, so a reused
    group id is never signalled.
    """
    if os.name == "nt":
        return _stop_background_commands_windows(root, pattern)
    stopped = 0
    for pgid_file in root.glob(pattern):
        with contextlib.suppress(OSError, ValueError):
            pgid = int(pgid_file.read_text(encoding="utf-8").strip())
            pid = int((pgid_file.parent / "run.pid").read_text(encoding="utf-8").strip())
            if pgid <= 1 or os.getpgid(pid) != pgid:
                continue
            os.killpg(pgid, signal.SIGKILL)
            stopped += 1
    return stopped


def _stop_background_commands_windows(root: Path, pattern: str) -> int:
    """The same on Windows, where there are no process groups to signal.

    ``run.pid`` holds the wrapper's pid as Git Bash numbers it (an MSYS pid);
    Git Bash maps it to the Windows one in ``/proc/<pid>/winpid``, and
    ``taskkill /T`` ends that process and everything it started.

    The pid is checked to still be that wrapper first, by its command line
    (``bash .domyn/processes/<conversation>/<handle>/run.sh``), as the POSIX
    path checks the group: a pid is reused once its command has ended, and
    ``taskkill /T`` on a reused one ends whatever tree it now heads. Measured:
    without the check, the cleanup ended the CI step's own shell, pytest with it.
    """
    targets = []
    for pgid_file in root.glob(pattern):
        with contextlib.suppress(OSError, ValueError):
            pid = int((pgid_file.parent / "run.pid").read_text(encoding="utf-8").strip())
            run_sh = "/".join([*pgid_file.parent.parts[-2:], "run.sh"])
            targets.append((pid, run_sh))
    if not targets:
        return 0
    # One line printed per process ended, which is the count returned.
    lines = [
        f'if tr "\\0" " " < /proc/{pid}/cmdline 2>/dev/null | grep -qF -- {shlex.quote(run_sh)} '
        f"&& w=$(cat /proc/{pid}/winpid 2>/dev/null) "
        f"&& taskkill //F //T //PID $w >/dev/null 2>&1; then echo stopped; fi"
        for pid, run_sh in targets
    ]
    with contextlib.suppress(Exception):
        from domyn.agents.tools.builtin.git_bash import find_git_bash

        # The script in the environment, as GitBashBackend sends a line: Git Bash
        # re-reads its command line, single quotes included.
        done = subprocess.run(
            [str(find_git_bash()), "-c", 'eval "$DOMYN_COMMAND"'],
            env={**os.environ, "DOMYN_COMMAND": "\n".join(lines)},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return done.stdout.count("stopped")
    return 0


@pytest.fixture(autouse=True)
def _state_off_the_real_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the remembered CLI state (`state.yaml`) out of the developer's ``~/.domyn``.

    A `Repl` reads it at startup and `/auto` writes it, so a test toggling it
    anywhere in the suite would otherwise turn it on for the next real session.
    """
    from domyn.agents.interfaces.cli.state import CliState

    monkeypatch.setattr(CliState, "path", classmethod(lambda cls: tmp_path / "state.yaml"))


@pytest.fixture(autouse=True)
def _no_update_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never ask PyPI for the latest version, nor write the check's file in ``~/.domyn``.

    `domyn run` checks once a day, and a test run on a released version (the release
    workflow tests the tag) would otherwise reach the network.

    The background thread is never started: it looks the two functions up when it
    runs, so one still running after the test would find them restored, ask PyPI and
    write the real ``~/.domyn/update-check.json``.
    """
    from domyn.agents.interfaces.cli import update_check

    monkeypatch.setattr(update_check, "latest_version", lambda: None)
    monkeypatch.setattr(update_check, "_update_checks_path", lambda: tmp_path / "update-check.json")
    monkeypatch.setattr(update_check, "threading", SimpleNamespace(Thread=_NeverStarted))


class _NeverStarted:
    """A thread whose ``start`` does nothing."""

    def __init__(self, target: Callable[[], None], daemon: bool) -> None:
        pass

    def start(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _no_session_home_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without ``DOMYN_PROJECT_DIR``.

    The built-in tools keep their state in the folder it names (`LocalBackend`), and a
    developer running the suite from a domyn session has it set: every backend a test
    builds would put its venvs and logs in that session's real home folder.
    """
    from domyn.agents.tools.builtin.session import PROJECT_DIR_VAR

    monkeypatch.delenv(PROJECT_DIR_VAR, raising=False)


@pytest.fixture(autouse=True)
def _forget_context_windows() -> None:
    """Start every test with no context window remembered.

    `llm/context_window.py` remembers windows in module-level dicts for as long as
    the process lives, and pytest runs all of a worker's tests in one process. Without
    this, a window one test taught (a rejection stating 32768 for an endpoint and model)
    would still be there in the next test that builds a provider for them, and that test
    would pass or fail depending on which of the two ran first.

    The compaction's record of the reserves it warned about is cleared for the same
    reason: a test expecting the warning would miss it after another had raised it.
    """
    from domyn.agents.planner_strategy.context_management.compaction import window

    context_window._answers.clear()
    context_window._stated.clear()
    context_window._assumed.clear()
    window._warned_reserves.clear()


@pytest.fixture(autouse=True)
def _no_background_commands_left(tmp_path: Path) -> Iterator[None]:
    """After each test, stop the background commands it started.

    Tests run their commands in a workspace under their own ``tmp_path``, at
    most two levels down (``tmp_path`` itself, or a directory in it).

    Scanned from ``tmp_path``, not from the session's base directory as it was
    before: that one holds every test's directory, it grows all run long, and
    two globs over it after each test made the suite quadratic — 1250
    directories by the end of ``tests/cli`` alone, 138s for the suite against
    63s without the scan. A ``tmp_path`` is a handful of entries and belongs to
    the test that is ending. ``pytest_sessionfinish`` still sweeps the whole
    base directory once, for whatever is left deeper.
    """
    yield
    _stop_background_commands(tmp_path, f"**/{_PROCESS_FILES}")
    # And those started with a state folder of their own (`state_dir`, the CLI's).
    _stop_background_commands(tmp_path, f"**/{_STATE_PROCESS_FILES}")


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Whatever a test left deeper, or a test interrupted before its teardown:
    the whole temporary directory, once, as the session ends (Ctrl-C included)."""
    factory = getattr(session.config, "_tmp_path_factory", None)
    if factory is None:
        return
    with contextlib.suppress(OSError, ValueError):
        _stop_background_commands(factory.getbasetemp(), f"**/{_PROCESS_FILES}")
        _stop_background_commands(factory.getbasetemp(), f"**/{_STATE_PROCESS_FILES}")


@pytest.fixture(autouse=True)
def _no_speech_model_downloads(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the speech model (670 MB) off the network and out of ``~/.domyn``.

    A ``LocalTranscriber`` built with its defaults downloads into the real
    ``~/.domyn/models`` the first time it is used, and a test reaching one by
    accident (a ``/voice`` in a REPL test) did exactly that once. Its models
    directory points at a temporary one, and Hugging Face is told it is offline,
    so such a test fails fast instead of downloading.
    """
    from domyn.agents.audio import local

    models: Path = tmp_path_factory.mktemp("models")
    monkeypatch.setattr(local, "_default_models_dir", lambda: models)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture(autouse=True)
def _local_engine_off_the_real_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Domyn Edge's engine keeps llama.cpp builds, a server's state file and the model
    under ``~/.domyn/engines`` and ``~/.domyn/models``, and its server outlives the
    process that starts it. A test must never read the developer's, find their running
    server, or leave files there: both folders are temporary ones, and the ports a test
    server may take are its own, apart from 19000-19099 where a real one lives."""
    from domyn.agents.llm.engines import local_engine, server

    engines: Path = tmp_path_factory.mktemp("engines")
    models: Path = tmp_path_factory.mktemp("edge-models")
    monkeypatch.setattr(server, "default_engines_dir", lambda: engines)
    monkeypatch.setattr(local_engine, "default_models_dir", lambda: models)
    # A llama-server the developer installed must not stand in for the one a test sets up.
    monkeypatch.setattr(local_engine, "on_path", lambda: None)


@pytest.fixture(autouse=True)
def _every_trace_is_a_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the `parent_event_id` of every run of every test, as it ends.

    The tree tests (`tests/runner/test_event_lineage.py`) pin the shape of the flows
    they build; this is what makes every other flow a test of the trace as well:
    each `Runner.run` that ends normally has its parents checked against what the
    conversation holds (`tests/trace_check.py`), so a flow that breaks the tree fails
    where it is tested, not where someone reads a trace.
    """
    import functools

    from domyn.agents.runner import Runner
    from tests.trace_check import problems

    original = Runner.run

    @functools.wraps(original)
    async def checked(self: Runner, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        events = []
        stream = original(self, *args, **kwargs)  # type: ignore[arg-type]
        try:
            async for event in stream:
                events.append(event)
                yield event
        finally:
            # A consumer that walks away closes this generator, not the one it wraps,
            # and `async for` does not close what it iterates: left open, the run's
            # own clean-up (tasks it started) would wait for the garbage collector.
            await stream.aclose()
        if not events:
            return
        names = ("application_name", "user_id")
        given = {**dict(zip(names, args, strict=False)), **kwargs}
        stored = []
        with contextlib.suppress(Exception):
            info = await self.conversation_manager.get_conversation(
                str(given["application_name"]),
                str(given["user_id"]),
                str(events[0].conversation_id),
            )
            stored = info.events_history if info else []
        found = problems(events, stored)
        assert not found, "the trace is not a tree:\n  " + "\n  ".join(found)

    monkeypatch.setattr(Runner, "run", checked)
