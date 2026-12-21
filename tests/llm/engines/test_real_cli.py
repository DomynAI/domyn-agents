"""The real command line, with a real server: ``domyn run``, ``domyn engine`` and their flags.

Every other test calls the code inside the test process. This one starts ``domyn`` as a
program, as a person does, so what only a real process shows is checked: option parsing, the
exit codes, what is printed, a server that has to outlive the command that started it (and
not hold its output pipes open), on Linux, macOS and Windows alike.

It runs through ``cli_launcher.py``, which differs from ``domyn`` in three things only: the
manifest it reads (the tiny model), the cache it starts it with (f16, ``TINY_CACHE_FLAGS``)
and the ports it may take. The home folder is a temporary
one (``HOME``, and ``USERPROFILE`` on Windows), so nothing of a developer's is touched. Skipped
unless ``DOMYN_REAL_ENGINE_TEST=1``, like ``test_real_engine.py``.
"""

import contextlib
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from domyn.agents.interfaces.cli.local_engine import ALLOW_DOWNLOAD_ENV, STOP_ENGINE_ENV

from .fake_llama import free_port_range
from .tiny_model import TINY_SESSION_CONTEXT, real_only

pytestmark = real_only

REPO = Path(__file__).resolve().parents[3]
LAUNCHER = Path(__file__).with_name("cli_launcher.py")

# What `domyn setup` writes for the local provider, with the tiny model's quant and a window
# an agent's own prompt fits in.
CONFIG = f"""\
version: '1.0'
entrypoint: Assistant
llm_providers:
- name: default_provider
  type: local
  model_name: domyn-edge
  quant: tiny
  context_window: {TINY_SESSION_CONTEXT}
  generation_params:
    max_tokens: 64
agents:
- name: Assistant
  description: A test agent
  instruction: ''
  llm_provider: default_provider
"""


def _said(result: subprocess.CompletedProcess[str]) -> str:
    """What a command printed, on one line: a console wraps its output at its own width."""
    return " ".join((result.stdout + result.stderr).split())


@pytest.fixture
def cli(tmp_path: Path) -> Iterator[SimpleNamespace]:
    """A home folder of its own with the project ``p``, and ``domyn(*args)`` to run the real
    command line in it with no input (``stdin`` closed: nobody can be asked anything)."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    project = home / ".domyn" / "projects" / "p"
    project.mkdir(parents=True)
    work.mkdir()
    (project / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (work / "edge.yaml").write_text(CONFIG, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in (ALLOW_DOWNLOAD_ENV, STOP_ENGINE_ENV)}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        PYTHONPATH=str(REPO),
        PYTHONIOENCODING="utf-8",
        DOMYN_TEST_PORT_START=str(free_port_range().start),
        NO_COLOR="1",
    )

    def domyn(*args: str) -> subprocess.CompletedProcess[str]:
        # A timeout, not a wait: a server that kept the command's pipes open would hang here.
        return subprocess.run(
            [sys.executable, str(LAUNCHER), *args],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
        )

    yield SimpleNamespace(home=home, work=work, domyn=domyn, tmp=tmp_path)
    with contextlib.suppress(Exception):
        domyn("engine", "stop")


def test_the_command_line_installs_starts_shares_stops_and_removes(cli: SimpleNamespace) -> None:
    domyn: Callable[..., subprocess.CompletedProcess[str]] = cli.domyn

    # 1. Nothing is installed and nobody can be asked: it refuses, and says what to do.
    refused = domyn("run", "--project", "p", "--no-banner", "hi")
    said = _said(refused)
    assert refused.returncode == 1, said
    assert "Domyn Edge is not installed" in said
    assert "domyn engine install" in said and "--allow-local-download" in said

    # 2. The explicit way: install, with no question asked.
    installed = domyn("engine", "install", "--quant", "tiny")
    assert installed.returncode == 0, _said(installed)
    assert "is installed in" in _said(installed)

    # 3. A session starts the server, answers, and leaves it running with a hint.
    first = domyn("run", "--project", "p", "--no-banner", "Once upon a time")
    said = _said(first)
    assert first.returncode == 0, said
    assert "Starting Domyn Edge" in said and "Completed in" in said, said
    assert "Session closed." in said
    assert "Domyn Edge is still running on port" in said and "domyn engine stop" in said

    # 4. Another command sees it.
    status = _said(domyn("engine", "status"))
    assert "running: yes" in status and "tiny" in status, status

    # 5. A second session uses it and starts nothing.
    second = domyn("run", "--project", "p", "--no-banner", "Once upon a time")
    said = _said(second)
    assert second.returncode == 0, said
    assert "Starting Domyn Edge" not in said and "still running" in said, said

    # 6. Stopping ends it.
    assert "Domyn Edge stopped." in _said(domyn("engine", "stop"))
    assert "running: no" in _said(domyn("engine", "status"))

    # 7. With the flags, a session that starts it stops it on the way out.
    flagged = domyn(
        "run", "--project", "p", "--no-banner", "--allow-local-download",
        "--stop-local-engine", "Once upon a time",
    )  # fmt: skip
    said = _said(flagged)
    assert flagged.returncode == 0, said
    assert "Domyn Edge stopped." in said and "still running" not in said, said
    assert "running: no" in _said(domyn("engine", "status"))

    # 8. Remove deletes what was installed.
    removed = domyn("engine", "remove", "--yes")
    assert removed.returncode == 0, _said(removed)
    assert not any((cli.home / ".domyn" / "models").glob("domyn-edge-*"))
    assert not (cli.home / ".domyn" / "engines" / "llama.cpp").exists()


def test_run_headless_never_asks_and_follows_the_same_flags(cli: SimpleNamespace) -> None:
    """The entry point CI and scripts use: no question under any circumstances, a download by
    default (nobody is there to answer), a refusal that says what to do under
    `--ask-local-download`, and the same `--stop-local-engine`."""
    domyn: Callable[..., subprocess.CompletedProcess[str]] = cli.domyn

    def headless(state: str, *flags: str) -> subprocess.CompletedProcess[str]:
        return domyn(
            "run-headless", "--config", "edge.yaml", "--state-dir", str(cli.tmp / state),
            *flags, "Once upon a time",
        )  # fmt: skip

    # 1. Nothing installed and `--ask-local-download`: a refusal, never a question, never a hang.
    refused = headless("s1", "--ask-local-download")
    said = _said(refused)
    assert refused.returncode == 1, said
    assert "Domyn Edge is not installed" in said and "--allow-local-download" in said

    # 2. By default it downloads, starts, completes the task and leaves the server up.
    done = headless("s2")
    said = _said(done)
    assert done.returncode == 0, said
    assert "Domyn Edge is still running on port" in said and "domyn engine stop" in said
    assert "running: yes" in _said(domyn("engine", "status"))

    # 3. `--stop-local-engine` leaves alone a server this command did not start.
    kept = _said(headless("s3", "--stop-local-engine"))
    assert "was already running, so it was left running" in kept, kept
    assert "running: yes" in _said(domyn("engine", "status"))

    # 4. And stops one it did start.
    assert "Domyn Edge stopped." in _said(domyn("engine", "stop"))
    stopped = headless("s4", "--allow-local-download", "--stop-local-engine")
    said = _said(stopped)
    assert stopped.returncode == 0, said
    assert "Domyn Edge stopped." in said and "still running" not in said, said
    assert "running: no" in _said(domyn("engine", "status"))
