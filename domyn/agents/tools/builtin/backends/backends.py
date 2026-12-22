"""Resolving a backend by the name a configuration gives it, finding the ones an agent
has, and saying why one could not use Docker.

The outermost module of the package: it knows every backend, and none of them knows
it, which is what lets ``base`` be imported by all the rest without a cycle.

It imports none of them up front: ``build_backend`` checks that this process has the
backend asked for (``DOMYN_ALLOWED_BACKENDS``, ``domyn/agents/settings.py``) and only then
imports its module, so the code of a disabled backend is never loaded.
"""

import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from domyn.agents.tools.builtin.backends.base import (
    BackendUnavailableError,
    CommandBackend,
    refuse_if_disabled,
)
from domyn.agents.tools.builtin.backends.options import DockerBackendOptions
from domyn.agents.tools.builtin.workspace import Workspace

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends.docker import DockerBackend

BACKEND_NAMES: tuple[str, ...] = ("auto", "local", "docker")


def build_backend(
    name: str,
    workspace: Workspace,
    *,
    isolate_environment: bool = True,
    allowed_env: Iterable[str] = (),
    state_dir: str | os.PathLike[str] | None = None,
    docker: DockerBackendOptions | None = None,
) -> CommandBackend:
    """Resolve a backend by name.

    An unknown name raises, unlike every other unknown config value here, which
    degrades with a warning: handing back a local backend to someone who asked
    for a container gives the illusion of a boundary, which is worse than none.

    ``local`` is this machine's shell: ``/bin/sh`` on macOS and Linux, Git Bash
    on Windows, where ``cmd.exe`` is never used. ``git_bash`` names the second
    explicitly, and exists on Windows only: elsewhere there is no Git Bash, and
    quietly running ``/bin/sh`` instead would be running something else than
    the configuration says.
    """
    if name == "git_bash":
        if os.name != "nt":
            raise BackendUnavailableError(
                "the 'git_bash' command backend runs on Windows only; use 'local' here. "
                "Refusing to fall back to another shell."
            )
        name = "local"
    if name == "auto":
        from domyn.agents.settings import settings

        if "docker" not in settings.allowed_backends:
            # A choice between the two, with one left: this machine, or the refusal below.
            # This is also a `domyn` the agent runs in our container, which has `local` only.
            name = "local"
    if name in ("local", "docker"):
        refuse_if_disabled(name)
    if name == "local":
        from domyn.agents.tools.builtin.backends.local import this_machine

        return this_machine(
            workspace,
            isolate_environment=isolate_environment,
            allowed_env=allowed_env,
            state_dir=state_dir,
        )
    if name == "auto":
        from domyn.agents.tools.builtin.backends.auto import AutoBackend

        return AutoBackend(
            workspace,
            isolate_environment=isolate_environment,
            allowed_env=allowed_env,
            docker=docker,
            state_dir=state_dir,
        )
    if name == "docker":
        from domyn.agents.tools.builtin.backends.docker import DockerBackend

        return DockerBackend(
            workspace, options=docker, allowed_env=allowed_env, state_dir=state_dir
        )
    raise BackendUnavailableError(
        f"unknown command backend '{name}' (available: {', '.join(BACKEND_NAMES)}, git_bash on Windows). "
        "Refusing to fall back to running on this machine."
    )


def is_docker_backend(backend: object) -> "TypeGuard[DockerBackend]":
    """Whether ``backend`` is a ``DockerBackend`` (an ``AutoBackend`` is one), for a
    front-end that wants its lifecycle. Imports nothing: where the module was never
    imported, nothing can be an instance of it."""
    module = sys.modules.get("domyn.agents.tools.builtin.backends.docker.backend")
    return module is not None and isinstance(backend, module.DockerBackend)


def command_backends(agent: Any) -> list[CommandBackend]:
    """The command backends of the agent and of every sub-agent that has its own."""
    found: list[CommandBackend] = []
    seen: set[int] = set()

    def walk(one: Any) -> None:
        if id(one) in seen:
            return
        seen.add(id(one))
        for built in getattr(one, "builtin_tools", None) or []:
            backend = getattr(built, "backend", None)
            if backend is not None and all(backend is not b for b in found):
                found.append(backend)
        for sub in getattr(one, "sub_agents", None) or []:
            walk(sub)

    walk(agent)
    return found


def docker_backends(agent: Any) -> "list[DockerBackend]":
    """Those of ``command_backends`` that are Docker's, ``auto`` ones included."""
    return [b for b in command_backends(agent) if is_docker_backend(b)]


def fallbacks(agent: Any) -> list[BackendUnavailableError]:
    """Why each ``backend: auto`` backend that could not use Docker runs commands on this
    machine instead (``AutoBackend.fallback``)."""
    found = (getattr(backend, "fallback", None) for backend in command_backends(agent))
    return [problem for problem in found if isinstance(problem, BackendUnavailableError)]


def where(config_file: Path | None) -> str:
    """The configuration file to edit, for the end of a sentence; empty when there is none."""
    return f" in {config_file}" if config_file is not None else ""


def fallback_text(problem: BackendUnavailableError, config_file: Path | None) -> str:
    """What to tell the user when ``backend: auto`` could not use Docker. Shared by `domyn run`'s
    startup and by the REPL, which rebuilds the agent, so both say the same thing."""
    lines = [f"\n  {problem.problem} Commands run on this machine, not in a container."]
    if problem.fix:
        lines.append(f"  To run them in a container: {problem.fix} Then run `domyn run` again.")
    lines.append(
        "  To always run on this machine (and not see this): set `backend: local` "
        f"in the cli tools bundle{where(config_file)}.\n"
    )
    return "\n".join(lines)
