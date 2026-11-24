"""Resolving a backend by the name a configuration gives it.

The outermost module of the package: it knows every backend, and none of them knows
it, which is what lets ``base`` be imported by all the rest without a cycle.

It imports none of them up front: ``build_backend`` checks that this process has the
backend asked for (``DOMYN_ALLOWED_BACKENDS``, ``domyn/agents/settings.py``) and only then
imports its module, so the code of a disabled backend is never loaded.
"""

import os
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING, TypeGuard

from domyn.agents.tools.builtin.backends.base import (
    BackendUnavailableError,
    CommandBackend,
    refuse_if_disabled,
)
from domyn.agents.tools.builtin.backends.options import DockerBackendOptions, SshBackendOptions
from domyn.agents.tools.builtin.workspace import Workspace

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends.docker import DockerBackend
    from domyn.agents.tools.builtin.backends.ssh import SshBackend

BACKEND_NAMES: tuple[str, ...] = ("auto", "local", "docker", "ssh")


def build_backend(
    name: str,
    workspace: Workspace,
    *,
    isolate_environment: bool = True,
    allowed_env: Iterable[str] = (),
    state_dir: str | os.PathLike[str] | None = None,
    docker: DockerBackendOptions | None = None,
    ssh: SshBackendOptions | None = None,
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
    if name in ("local", "docker", "ssh"):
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
    if name == "ssh":
        from domyn.agents.tools.builtin.backends.ssh import SshBackend

        return SshBackend(workspace, options=ssh, allowed_env=allowed_env)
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


def is_ssh_backend(backend: object) -> "TypeGuard[SshBackend]":
    """Whether ``backend`` is an ``SshBackend``, as ``is_docker_backend`` asks it."""
    module = sys.modules.get("domyn.agents.tools.builtin.backends.ssh.backend")
    return module is not None and isinstance(backend, module.SshBackend)
