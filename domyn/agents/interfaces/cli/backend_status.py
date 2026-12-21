"""Where a session's tools run, and what to say when Docker could not be used.

Shared by `domyn run`'s startup and by the REPL, which rebuilds the agent on `/model`
and on a changed config file and has to report the same thing the same way.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from domyn.agents.tools.builtin.backends import (
    BackendUnavailableError,
    CommandBackend,
    is_docker_backend,
)

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends import DockerBackend


def builtin_bundles(agent: Any) -> list[Any]:
    """The built-in tool sets of the agent and of every sub-agent that has its own."""
    found: list[Any] = []
    seen: set[int] = set()

    def walk(one: Any) -> None:
        if id(one) in seen:
            return
        seen.add(id(one))
        found.extend(getattr(one, "builtin_tools", None) or [])
        for sub in getattr(one, "sub_agents", None) or []:
            walk(sub)

    walk(agent)
    return found


def command_backends(agent: Any) -> list[CommandBackend]:
    """The command backends of the agent and of every sub-agent that has its own."""
    found: list[CommandBackend] = []
    for built in builtin_bundles(agent):
        backend = getattr(built, "backend", None)
        if backend is not None and all(backend is not b for b in found):
            found.append(backend)
    return found


def docker_backends(agent: Any) -> "list[DockerBackend]":
    return [b for b in command_backends(agent) if is_docker_backend(b)]


def where(config_file: Path | None) -> str:
    return f" in {config_file}" if config_file is not None else ""


def fallbacks(agent: Any) -> list[BackendUnavailableError]:
    """Why each ``backend: auto`` backend that could not use Docker runs commands on this
    machine instead (``AutoBackend.fallback``)."""
    found = (getattr(backend, "fallback", None) for backend in command_backends(agent))
    return [problem for problem in found if isinstance(problem, BackendUnavailableError)]


def fallback_text(problem: BackendUnavailableError, config_file: Path | None) -> str:
    lines = [f"\n  {problem.problem} Commands run on this machine, not in a container."]
    if problem.fix:
        lines.append(f"  To run them in a container: {problem.fix} Then run `domyn run` again.")
    lines.append(
        "  To always run on this machine (and not see this): set `backend: local` "
        f"in the cli tools bundle{where(config_file)}.\n"
    )
    return "\n".join(lines)
