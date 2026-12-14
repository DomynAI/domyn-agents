"""Where a command actually runs. See ``base`` for the interface.

``base`` is imported by everything else here; ``backends`` is the outermost module
and imports them all. The names below are what code outside the package uses.

The backends themselves (``LocalBackend``, ``GitBashBackend``, ``AutoBackend``,
``DockerBackend``, ``SshBackend``) are imported on first use, not with the package: where the host
disables one (``DOMYN_ALLOWED_BACKENDS``, ``domyn/agents/settings.py``), its module
cannot be imported, and ``from ...backends import CommandBackend`` must still work.
"""

from typing import TYPE_CHECKING, Any

from domyn.agents.tools.builtin.backends.backends import (
    BACKEND_NAMES,
    build_backend,
    is_docker_backend,
    is_ssh_backend,
)
from domyn.agents.tools.builtin.backends.base import (
    BackendUnavailableError,
    CommandBackend,
    CommandResult,
    ToolHost,
)
from domyn.agents.tools.builtin.backends.options import DockerBackendOptions, SshBackendOptions

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends.auto import AutoBackend
    from domyn.agents.tools.builtin.backends.docker import DockerBackend
    from domyn.agents.tools.builtin.backends.local import GitBashBackend, LocalBackend
    from domyn.agents.tools.builtin.backends.ssh import SshBackend


def __getattr__(name: str) -> Any:
    # Plain imports, not `import_module` on a string: a compiler that follows imports
    # (Nuitka, PyInstaller) must see them to ship these modules.
    if name in ("LocalBackend", "GitBashBackend"):
        from domyn.agents.tools.builtin.backends import local

        return getattr(local, name)
    if name == "AutoBackend":
        from domyn.agents.tools.builtin.backends.auto import AutoBackend

        return AutoBackend
    if name == "DockerBackend":
        from domyn.agents.tools.builtin.backends.docker import DockerBackend

        return DockerBackend
    if name == "SshBackend":
        from domyn.agents.tools.builtin.backends.ssh import SshBackend

        return SshBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BACKEND_NAMES",
    "AutoBackend",
    "BackendUnavailableError",
    "CommandBackend",
    "CommandResult",
    "DockerBackend",
    "DockerBackendOptions",
    "GitBashBackend",
    "LocalBackend",
    "SshBackend",
    "SshBackendOptions",
    "ToolHost",
    "build_backend",
    "is_docker_backend",
    "is_ssh_backend",
]
