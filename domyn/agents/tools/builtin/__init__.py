"""Tools the framework ships but never mounts by itself.

The distinction is the whole point. ``Agent`` gets no tools automatically, so a
customer-facing agent does not silently acquire shell access because someone
added a default somewhere. Mounting is always an explicit act: the CLI does it
for its own agent, and a YAML config does it by naming a bundle. Every comparable
tool converged on the same separation — in pi the tools live in the coding agent,
not in the agent core; in Hermes they are toolsets you enable.

Bundles rather than individual names because the useful unit is a capability,
not a function: "this agent can work with files" is a decision someone can
reason about, "this agent has ``glob_files``" is not.

    from domyn.agents.tools.builtin import bundle
    agent.tools.extend(bundle("files", "shell", root="/path/to/project"))

Everything is bound to a :class:`~domyn.agents.tools.builtin.workspace.Workspace`
at construction, so a tool physically cannot reach outside it — the root is not
an argument the model can pass.

Where commands run is a separate axis, the
:class:`~domyn.agents.tools.builtin.backends.CommandBackend`. Two ship: the local
machine, and a Docker container (``backend: docker``, ``backends/docker/``).
:func:`bundle` accepts one and returns it via :class:`BuiltinTools` so the caller
can shut it down, because a container has to be removed and finding the end of a
session later, under pressure, is how teardown gets forgotten.

The ``browser`` bundle runs on that same backend — every browser command is a
shell line — so it goes wherever the shell goes. It is known but never on by
default (:data:`DEFAULT_BUNDLES`): browsing reads untrusted pages, and an agent
should not start doing that because a config entry left its list empty.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel
from pydantic import Field as PydanticField

from domyn.agents.llm.base import BaseLLMProvider
from domyn.agents.logger import get_logger
from domyn.agents.resources.base import Resource, ResourceError
from domyn.agents.tools.builtin.backends import (
    BackendUnavailableError,
    CommandBackend,
    CommandResult,
    DockerBackendOptions,
    SshBackendOptions,
    build_backend,
    is_ssh_backend,
)
from domyn.agents.tools.builtin.browser import browser_tools
from domyn.agents.tools.builtin.browser_sessions import BrowserOptions, BrowserSessions
from domyn.agents.tools.builtin.files import file_tools
from domyn.agents.tools.builtin.images import image_tools
from domyn.agents.tools.builtin.shell import run_command_tool, shell_tools
from domyn.agents.tools.builtin.workspace import Workspace, WorkspaceError, is_ignored

if TYPE_CHECKING:  # the names in `__all__` below, for linters and type checkers
    from domyn.agents.tools.builtin.backends import (
        DockerBackend,
        GitBashBackend,
        LocalBackend,
        SshBackend,
    )

# Imported on first use, never with this package: a backend the host disables
# (`DOMYN_ALLOWED_BACKENDS`) cannot be imported, and the tools must still load.
_LAZY_BACKENDS = ("DockerBackend", "GitBashBackend", "LocalBackend", "SshBackend")


def __getattr__(name: str) -> Any:
    if name in _LAZY_BACKENDS:
        from domyn.agents.tools.builtin import backends

        return getattr(backends, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Bundle name -> what it contains. Kept small and coarse on purpose.
BUNDLES: tuple[str, ...] = ("files", "shell", "browser")

# What a bundle entry gets when it does not list its bundles. Not `BUNDLES`:
# adding a bundle must not switch it on for every existing config.
DEFAULT_BUNDLES: tuple[str, ...] = ("files", "shell")

# What each bundle mounts, by tool name. Static because a describe call (`/config`)
# must not build a workspace and a command backend just to list names;
# `TestBundles` fails if this drifts from what `bundle()` actually builds.
BUNDLE_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "files": (
        "read_file",
        "list_dir",
        "glob_files",
        "grep",
        "write_file",
        "append_file",
        "edit_file",
    ),
    "shell": ("run_command", "check_command", "list_commands", "stop_command"),
    "browser": (
        "browser_open",
        "browser_snapshot",
        "browser_read",
        "browser_scroll",
        "browser_back",
        "browser_click",
        "browser_type",
        "browser_press",
    ),
}
# What the `files` bundle mounts besides, for an agent whose model reads images
# (`BaseLLMProvider.vision`). Apart from `BUNDLE_TOOL_NAMES` because whether they
# are there depends on the provider, not on the bundle being listed.
VISION_TOOL_NAMES: tuple[str, ...] = ("read_image",)

# What each bundle is for, in one line — what `domyn setup` shows beside its name
# when asking which to mount. A new bundle needs an entry here, in `BUNDLES` and in
# `BUNDLE_TOOL_NAMES`; `TestBundles` fails if they disagree.
BUNDLE_DESCRIPTIONS: dict[str, str] = {
    "files": "read, search and edit files in the workspace (writes ask first)",
    "shell": "run commands in the workspace (always asks first)",
    "browser": "browse the web with agent-browser (reads untrusted pages)",
}


@dataclass
class BuiltinTools:
    """The tools, plus the things behind them that outlive a single call.

    A plain list would be enough today and wrong tomorrow: a container backend
    has to be stopped, and nothing in a list of tools can be asked to do that.
    Iterating still yields the tools, so callers that only want to mount them
    do not have to know any of this.
    """

    tools: list[Any] = field(default_factory=list)
    workspace: Workspace | None = None
    backend: CommandBackend | None = None
    browser: BrowserSessions | None = None

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.tools)

    def __len__(self) -> int:
        return len(self.tools)

    async def end_agent_call(self, conversation_id: str, agent_call: str) -> None:
        """A call to a sub-agent ended: release what the tools kept for it (its
        browser). The runner calls it on every AGENT_END."""
        if self.browser is not None:
            await self.browser.end_agent_call(conversation_id, agent_call)

    async def close(self) -> None:
        """Release anything the tools hold. Safe to call more than once, and
        safe when nothing was ever started."""
        # The browser first: closing it is a command, and needs the backend.
        if self.browser is not None:
            await self.browser.close()
        if self.backend is not None:
            await self.backend.close()


def bundle(
    *names: str,
    root: str | os.PathLike[str] | None = None,
    workspace: Workspace | None = None,
    backend: CommandBackend | str | None = None,
    allowed_env: Iterable[str] = (),
    browser: BrowserOptions | None = None,
    llm_provider: BaseLLMProvider | None = None,
) -> BuiltinTools:
    """Build the tools in the named bundles, bound to one workspace.

    Args:
        names: Bundle names — ``files``, ``shell``, ``browser``. An unknown name is logged
            and skipped: losing a capability is recoverable, and a typo in a
            config file should not stop an agent from starting.
        root: Workspace root. Defaults to the current directory.
        workspace: An already-built workspace, when several bundles share one.
        backend: Where commands run — a backend, or a name to resolve. An
            unknown *backend* name raises, unlike an unknown bundle name:
            handing back a local backend to someone who asked for a container
            gives them the illusion of a boundary, which is worse than none.
        allowed_env: Extra environment variable names ``run_command``'s
            subprocess may see, beyond the fixed safe set. Only used when
            *backend* is a name or omitted — a backend passed in already has
            its own environment policy.
        browser: How the ``browser`` bundle launches and fences its browser.
        llm_provider: The provider of the agent the tools are for. When its model
            reads images (``vision``), ``files`` also mounts ``read_image``, which
            asks that same provider.

    Returns:
        A :class:`BuiltinTools`, which iterates as the list of tools.
    """
    space = workspace or Workspace.at(root)
    resolved: CommandBackend | None = None
    if isinstance(backend, str):
        resolved = build_backend(backend, space, allowed_env=allowed_env)
    elif backend is not None:
        resolved = backend

    tools: list[Any] = []
    sessions: BrowserSessions | None = None
    for name in names:
        if name == "files":
            tools.extend(file_tools(space, host=resolved))
            # `is True`, on a real provider: a mocked one answers every attribute
            # with something truthy, and one mocked to the class has no fields.
            if (
                isinstance(llm_provider, BaseLLMProvider)
                and getattr(llm_provider, "vision", False) is True
            ):
                tools.extend(image_tools(space, llm_provider, backend=resolved))
        elif name == "shell":
            resolved = resolved or build_backend("local", space, allowed_env=allowed_env)
            tools.extend(shell_tools(space, backend=resolved))
        elif name == "browser":
            # The same backend as the shell, so the browser is wherever the commands are:
            # in a container image, agent-browser and Chrome are there too.
            resolved = resolved or build_backend("local", space, allowed_env=allowed_env)
            # Over ssh, on this machine unless the bundle asks for the server's.
            where = resolved.browser_backend if is_ssh_backend(resolved) else resolved
            browser_list, sessions = browser_tools(backend=where, options=browser)
            tools.extend(browser_list)
        else:
            get_logger().warning(
                f"unknown tool bundle '{name}' (known: {', '.join(BUNDLES)}); skipping"
            )

    get_logger().info(
        f"built {len(tools)} built-in tool(s) from {list(names)} rooted at {space.root}"
        + (f" running on the {resolved.name} backend" if resolved else "")
    )
    return BuiltinTools(tools=tools, workspace=space, backend=resolved, browser=sessions)


def access_folders(resources: Iterable[Resource]) -> tuple[list[Path], list[Path]]:
    """The folders on this machine of ``resources``: those of read-only ones, then the
    others. A resource with no local folder (a remote store) gives none."""
    read_only: list[Path] = []
    writable: list[Path] = []
    for one in resources:
        roots: list[Path] = list(one.local_roots() or [])
        (read_only if one.read_only else writable).extend(roots)
    return read_only, writable


class BuiltinBundleConfig(BaseModel):
    """A named, declarative request for built-in tool bundles.

    Exists because :func:`bundle` returns many tools from one call — ``files``
    alone is several ``FunctionTool``s — while a ``ConfigurationV1`` ``tools:``
    entry maps to exactly one ``BaseTool`` (``Tool.from_config`` is 1:1). A
    ``tool_bundles:`` list sidesteps that the same way ``mcp_servers:`` already
    does: declared once at the top level, referenced by name per agent, and
    expanded before the agent is built rather than resolved through the
    single-tool registry path.
    """

    name: str
    bundles: list[str] = PydanticField(default_factory=lambda: list(DEFAULT_BUNDLES))
    workspace: str | None = None
    extra_roots: list[str] = PydanticField(default_factory=list)
    """Folders the file tools may reach besides ``workspace``, which stays where
    commands run and relative paths start (`Workspace.extra_roots`). `domyn
    run-headless` gives ``/`` here: the whole machine within reach, the folder it was
    started in as the place to start from."""
    backend: str = "auto"
    """Where ``run_command`` runs: ``auto`` (a Docker container when Docker can be
    used, else this machine, with a warning), ``docker`` (a container, or refuse to
    start), ``local`` (this machine) or ``ssh`` (a server, see ``ssh``)."""
    isolate_environment: bool = True
    allowed_env: list[str] = PydanticField(default_factory=list)
    """Extra environment variable names ``run_command``'s subprocess may see,
    beyond the fixed safe set (``PATH``, ``HOME``, etc.). Empty by default —
    secrets loaded into the CLI's own environment (from ``.env`` or
    ``~/.domyn/credentials``) are not visible to shell commands unless named
    here."""
    browser: BrowserOptions = PydanticField(default_factory=BrowserOptions)
    """Options for the ``browser`` bundle; ignored unless it is listed."""
    docker: DockerBackendOptions = PydanticField(default_factory=DockerBackendOptions)
    """Options for the Docker backend; ignored when ``backend`` is ``local``."""
    ssh: SshBackendOptions = PydanticField(default_factory=SshBackendOptions)
    """Options for the SSH backend (the server and the folder on it); read only when
    ``backend`` is ``ssh``."""

    def build(
        self,
        *,
        resource: Resource | None = None,
        extra_roots: Iterable[str | os.PathLike[str]] = (),
        llm_provider: BaseLLMProvider | None = None,
        resources: Iterable[Resource] = (),
    ) -> BuiltinTools:
        """Build the bundle's tools.

        With ``resource`` (an agent's ``tool_bundles: [{use, workspace}]``), the
        resource's first root is the workspace and its other roots are reachable too.
        Only a resource on this machine can be a workspace (the loader checks,
        ``check_bundle_resource``). Without one, the bundle's own ``workspace`` and
        ``extra_roots`` apply.

        ``resources`` are the others the configuration declares. Reaching nothing
        themselves, they say which folders are read-only (`access_folders`): the folders
        of ``resource`` and of every resource here, each with its own access, so a
        read-only skills resource is read-only to the file tools however its folders
        reach the workspace, and a read-only workspace does not lock a writable skill
        folder. The Docker backend mounts each folder the same way.

        ``extra_roots`` widens the workspace the same way the CLI's own
        ``skill_dirs`` does today (see ``Workspace.extra_roots``) — passed in
        rather than declared in the YAML, because which directories those are
        is resolved at run time (the CLI's configured skill directories), not
        something a persisted file should freeze.

        Where the tools keep their state is the folder ``DOMYN_PROJECT_DIR`` names
        (``LocalBackend``); without it, ``.domyn`` in the workspace. It is not added to the
        workspace: outside a project ``~/.domyn`` is shared by every
        folder a session runs in, so the ungated file tools would read the logs and
        output of conversations started anywhere. Those are read through the shell
        (``check_command``, ``run_command``), as the browser's files already are.

        ``llm_provider`` is the provider of the agent the bundle is built for,
        which decides whether ``files`` comes with ``read_image`` (see `bundle`).
        """
        read_only, writable = access_folders([*([resource] if resource else []), *resources])
        if resource is None:
            space = Workspace.at(
                self.workspace,
                also=[*self.extra_roots, *extra_roots],
                read_only=read_only,
                writable=writable,
            )
        else:
            roots = resource.local_roots()
            if not roots:
                raise ResourceError(
                    f"tool bundle {self.name!r}: resource {resource.id!r} ({resource.type}) "
                    "is not a folder on this machine"
                )
            space = Workspace.at(
                roots[0],
                also=[*roots[1:], *self.extra_roots, *extra_roots],
                read_only=read_only,
                writable=writable,
            )
        backend = build_backend(
            self.backend,
            space,
            isolate_environment=self.isolate_environment,
            allowed_env=self.allowed_env,
            docker=self.docker,
            ssh=self.ssh,
        )
        return bundle(
            *self.bundles,
            workspace=space,
            backend=backend,
            browser=self.browser,
            llm_provider=llm_provider,
        )


__all__ = [
    "BUNDLES",
    "BUNDLE_DESCRIPTIONS",
    "BUNDLE_TOOL_NAMES",
    "DEFAULT_BUNDLES",
    "VISION_TOOL_NAMES",
    "BackendUnavailableError",
    "BrowserOptions",
    "BrowserSessions",
    "BuiltinBundleConfig",
    "BuiltinTools",
    "CommandBackend",
    "CommandResult",
    "DockerBackend",
    "DockerBackendOptions",
    "GitBashBackend",
    "LocalBackend",
    "SshBackend",
    "SshBackendOptions",
    "Workspace",
    "WorkspaceError",
    "browser_tools",
    "build_backend",
    "bundle",
    "file_tools",
    "image_tools",
    "is_ignored",
    "run_command_tool",
    "shell_tools",
]
