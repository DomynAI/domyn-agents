"""The ``docker:`` and ``ssh:`` blocks of a shell bundle's configuration.

Outside ``docker/`` and ``ssh/``, because the configuration schema reads them in every
process, also one where those backends are disabled and their packages cannot be
imported (``DOMYN_ALLOWED_BACKENDS``, ``domyn/agents/settings.py``)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

REGISTRY_HOSTS: tuple[str, ...] = ("pypi.org", "files.pythonhosted.org", "registry.npmjs.org")
"""The package registries. Always reachable, also when the network is limited to a
list of hosts: a container that cannot ``pip install`` would be a worse agent, not a
safer one."""

_NOT_A_HOST_CHARACTERS = "/: \t"


class DockerBackendOptions(BaseModel):
    """How the Docker backend runs. Read when ``backend`` is ``docker`` or ``auto``."""

    model_config = ConfigDict(extra="forbid")

    image: str = "auto"
    """``auto`` builds ``domyn-container`` from ``python:3.12-slim`` on first use. Any
    other value is used as it is and must provide ``bash``, ``timeout`` and ``ps``."""

    allowed_network: Literal["public", "none"] | list[str] = "public"
    """What a command can reach, in one setting:

    * ``public`` (default): any public host over HTTPS (port 443). Private,
      loopback, link-local and metadata addresses are refused, so the container
      cannot reach your network or your machine.
    * a list of hosts (``[github.com, "*.example.com"]``): only those, plus the
      package registries. Setting a list replaces ``public``.
    * ``none``: no network at all.
    """

    memory: str = "2g"
    cpus: float = 2.0
    pids_limit: int = 512

    docker_binary: str = "docker"
    """The CLI to run: ``docker``, or ``podman``, or a path."""

    @field_validator("allowed_network")
    @classmethod
    def _clean_hosts(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        hosts = [_clean_host(entry) for entry in value]
        return list(dict.fromkeys(hosts))

    @property
    def has_network(self) -> bool:
        return self.allowed_network != "none"

    def allowed_hosts(self) -> list[str]:
        """What the proxy is started with: ``*`` for ``public``, else the registries
        and the listed hosts. Empty for ``none``, which has no proxy."""
        if self.allowed_network == "public":
            return ["*"]
        if isinstance(self.allowed_network, list):
            return list(dict.fromkeys([*REGISTRY_HOSTS, *self.allowed_network]))
        return []

    def describe_network(self) -> str:
        """One phrase for the notice that says the container is ready."""
        if self.allowed_network == "public":
            return "network: public HTTPS only"
        if isinstance(self.allowed_network, list):
            return f"network: {len(self.allowed_network)} allowed host(s) + registries"
        return "no network"


def _clean_host(entry: object) -> str:
    host = str(entry).strip().lower()
    if not host or host == "*" or any(c in host for c in _NOT_A_HOST_CHARACTERS):
        raise ValueError(
            f"'{entry}' is not a host name: write github.com or *.example.com "
            "(HTTPS, port 443), or use `allowed_network: public` for any public host"
        )
    return host


class SshBackendOptions(BaseModel):
    """Where the SSH backend runs the tools.

    ``host`` is passed to the system ``ssh`` as it is, so a ``Host`` alias of
    ``~/.ssh/config`` works, with everything that file says about it (user, port, key,
    jump host). The other connection fields are for a server the file does not name.
    """

    model_config = ConfigDict(extra="forbid")

    host: str = ""
    """The server: a ``Host`` of ``~/.ssh/config``, ``name`` or ``user@name``."""

    workspace: str = ""
    """The folder on the server the tools work in, as an absolute path: commands start
    there and the file tools may not leave it."""

    user: str | None = None
    port: int | None = None
    identity_file: str | None = None
    """A private key on this machine, when neither the agent nor ``~/.ssh/config``
    gives one."""

    state_dir: str | None = None
    """Where the tools keep their state on the server: the logs of background commands
    and the copy of the skills. Absolute, or relative to ``workspace``. By default
    ``~/.cache/domyn/<id>`` on the server, one per server and workspace, outside the
    workspace so the file tools and ``git`` do not see it."""

    browser: Literal["local", "remote"] = "local"
    """Where the ``browser`` bundle runs: on this machine (the default), or on the
    server, which then needs agent-browser and Chrome."""

    config_file: str | None = None
    """An ``ssh`` configuration file to read instead of ``~/.ssh/config`` (``ssh -F``)."""

    connect_timeout_s: int = 15
    binary: str = "ssh"
    """The ``ssh`` command: a name looked up on PATH, or a path."""

    @field_validator("workspace", "state_dir")
    @classmethod
    def _no_tilde(cls, value: str | None) -> str | None:
        # Every path built on these goes into a shell line quoted, where `~` is not
        # expanded: it would name a folder called `~`.
        if value is not None and value.startswith("~"):
            raise ValueError(f"{value!r}: write the absolute path on the server, without '~'")
        return value

    @field_validator("workspace")
    @classmethod
    def _absolute(cls, value: str) -> str:
        if value and not value.startswith("/"):
            raise ValueError(f"{value!r}: the workspace must be an absolute path on the server")
        return value
