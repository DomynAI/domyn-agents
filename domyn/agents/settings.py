"""What the process running domyn allows: read from its environment once, at import.

No configuration can change these, from a file or from a database: the loader writes
no environment variable, and ``${VAR}`` only reads one.

* ``DOMYN_ALLOWED_BACKENDS``: the built-in command backends this process has, as a JSON list
  of ``local``, ``docker`` and ``ssh``; unset, all three. A backend left out cannot be built and its
  module cannot be imported. ``local`` also covers the file tools' bodies run in this
  process; ``auto`` is not a backend but a choice between the two, so it needs neither
  name. Our Docker container sets ``["local"]`` for the domyn running inside it.
* ``DOMYN_CODE_FROM_CONFIG``: ``allow`` (the default) or ``deny``, whether data may
  name code to load: a ``path`` in ``tools`` or ``hooks``, or a ``FunctionTool``
  built from a serialized function (a module and a name).
* ``DOMYN_USER_AGENT``: the ``User-Agent`` of every HTTP and WebSocket request domyn makes
  (``domyn.agents.core.user_agent``); unset, ``DomynAgents/<version>``. Printable ASCII, with
  no space at either end. A request whose own headers name one (an endpoint configured
  with its own ``User-Agent``) keeps it.

A value that does not parse stops the process.
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Visible ASCII, inner spaces allowed: what a header value may hold, so a value that
# would break the request line (a newline, a non-ASCII character) stops the process here.
USER_AGENT_PATTERN = r"^[!-~](?:[ -~]*[!-~])?$"


def default_user_agent() -> str:
    """``DomynAgents/<the installed version>``."""
    from domyn import __version__

    return f"DomynAgents/{__version__}"


class HostSettings(BaseSettings):
    """The process's settings (see the module). Frozen: read once, never widened."""

    model_config = SettingsConfigDict(env_prefix="DOMYN_", frozen=True)

    allowed_backends: frozenset[Literal["local", "docker", "ssh"]] = frozenset(
        {"local", "docker", "ssh"}
    )
    code_from_config: Literal["allow", "deny"] = "allow"
    user_agent: str = Field(default_factory=default_user_agent, pattern=USER_AGENT_PATTERN)


settings = HostSettings()
