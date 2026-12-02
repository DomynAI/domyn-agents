"""What the process running domyn allows: read from its environment once, at import.

No configuration can change these, from a file or from a database: the loader writes
no environment variable, and ``${VAR}`` only reads one.

* ``DOMYN_ALLOWED_BACKENDS``: the built-in command backends this process has, as a JSON list
  of ``local`` and ``docker``; unset, both. A backend left out cannot be built and its
  module cannot be imported. ``local`` also covers the file tools' bodies run in this
  process; ``auto`` is not a backend but a choice between the two, so it needs neither
  name. Our Docker container sets ``["local"]`` for the domyn running inside it.
* ``DOMYN_CODE_FROM_CONFIG``: ``allow`` (the default) or ``deny``, whether data may
  name code to load: a ``path`` in ``tools`` or ``hooks``, or a ``FunctionTool``
  built from a serialized function (a module and a name).

A value that does not parse stops the process.
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class HostSettings(BaseSettings):
    """The process's settings (see the module). Frozen: read once, never widened."""

    model_config = SettingsConfigDict(env_prefix="DOMYN_", frozen=True)

    allowed_backends: frozenset[Literal["local", "docker"]] = frozenset({"local", "docker"})
    code_from_config: Literal["allow", "deny"] = "allow"


settings = HostSettings()
