"""The SSH backend: the tools run on a server, the agent on this machine (``backend.py``).

Importable only where the process has ``ssh`` (``DOMYN_ALLOWED_BACKENDS``,
``domyn/agents/settings.py``): every module below goes through this one first. Its
options are in ``backends/options.py``, which the configuration schema reads everywhere.
"""

from domyn.agents.tools.builtin.backends.base import refuse_import_unless_allowed

refuse_import_unless_allowed("ssh")

# The guard above must run before the modules of the package are imported.
# ruff: noqa: E402

from domyn.agents.tools.builtin.backends.ssh.backend import SshBackend
from domyn.agents.tools.builtin.backends.ssh.connection import SshUnavailableError

__all__ = ["SshBackend", "SshUnavailableError"]
