"""The Docker backend for ``run_command``: ``backend: docker`` or ``auto``.

``backend`` holds the backend, which coordinates the rest: ``cli`` runs ``docker``,
``images`` prepares the image, ``network`` is the proxy and the internal network,
``mounts`` and ``state`` decide what the container sees, ``containers`` starts it,
``installs`` keeps what the agent installed, and ``scope`` names and labels it all.

Importable only where the process has ``docker``
(``DOMYN_ALLOWED_BACKENDS``, ``domyn/agents/settings.py``): every module below goes
through this one first, so none of them loads elsewhere. ``tool_host.py`` is run by its
path in the container, never imported.
"""

from domyn.agents.tools.builtin.backends.base import refuse_import_unless_allowed

refuse_import_unless_allowed("docker")

# The guard above must run before the modules of the package are imported.
# ruff: noqa: E402

from domyn.agents.tools.builtin.backends.docker.backend import DockerBackend
from domyn.agents.tools.builtin.backends.docker.images import IMAGE_REPOSITORY, default_image
from domyn.agents.tools.builtin.backends.options import REGISTRY_HOSTS, DockerBackendOptions

__all__ = [
    "IMAGE_REPOSITORY",
    "REGISTRY_HOSTS",
    "DockerBackend",
    "DockerBackendOptions",
    "default_image",
]
