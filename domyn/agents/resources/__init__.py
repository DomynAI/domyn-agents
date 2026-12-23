"""Resources: places files live, declared once in a configuration and named by id.

See :mod:`domyn.agents.resources.base` for the interface and
:mod:`domyn.agents.resources.config` for what a configuration's ``resources:``
must satisfy when it loads. Two types ship here, ``local_dir`` and ``remote_store`` (over ``fsspec``); an application
registers a type of its own by subclassing :class:`Resource`; a type no class
registers is skipped when a configuration loads, with everything that names it.
"""

from domyn.agents.resources.base import (
    FindQuery,
    MountSpec,
    Resource,
    ResourceEntry,
    ResourceError,
    UnknownResourceTypeError,
    relative_path,
    resolve_resource,
)
from domyn.agents.resources.local import LocalDirResource
from domyn.agents.resources.remote import RemoteStoreResource

__all__ = [
    "FindQuery",
    "LocalDirResource",
    "MountSpec",
    "RemoteStoreResource",
    "Resource",
    "ResourceEntry",
    "ResourceError",
    "UnknownResourceTypeError",
    "relative_path",
    "resolve_resource",
]
