"""A resource: a place files live, declared once in a configuration and named by id.

A resource is a **declaration, not behaviour**. Loading a configuration does nothing
with one beyond checking it can be used: it says "this place exists, here is its id,
here is how to reach it". Whatever needs a place — a tool bundle, a skills or
instructions source, an application's sandbox — names the resource by id, and that is
the only thing that makes it do anything.

Two views, because consumers need two different things:

* the **file-store view** (:meth:`Resource.list`, :meth:`~Resource.read`,
  :meth:`~Resource.write`, :meth:`~Resource.stat`), what skills, instructions and
  file tools need, which every type implements;
* the **mount view** (:meth:`Resource.materialize`), what something running a
  process needs: a local directory. Only a type that can give one implements it;
  an execution bundle bound to a resource without one is refused when the
  configuration loads.

Types self-register by their ``type`` tag, as skill and instruction sources do, so an
application adds its own by subclassing, with no change here.
"""

from __future__ import annotations

import builtins
import posixpath
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)


class ResourceError(ValueError):
    """A resource is declared, referenced or used wrongly.

    A ``ValueError`` so the loader's callers, which already report a bad
    configuration by catching one, report these too.
    """


class UnknownResourceTypeError(ResourceError):
    """A resource's ``type`` names no registered class: a configuration written for a
    newer version, or a type whose module this process has not imported.

    Apart from the other errors because the loader skips such a resource, with a
    warning, rather than refusing the configuration.
    """

    def __init__(self, resource_id: Any, resource_type: str, known: list[str]) -> None:
        self.resource_id = resource_id
        self.resource_type = resource_type
        self.known = known
        super().__init__(
            f"Resource {resource_id!r}: unknown type '{resource_type}' "
            f"(known: {', '.join(known) or 'none registered'})"
        )


@dataclass(frozen=True)
class ResourceEntry:
    """One file or folder of a resource, as its file-store view lists it."""

    path: str
    """Relative to the resource, ``/``-separated, never starting with ``/``."""
    is_dir: bool
    size: int | None = None


@dataclass(frozen=True)
class MountSpec:
    """Where a resource is on this machine, for something that runs a process in it."""

    paths: tuple[Path, ...]
    """Absolute folders, the primary one first."""
    read_only: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    """Whatever another type needs to describe its mount; empty for ``local_dir``."""


def relative_path(path: str) -> str:
    """``path`` as a resource-relative, ``/``-separated path, or a :class:`ResourceError`.

    The fence every type applies before it touches anything: absolute paths, a
    ``~`` and any ``..`` that climbs out are refused, so a path can only name
    something inside the resource. ``""`` and ``"."`` are the resource itself.
    """
    raw = str(path).replace("\\", "/")
    # A drive (`C:`) too: on Windows, joining it to a folder replaces the folder.
    if raw.startswith(("/", "~")) or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ResourceError(f"'{path}' is not relative to the resource. Use a relative path.")
    normalized = posixpath.normpath(raw) if raw else "."
    if normalized == ".." or normalized.startswith("../"):
        raise ResourceError(f"'{path}' leads outside the resource.")
    return "" if normalized == "." else normalized


class Resource(BaseModel, ABC):
    """Base class of every resource type."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    _registry: ClassVar[dict[str, type[Resource]]] = {}

    id: str = Field(
        min_length=1,
        description=(
            "Unique within the configuration, and never derived from an agent's name: "
            "renaming an agent must not move its files."
        ),
    )
    type: ClassVar[str]
    """The tag a configuration names the type by. A property of the class, not of
    the instance: each type sets it, and the class registers under it."""
    read_only: bool = False
    """Enforced by the resource, not by the bundles bound to it: its file-store view
    refuses to write, and its mount view says so (``MountSpec.read_only``) to
    whatever mounts it. Commands run in it are not refused: a ``local_dir`` cannot
    keep a process from writing to a folder, a type mounted read-only can."""

    mountable: ClassVar[bool] = False
    """Whether :meth:`materialize` gives a local directory. Read at load time, where
    an execution bundle bound to a resource without one is refused."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # The class's own tag only: a subclass that sets none must not register
        # again under its parent's and replace it.
        tag = cls.__dict__.get("type")
        if isinstance(tag, str) and tag:
            Resource._registry[tag] = cls

    @model_validator(mode="before")
    @classmethod
    def _take_type(cls, data: Any) -> Any:
        """A configuration's mapping names its type; the class already is one. The
        key is taken out, so ``extra="forbid"`` still refuses every other key the
        type does not have, and one naming another type is refused."""
        if not isinstance(data, dict) or "type" not in data:
            return data
        given, own = data["type"], getattr(cls, "type", None)
        if given != own:
            raise ValueError(f"type {given!r} is not {cls.__name__}'s ({own!r})")
        return {key: value for key, value in data.items() if key != "type"}

    @model_serializer(mode="wrap")
    def _with_type(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Dumped with its ``type``, so what ``model_dump`` writes loads back."""
        return {"id": self.id, "type": self.type, **handler(self)}

    # -- load time ---------------------------------------------------------

    def check(self) -> builtins.list[str]:
        """What is wrong with this resource as declared, before any use.

        Raises :class:`ResourceError` for what makes it unusable; returns warnings for what may still be fine (a folder that does
        not exist yet). Cheap: no network, no listing.
        """
        return []

    def local_roots(self) -> tuple[Path, ...] | None:
        """The folders on this machine the resource is, primary first; ``None`` when
        it is not on this machine. What a local consumer reads directly, with the
        link and containment checks it already has."""
        return None

    def describe(self) -> str:
        return f"{self.type} {self.id!r}"

    # -- file-store view ---------------------------------------------------
    #
    # The four calls check what they are given here, once for every type: a path
    # outside the resource and a write to a read-only one never reach a subclass,
    # which implements the `_` methods below on a path already inside it.

    async def list(self, path: str = "") -> builtins.list[ResourceEntry]:
        """What a folder holds, sorted by name; empty when it does not exist."""
        return await self._list(relative_path(path))

    async def read(self, path: str) -> bytes:
        """A file's contents. ``FileNotFoundError`` when there is none."""
        return await self._read(self._file(path))

    async def write(self, path: str, data: bytes) -> None:
        """Create or replace a file. Refused on a read-only resource."""
        if self.read_only:
            raise ResourceError(f"Resource {self.id!r} is read-only: '{path}' was not written.")
        await self._write(self._file(path), data)

    async def stat(self, path: str) -> ResourceEntry | None:
        """The entry at ``path``, or ``None`` when there is nothing there."""
        return await self._stat(relative_path(path))

    async def read_text(self, path: str) -> str:
        return (await self.read(path)).decode("utf-8", errors="replace")

    @staticmethod
    def _file(path: str) -> str:
        relative = relative_path(path)
        if not relative:
            raise ResourceError("A file needs a name: the path is the resource itself.")
        return relative

    # A subclass implements these. `relative` is inside the resource, as
    # `relative_path` gives it: forward slashes, no `..`, no leading `/` or `~`,
    # `""` for the resource itself (never for `_read` and `_write`).

    @abstractmethod
    async def _list(self, relative: str) -> builtins.list[ResourceEntry]: ...

    @abstractmethod
    async def _read(self, relative: str) -> bytes: ...

    @abstractmethod
    async def _write(self, relative: str, data: bytes) -> None: ...

    @abstractmethod
    async def _stat(self, relative: str) -> ResourceEntry | None: ...

    # -- mount view --------------------------------------------------------

    async def materialize(self) -> MountSpec:
        """The resource as local folders, for a consumer that runs a process in it."""
        raise ResourceError(
            f"Resource {self.id!r} ({self.type}) cannot be used as a local folder: "
            "commands cannot run in it."
        )


def resolve_resource(value: Any) -> Resource:
    """A resource from its configuration mapping, or the instance itself.

    Raises on an unknown ``type`` rather than guessing, like every other typed
    entry of a configuration.
    """
    if isinstance(value, Resource):
        return value
    if not isinstance(value, dict):
        raise ResourceError(f"A resource must be a mapping with 'id' and 'type', got {value!r}")
    tag = value.get("type")
    if not tag:
        raise ResourceError(f"Resource {value.get('id')!r} has no 'type'")
    subclass = Resource._registry.get(tag)
    if subclass is None:
        raise UnknownResourceTypeError(value.get("id"), str(tag), sorted(Resource._registry))
    return subclass.model_validate(value)
