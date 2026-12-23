"""A resource: a place files live, declared once in a configuration and named by id.

A resource is a **declaration, not behaviour**. Loading a configuration does nothing
with one beyond checking it can be used: it says "this place exists, here is its id,
here is how to reach it". Whatever needs a place — a tool bundle, a skills or
instructions source, an application's sandbox — names the resource by id, and that is
the only thing that makes it do anything.

Two views, because consumers need two different things:

* the **file-store view** (:meth:`Resource.list`, :meth:`~Resource.find`,
  :meth:`~Resource.read`, :meth:`~Resource.write`, :meth:`~Resource.stat`), what
  skills, instructions and file tools need, which every type implements (``find``
  has a default, a walk over ``list``, which a type that can search overrides);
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
from collections.abc import Awaitable, Callable, Generator, Iterable, Sized
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from domyn.agents.logger import get_logger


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


def _walk_order(entry: ResourceEntry) -> str:
    """The key that makes a depth-first walk give its files in plain path order: a
    folder sorts as its name followed by ``/``, which is how every path under it
    starts (``a.b/`` before ``a/``, ``a.md`` before ``a/``)."""
    return f"{entry.path}/" if entry.is_dir else entry.path


class FindQuery(BaseModel):
    """What :meth:`Resource.find` was asked, and the rules every implementation applies.

    The default is :meth:`walk`. A type that searches its backend instead hands what
    the backend returned to :meth:`searched`, which applies the rules the search could
    not (hidden folders, ``skip_dirs``, depth, exact names) so it returns what the walk
    would, apart from which entries ``limit`` keeps.
    """

    model_config = ConfigDict(frozen=True)

    base: str
    """The folder searched, inside the resource (``""`` for the resource itself)."""
    names: frozenset[str] = frozenset()
    """Exact file names, case-sensitive; empty matches every file."""
    max_depth: int | None = Field(default=None, ge=0)
    """Levels of folders below ``base`` entered: ``0`` is the files directly in it."""
    skip_dirs: frozenset[str] = frozenset()
    """Folder names never entered, at any depth (as hidden folders never are)."""
    limit: int | None = Field(default=None, ge=0)

    def matches(self, path: str) -> bool:
        """Whether a file at ``path`` is one asked for, by its name alone."""
        return not self.names or posixpath.basename(path) in self.names

    def enters(self, path: str, depth: int) -> bool:
        """Whether the folder at ``path``, ``depth`` levels below ``base``, is entered."""
        name = posixpath.basename(path)
        return (
            not name.startswith(".")
            and name not in self.skip_dirs
            and (self.max_depth is None or depth <= self.max_depth)
        )

    def admits(self, path: str) -> bool:
        """Whether a file at ``path`` (relative to the resource) is in the result: under
        ``base``, reached through folders the walk enters, and named as asked."""
        if self.base:
            if not path.startswith(f"{self.base}/"):
                return False
            path = path[len(self.base) + 1 :]
        parts = path.split("/") if path else []
        if not parts or "" in parts:
            return False
        folders = parts[:-1]
        prefix = self.base
        for depth, name in enumerate(folders, start=1):
            prefix = f"{prefix}/{name}" if prefix else name
            if not self.enters(prefix, depth):
                return False
        return self.matches(path)

    def is_full(self, found: Sized) -> bool:
        return self.limit is not None and len(found) >= self.limit

    def kept(self, found: Iterable[ResourceEntry]) -> builtins.list[ResourceEntry]:
        """``found`` sorted by path, the first ``limit`` of it."""
        ordered = sorted(found, key=lambda entry: entry.path)
        return ordered if self.limit is None else ordered[: self.limit]

    def searched(
        self, found: Iterable[ResourceEntry], resource_id: str
    ) -> builtins.list[ResourceEntry]:
        """For a type that searches its backend: of what the backend returned, the
        files the walk would find, sorted by path. Past ``limit`` the first returned
        are kept, with a warning, since which ones depends on the backend."""
        admitted: dict[str, ResourceEntry] = {}
        for entry in found:
            if not entry.is_dir and entry.path not in admitted and self.admits(entry.path):
                admitted[entry.path] = entry
        kept = builtins.list(admitted.values())
        if self.limit is not None and len(kept) > self.limit:
            get_logger().warning(
                f"resource {resource_id!r}: {len(kept)} files found under "
                f"'{self.base or '.'}', only the first {self.limit} returned were kept"
            )
            kept = kept[: self.limit]
        return sorted(kept, key=lambda entry: entry.path)

    def walk(
        self,
    ) -> Generator[str, builtins.list[ResourceEntry], builtins.list[ResourceEntry]]:
        """The default search, without its I/O: yields each folder to list, is sent
        what it holds, and returns the result.

        Depth first in path order, so stopping at ``limit`` keeps the first matches
        in path order. A driver sends a folder's listing (``_list``, or a synchronous
        one run in a thread) and reads ``StopIteration.value``.
        """
        found: builtins.list[ResourceEntry] = []
        listed = yield self.base
        stack = [(0, iter(sorted(listed, key=_walk_order)))]
        while stack and not self.is_full(found):
            depth, children = stack[-1]
            entry = next(children, None)
            if entry is None:
                stack.pop()
            elif entry.is_dir:
                if self.enters(entry.path, depth + 1):
                    listed = yield entry.path
                    stack.append((depth + 1, iter(sorted(listed, key=_walk_order))))
            elif self.matches(entry.path):
                found.append(entry)
        return self.kept(found)

    def walk_with(
        self, list_folder: Callable[[str], builtins.list[ResourceEntry]]
    ) -> builtins.list[ResourceEntry]:
        """:meth:`walk`, listing each folder with ``list_folder``."""
        walk = self.walk()
        try:
            folder = next(walk)
            while True:
                folder = walk.send(list_folder(folder))
        except StopIteration as done:
            return done.value  # type: ignore[no-any-return]

    async def walk_async(
        self, list_folder: Callable[[str], Awaitable[builtins.list[ResourceEntry]]]
    ) -> builtins.list[ResourceEntry]:
        """:meth:`walk`, listing each folder with ``await list_folder(folder)``."""
        walk = self.walk()
        try:
            folder = next(walk)
            while True:
                folder = walk.send(await list_folder(folder))
        except StopIteration as done:
            return done.value  # type: ignore[no-any-return]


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
    type: str
    read_only: bool = False
    """Enforced by the resource, not by the bundles bound to it: its file-store view
    refuses to write, and its mount view says so (``MountSpec.read_only``) to
    whatever mounts it. Commands run in it are not refused: a ``local_dir`` cannot
    keep a process from writing to a folder, a type mounted read-only can."""

    mountable: ClassVar[bool] = False
    """Whether :meth:`materialize` gives a local directory. Read at load time, where
    an execution bundle bound to a resource without one is refused."""

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        # After the model is built, so `model_fields` is populated — see
        # SkillSource.__pydantic_init_subclass__ for why it is read here.
        super().__pydantic_init_subclass__(**kwargs)
        tag = getattr(cls.model_fields.get("type"), "default", None)
        if isinstance(tag, str) and tag:
            Resource._registry[tag] = cls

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

    async def find(
        self,
        path: str = "",
        names: Iterable[str] = (),
        *,
        max_depth: int | None = None,
        skip_dirs: Iterable[str] = (),
        limit: int | None = None,
    ) -> builtins.list[ResourceEntry]:
        """Files under ``path``, at any depth (up to ``max_depth``), whose name is one
        of ``names``, sorted by path. Hidden folders and ``skip_dirs`` are not entered.

        ``names`` are exact, case-sensitive file names; none matches every file. A
        ``max_depth`` of ``0`` is the files directly in ``path``, ``None`` no limit.
        At most ``limit`` entries; past it the first in path order are kept, or, for
        a type that searches its backend, whichever it returned first (with a
        warning). A missing ``path``, or one that is a file, gives ``[]``. Links are
        never followed.
        """
        query = FindQuery(
            base=relative_path(path),
            names=frozenset((names,) if isinstance(names, str) else names),
            max_depth=max_depth,
            skip_dirs=frozenset((skip_dirs,) if isinstance(skip_dirs, str) else skip_dirs),
            limit=limit,
        )
        return await self._find(
            query.base, query.names, query.max_depth, query.skip_dirs, query.limit
        )

    def shown_path(self, relative: str) -> str | None:
        """The path the model is shown for the file at ``relative`` (as :meth:`list`
        and :meth:`find` give it), when the model can open it by that path; ``None``,
        the default, when it cannot, and the file is named by the resource instead."""
        return None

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

    async def _find(
        self,
        relative: str,
        names: frozenset[str],
        max_depth: int | None,
        skip_dirs: frozenset[str],
        limit: int | None,
    ) -> builtins.list[ResourceEntry]:
        """Default: a walk over ``_list``, one folder at a time. A type that can search
        overrides it, and must return what this returns for the same tree, apart from
        which entries are kept when ``limit`` truncates (:class:`FindQuery` holds the
        rules)."""
        query = FindQuery(
            base=relative, names=names, max_depth=max_depth, skip_dirs=skip_dirs, limit=limit
        )
        return await query.walk_async(self._list)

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
