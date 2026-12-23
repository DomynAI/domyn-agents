"""``local_dir``: folders on this machine, as an ordered list of roots.

The first root is the primary one: a ``files`` bundle's workspace, and where the
file-store view writes. The others are read too, earlier wins — what
``Workspace.extra_roots`` does for skill folders. A root is not a restriction: a
consumer reads the folder its entry names under every root (``{id, path: skills}``),
the root itself when it names none.

A relative root means the folder the process runs in, resolved on every use, as a
skills path always has; ``~`` is the user's home.
"""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path

from pydantic import Field, field_validator

from domyn.agents.core.links import is_link
from domyn.agents.resources.base import (
    FindQuery,
    MountSpec,
    Resource,
    ResourceEntry,
    ResourceError,
    relative_path,
)


class LocalDirResource(Resource):
    """Folders on this machine, the first one primary."""

    type: str = "local_dir"
    paths: builtins.list[str] = Field(min_length=1)

    mountable = True

    @field_validator("paths", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> object:
        # One root may be written on its own: `paths: .`
        return [value] if isinstance(value, str | Path) else value

    @field_validator("paths")
    @classmethod
    def _as_strings(cls, value: builtins.list[str]) -> builtins.list[str]:
        if any(not str(one).strip() for one in value):
            raise ValueError("an empty entry in 'paths' would mean the working folder by accident")
        return [str(one) for one in value]

    def local_roots(self) -> tuple[Path, ...]:
        """As written, ``~`` expanded. Kept relative when written so: the skills and
        instructions readers check a relative path's every folder for links, which
        an absolute one would skip."""
        return tuple(Path(one).expanduser() for one in self.paths)

    def check(self) -> builtins.list[str]:
        """A root that does not exist, when it is absolute. A relative one names a folder
        of wherever the process runs (a project's ``.domyn``), which most places lack."""
        return [
            f"resource {self.id!r}: {root} does not exist"
            for root in self.local_roots()
            if root.is_absolute() and not root.exists()
        ]

    def describe(self) -> str:
        return f"{self.type} {self.id!r} ({', '.join(self.paths)})"

    # -- file-store view ---------------------------------------------------

    def _candidate(self, root: Path, relative: str) -> Path | None:
        """Where ``relative`` is under one root, or ``None`` when that root cannot
        hold it. A link on the way is refused, never followed: it could lead
        anywhere on the disk."""
        if root.is_file() or is_link(root):
            # A root that is one file holds that file, by its name.
            if is_link(root):
                return None
            return root if relative == root.name else None
        target = root
        for part in relative.split("/") if relative else ():
            target = target / part
            if is_link(target):
                raise ResourceError(
                    f"'{relative}' goes through a link in resource {self.id!r}, not followed."
                )
        return target

    def shown_path(self, relative: str) -> str | None:
        """The file on this machine: under the first root that holds it, as an
        absolute path (links not resolved, and refused on the way, as a read refuses
        them). ``None`` when no root holds it."""
        try:
            inside = relative_path(relative)
            for root in self.local_roots():
                candidate = self._candidate(root, inside)
                if candidate is not None and candidate.is_file() and not is_link(candidate):
                    return str(candidate.absolute())
        except ResourceError:
            return None
        return None

    def _read_sync(self, relative: str) -> bytes:
        for root in self.local_roots():
            candidate = self._candidate(root, relative)
            if candidate is not None and candidate.is_file():
                return candidate.read_bytes()
        raise FileNotFoundError(f"'{relative}' is not in resource {self.id!r}")

    def _write_sync(self, relative: str, data: bytes) -> None:
        primary = self.local_roots()[0]
        if not primary.is_dir() or is_link(primary):
            raise ResourceError(
                f"Resource {self.id!r}: {primary} is not a folder, nothing can be written there."
            )
        target = self._candidate(primary, relative)
        assert target is not None  # a folder root always has a candidate
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def _list_sync(self, relative: str) -> builtins.list[ResourceEntry]:
        found: dict[str, ResourceEntry] = {}
        for root in self.local_roots():
            if not relative and root.is_file() and not is_link(root):
                found.setdefault(root.name, ResourceEntry(root.name, False, root.stat().st_size))
                continue
            folder = self._candidate(root, relative)
            if folder is None or not folder.is_dir():
                continue
            for child in sorted(folder.iterdir(), key=lambda one: one.name):
                if is_link(child):
                    continue
                name = f"{relative}/{child.name}" if relative else child.name
                is_dir = child.is_dir()
                found.setdefault(
                    child.name,
                    ResourceEntry(name, is_dir, None if is_dir else child.stat().st_size),
                )
        return [found[name] for name in sorted(found)]

    def _stat_sync(self, relative: str) -> ResourceEntry | None:
        for root in self.local_roots():
            candidate = self._candidate(root, relative)
            if candidate is None or not candidate.exists():
                continue
            is_dir = candidate.is_dir()
            return ResourceEntry(relative, is_dir, None if is_dir else candidate.stat().st_size)
        return None

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        return await asyncio.to_thread(self._list_sync, relative)

    async def _find(
        self,
        relative: str,
        names: frozenset[str],
        max_depth: int | None,
        skip_dirs: frozenset[str],
        limit: int | None,
    ) -> builtins.list[ResourceEntry]:
        # The default walk, in one thread rather than one hop per folder: the roots
        # merged as `_list` merges them (earlier wins a path), links never entered.
        query = FindQuery(
            base=relative, names=names, max_depth=max_depth, skip_dirs=skip_dirs, limit=limit
        )
        return await asyncio.to_thread(query.walk_with, self._list_sync)

    async def _read(self, relative: str) -> bytes:
        return await asyncio.to_thread(self._read_sync, relative)

    async def _write(self, relative: str, data: bytes) -> None:
        await asyncio.to_thread(self._write_sync, relative, data)

    async def _stat(self, relative: str) -> ResourceEntry | None:
        return await asyncio.to_thread(self._stat_sync, relative)

    # -- mount view --------------------------------------------------------

    async def materialize(self) -> MountSpec:
        """The folders themselves: a local folder is its own mount, nothing is copied."""
        return MountSpec(
            paths=tuple(root.resolve() for root in self.local_roots()), read_only=self.read_only
        )
