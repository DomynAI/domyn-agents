"""A resource that is not on this machine, held in memory.

Stands in for a type an application registers itself: what the library must handle
for any resource without local folders — read through the file-store view, refused
as a place to run commands — is tested against it.
"""

from __future__ import annotations

import builtins
import posixpath
from typing import Any, ClassVar

from pydantic import Field, PrivateAttr

from domyn.agents.resources import Resource, ResourceEntry, relative_path


class InMemoryResource(Resource):
    type: ClassVar[str] = "test_memory"
    files: dict[str, str] = Field(default_factory=dict)

    _data: dict[str, bytes] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        self._data = {relative_path(k): v.encode() for k, v in self.files.items()}

    def _folders(self) -> set[str]:
        found: set[str] = set()
        for name in self._data:
            parent = posixpath.dirname(name)
            while parent:
                found.add(parent)
                parent = posixpath.dirname(parent)
        return found

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        children: dict[str, ResourceEntry] = {}
        for name in [*self._data, *self._folders()]:
            parent = posixpath.dirname(name)
            if parent == relative:
                children[name] = ResourceEntry(name, name not in self._data)
        return [children[k] for k in sorted(children)]

    async def _read(self, relative: str) -> bytes:
        try:
            return self._data[relative]
        except KeyError:
            raise FileNotFoundError(relative) from None

    async def _write(self, relative: str, data: bytes) -> None:
        self._data[relative] = data

    async def _stat(self, relative: str) -> ResourceEntry | None:
        if relative in self._data:
            return ResourceEntry(relative, False, len(self._data[relative]))
        return (
            ResourceEntry(relative, True) if relative in self._folders() or not relative else None
        )
