"""What `Resource` checks before any type sees a path, whichever type it is."""

from __future__ import annotations

import builtins
from typing import ClassVar

import pytest

from domyn.agents.resources import Resource, ResourceEntry, ResourceError


class Recording(Resource):
    """A type that checks nothing and records every path it is given."""

    type: ClassVar[str] = "test_recording"

    def model_post_init(self, context: object) -> None:
        self._given: builtins.list[str] = []

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        self._given.append(relative)
        return []

    async def _read(self, relative: str) -> bytes:
        self._given.append(relative)
        return b"x"

    async def _write(self, relative: str, data: bytes) -> None:
        self._given.append(relative)

    async def _stat(self, relative: str) -> ResourceEntry | None:
        self._given.append(relative)
        return None


# A drive too: on Windows, `Path("D:/work") / "C:"` is `C:`, outside the folder.
OUTSIDE = ["../x", "a/../../x", "/etc/passwd", "~/x", "/", "C:\\x", "c:x", "a\\..\\..\\x"]


class TestEveryTypeIsGivenOnlyPathsInsideIt:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", OUTSIDE)
    async def test_a_path_outside_reaches_no_type(self, path: str) -> None:
        resource = Recording(id="r")
        for call in (
            resource.list(path),
            resource.read(path),
            resource.write(path, b""),
            resource.stat(path),
        ):
            with pytest.raises(ResourceError):
                await call
        assert resource._given == []

    @pytest.mark.asyncio
    async def test_the_path_it_is_given_is_normalised(self) -> None:
        resource = Recording(id="r")
        await resource.read("./a//b/")
        await resource.list(".")
        assert resource._given == ["a/b", ""]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["", ".", "a/.."])
    async def test_a_file_needs_a_name(self, path: str) -> None:
        resource = Recording(id="r")
        with pytest.raises(ResourceError, match="needs a name"):
            await resource.read(path)
        with pytest.raises(ResourceError, match="needs a name"):
            await resource.write(path, b"")
        assert resource._given == []

    @pytest.mark.asyncio
    async def test_a_read_only_resource_is_never_asked_to_write(self) -> None:
        resource = Recording(id="r", read_only=True)
        with pytest.raises(ResourceError, match="read-only"):
            await resource.write("a.md", b"no")
        assert resource._given == []
        assert await resource.read("a.md") == b"x"
