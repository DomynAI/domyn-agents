"""``Resource.find``: the default walk over ``_list`` and every override return the same
files for the same tree, and the skills and instructions sources read through it."""

from __future__ import annotations

import asyncio
import builtins
import logging
import posixpath
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import PrivateAttr

from domyn.agents.instructions.sources import ResourceInstructionsSource
from domyn.agents.resources import (
    FindQuery,
    LocalDirResource,
    RemoteStoreResource,
    Resource,
    ResourceEntry,
    ResourceError,
)
from domyn.agents.skills.models import SkillQuery
from domyn.agents.skills.sources import ResourceSkillSource
from tests.resources.fake import InMemoryResource

TREE = {
    "top/SKILL.md": "depth 0",
    "top/a/SKILL.md": "depth 1",
    "top/a/b/SKILL.md": "depth 2",
    "top/a/b/c/SKILL.md": "depth 3, past max_depth 2",
    "top/a/.marker": "a hidden file named in names",
    "top/a/MY_SKILL.md": "contains a name",
    "top/a/SKILL.md.bak": "contains a name",
    "top/a-b/SKILL.md": "sorts before top/a/ as a path",
    "top/a.b/SKILL.md": "sorts before top/a/ as a path",
    "top/.hidden/SKILL.md": "hidden folder",
    "top/node_modules/SKILL.md": "skipped folder",
    "top/x/node_modules/y/SKILL.md": "skipped folder, deeper",
    "outside/SKILL.md": "not under top",
}

NAMES = ("SKILL.md", ".marker")


class SearchingResource(InMemoryResource):
    """A type that searches its backend loosely (a name *containing* the query, every
    folder entered), and relies on ``FindQuery.searched`` for the rest."""

    type: str = "test_searching"

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        raise AssertionError("a searching type is not asked to list")

    async def _find(
        self,
        relative: str,
        names: frozenset[str],
        max_depth: int | None,
        skip_dirs: frozenset[str],
        limit: int | None,
    ) -> builtins.list[ResourceEntry]:
        query = FindQuery(
            base=relative, names=names, max_depth=max_depth, skip_dirs=skip_dirs, limit=limit
        )
        # Backend order, reversed, so the result has to be sorted.
        hits = [
            ResourceEntry(path, False, len(data))
            for path, data in sorted(self._data.items(), reverse=True)
            if not names or any(name in posixpath.basename(path) for name in names)
        ]
        return query.searched(hits, self.id)


def _memory(files: dict[str, str]) -> Resource:
    return InMemoryResource(id="r", files=files)


def _searching(files: dict[str, str]) -> Resource:
    return SearchingResource(id="r", files=files)


@pytest.fixture
def local(tmp_path: Path) -> Callable[[dict[str, str]], Resource]:
    def build(files: dict[str, str]) -> Resource:
        for name, text in files.items():
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        return LocalDirResource(id="r", paths=[str(tmp_path)])

    return build


@pytest.fixture
def remote() -> Iterator[Callable[[dict[str, str]], Resource]]:
    fsspec = pytest.importorskip("fsspec")
    fs = fsspec.filesystem("memory")
    fs.store.clear()

    def build(files: dict[str, str]) -> Resource:
        for name, text in files.items():
            fs.pipe_file(f"/bucket/{name}", text.encode())
        return RemoteStoreResource(id="r", uri="memory://bucket")

    yield build
    fs.store.clear()


@pytest.fixture(params=["default", "local_dir", "remote_store", "searching"])
def make(request: pytest.FixtureRequest) -> Callable[[dict[str, str]], Resource]:
    return {
        "default": lambda: _memory,
        "local_dir": lambda: request.getfixturevalue("local"),
        "remote_store": lambda: request.getfixturevalue("remote"),
        "searching": lambda: _searching,
    }[request.param]()  # type: ignore[no-any-return]


def _paths(entries: list[ResourceEntry]) -> list[str]:
    return [entry.path for entry in entries]


class TestConformance:
    """Every implementation, on the same tree, gives the same list."""

    @pytest.mark.asyncio
    async def test_names_depth_hidden_and_skipped_folders(self, make: Any) -> None:
        resource = make(TREE)

        found = await resource.find("top", NAMES, max_depth=2, skip_dirs=("node_modules",))

        assert _paths(found) == [
            "top/SKILL.md",
            "top/a-b/SKILL.md",
            "top/a.b/SKILL.md",
            "top/a/.marker",
            "top/a/SKILL.md",
            "top/a/b/SKILL.md",
        ]
        assert all(not entry.is_dir for entry in found)

    @pytest.mark.asyncio
    async def test_no_depth_limit_and_no_skipped_folders(self, make: Any) -> None:
        found = await make(TREE).find("top", ["SKILL.md"])

        assert _paths(found) == [
            "top/SKILL.md",
            "top/a-b/SKILL.md",
            "top/a.b/SKILL.md",
            "top/a/SKILL.md",
            "top/a/b/SKILL.md",
            "top/a/b/c/SKILL.md",
            "top/node_modules/SKILL.md",
            "top/x/node_modules/y/SKILL.md",
        ]

    @pytest.mark.asyncio
    async def test_depth_zero_is_the_folder_alone(self, make: Any) -> None:
        assert _paths(await make(TREE).find("top", NAMES, max_depth=0)) == ["top/SKILL.md"]

    @pytest.mark.asyncio
    async def test_no_names_matches_every_file(self, make: Any) -> None:
        found = await make(TREE).find("top/a/b")

        assert _paths(found) == ["top/a/b/SKILL.md", "top/a/b/c/SKILL.md"]

    @pytest.mark.asyncio
    async def test_the_whole_resource(self, make: Any) -> None:
        found = await make(TREE).find("", ["SKILL.md"], max_depth=1)

        assert _paths(found) == ["outside/SKILL.md", "top/SKILL.md"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["missing", "top/SKILL.md"])
    async def test_a_missing_path_or_a_file_finds_nothing(self, make: Any, path: str) -> None:
        assert await make(TREE).find(path, NAMES) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["../top", "/top", "~/top"])
    async def test_a_path_outside_the_resource_is_refused(self, make: Any, path: str) -> None:
        with pytest.raises(ResourceError):
            await make(TREE).find(path, NAMES)

    @pytest.mark.asyncio
    async def test_limit_returns_sorted_entries(self, make: Any) -> None:
        found = await make(TREE).find("top", ["SKILL.md"], limit=3)

        assert len(found) == 3
        assert _paths(found) == sorted(_paths(found))


class TestLimit:
    @pytest.mark.asyncio
    async def test_the_walk_keeps_the_first_in_path_order(self, local: Any) -> None:
        for resource in (_memory(TREE), local(TREE)):
            found = await resource.find("top", ["SKILL.md"], limit=2)
            assert _paths(found) == ["top/SKILL.md", "top/a-b/SKILL.md"]

    @pytest.mark.asyncio
    async def test_the_walk_stops_listing_once_the_limit_is_reached(self) -> None:
        resource = _Recording(id="r", files=TREE)

        await resource.find("top", ["SKILL.md"], limit=1)

        assert resource._calls == [("list", "top")]

    @pytest.mark.asyncio
    async def test_a_searching_type_warns_and_keeps_what_its_backend_gave_first(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            found = await _searching(TREE).find("top", ["SKILL.md"], limit=2)

        # The fake's backend returns paths in reverse order: these two come first.
        assert _paths(found) == ["top/node_modules/SKILL.md", "top/x/node_modules/y/SKILL.md"]
        assert "only the first 2" in caplog.text

    @pytest.mark.asyncio
    async def test_the_walk_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            await _memory(TREE).find("top", ["SKILL.md"], limit=2)
        assert "only the first" not in caplog.text

    @pytest.mark.asyncio
    async def test_a_negative_limit_or_depth_is_refused(self) -> None:
        with pytest.raises(ValueError):
            await _memory(TREE).find("top", limit=-1)
        with pytest.raises(ValueError):
            await _memory(TREE).find("top", max_depth=-1)


class TestLocalDir:
    @pytest.mark.asyncio
    async def test_the_earlier_root_wins_a_path(self, tmp_path: Path) -> None:
        for root, text in (("one", "first"), ("two", "second")):
            (tmp_path / root / "s").mkdir(parents=True)
            (tmp_path / root / "s" / "SKILL.md").write_text(text)
        (tmp_path / "two" / "t").mkdir()
        (tmp_path / "two" / "t" / "SKILL.md").write_text("only in two")
        resource = LocalDirResource(id="r", paths=[str(tmp_path / "one"), str(tmp_path / "two")])

        found = await resource.find("", ["SKILL.md"])

        assert _paths(found) == ["s/SKILL.md", "t/SKILL.md"]
        assert found[0].size == len("first")

    @pytest.mark.asyncio
    async def test_links_are_not_followed(self, tmp_path: Path) -> None:
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "SKILL.md").write_text("x")
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "linked").symlink_to(tmp_path / "elsewhere")
        (tmp_path / "root" / "SKILL.md").symlink_to(tmp_path / "elsewhere" / "SKILL.md")
        resource = LocalDirResource(id="r", paths=[str(tmp_path / "root")])

        assert await resource.find("", ["SKILL.md"]) == []
        with pytest.raises(ResourceError, match="link"):
            await resource.find("linked", ["SKILL.md"])


class TestShownPath:
    def test_the_default_shows_nothing(self) -> None:
        assert _memory(TREE).shown_path("top/SKILL.md") is None

    def test_local_dir_shows_the_file_under_the_first_root_holding_it(self, tmp_path: Path) -> None:
        (tmp_path / "one").mkdir()
        (tmp_path / "two" / "s").mkdir(parents=True)
        (tmp_path / "two" / "s" / "SKILL.md").write_text("x")
        resource = LocalDirResource(id="r", paths=[str(tmp_path / "one"), str(tmp_path / "two")])

        assert resource.shown_path("s/SKILL.md") == str(tmp_path / "two" / "s" / "SKILL.md")

    def test_local_dir_shows_an_absolute_path_for_a_relative_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "AGENTS.md").write_text("x")
        monkeypatch.chdir(tmp_path)
        resource = LocalDirResource(id="r", paths=["root"])

        assert resource.shown_path("AGENTS.md") == str(tmp_path / "root" / "AGENTS.md")

    @pytest.mark.parametrize("relative", ["missing.md", "s", "../escape.md", "linked/SKILL.md"])
    def test_local_dir_shows_nothing_it_would_not_read(self, tmp_path: Path, relative: str) -> None:
        (tmp_path / "root" / "s").mkdir(parents=True)
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "SKILL.md").write_text("x")
        (tmp_path / "root" / "linked").symlink_to(tmp_path / "elsewhere")
        resource = LocalDirResource(id="r", paths=[str(tmp_path / "root")])

        assert resource.shown_path(relative) is None


class TestFindQuery:
    @pytest.mark.parametrize(
        ("path", "admitted"),
        [
            ("top/a/SKILL.md", True),
            ("top/a/b/c/SKILL.md", False),  # deeper than max_depth
            ("top/.hidden/SKILL.md", False),
            ("top/x/node_modules/y/SKILL.md", False),
            ("top/a/MY_SKILL.md", False),
            ("top", False),
            ("topper/SKILL.md", False),
            ("outside/SKILL.md", False),
        ],
    )
    def test_admits_what_the_walk_would_find(self, path: str, admitted: bool) -> None:
        query = FindQuery(
            base="top",
            names=frozenset(NAMES),
            max_depth=2,
            skip_dirs=frozenset({"node_modules"}),
        )
        assert query.admits(path) is admitted

    @pytest.mark.asyncio
    async def test_a_single_name_given_as_a_string_is_one_name(self) -> None:
        assert _paths(await _memory(TREE).find("top", "SKILL.md", max_depth=0)) == ["top/SKILL.md"]


class _Recording(InMemoryResource):
    """Records every request the sources make."""

    type: str = "test_recording"

    _calls: list[tuple[str, str]] = PrivateAttr(default_factory=list)

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        self._calls.append(("list", relative))
        return await super()._list(relative)

    async def _read(self, relative: str) -> bytes:
        self._calls.append(("read", relative))
        return await super()._read(relative)


class _RecordingSearch(_Recording):
    """Searches in one request, and shows the model where its files are."""

    type: str = "test_recording_search"

    async def _find(
        self,
        relative: str,
        names: frozenset[str],
        max_depth: int | None,
        skip_dirs: frozenset[str],
        limit: int | None,
    ) -> builtins.list[ResourceEntry]:
        self._calls.append(("find", relative))
        query = FindQuery(
            base=relative, names=names, max_depth=max_depth, skip_dirs=skip_dirs, limit=limit
        )
        return query.searched((ResourceEntry(path, False) for path in self._data), self.id)

    def shown_path(self, relative: str) -> str | None:
        return f"/mnt/store/{relative}"


def _skill(name: str) -> str:
    return f"---\nname: {name}\ndescription: {name}\n---\nbody of {name}"


SKILLS = {
    "skills/loose.md": _skill("loose"),
    "skills/.loose.md": _skill("hidden-loose"),
    "skills/own/SKILL.md": _skill("own"),
    "skills/own/nested/SKILL.md": _skill("not-entered"),
    "skills/group/deep/SKILL.md": _skill("deep"),
    "skills/group/not-a-skill.md": _skill("not-loose-below-the-top"),
    "skills/both/SKILL.md": _skill("both-upper"),
    "skills/both/skill.md": _skill("both-lower"),
    "skills/.hidden/SKILL.md": _skill("hidden"),
    "skills/node_modules/x/SKILL.md": _skill("dependency"),
    "skills/a/b/c/d/SKILL.md": _skill("depth-4"),
    "skills/a/b/c/d/e/SKILL.md": _skill("depth-5"),
    "elsewhere/SKILL.md": _skill("outside-the-path"),
}


class TestSkillsSource:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_class", [_Recording, _RecordingSearch])
    async def test_the_same_skills_whether_the_type_searches_or_not(
        self, resource_class: type[_Recording]
    ) -> None:
        far = resource_class(id="far", files=SKILLS)
        source = ResourceSkillSource(resource={"id": "far", "path": "skills"}).bind({"far": far})

        loaded = await source.load(SkillQuery())

        assert [s.name for s in loaded.index.skills] == [
            "depth-4",
            "both-upper",
            "deep",
            "loose",
            "own",
        ]

    @pytest.mark.asyncio
    async def test_a_folder_that_is_a_skill_is_that_skill_alone(self) -> None:
        far = _RecordingSearch(id="far", files=SKILLS)
        source = ResourceSkillSource(resource={"id": "far", "path": "skills/own"}).bind(
            {"far": far}
        )

        loaded = await source.load(SkillQuery())

        assert [s.name for s in loaded.index.skills] == ["own"]

    @pytest.mark.asyncio
    async def test_a_searching_type_is_not_listed_below_the_path(self) -> None:
        far = _RecordingSearch(id="far", files=SKILLS)
        source = ResourceSkillSource(resource={"id": "far", "path": "skills"}).bind({"far": far})

        await source.load(SkillQuery())

        assert [call for call in far._calls if call[0] != "read"] == [
            ("find", "skills"),
            ("list", "skills"),
        ]

    @pytest.mark.asyncio
    async def test_a_type_that_cannot_search_is_walked_folder_by_folder(self) -> None:
        far = _Recording(id="far", files={"s/one/SKILL.md": _skill("one"), "s/t.md": _skill("t")})
        source = ResourceSkillSource(resource={"id": "far", "path": "s"}).bind({"far": far})

        await source.load(SkillQuery())

        assert sorted(call for call in far._calls if call[0] == "list") == [
            ("list", "s"),
            ("list", "s"),
            ("list", "s/one"),
        ]

    @pytest.mark.asyncio
    async def test_the_shown_path_is_the_skill_path(self) -> None:
        far = _RecordingSearch(id="far", files=SKILLS)
        source = ResourceSkillSource(resource={"id": "far", "path": "skills"}).bind({"far": far})

        loaded = await source.load(SkillQuery())

        own = next(s for s in loaded.index.skills if s.name == "own")
        assert own.path == Path("/mnt/store/skills/own/SKILL.md")
        assert loaded.body("own").path == Path("/mnt/store/skills/own/SKILL.md")  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_no_shown_path_leaves_the_skill_without_one(self) -> None:
        far = _Recording(id="far", files=SKILLS)
        source = ResourceSkillSource(resource={"id": "far", "path": "skills"}).bind({"far": far})

        loaded = await source.load(SkillQuery())

        assert all(s.path is None for s in loaded.index.skills)


INSTRUCTIONS = {
    "SOUL.md": "top soul",
    "AGENTS.md": "top brief",
    "AGENT.md": "top brief, second spelling",
    "b/AGENTS.md": "",
    "b/AGENT.md": "b brief, the first spelling being empty",
    "a/SOUL.md": "a soul",
    "a/deep/AGENTS.md": "deep brief",
    ".hidden/AGENTS.md": "hidden",
    "a/b/c/d/e/AGENTS.md": "past the depth",
}


class TestInstructionsSource:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_class", [_Recording, _RecordingSearch])
    async def test_breadth_first_with_the_per_folder_rules(
        self, resource_class: type[_Recording]
    ) -> None:
        far = resource_class(id="far", files=INSTRUCTIONS)
        source = ResourceInstructionsSource(resource=[{"id": "far", "walk": True}]).bind(
            {"far": far}
        )

        loaded = await source.load()

        assert [p.text for p in loaded.soul] == ["top soul"]
        assert loaded.superseded == (
            "/mnt/store/a/SOUL.md" if resource_class is _RecordingSearch else "far:a/SOUL.md",
        )
        assert [p.text for p in loaded.agent] == [
            "top brief",
            "b brief, the first spelling being empty",
            "deep brief",
        ]

    @pytest.mark.asyncio
    async def test_a_searching_type_is_not_listed(self) -> None:
        far = _RecordingSearch(id="far", files=INSTRUCTIONS)
        source = ResourceInstructionsSource(resource=[{"id": "far", "walk": True}]).bind(
            {"far": far}
        )

        await source.load()

        assert [call for call in far._calls if call[0] != "read"] == [("find", "")]

    @pytest.mark.asyncio
    async def test_without_walk_the_three_names_are_read_at_the_top(self) -> None:
        far = _Recording(id="far", files=INSTRUCTIONS)
        source = ResourceInstructionsSource(resource=[{"id": "far"}]).bind({"far": far})

        loaded = await source.load()

        assert [p.text for p in loaded.parts] == ["top soul", "top brief"]
        assert sorted(far._calls) == [
            ("read", "AGENT.md"),
            ("read", "AGENTS.md"),
            ("read", "SOUL.md"),
        ]

    @pytest.mark.asyncio
    async def test_the_shown_path_names_the_instruction(self) -> None:
        far = _RecordingSearch(id="far", files=INSTRUCTIONS)
        source = ResourceInstructionsSource(resource=[{"id": "far"}]).bind({"far": far})

        loaded = await source.load()

        assert [p.path for p in loaded.parts] == ["/mnt/store/SOUL.md", "/mnt/store/AGENTS.md"]

    @pytest.mark.asyncio
    async def test_the_files_are_read_at_once_and_kept_in_order(self) -> None:
        started: list[str] = []
        release = asyncio.Event()

        class Slow(_Recording):
            type: str = "test_slow"

            async def _read(self, relative: str) -> bytes:
                started.append(relative)
                if len(started) == 3:
                    release.set()
                # Each read waits for every other one to have started.
                await asyncio.wait_for(release.wait(), timeout=2)
                return await super()._read(relative)

        far = Slow(id="far", files={"SOUL.md": "s", "x/AGENTS.md": "x", "y/AGENTS.md": "y"})
        source = ResourceInstructionsSource(resource=[{"id": "far", "walk": True}]).bind(
            {"far": far}
        )

        loaded = await source.load()

        assert len(started) == 3
        assert [p.text for p in loaded.parts] == ["s", "x", "y"]
