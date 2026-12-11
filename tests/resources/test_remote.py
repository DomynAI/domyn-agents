"""``remote_store`` over fsspec's in-memory backend, which needs no network."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.loader.config import ConfigurationV1
from domyn.agents.resources import RemoteStoreResource, ResourceError, resolve_resource

fsspec = pytest.importorskip("fsspec")


@pytest.fixture
def bucket() -> Any:
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    fs.pipe_file("/b/skills/one/SKILL.md", b"---\nname: one\ndescription: d\n---\nbody")
    fs.pipe_file("/b/SOUL.md", b"soul")
    yield fs
    fs.store.clear()


def _resource(**extra: Any) -> RemoteStoreResource:
    return RemoteStoreResource(id="r", uri="memory://b", **extra)


class TestFileStore:
    @pytest.mark.asyncio
    async def test_list_read_stat(self, bucket: Any) -> None:
        r = _resource()
        assert [e.path for e in await r.list("")] == ["SOUL.md", "skills"]
        assert [e.path for e in await r.list("skills")] == ["skills/one"]
        assert await r.read_text("SOUL.md") == "soul"
        entry = await r.stat("skills")
        assert entry is not None and entry.is_dir
        assert await r.stat("nope") is None
        assert await r.list("nope") == []

    @pytest.mark.asyncio
    async def test_a_missing_file(self, bucket: Any) -> None:
        with pytest.raises(FileNotFoundError):
            await _resource().read("nope.md")

    @pytest.mark.asyncio
    async def test_write_and_read_only(self, bucket: Any) -> None:
        await _resource().write("notes/a.md", b"hi")
        assert await _resource().read_text("notes/a.md") == "hi"
        with pytest.raises(ResourceError, match="read-only"):
            await _resource(read_only=True).write("x.md", b"no")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["../x", "/etc/passwd", "~/x"])
    async def test_the_fence(self, bucket: Any, path: str) -> None:
        with pytest.raises(ResourceError):
            await _resource().read(path)


class TestDeclaration:
    def test_resolved_by_type(self) -> None:
        assert isinstance(
            resolve_resource({"id": "r", "type": "remote_store", "uri": "memory://b"}),
            RemoteStoreResource,
        )

    def test_a_uri_without_a_scheme(self) -> None:
        with pytest.raises(ValueError, match="no scheme"):
            RemoteStoreResource(id="r", uri="/some/folder")

    def test_an_unknown_scheme(self) -> None:
        with pytest.raises(ResourceError, match="no filesystem is known"):
            RemoteStoreResource(id="r", uri="nosuch://x").check()

    def test_a_missing_backend_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "s3fs", None)
        with pytest.raises(ResourceError, match=r"domyn\[s3\]"):
            RemoteStoreResource(id="r", uri="s3://bucket/x").check()

    def test_it_is_not_on_this_machine(self) -> None:
        assert _resource().local_roots() is None


class TestLoading:
    def _raw(self, tmp_path: Path, **agent: Any) -> dict[str, Any]:
        return {
            "version": "1.0",
            "entrypoint": "Main",
            "llm_providers": [
                {
                    "name": "p",
                    "type": "vllm",
                    "model_name": "m",
                    "url": "http://x/v1/chat/completions",
                }
            ],
            "resources": [{"id": "far", "type": "remote_store", "uri": "memory://b"}],
            "tool_bundles": [{"name": "b", "bundles": ["files"]}],
            "agents": [
                {
                    "name": "Main",
                    "description": "d",
                    "instruction": "i",
                    "llm_provider": "p",
                    **agent,
                }
            ],
        }

    def test_skills_read_a_remote_resource(self, bucket: Any, tmp_path: Path) -> None:
        raw = self._raw(
            tmp_path,
            skills={"source": {"type": "resource", "resource": {"id": "far", "path": "skills"}}},
        )
        config = ConfigurationV1.from_dict(raw)
        agent = config.agents[0]
        assert [r.id for r in agent.resources] == ["far"]

    def test_the_files_bundle_is_refused_on_it(self, bucket: Any, tmp_path: Path) -> None:
        raw = self._raw(tmp_path, tool_bundles=[{"use": "b", "workspace": "far"}])
        with pytest.raises(ResourceError, match="local_dir"):
            ConfigurationV1.from_dict(raw)

    @pytest.mark.asyncio
    async def test_instructions_are_read_from_it(self, bucket: Any, tmp_path: Path) -> None:
        raw = self._raw(
            tmp_path, standing_instructions={"source": {"type": "resource", "resource": "far"}}
        )
        agent = ConfigurationV1.from_dict(raw).agents[0]
        loaded = await agent.standing_instructions.source.load()  # type: ignore[union-attr]
        assert [i.text for i in loaded.soul] == ["soul"]
