"""Read-only folders: the write tools refuse a path in a folder of a read-only resource,
wherever their bodies run (in this process, through the local backend, in a container),
and the read tools work as usual. Access is per folder: the workspace, the skill folders
and the rest can come from resources with different access, and the deepest folder a
resource declares around a path decides.

What a command can write is the backend's: the Docker backend mounts each folder with
its access (`tests/tools/test_docker_backend.py`); this machine has nothing to mount."""

import json
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from domyn.agents.resources import LocalDirResource
from domyn.agents.tools.builtin import BuiltinBundleConfig, Workspace
from domyn.agents.tools.builtin.backends import CommandBackend, CommandResult, LocalBackend
from domyn.agents.tools.builtin.backends.base import ToolHost
from domyn.agents.tools.builtin.files import file_tools

REFUSAL = "read-only folder"

WRITES: list[tuple[str, dict[str, str]]] = [
    ("write_file", {"path": "a.md", "content": "new"}),
    ("write_file", {"path": "new/b.md", "content": "new"}),
    ("append_file", {"path": "a.md", "content": "more"}),
    ("edit_file", {"path": "a.md", "old": "old", "new": "new"}),
]

WHERE = ["in this process", "local backend", "container"]


class _Container(CommandBackend):
    """Stands in for a container: the file tools send their bodies here, as they do to
    the Docker backend, and every request that would reach the container is kept."""

    name = "container"

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    @property
    def tool_host(self) -> ToolHost:
        return ToolHost(command="tool_host", roots=(PurePosixPath("/"),))

    async def run(
        self,
        command: str,
        *,
        timeout: float,
        conversation_id: str = "",
        stdin: str | None = None,
    ) -> CommandResult:
        self.requests.append(json.loads(stdin or "{}"))
        return CommandResult(
            exit_code=0, stdout=json.dumps({"ok": True, "result": "done"}), stderr=""
        )


def _host(where: str, workspace: Workspace, tmp_path: Path) -> CommandBackend | None:
    if where == "in this process":
        return None
    if where == "local backend":
        return LocalBackend(workspace, state_dir=tmp_path / "state")
    return _Container()


async def _call(tools: list[Any], name: str, **arguments: str) -> Any:
    tool = next(one for one in tools if one.name == name)
    return await tool.execute(conversation_id="c1", **arguments)


def _folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "a.md").write_text("old", encoding="utf-8")
    return path


async def _write(workspace: Workspace, host: CommandBackend | None, path: Path) -> Any:
    return await _call(file_tools(workspace, host), "write_file", path=str(path), content="new")


def _written(path: Path, result: Any, host: CommandBackend | None) -> bool:
    """Whether the write went through: on disk, or sent to the container."""
    if isinstance(host, _Container):
        return (
            result.success
            and host.requests[-1:] != []
            and (host.requests[-1]["arguments"]["path"] == str(path))
        )
    return result.success and path.read_text(encoding="utf-8") == "new"


class TestAReadOnlyWorkspace:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    @pytest.mark.parametrize(("name", "arguments"), WRITES, ids=lambda x: str(x))
    async def test_a_write_is_refused_and_nothing_changes(
        self, tmp_path: Path, where: str, name: str, arguments: dict[str, str]
    ) -> None:
        folder = _folder(tmp_path / "ws")
        workspace = Workspace.at(folder, read_only=[folder])
        host = _host(where, workspace, tmp_path)

        result = await _call(file_tools(workspace, host), name, **arguments)

        assert not result.success
        assert REFUSAL in str(result.error)
        assert (folder / "a.md").read_text(encoding="utf-8") == "old"
        assert not (folder / "new").exists()
        if isinstance(host, _Container):
            # Refused on this side: a container rebuilds the workspace from its roots
            # and would not know which folders are read-only.
            assert host.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_reading_works_as_usual(self, tmp_path: Path, where: str) -> None:
        folder = _folder(tmp_path / "ws")
        workspace = Workspace.at(folder, read_only=[folder])
        host = _host(where, workspace, tmp_path)
        tools = file_tools(workspace, host)

        read = await _call(tools, "read_file", path="a.md")
        listed = await _call(tools, "list_dir", path=".")

        assert read.success and listed.success
        if isinstance(host, _Container):
            assert [request["operation"] for request in host.requests] == [
                "read_file",
                "list_dir",
            ]
        else:
            assert "old" in str(read.data)
            assert "a.md" in str(listed.data)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_writable_workspace_still_writes(self, tmp_path: Path, where: str) -> None:
        folder = _folder(tmp_path / "ws")
        workspace = Workspace.at(folder, writable=[folder])
        host = _host(where, workspace, tmp_path)

        result = await _write(workspace, host, folder / "a.md")

        assert _written(folder / "a.md", result, host), result.error


class TestFoldersOfDifferentAccess:
    """Each case: the folder written to is refused exactly when its own access is
    read-only, whatever the access of the other folders."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_read_only_workspace_with_a_writable_skill_folder(
        self, tmp_path: Path, where: str
    ) -> None:
        ws, skills = _folder(tmp_path / "ws"), _folder(tmp_path / "skills")
        workspace = Workspace.at(ws, also=[skills], read_only=[ws], writable=[skills])
        host = _host(where, workspace, tmp_path)

        refused = await _write(workspace, host, ws / "a.md")
        allowed = await _write(workspace, host, skills / "a.md")

        assert not refused.success and REFUSAL in str(refused.error)
        assert (ws / "a.md").read_text(encoding="utf-8") == "old"
        assert _written(skills / "a.md", allowed, host), allowed.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_writable_workspace_with_a_read_only_skill_folder(
        self, tmp_path: Path, where: str
    ) -> None:
        ws, skills = _folder(tmp_path / "ws"), _folder(tmp_path / "skills")
        workspace = Workspace.at(ws, also=[skills], read_only=[skills], writable=[ws])
        host = _host(where, workspace, tmp_path)

        refused = await _write(workspace, host, skills / "a.md")
        allowed = await _write(workspace, host, ws / "a.md")

        assert not refused.success and REFUSAL in str(refused.error)
        assert (skills / "a.md").read_text(encoding="utf-8") == "old"
        assert _written(ws / "a.md", allowed, host), allowed.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_read_only_folder_inside_a_writable_workspace(
        self, tmp_path: Path, where: str
    ) -> None:
        ws = _folder(tmp_path / "ws")
        locked = _folder(ws / ".domyn")
        workspace = Workspace.at(ws, read_only=[locked], writable=[ws])
        host = _host(where, workspace, tmp_path)

        refused = await _write(workspace, host, locked / "a.md")
        allowed = await _write(workspace, host, ws / "a.md")

        assert not refused.success and REFUSAL in str(refused.error)
        assert (locked / "a.md").read_text(encoding="utf-8") == "old"
        assert _written(ws / "a.md", allowed, host), allowed.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_writable_folder_inside_a_read_only_workspace(
        self, tmp_path: Path, where: str
    ) -> None:
        ws = _folder(tmp_path / "ws")
        notes = _folder(ws / "notes")
        workspace = Workspace.at(ws, read_only=[ws], writable=[notes])
        host = _host(where, workspace, tmp_path)

        refused = await _write(workspace, host, ws / "a.md")
        allowed = await _write(workspace, host, notes / "a.md")

        assert not refused.success and REFUSAL in str(refused.error)
        assert _written(notes / "a.md", allowed, host), allowed.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("where", WHERE)
    async def test_a_root_no_resource_declares_takes_the_access_of_what_holds_it(
        self, tmp_path: Path, where: str
    ) -> None:
        """A folder given with `--skills` has no access of its own: inside a read-only
        folder it is read-only, and naming it does not open it."""
        ws = _folder(tmp_path / "ws")
        shared = tmp_path / "shared"
        extra = _folder(shared / "skills")
        workspace = Workspace.at(ws, also=[extra], read_only=[shared], writable=[ws])
        host = _host(where, workspace, tmp_path)

        refused = await _write(workspace, host, extra / "a.md")

        assert not refused.success and REFUSAL in str(refused.error)
        assert (extra / "a.md").read_text(encoding="utf-8") == "old"

    def test_a_folder_named_both_ways_is_read_only(self, tmp_path: Path) -> None:
        ws = _folder(tmp_path / "ws")
        workspace = Workspace.at(ws, read_only=[ws], writable=[ws])
        assert workspace.is_read_only(ws / "a.md")

    def test_a_read_only_folder_widens_nothing(self, tmp_path: Path) -> None:
        ws, elsewhere = _folder(tmp_path / "ws"), _folder(tmp_path / "elsewhere")
        workspace = Workspace.at(ws, read_only=[elsewhere])
        assert not workspace.contains(elsewhere / "a.md")
        assert workspace.roots == (ws.resolve(),)


class TestABundleAndTheResourcesOfItsConfiguration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend", ["local", "docker"])
    async def test_every_folder_of_a_read_only_workspace_resource_is_read_only(
        self, tmp_path: Path, backend: str
    ) -> None:
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        resource = LocalDirResource(id="w", paths=[str(first), str(second)], read_only=True)

        built = BuiltinBundleConfig(name="b", bundles=["files"], backend=backend).build(
            resource=resource
        )

        assert built.workspace is not None and built.workspace.read_only
        for path in (first / "x.md", second / "x.md"):
            result = await _call(built.tools, "write_file", path=str(path), content="x")
            assert not result.success and REFUSAL in str(result.error)
        assert list(first.iterdir()) == [] and list(second.iterdir()) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend", ["local", "docker"])
    async def test_a_read_only_skills_resource_beside_a_writable_workspace(
        self, tmp_path: Path, backend: str
    ) -> None:
        """The skill folders reach the workspace as plain paths (`extra_roots`); the
        configuration's resources say which of them are read-only."""
        ws, skills = _folder(tmp_path / "ws"), _folder(tmp_path / "skills")
        workspace_resource = LocalDirResource(id="workspace", paths=[str(ws)])
        skills_resource = LocalDirResource(id="skills", paths=[str(skills)], read_only=True)

        built = BuiltinBundleConfig(name="b", bundles=["files"], backend=backend).build(
            resource=workspace_resource,
            extra_roots=[skills],
            resources=[workspace_resource, skills_resource],
        )

        refused = await _call(built.tools, "write_file", path=str(skills / "a.md"), content="x")
        assert not refused.success and REFUSAL in str(refused.error)
        assert (skills / "a.md").read_text(encoding="utf-8") == "old"
        assert built.workspace is not None and not built.workspace.read_only

    def test_a_writable_resource_gives_a_writable_workspace(self, tmp_path: Path) -> None:
        built = BuiltinBundleConfig(name="b", bundles=["files"], backend="local").build(
            resource=LocalDirResource(id="w", paths=[str(tmp_path)])
        )
        assert built.workspace is not None and not built.workspace.read_only
