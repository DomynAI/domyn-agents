"""`DOMYN_ALLOWED_BACKENDS`: a backend the process does not have cannot be built, and nothing
runs on this machine without `local`.

These run in this process, where every backend module is already imported, so they test
the checks in `build_backend` and in the tools; that a missing backend's module cannot
even be imported is `test_backend_imports.py`, in processes of its own.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field, ValidationError

from domyn.agents import settings as host
from domyn.agents.llm.base import BaseLLMProvider, LLMMessage, LLMResponse
from domyn.agents.settings import HostSettings
from domyn.agents.tools.builtin import BuiltinBundleConfig, Workspace, bundle, file_tools
from domyn.agents.tools.builtin.backends import (
    AutoBackend,
    BackendUnavailableError,
    CommandBackend,
    CommandResult,
    DockerBackend,
    LocalBackend,
    SshBackend,
    SshBackendOptions,
    build_backend,
)


@pytest.fixture
def allow(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Give this process these backends, as `DOMYN_ALLOWED_BACKENDS` would."""

    def set_allowed(*names: str) -> None:
        monkeypatch.setattr(host, "settings", HostSettings(allowed_backends=frozenset(names)))

    return set_allowed


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    (tmp_path / "notes.md").write_text("hello\n", encoding="utf-8")
    return Workspace.at(tmp_path)


class _OwnBackend(CommandBackend):
    """A backend written outside the package: not one of the built-in names, never judged."""

    name = "own"

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def run(
        self, command: str, *, timeout: float, conversation_id: str = "", stdin: str | None = None
    ) -> CommandResult:
        self.commands.append(command)
        return CommandResult(exit_code=0, stdout="ran elsewhere\n", stderr="")


class _Model(BaseLLMProvider):
    model_name: str = "m"
    supported_structured_outputs: list[Any] | None = None
    asked: list[Any] = Field(default_factory=list)

    async def generate(self, messages: list[LLMMessage], *args: Any, **kwargs: Any) -> LLMResponse:
        self.asked.append(messages)
        return LLMResponse(content="red", generated_tokens=1, execution_time=0.0)

    async def generate_streaming(self, messages: list[LLMMessage], **kwargs: Any) -> Any:
        raise NotImplementedError


class TestTheValue:
    def test_unset_is_all_three(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DOMYN_ALLOWED_BACKENDS", raising=False)
        assert HostSettings().allowed_backends == {"local", "docker", "ssh"}

    @pytest.mark.parametrize(
        "names", [[], ["local"], ["docker"], ["ssh"], ["docker", "local", "ssh"]]
    )
    def test_is_a_json_list(self, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
        monkeypatch.setenv("DOMYN_ALLOWED_BACKENDS", json.dumps(names))
        assert HostSettings().allowed_backends == set(names)

    @pytest.mark.parametrize("value", ["", "local", "*", "none", '["lcoal"]', '["auto"]'])
    def test_anything_else_stops_the_process(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("DOMYN_ALLOWED_BACKENDS", value)
        with pytest.raises(ValueError):
            HostSettings()

    def test_cannot_be_changed_once_read(self) -> None:
        settings = HostSettings(allowed_backends=frozenset())
        with pytest.raises(ValidationError):
            settings.allowed_backends = frozenset({"local"})  # type: ignore[misc]


class TestNoneOfThem:
    @pytest.fixture(autouse=True)
    def _none(self, allow: Callable[..., None]) -> None:
        allow()

    @pytest.mark.parametrize("name", ["local", "docker", "auto", "ssh"])
    def test_none_is_built_by_name(self, name: str, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError, match="not available in this process"):
            build_backend(name, workspace)

    def test_the_shell_does_not_default_to_this_machine(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError):
            bundle("shell", workspace=workspace)

    def test_the_file_tools_do_not_run_here_without_a_backend(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError):
            file_tools(workspace)
        with pytest.raises(BackendUnavailableError):
            bundle("files", workspace=workspace)

    @pytest.mark.asyncio
    async def test_a_backend_of_ones_own_runs(self, workspace: Workspace) -> None:
        own = _OwnBackend()
        tools = {t.name: t for t in bundle("shell", workspace=workspace, backend=own)}
        result = await tools["run_command"].execute(command="echo hi", reasoning="test")
        assert result.success, result.error
        assert own.commands

    @pytest.mark.asyncio
    async def test_but_file_tools_on_it_do_not_read_this_machine(
        self, workspace: Workspace
    ) -> None:
        """A backend with no tool host would have the bodies run in this process, on this
        machine's disk, while its commands run elsewhere."""
        tools = {t.name: t for t in bundle("files", workspace=workspace, backend=_OwnBackend())}
        result = await tools["read_file"].execute(path="notes.md")
        assert not result.success
        assert "not available in this process" in str(result.error)

    @pytest.mark.asyncio
    async def test_nor_does_read_image(self, workspace: Workspace) -> None:
        model = _Model(vision=True)
        tools = {
            t.name: t
            for t in bundle("files", workspace=workspace, backend=_OwnBackend(), llm_provider=model)
        }
        result = await tools["read_image"].execute(path="notes.md", query="?")
        assert not result.success
        assert "not available in this process" in str(result.error)
        assert not model.asked


class TestDockerAlone:
    @pytest.fixture(autouse=True)
    def _docker(self, allow: Callable[..., None]) -> None:
        allow("docker")

    def test_auto_has_nothing_to_fall_back_to(self, workspace: Workspace) -> None:
        backend = build_backend("auto", workspace)
        assert isinstance(backend, AutoBackend)
        assert backend._local is None

    def test_local_is_refused(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError, match="'local'"):
            build_backend("local", workspace)

    @pytest.mark.asyncio
    async def test_auto_refuses_instead_of_falling_back(
        self, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def no_docker(self: DockerBackend) -> None:
            raise BackendUnavailableError("Docker is not running.")

        monkeypatch.setattr(DockerBackend, "check", no_docker)
        backend = AutoBackend(workspace)
        with pytest.raises(BackendUnavailableError, match="Docker is not running"):
            await backend.check()
        assert backend.fallback is None
        assert backend.tool_host is not None  # never decided for this machine


class TestLocalAlone:
    """What our container gives the `domyn` running inside it."""

    @pytest.fixture(autouse=True)
    def _local(self, allow: Callable[..., None]) -> None:
        allow("local")

    def test_auto_is_this_machine(self, workspace: Workspace) -> None:
        backend = build_backend("auto", workspace)
        assert isinstance(backend, LocalBackend)
        assert bundle("files", "shell", workspace=workspace)

    def test_an_explicit_docker_is_refused(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError, match="'docker'"):
            build_backend("docker", workspace)


class TestSshAlone:
    """The tools on a server: nothing of this machine is needed but the browser, which
    runs here unless the bundle asks for the server's."""

    @pytest.fixture(autouse=True)
    def _ssh(self, allow: Callable[..., None]) -> None:
        allow("ssh")

    def _ssh_backend(self, workspace: Workspace, **options: Any) -> SshBackend:
        built = build_backend(
            "ssh", workspace, ssh=SshBackendOptions(host="box", workspace="/srv/w", **options)
        )
        assert isinstance(built, SshBackend)
        return built

    def test_it_is_built(self, workspace: Workspace) -> None:
        self._ssh_backend(workspace)

    def test_the_browser_here_is_refused(self, workspace: Workspace) -> None:
        backend = self._ssh_backend(workspace)
        with pytest.raises(BackendUnavailableError, match="'local'"):
            backend.browser_backend  # noqa: B018

    def test_the_browser_on_the_server_is_not(self, workspace: Workspace) -> None:
        backend = self._ssh_backend(workspace, browser="remote")
        assert backend.browser_backend is backend

    def test_local_is_refused(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError, match="'local'"):
            build_backend("local", workspace)


class TestSshOff:
    @pytest.fixture(autouse=True)
    def _both(self, allow: Callable[..., None]) -> None:
        allow("local", "docker")

    def test_it_is_refused(self, workspace: Workspace) -> None:
        with pytest.raises(BackendUnavailableError, match="'ssh'"):
            build_backend("ssh", workspace, ssh=SshBackendOptions(host="box", workspace="/w"))
