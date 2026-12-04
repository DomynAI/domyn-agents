"""``backend: auto``: Docker when it can be used, this machine when it cannot, and
the fallback is said rather than silent. An explicit ``docker`` still refuses."""

import os
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.resources import LocalDirResource
from domyn.agents.tools.builtin import (
    BuiltinBundleConfig,
    DockerBackend,
    DockerBackendOptions,
    LocalBackend,
    Workspace,
    build_backend,
    file_tools,
)
from domyn.agents.tools.builtin.backends import BackendUnavailableError, CommandResult
from domyn.agents.tools.builtin.backends.auto import AutoBackend
from domyn.agents.tools.builtin.backends.docker import backend as docker_backend
from domyn.agents.tools.builtin.backends.local import GitBashBackend

# What a fallback is named after: what now runs the commands, Git Bash on Windows.
this_machine_name = "git_bash" if os.name == "nt" else "local"


@pytest.fixture
def docker_works(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Docker as a machine that has it: what `DockerBackend` does is recorded, and
    nothing is run. `AutoBackend` is one, so it reaches these through `super()`."""
    calls: list[str] = []

    async def check(self: DockerBackend) -> None:
        calls.append("check")

    async def prepare(self: DockerBackend) -> None:
        calls.append("prepare")

    async def run(self: DockerBackend, command: str, **kwargs: Any) -> CommandResult:
        calls.append(f"run {command}")
        return CommandResult(exit_code=0, stdout="in the container", stderr="")

    async def end_conversation(self: DockerBackend, conversation_id: str) -> None:
        calls.append(f"end {conversation_id}")

    async def close(self: DockerBackend) -> None:
        calls.append("close")

    for name, replacement in (
        ("check", check),
        ("prepare", prepare),
        ("run", run),
        ("end_conversation", end_conversation),
        ("close", close),
    ):
        monkeypatch.setattr(DockerBackend, name, replacement)
    return calls


def _auto(tmp_path: Path, **docker: Any) -> AutoBackend:
    backend = build_backend(
        "auto",
        Workspace.at(tmp_path),
        docker=DockerBackendOptions(docker_binary="/no/such/docker", **docker),
    )
    assert isinstance(backend, AutoBackend)
    return backend


class TestFallback:
    @pytest.mark.asyncio
    async def test_without_docker_commands_run_here_and_it_is_said(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Docker as missing, not as refused: on Windows it is refused first (below).
        monkeypatch.setattr(docker_backend, "_ON_WINDOWS", False)
        backend = _auto(tmp_path)
        notices: list[str] = []
        backend.on_notice = notices.append

        await backend.check()

        assert backend._on_this_machine and isinstance(backend._local, LocalBackend)
        assert backend.fallback is not None and "Docker was not found" in backend.fallback.problem
        assert backend.is_isolated is False and backend.name == this_machine_name
        assert len(notices) == 1 and "not in a container" in notices[0]

        result = await backend.run("echo hi", timeout=10, conversation_id="c")
        assert result.stdout.strip() == "hi"

    @pytest.mark.asyncio
    async def test_it_decides_once(self, tmp_path: Path) -> None:
        backend = _auto(tmp_path)
        notices: list[str] = []
        backend.on_notice = notices.append
        await backend.check()
        await backend.check()
        await backend.run("true", timeout=10)
        assert len(notices) == 1

    @pytest.mark.asyncio
    async def test_a_command_decides_when_nothing_checked_first(self, tmp_path: Path) -> None:
        backend = _auto(tmp_path)
        result = await backend.run("echo hi", timeout=10)
        assert result.stdout.strip() == "hi"
        assert backend.fallback is not None

    @pytest.mark.asyncio
    async def test_with_docker_it_is_the_chosen_backend(
        self, tmp_path: Path, docker_works: list[str]
    ) -> None:
        backend = AutoBackend(Workspace.at(tmp_path))

        await backend.check()
        assert backend.fallback is None
        assert backend.is_isolated and backend.destroys_on_close and backend.name == "docker"
        assert (await backend.run("ls", timeout=5)).stdout == "in the container"
        await backend.end_conversation("c")
        await backend.close()
        assert docker_works == ["check", "run ls", "end c", "close"]

    @pytest.mark.asyncio
    async def test_with_docker_a_tool_body_is_run_through_the_backend(
        self, tmp_path: Path, docker_works: list[str]
    ) -> None:
        backend = AutoBackend(Workspace.at(tmp_path))
        await backend.check()

        assert backend.tool_host is not None and backend.tool_host.command

    @pytest.mark.asyncio
    async def test_before_deciding_it_is_not_claimed_to_isolate(self, tmp_path: Path) -> None:
        backend = _auto(tmp_path)
        assert backend.is_isolated is False
        assert isinstance(backend, DockerBackend)

    @pytest.mark.asyncio
    async def test_closing_an_undecided_backend_is_fine(self, tmp_path: Path) -> None:
        await _auto(tmp_path).close()


class TestAnImageThatWillNotPull:
    """Docker is there but the image cannot be had: `auto` still starts, on this machine."""

    @pytest.mark.asyncio
    async def test_it_falls_back_when_preparing_fails(
        self, tmp_path: Path, docker_works: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def unpullable(self: DockerBackend) -> None:
            raise BackendUnavailableError("could not pull the image x.", fix="Check the network.")

        monkeypatch.setattr(DockerBackend, "prepare", unpullable)
        backend = AutoBackend(Workspace.at(tmp_path))
        notices: list[str] = []
        backend.on_notice = notices.append

        await backend.check()
        assert backend.name == "docker" and backend.fallback is None
        await backend.prepare()

        assert backend.name == this_machine_name and backend.is_isolated is False
        assert backend.fallback is not None and "could not pull" in backend.fallback.problem
        assert notices and "not in a container" in notices[-1]
        assert (
            await backend.run("echo hi", timeout=10, conversation_id="c")
        ).stdout.strip() == "hi"


class TestToolsFollowTheBackend:
    @pytest.mark.asyncio
    async def test_a_tool_body_runs_on_this_machine_when_commands_do(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("here", encoding="utf-8")
        backend = _auto(tmp_path)
        await backend.check()

        tool = {t.name: t for t in file_tools(Workspace.at(tmp_path), host=backend)}["read_file"]

        result = await tool.execute(path="a.txt", conversation_id="c")

        assert result.success and "here" in result.data
        assert backend.tool_host is None  # in this process, nothing to exec


class TestWhatIsExplicit:
    @pytest.mark.asyncio
    async def test_docker_still_refuses_when_unusable(self, tmp_path: Path) -> None:
        backend = build_backend(
            "docker",
            Workspace.at(tmp_path),
            docker=DockerBackendOptions(docker_binary="/no/such/docker"),
        )
        with pytest.raises(BackendUnavailableError):
            await backend.check()

    def test_local_is_local(self, tmp_path: Path) -> None:
        assert isinstance(build_backend("local", Workspace.at(tmp_path)), LocalBackend)

    def test_a_bundle_entry_defaults_to_auto(self, tmp_path: Path) -> None:
        entry = BuiltinBundleConfig(name="x", bundles=["shell"])
        assert entry.backend == "auto"
        assert isinstance(
            entry.build(resource=LocalDirResource(id="w", paths=[str(tmp_path)])).backend,
            AutoBackend,
        )

    def test_the_browser_goes_where_the_commands_go(self, tmp_path: Path) -> None:
        entry = BuiltinBundleConfig(name="x", bundles=["shell", "browser"])
        built = entry.build(resource=LocalDirResource(id="w", paths=[str(tmp_path)]))
        assert built.browser is not None
        assert built.browser.backend is built.backend


class TestTheStateFolder:
    """Whichever backend is chosen keeps a conversation's state in the same place."""

    def test_it_is_handed_to_both(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = Workspace.at(tmp_path / "ws")
        (tmp_path / "ws").mkdir(exist_ok=True)
        state = tmp_path / "state"
        auto = build_backend("auto", ws, state_dir=state)
        assert isinstance(auto, AutoBackend)
        assert (
            auto.state_dir == str(state) == build_backend("docker", ws, state_dir=state).state_dir
        )

    def test_the_environment_is_read_once_when_none_is_given(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "ws").mkdir()
        monkeypatch.setenv("DOMYN_PROJECT_DIR", str(tmp_path / "proj"))
        auto = AutoBackend(Workspace.at(tmp_path / "ws"))
        monkeypatch.setenv("DOMYN_PROJECT_DIR", str(tmp_path / "other"))
        assert auto.state_dir == str(tmp_path / "proj")

    @pytest.mark.asyncio
    async def test_the_local_fallback_uses_it_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "ws").mkdir()
        state = tmp_path / "state"
        auto = AutoBackend(Workspace.at(tmp_path / "ws"), state_dir=state)

        async def refuse(self: Any) -> None:
            raise BackendUnavailableError("no docker")

        monkeypatch.setattr(
            "domyn.agents.tools.builtin.backends.docker.DockerBackend.check", refuse
        )
        await auto.decide()
        assert auto._on_this_machine and auto._local.state_dir == state.as_posix()

    def test_without_any_it_is_dot_domyn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "ws").mkdir()
        monkeypatch.delenv("DOMYN_PROJECT_DIR", raising=False)
        assert AutoBackend(Workspace.at(tmp_path / "ws")).state_dir == ".domyn"


class TestInsideTheContainer:
    def test_a_domyn_started_in_our_container_runs_its_tools_there_quietly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Our container gives it `DOMYN_ALLOWED_BACKENDS=["local"]`: `auto` is this machine."""
        from domyn.agents import settings as host

        monkeypatch.setattr(
            host, "settings", host.HostSettings(allowed_backends=frozenset({"local"}))
        )
        assert isinstance(build_backend("auto", Workspace.at(tmp_path)), LocalBackend)


class TestOnWindows:
    """Docker is refused on Windows until its mounts translate Windows paths: ``auto``
    runs commands in Git Bash, and says why; ``docker`` asked for by name refuses."""

    @pytest.fixture(autouse=True)
    def windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(docker_backend, "_ON_WINDOWS", True)

    @pytest.mark.asyncio
    async def test_auto_falls_back_to_this_machine_and_says_why(self, tmp_path: Path) -> None:
        backend = _auto(tmp_path)
        notices: list[str] = []
        backend.on_notice = notices.append

        await backend.check()

        assert backend._on_this_machine and backend.name == this_machine_name
        assert backend.fallback is not None and "Windows" in backend.fallback.problem
        # Refused before Docker is looked for: not "Docker was not found".
        assert "not found" not in backend.fallback.problem
        assert len(notices) == 1 and "not in a container" in notices[0]

    def test_the_fallback_is_git_bash_on_windows(self, tmp_path: Path) -> None:
        local = _auto(tmp_path)._local
        assert isinstance(local, GitBashBackend) == (os.name == "nt")

    @pytest.mark.asyncio
    async def test_docker_by_name_refuses(self, tmp_path: Path) -> None:
        backend = build_backend("docker", Workspace.at(tmp_path))

        with pytest.raises(BackendUnavailableError) as raised:
            await backend.check()

        assert "Windows" in raised.value.problem and raised.value.fix is not None
        assert "local" in raised.value.fix
