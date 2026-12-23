"""What the REPL does for a managed command backend.

The backend itself is tested in ``tests/tools/test_docker_backend.py``; here it is
a fake, so the session's side — preparing under a message, warming the next
conversation's container, destroying the last one's, saying what happens to
running commands — is checked without Docker.
"""

import asyncio
import io
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from rich.console import Console

from domyn.agents.interfaces.cli import Theme
from domyn.agents.tools.builtin import (
    BackendUnavailableError,
    BuiltinTools,
    CommandBackend,
    CommandResult,
    DockerBackend,
)
from tests.cli.test_repl_session import _agent, _repl


class FakeDockerBackend(DockerBackend):
    name = "fake-backend"
    is_isolated = True
    destroys_on_close = True

    def __init__(self, *, fail_prepare: bool = False) -> None:
        self.events: list[tuple[str, str]] = []
        self.fail_prepare = fail_prepare

    async def run(
        self, command: str, *, timeout: float, conversation_id: str = "", stdin: str | None = None
    ) -> CommandResult:
        return CommandResult(exit_code=0, stdout="", stderr="")

    async def prepare(self) -> None:
        self.events.append(("prepare", ""))
        if self.fail_prepare:
            raise RuntimeError("Docker is not running")
        if self.on_notice:
            self.on_notice("Preparing the image (first run only)…")

    async def check(self) -> None:
        self.events.append(("check", ""))

    async def warm_up(self, conversation_id: str) -> None:
        self.events.append(("warm_up", conversation_id))

    async def end_conversation(self, conversation_id: str) -> None:
        self.events.append(("end", conversation_id))

    async def close(self) -> None:
        self.events.append(("close", ""))


def _with_backend(*script: str, **kwargs: Any):  # type: ignore[no-untyped-def]
    backend = FakeDockerBackend(**kwargs)
    repl, out = _repl(*script)
    repl._agent.builtin_tools.append(BuiltinTools(backend=backend))
    repl._route_browser_notices()
    return repl, out, backend


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


class TestPreparing:
    @pytest.mark.asyncio
    async def test_the_backend_is_prepared_before_the_first_prompt_and_says_so(self) -> None:
        repl, out, backend = _with_backend()
        first = repl._state.conversation_id
        await repl.run()
        await _settle()
        assert backend.events[0] == ("prepare", "")
        assert ("warm_up", first) in backend.events
        assert "Preparing the image" in out.getvalue()

    @pytest.mark.asyncio
    async def test_a_failure_is_reported_and_the_session_carries_on(self) -> None:
        repl, out, backend = _with_backend(fail_prepare=True)
        assert await repl.run() == 0
        assert "Backend unavailable: Docker is not running" in out.getvalue()
        assert not any(kind == "warm_up" for kind, _ in backend.events)

    @pytest.mark.asyncio
    async def test_a_session_without_a_managed_backend_is_untouched(self) -> None:
        repl, out = _repl()
        assert await repl.run() == 0
        assert "Backend" not in out.getvalue()


class TestConversationsEnd:
    @pytest.mark.asyncio
    async def test_clear_destroys_the_old_container_and_warms_the_new_one(self) -> None:
        repl, _, backend = _with_backend("/clear")
        old = repl._state.conversation_id
        await repl.run()
        await _settle()
        new = repl._state.conversation_id
        assert new != old
        assert ("end", old) in backend.events
        assert ("warm_up", new) in backend.events
        assert backend.events.index(("end", old)) < backend.events.index(("warm_up", new))

    @pytest.mark.asyncio
    async def test_the_session_closing_closes_the_backend(self) -> None:
        repl, _, backend = _with_backend()
        await repl.run()
        assert ("close", "") in backend.events


class TestWhatSurvives:
    @pytest.mark.asyncio
    async def test_running_commands_are_said_to_stop_with_the_container(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.interfaces.cli import processes_view

        monkeypatch.setattr(processes_view, "summary", lambda state: "1 command is running")
        repl, out, _ = _with_backend()
        await repl.close()
        text = out.getvalue()
        assert "will be stopped" in text and "will keep going" not in text

    @pytest.mark.asyncio
    async def test_on_this_machine_they_keep_going(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from domyn.agents.interfaces.cli import processes_view

        monkeypatch.setattr(processes_view, "summary", lambda state: "1 command is running")
        repl, out = _repl()
        await repl.close()
        assert "will keep going" in out.getvalue()


class _Down(FakeDockerBackend):
    """A backend whose Docker is not running."""

    def __init__(self, *, fix: str | None = "Start Docker Desktop (`open -a Docker`).") -> None:
        super().__init__()
        self._fix = fix
        self.checked = 0

    async def check(self) -> None:
        self.checked += 1
        raise BackendUnavailableError("Docker is installed but not running.", fix=self._fix)


class TestStartingWithoutDocker:
    """`domyn run` refuses to start when the configured backend cannot be used, and says
    both ways out: start Docker, or switch to running commands locally."""

    async def _start(self, backend: CommandBackend, config_file: Path | None) -> tuple[int, str]:
        from domyn.agents.cli.commands.run import command as run_command

        buffer = io.StringIO()
        agent = _agent()
        agent.builtin_tools.append(BuiltinTools(backend=backend))
        with patch.object(run_command, "console", Console(file=buffer, width=100)):
            code = await run_command.start_session(
                agent,
                Theme.build(allow_animation=False),
                initial_prompt=None,
                verbose=False,
                show_status=False,
                config_file=config_file,
            )
        return code, buffer.getvalue()

    @pytest.mark.asyncio
    async def test_it_stops_and_names_both_ways_out(self, tmp_path: Path) -> None:
        backend = _Down()
        config = tmp_path / "config.yaml"

        code, text = await self._start(backend, config)

        assert code == 1
        assert backend.checked == 1
        assert "Docker is installed but not running." in text
        assert "open -a Docker" in text and "run `domyn run` again" in text
        # Unwrapped: a long path wraps at the width of the console.
        flat = " ".join(text.split())
        assert "`backend: local`" in flat and "cli tools bundle" in flat
        assert str(config) in text.replace("\n", "")

    @pytest.mark.asyncio
    async def test_a_file_less_agent_is_told_to_edit_its_config(self) -> None:
        _, text = await self._start(_Down(), None)

        assert "backend: local" in text
        assert " in /" not in text

    @pytest.mark.asyncio
    async def test_no_repl_starts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from domyn.agents.cli.commands.run import command as run_command

        def boom(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a session was started without a usable backend")

        monkeypatch.setattr(run_command, "Repl", boom)

        code, _ = await self._start(_Down(), None)

        assert code == 1

    @pytest.mark.asyncio
    async def test_a_usable_backend_lets_the_session_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.cli.commands.run import command as run_command

        started: list[bool] = []

        class _Stub:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def run(self, initial_prompt: str | None) -> int:
                started.append(True)
                return 0

        monkeypatch.setattr(run_command, "Repl", _Stub)

        code, _ = await self._start(FakeDockerBackend(), None)

        assert code == 0 and started == [True]

    @pytest.mark.asyncio
    async def test_a_session_without_a_managed_backend_is_not_asked(self) -> None:
        from domyn.agents.cli.commands.run import command as run_command

        assert await run_command._unusable_backend(_agent()) is None


class TestStartingWithAutoBackend:
    """`backend: auto` starts either way, says where commands run, and warns on a fallback."""

    async def _start(self, backend: CommandBackend, show_status: bool) -> tuple[int, str]:
        from domyn.agents.cli.commands.run import command as run_command

        buffer = io.StringIO()
        agent = _agent()
        agent.builtin_tools.append(BuiltinTools(backend=backend))
        with patch.object(run_command, "console", Console(file=buffer, width=120)):
            code = await run_command.start_session(
                agent,
                Theme.build(allow_animation=False),
                initial_prompt=None,
                verbose=False,
                show_status=show_status,
                config_file=Path("/x/config.yaml"),
            )
        return code, buffer.getvalue()

    @pytest.mark.asyncio
    async def test_a_fallback_warns_and_the_session_starts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from domyn.agents.cli.commands.run import command as run_command
        from domyn.agents.tools.builtin import DockerBackendOptions, Workspace
        from domyn.agents.tools.builtin.backends.auto import AutoBackend

        started: list[bool] = []

        class _Repl:
            def __init__(self, *a: Any, **k: Any) -> None: ...

            async def run(self, prompt: Any) -> int:
                started.append(True)
                return 0

        from domyn.agents.tools.builtin.backends.docker import backend as docker_backend

        monkeypatch.setattr(run_command, "Repl", _Repl)
        # Docker as missing, not as refused, which it is first on Windows.
        monkeypatch.setattr(docker_backend, "_ON_WINDOWS", False)
        backend = AutoBackend(
            Workspace.at(tmp_path), docker=DockerBackendOptions(docker_binary="/no/such/docker")
        )

        code, text = await self._start(backend, show_status=True)

        assert code == 0 and started == [True]
        flat = text.replace("\n", " ")
        assert "Docker was not found" in text and "not in a container" in text
        assert "backend: local" in flat
        assert "tools: this machine" in flat

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="no Docker backend on Windows yet")
    async def test_a_container_on_the_home_folder_warns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.cli.commands.run import command as run_command

        class _Repl:
            def __init__(self, *a: Any, **k: Any) -> None: ...

            async def run(self, prompt: Any) -> int:
                return 0

        class _InHome(FakeDockerBackend):
            workspace_root = Path.home().resolve()

        monkeypatch.setattr(run_command, "Repl", _Repl)
        _, text = await self._start(_InHome(), show_status=True)
        flat = " ".join(text.split())
        assert "from your home folder" in flat and "backend: local" in flat
        assert "macOS" not in flat
        assert "/x/config.yaml" in flat

        _, quiet = await self._start(FakeDockerBackend(), show_status=True)
        assert "home folder" not in quiet

    @pytest.mark.asyncio
    async def test_a_usable_docker_shows_docker_and_no_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.cli.commands.run import command as run_command

        class _Repl:
            def __init__(self, *a: Any, **k: Any) -> None: ...

            async def run(self, prompt: Any) -> int:
                return 0

        monkeypatch.setattr(run_command, "Repl", _Repl)
        code, text = await self._start(FakeDockerBackend(), show_status=True)

        assert code == 0
        assert "tools: docker" in text
        assert "not in a container" not in text

    @pytest.mark.asyncio
    async def test_the_browser_is_not_said_to_be_somewhere_else(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from domyn.agents.cli.commands.run import command as run_command

        class _Repl:
            def __init__(self, *a: Any, **k: Any) -> None: ...

            async def run(self, prompt: Any) -> int:
                return 0

        monkeypatch.setattr(run_command, "Repl", _Repl)
        buffer = io.StringIO()
        agent = _agent()
        agent.builtin_tools.append(
            BuiltinTools(backend=FakeDockerBackend(), browser=SimpleNamespace())
        )
        with patch.object(run_command, "console", Console(file=buffer, width=140)):
            await run_command.start_session(
                agent,
                Theme.build(allow_animation=False),
                initial_prompt=None,
                verbose=False,
                show_status=True,
            )
        line = buffer.getvalue()
        assert "tools: docker" in line
        assert "browser: this machine" not in line  # it runs in the container too


class TestARebuiltAgentWithoutDocker:
    """`/model` and a changed config file rebuild the agent, and with it an ``auto``
    backend that has not decided yet. It decides before the prompt comes back and a
    fallback is said as the startup warning: decided by the warm-up in the background,
    the notice was printed over the prompt, where it read as something typed."""

    @staticmethod
    def _falling_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
        from domyn.agents.tools.builtin import DockerBackendOptions, Workspace
        from domyn.agents.tools.builtin.backends.auto import AutoBackend
        from domyn.agents.tools.builtin.backends.docker import backend as docker_backend

        # Docker as missing, not as refused, which it is first on Windows.
        monkeypatch.setattr(docker_backend, "_ON_WINDOWS", False)
        agent = _agent()
        agent.builtin_tools.append(
            BuiltinTools(
                backend=AutoBackend(
                    Workspace.at(tmp_path),
                    docker=DockerBackendOptions(docker_binary="/no/such/docker"),
                )
            )
        )
        return agent

    @staticmethod
    def _assert_warned_once_before(text: str, then: str) -> None:
        flat = " ".join(text.split())  # the console wraps the warning
        assert flat.count("not in a container") == 1
        assert "Docker was not found" in flat
        assert "set `backend: local`" in flat
        assert flat.index("not in a container") < flat.index(then)

    @pytest.mark.asyncio
    async def test_model_warns_before_saying_the_new_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from domyn.agents.interfaces.cli import config as cfg
        from domyn.agents.interfaces.cli import repl as repl_mod

        monkeypatch.setattr(cfg, "GLOBAL_DIR", tmp_path / "home" / ".domyn")
        updated = cfg.configuration_v1_dict_from(
            cfg.ProviderConfig(type="openai", model_name="m2"),
            cfg.AgentConfig(),
            cfg.CompactionConfig(),
        )
        monkeypatch.setattr(repl_mod, "run_setup", lambda *args, **kwargs: updated)
        reloaded = self._falling_back(tmp_path, monkeypatch)

        async def _load(*args: Any, **kwargs: Any) -> Any:
            return reloaded

        monkeypatch.setattr(repl_mod, "load_application_from_file", _load)
        repl, out = _repl("/model", config=updated, config_file=cfg.config_path())

        await repl.run()
        await _settle()

        self._assert_warned_once_before(out.getvalue(), "Now using")

    @pytest.mark.asyncio
    async def test_a_reload_warns_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reloaded = self._falling_back(tmp_path, monkeypatch)
        repl, out = _repl()

        async def _reload() -> Any:
            return reloaded, {}, []

        repl._reload = _reload
        repl._config_content = b"before"
        monkeypatch.setattr(repl, "_read_config", lambda: b"after")

        assert await repl._reload_if_changed()
        await _settle()

        self._assert_warned_once_before(out.getvalue(), "Reloaded")

    @pytest.mark.asyncio
    async def test_a_usable_backend_is_checked_before_it_is_warmed_and_says_nothing(
        self,
    ) -> None:
        backend = FakeDockerBackend()
        reloaded = _agent()
        reloaded.builtin_tools.append(BuiltinTools(backend=backend))
        repl, out = _repl()

        async def _reload() -> Any:
            return reloaded, {}, []

        repl._reload = _reload
        repl._config_content = b"before"
        repl._read_config = lambda: b"after"  # type: ignore[method-assign]

        assert await repl._reload_if_changed()
        await _settle()

        assert [name for name, _ in backend.events] == ["check", "warm_up"]
        assert "not in a container" not in out.getvalue()
