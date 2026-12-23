"""What a session says and asks about running Domyn Edge: ``domyn run`` and the others.

The engine is tested on its own (``tests/llm/engines``); here it is a stand-in, so the
terminal around it is checked: finding the providers, asking before a download, refusing
when nobody can be asked, and the last line about the server when the session ends.
"""

import io
from collections.abc import Collection
from typing import Any
from unittest.mock import AsyncMock

import pytest
from rich.console import Console

from domyn.agents.cli.commands.run import command as run_command
from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli import local_engine as ui
from domyn.agents.interfaces.cli.local_engine import (
    LocalEnginePolicy,
    local_providers,
    prepare_local_providers,
    running_hint,
    stopped_or_hint,
)
from domyn.agents.llm import LocalProvider
from domyn.agents.llm.engines import (
    Download,
    DownloadNotAllowedError,
    LocalEngine,
    LocalEngineError,
    RunningServer,
    ServerMismatchError,
)
from domyn.agents.llm.engines import server as srv
from tests.cli.test_repl_session import _agent

THEME = Theme.build(allow_animation=False)
PENDING = [Download("llama.cpp b13304", 17_000_000), Download("Domyn Edge (q8_0)", 4_182_475_008)]


def _server(started_here: bool = True, port: int = 19003) -> RunningServer:
    return RunningServer(
        url=f"http://127.0.0.1:{port}/v1/chat/completions", port=port, alias="domyn-edge",
        context=262144, quant="q8_0", started_here=started_here, pid=42,
    )  # fmt: skip


def _record(pid: int = 42) -> srv.ServerState:
    """The state file's record of a server with ``pid`` (``_server()``'s by default)."""
    return srv.ServerState(
        pid=pid, port=19003, alias="domyn-edge", build=13304, quant="q8_0", context=262144,
        variant="metal", model_path="/m", idle_seconds=900, started_at=0.0,
        process_started=0.0,
    )  # fmt: skip


class _Engine:
    """What the session asks of ``LocalEngine``."""

    def __init__(self, pending: list[Download] | None = None, *, stopped: bool = True) -> None:
        self._pending = pending or []
        self.asked_for: list[str] = []
        self.stops = 0
        self._stopped = stopped
        self.model = LocalEngine().model
        self.state: srv.ServerState | None = None

    def pending(self, quant: str) -> list[Download]:
        self.asked_for.append(quant)
        return [item for item in self._pending if "Domyn" not in item.what or quant in item.what]

    def current(self) -> srv.ServerState | None:
        return self.state

    def stop(self, *, only: Collection[int] | None = None) -> bool:
        self.stops += 1
        if only is not None and (self.state is None or self.state.pid not in only):
            return False
        return self._stopped


def _console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, width=200), buffer


def _local(quant: str = "q8_0", context: int = 65536) -> LocalProvider:
    return LocalProvider(quant=quant, context_window=context)


def _local_agent(**provider_args: Any) -> Any:
    agent = _agent()
    agent.llm_provider = _local(**provider_args)
    return agent


@pytest.fixture
def prepare_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def prepare(self: LocalProvider, **kwargs: Any) -> RunningServer:
        calls.append(kwargs)
        running = _server()
        self._server = running
        self.url = running.url
        return running

    monkeypatch.setattr(LocalProvider, "prepare", prepare)
    return calls


class TestFindingTheProviders:
    def test_only_a_local_provider_counts_and_sub_agents_are_searched(self) -> None:
        plain = _agent()
        assert local_providers(plain) == []

        sub, root = _local_agent(), _agent()
        root.sub_agents = [sub]
        assert local_providers(root) == [sub.llm_provider]

    def test_one_provider_shared_by_two_agents_is_prepared_once(self) -> None:
        shared = _local()
        root, sub = _agent(), _agent()
        root.llm_provider = shared
        sub.llm_provider = shared
        root.sub_agents = [sub]

        assert local_providers(root) == [shared]


class TestPreparing:
    @pytest.mark.asyncio
    async def test_an_agent_with_no_local_provider_costs_nothing(self) -> None:
        console, _ = _console()
        assert await prepare_local_providers(_agent(), console, THEME, LocalEnginePolicy()) == []

    @pytest.mark.asyncio
    async def test_the_permission_to_download_reaches_the_provider(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)
        console, _ = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine())
        servers = await prepare_local_providers(
            _local_agent(),
            console,
            THEME,
            LocalEnginePolicy(allow_download=True),
        )

        assert [s.port for s in servers] == [19003]
        assert prepare_calls[0]["allow_download"] is True

    @pytest.mark.asyncio
    async def test_without_a_person_to_ask_the_provider_is_told_not_to_download(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)
        console, _ = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine(PENDING))
        await prepare_local_providers(
            _local_agent(),
            console,
            THEME,
            LocalEnginePolicy(),
        )

        assert prepare_calls[0]["allow_download"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("answer", "allowed"), [("", True), ("y", True), ("Yes", True)])
    async def test_a_person_is_asked_once_with_the_sizes_and_yes_downloads(
        self,
        answer: str,
        allowed: bool,
        prepare_calls: list[dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)
        asked: list[str] = []

        def read_line(console: Console, message: str, **_: Any) -> str:
            asked.append(message)
            return answer

        monkeypatch.setattr("domyn.agents.interfaces.cli.prompt.read_line", read_line)
        console, shown = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine(PENDING))
        await prepare_local_providers(
            _local_agent(),
            console,
            THEME,
            LocalEnginePolicy(),
        )

        assert len(asked) == 1 and "Download now? [Y/n]" in asked[0]
        text = " ".join(shown.getvalue().split())
        assert "llama.cpp b13304 (16 MiB) and Domyn Edge (q8_0) (3.9 GiB)" in text
        assert prepare_calls[0]["allow_download"] is allowed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", ["n", "no", "nope", " N "])
    async def test_no_downloads_nothing_and_points_at_setup(
        self, answer: str, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)
        monkeypatch.setattr("domyn.agents.interfaces.cli.prompt.read_line", lambda *a, **k: answer)
        console, _ = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine(PENDING))
        with pytest.raises(DownloadNotAllowedError, match="domyn setup"):
            await prepare_local_providers(
                _local_agent(),
                console,
                THEME,
                LocalEnginePolicy(),
            )

        assert prepare_calls == []

    @pytest.mark.asyncio
    async def test_nothing_to_download_means_nothing_is_asked(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)

        def never(*_: Any, **__: Any) -> str:
            raise AssertionError("asked with nothing to download")

        monkeypatch.setattr("domyn.agents.interfaces.cli.prompt.read_line", never)
        console, _ = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine([]))
        await prepare_local_providers(
            _local_agent(),
            console,
            THEME,
            LocalEnginePolicy(),
        )

        assert len(prepare_calls) == 1

    @pytest.mark.asyncio
    async def test_a_policy_that_does_not_ask_refuses_on_a_terminal_too(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A service: the question would hold the event loop until somebody answered."""
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)

        def never(*_: Any, **__: Any) -> str:
            raise AssertionError("asked by a policy that does not ask")

        monkeypatch.setattr("domyn.agents.interfaces.cli.prompt.read_line", never)
        console, _ = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine(PENDING))
        await prepare_local_providers(_local_agent(), console, THEME, LocalEnginePolicy(ask=False))

        assert prepare_calls[0]["allow_download"] is False

    def test_a_question_the_engine_cannot_answer_asks_about_nothing(self) -> None:
        class Failing(_Engine):
            def pending(self, quant: str) -> list[Download]:
                raise LocalEngineError("no llama.cpp build is pinned for this machine")

        assert ui._pending_or_none(Failing(), "q8_0") == []  # type: ignore[arg-type]
        # The start itself reports it, with what to do.

    @pytest.mark.asyncio
    async def test_the_downloads_asked_about_are_those_of_the_configurations_quants(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)
        asked: list[str] = []
        monkeypatch.setattr(
            "domyn.agents.interfaces.cli.prompt.read_line",
            lambda console, message, **_: asked.append(message) or "",
        )
        root, sub = _local_agent(), _local_agent(quant="bf16")
        root.sub_agents = [sub]
        engine = _Engine([*PENDING, Download("Domyn Edge (bf16)", 7_865_361_408)])
        console, shown = _console()

        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)
        await prepare_local_providers(root, console, THEME, LocalEnginePolicy())

        assert engine.asked_for == ["q8_0", "bf16"]
        assert len(asked) == 1  # once, the engine named once
        text = " ".join(shown.getvalue().split())
        assert text.count("llama.cpp b13304") == 1
        assert "Domyn Edge (q8_0)" in text and "Domyn Edge (bf16)" in text

    @pytest.mark.asyncio
    async def test_what_the_engine_warns_about_is_printed_as_a_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)

        async def prepare(self: LocalProvider, **kwargs: Any) -> RunningServer:
            kwargs["on_warning"]("Domyn Edge is already running with 256k context")
            return _server(started_here=False)

        monkeypatch.setattr(LocalProvider, "prepare", prepare)
        console, _ = _console()
        printed: list[tuple[str, Any]] = []
        monkeypatch.setattr(
            console, "print", lambda *text, style=None, **_: printed.append((*text, style))
        )

        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine())
        await prepare_local_providers(
            _local_agent(),
            console,
            THEME,
            LocalEnginePolicy(),
        )

        warning = ("  Domyn Edge is already running with 256k context", THEME.style("warning"))
        assert warning in printed

    @pytest.mark.asyncio
    async def test_a_notice_after_a_download_is_printed_under_its_bar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)

        async def prepare(self: LocalProvider, **kwargs: Any) -> RunningServer:
            kwargs["on_notice"]("Downloading the model: only this once.")
            for done in (1_000, 2_000, 4_000):
                kwargs["on_progress"]("Domyn Edge", done, 4_000)
            kwargs["on_notice"]("Starting Domyn Edge (q8_0, 64k context)")
            return _server()

        monkeypatch.setattr(LocalProvider, "prepare", prepare)
        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine())
        buffer = io.StringIO()
        console = Console(file=buffer, width=200, force_terminal=True)
        await prepare_local_providers(_local_agent(), console, THEME, LocalEnginePolicy())

        text = buffer.getvalue()
        downloading = text.index("Downloading the model")
        bar = text.rindex("Domyn Edge", 0, text.index("Starting Domyn Edge"))
        assert downloading < bar < text.index("Starting Domyn Edge")
        assert "4.0/4.0 kB" in text[bar : text.index("Starting Domyn Edge")]


class TestTheLastLine:
    def test_a_server_left_running_says_where_and_how_to_stop_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console, shown = _console()
        engine = _Engine()
        engine.state = srv.ServerState(
            pid=42, port=19003, alias="domyn-edge", build=13304, quant="q8_0", context=262144,
            variant="metal", model_path="/m", idle_seconds=900, started_at=0.0,
            process_started=0.0,
        )  # fmt: skip

        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)
        stopped_or_hint(console, THEME, [_server()], LocalEnginePolicy())

        text = " ".join(shown.getvalue().split())
        assert "still running on port 19003" in text
        assert "256k context" in text and "GiB" in text and "15 min idle" in text
        assert "domyn engine stop" in text
        assert engine.stops == 0

    def test_a_hint_without_a_record_still_says_how_to_stop(self) -> None:
        assert "domyn engine stop" in running_hint(_Engine())  # type: ignore[arg-type]

    def test_the_stop_flag_stops_a_server_this_session_started(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console, shown = _console()
        engine = _Engine()
        engine.state = _record()
        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)

        stopped_or_hint(
            console, THEME, [_server(started_here=True)], LocalEnginePolicy(stop_on_exit=True)
        )

        assert engine.stops == 1
        assert "Domyn Edge stopped." in shown.getvalue()

    def test_the_stop_flag_leaves_a_server_another_session_started_since_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console, shown = _console()
        engine = _Engine()
        engine.state = _record(pid=7)
        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)

        stopped_or_hint(
            console, THEME, [_server(started_here=True)], LocalEnginePolicy(stop_on_exit=True)
        )

        assert "restarted by another session" in shown.getvalue()

    def test_the_stop_flag_leaves_a_server_it_did_not_start_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console, shown = _console()
        engine = _Engine()
        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)

        stopped_or_hint(
            console, THEME, [_server(started_here=False)], LocalEnginePolicy(stop_on_exit=True)
        )

        assert engine.stops == 0
        assert "already running, so it was left running" in " ".join(shown.getvalue().split())

    def test_a_server_that_was_gone_by_then_is_said_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console, shown = _console()
        monkeypatch.setattr(ui, "LocalEngine", lambda: _Engine(stopped=False))

        stopped_or_hint(console, THEME, [_server()], LocalEnginePolicy(stop_on_exit=True))

        assert "no longer running" in shown.getvalue()

    def test_a_session_with_no_local_provider_says_nothing(self) -> None:
        console, shown = _console()
        stopped_or_hint(console, THEME, [], LocalEnginePolicy(stop_on_exit=True))
        assert shown.getvalue() == ""


class TestTheRunCommand:
    """`start_session` around the REPL: prepare first, say the last line after it."""

    async def _start(
        self, agent: Any, monkeypatch: pytest.MonkeyPatch, policy: LocalEnginePolicy | None = None
    ) -> tuple[int, str, AsyncMock]:
        buffer = io.StringIO()
        session = AsyncMock(return_value=0)
        monkeypatch.setattr(run_command, "_run_session", session)
        monkeypatch.setattr(run_command, "console", Console(file=buffer, width=200))
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)
        code = await run_command.start_session(
            agent, THEME, initial_prompt=None, verbose=False, show_status=False,
            local_engine=policy,
        )  # fmt: skip
        return code, buffer.getvalue(), session

    @pytest.mark.asyncio
    async def test_the_server_is_up_before_the_session_and_left_running_after(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, text, session = await self._start(
            _local_agent(), monkeypatch, LocalEnginePolicy(allow_download=True)
        )

        assert code == 0 and session.await_count == 1
        assert prepare_calls[0]["allow_download"] is True
        assert "domyn engine stop" in text

    @pytest.mark.asyncio
    async def test_a_plain_agent_is_run_exactly_as_before(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, text, session = await self._start(_agent(), monkeypatch)

        assert code == 0 and session.await_count == 1
        assert prepare_calls == []
        assert "engine" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "said"),
        [
            (
                srv.ServerError(
                    "the server exited while starting: out of memory. "
                    "Run `domyn setup` to choose a smaller quant or context window."
                ),
                "domyn setup",
            ),
            (
                ServerMismatchError(
                    "Domyn Edge is already running with q8_0, 16k context, and this "
                    "configuration asks for q8_0, 64k context."
                ),
                "already running with q8_0, 16k context",
            ),
        ],
        ids=["failed start", "another server"],
    )
    async def test_a_server_that_cannot_serve_it_ends_with_the_reason_and_closes_the_agent(
        self, error: Exception, said: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def refuse(self: LocalProvider, **_: Any) -> RunningServer:
            raise error

        monkeypatch.setattr(LocalProvider, "prepare", refuse)
        agent = _local_agent()
        closed: list[Any] = []

        async def close(self: Any, **_: Any) -> None:
            closed.append(self)

        monkeypatch.setattr(type(agent), "close", close)

        code, text, session = await self._start(agent, monkeypatch)

        assert code == 1 and session.await_count == 0
        assert said in " ".join(text.split())
        assert closed == [agent]

    @pytest.mark.asyncio
    async def test_the_session_ending_in_an_error_still_says_the_last_line(
        self, prepare_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buffer = io.StringIO()
        monkeypatch.setattr(run_command, "_run_session", AsyncMock(side_effect=RuntimeError("x")))
        monkeypatch.setattr(run_command, "console", Console(file=buffer, width=200))
        monkeypatch.setattr(ui, "interactive_terminal", lambda: False)

        with pytest.raises(RuntimeError):
            await run_command.start_session(
                _local_agent(), THEME, initial_prompt=None, verbose=False, show_status=False
            )

        assert "domyn engine stop" in buffer.getvalue()


def test_the_flags_have_environment_variables_for_containers() -> None:
    assert ui.ALLOW_DOWNLOAD_ENV == "DOMYN_ALLOW_LOCAL_DOWNLOAD"
    assert ui.STOP_ENGINE_ENV == "DOMYN_STOP_LOCAL_ENGINE"
