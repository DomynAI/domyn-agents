"""Tests for --targets-file: the file, the drain of a space removed, and the supervisor
following the file while it serves."""

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from domyn.agents import BaseEvent, ExecutionEventType
from domyn.agents.cli.commands.serve import supervisor as supervisor_module
from domyn.agents.cli.commands.serve.supervisor import (
    REMOVED_CODE,
    RemovableAdapter,
    TargetsSupervisor,
)
from domyn.agents.cli.commands.serve.targets import RelayTarget, ServedTarget, TargetSetupError
from domyn.agents.cli.commands.serve.targets_file import (
    TargetDefaults,
    parse_targets,
    read_targets_file,
)

DEFAULTS = TargetDefaults(space_id="shared", base_url="relay.example.com", configuration_id="cfg")


def _parse(text: str, defaults: TargetDefaults = DEFAULTS) -> list[RelayTarget]:
    return parse_targets(text, defaults, source="targets.yaml")


class TestTheFile:
    def test_lists_targets_with_their_fields(self) -> None:
        [first, second] = _parse(
            "targets:\n"
            "  - {channel_id: a, space_id: s1, base_url: h1, configuration_id: c1}\n"
            "  - {channel_id: b, space_id: s2, base_url: h2}\n"
        )
        assert first == RelayTarget("a", "s1", "h1", "c1")
        assert second == RelayTarget("b", "s2", "h2", None)

    def test_left_out_fields_take_the_shared_ones(self) -> None:
        [target] = _parse("targets:\n  - channel_id: a\n")
        # The shared configuration belongs to the shared space: given to a target
        # that names no space of its own.
        assert target == RelayTarget("a", "shared", "relay.example.com", "cfg")

    def test_the_shared_configuration_is_not_given_to_another_space(self) -> None:
        [target] = _parse("targets:\n  - {channel_id: a, space_id: other}\n")
        assert target.configuration_id is None

    @pytest.mark.parametrize("written", ["0012345", "0x1A", "1_000", "123", "1.5"])
    def test_an_id_yaml_reads_as_a_number_is_refused(self, written: str) -> None:
        """Unquoted, 0012345 is read as 5349: its text cannot be given back."""
        with pytest.raises(TargetSetupError, match="read as a number; quote it"):
            _parse(f"targets:\n  - {{channel_id: {written}}}\n")

    def test_an_id_quoted_is_kept_as_written(self) -> None:
        [target] = _parse('targets:\n  - {channel_id: "0012345", space_id: "0x1A"}\n')
        assert (target.channel_id, target.space_id) == ("0012345", "0x1A")

    def test_a_file_that_is_not_utf8_is_a_setup_error(self, tmp_path: Path) -> None:
        path = tmp_path / "targets.yaml"
        path.write_bytes("targets:\n  - channel_id: a # caf\xe9\n".encode("latin-1"))
        with pytest.raises(TargetSetupError, match="not UTF-8"):
            read_targets_file(path)

    @pytest.mark.parametrize(
        ("text", "says"),
        [
            ("targets: []\n", "lists no targets"),
            ("", "must have a 'targets' list"),
            ("targets: {channel_id: a}\n", "must have a 'targets' list"),
            ("targets:\n  - a\n", "must be a mapping"),
            ("targets:\n  - {space_id: s}\n", "has no channel_id"),
            ("targets:\n  - {channel_id: a, space: s}\n", "unknown field space"),
            ("targets:\n  - {channel_id: [a]}\n", "must be text"),
            ("targets: [\n", "not valid YAML"),
            ("targets:\n  - {channel_id: a}\n  - {channel_id: a}\n", "a"),
        ],
    )
    def test_a_mistake_is_refused_naming_the_file(self, text: str, says: str) -> None:
        with pytest.raises(TargetSetupError, match=r"targets\.yaml|channel") as error:
            _parse(text)
        assert says in str(error.value)

    def test_a_target_with_no_space_and_nothing_to_fall_back_to_is_refused(self) -> None:
        with pytest.raises(TargetSetupError, match="no space_id or base_url"):
            _parse("targets:\n  - channel_id: a\n", TargetDefaults())


# ---------------------------------------------------------------------------
# A space removed
# ---------------------------------------------------------------------------


class _Inner:
    """An adapter whose turns run until told to end."""

    def __init__(self) -> None:
        self.turns: dict[str, asyncio.Event] = {}
        self.tasks: list[asyncio.Task[None]] = []
        self.closed = False

    @property
    def in_flight_count(self) -> int:
        return sum(not task.done() for task in self.tasks)

    async def invoke(self, event: BaseEvent, emit: Any, emit_priority: Any, **_: Any) -> None:
        done = self.turns.setdefault(event.conversation_id or "", asyncio.Event())

        async def turn() -> None:
            await done.wait()
            if event.metadata.get("asks"):
                await emit_priority(
                    BaseEvent(
                        event_type=ExecutionEventType.TOOL_NEEDS_FEEDBACK,
                        author="Agent",
                        conversation_id=event.conversation_id,
                    )
                )

        self.tasks.append(asyncio.create_task(turn()))

    def on_tool_response(self, event: BaseEvent) -> None:
        pass

    def on_cancel(self, event: BaseEvent) -> None:
        pass

    async def close(self) -> None:
        self.closed = True


def _start(conversation: str, *, asks: bool = False) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.AGENT_START,
        author="platform",
        conversation_id=conversation,
        interaction_id=f"i-{conversation}",
        turn_id=f"t-{conversation}",
        metadata={"asks": True} if asks else {},
    )


class TestADrain:
    @pytest.mark.asyncio
    async def test_waits_for_the_running_turns_and_reports_them(self) -> None:
        inner = _Inner()
        adapter = RemovableAdapter(inner)
        await adapter.invoke(_start("c1"), AsyncMock(), AsyncMock())
        reports: list[int] = []

        drain = asyncio.create_task(adapter.drain(reports.append, every=0.02, tick=0.005))
        await _until(lambda: len(reports) >= 2)
        assert not drain.done()
        assert reports and set(reports) == {1}

        inner.turns["c1"].set()
        await asyncio.wait_for(drain, 1)

    @pytest.mark.asyncio
    async def test_refuses_every_turn_once_removed(self) -> None:
        inner = _Inner()
        adapter = RemovableAdapter(inner)
        await adapter.drain(lambda _: None)
        emit_priority = AsyncMock()

        await adapter.invoke(_start("c1"), AsyncMock(), emit_priority)

        assert inner.tasks == []
        [refusal] = [c.args[0] for c in emit_priority.await_args_list]
        assert refusal.event_type == ExecutionEventType.ERROR_OCCURRED
        assert refusal.error_code == REMOVED_CODE

    @pytest.mark.asyncio
    async def test_ends_the_turns_waiting_for_an_approval(self) -> None:
        inner = _Inner()
        adapter = RemovableAdapter(inner)
        start = _start("c1", asks=True)
        emit_priority = AsyncMock()
        await adapter.invoke(start, AsyncMock(), emit_priority)
        inner.turns["c1"].set()
        await asyncio.gather(*inner.tasks)
        assert adapter.waiting_count == 1

        await adapter.drain(lambda _: None)

        question, ended = (c.args[0] for c in emit_priority.await_args_list)
        assert question.event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK
        assert ended.event_type == ExecutionEventType.AGENT_END
        assert ended.error_code == REMOVED_CODE
        assert (ended.conversation_id, ended.interaction_id, ended.turn_id) == (
            "c1",
            "i-c1",
            "t-c1",
        )
        assert ended.parent_event_id == start.event_id
        assert adapter.waiting_count == 0

    @pytest.mark.asyncio
    async def test_an_answered_question_no_longer_waits(self) -> None:
        inner = _Inner()
        adapter = RemovableAdapter(inner)
        await adapter.invoke(_start("c1", asks=True), AsyncMock(), AsyncMock())
        inner.turns["c1"].set()
        await asyncio.gather(*inner.tasks)

        await adapter.invoke(_start("c1"), AsyncMock(), AsyncMock())

        assert adapter.waiting_count == 0


# ---------------------------------------------------------------------------
# The supervisor
# ---------------------------------------------------------------------------


class _Server:
    """An AgentServer that serves until cancelled."""

    def __init__(self, *, channel: Any, adapter: Any) -> None:
        self.channel = channel
        self.adapter = adapter

    async def serve(self) -> None:
        if getattr(self.channel, "dies", False):
            raise ConnectionError("dropped")
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()


class _Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "targets.yaml"
        self.built: list[list[str]] = []
        self.built_at: list[float] = []
        self.loaded_against: list[int] = []
        self.fresh: list[bool] = []
        self.inners: dict[str, list[_Inner]] = {}
        self.channels: dict[str, list[Any]] = {}
        self.fail: set[str] = set()
        # Channels whose every server stops as soon as it starts.
        self.dying: set[str] = set()
        self.output = Console(record=True, width=300)

    def write(self, *channels: str, space: str = "s") -> None:
        lines = "".join(f"  - {{channel_id: {c}, space_id: {space}-{c}}}\n" for c in channels)
        self.path.write_text("targets:\n" + lines)

    async def build_targets(
        self,
        _entry: str,
        targets: list[RelayTarget],
        *,
        loaded: tuple[Any, ...] = (),
        fresh: bool = False,
        **_: Any,
    ) -> list[ServedTarget]:
        self.built.append([t.channel_id for t in targets])
        self.built_at.append(time.monotonic())
        self.loaded_against.append(len(loaded))
        self.fresh.append(fresh)
        for target in targets:
            if target.channel_id in self.fail:
                raise TargetSetupError("broken")
        served = []
        for target in targets:
            inner = _Inner()
            self.inners.setdefault(target.channel_id, []).append(inner)
            served.append(ServedTarget(target=target, adapter=inner, loaded=MagicMock()))
        return served

    def open_channel(self, target: RelayTarget) -> Any:
        channel = MagicMock(
            name=target.channel_id, close=AsyncMock(), dies=target.channel_id in self.dying
        )
        del channel.flush
        self.channels.setdefault(target.channel_id, []).append(channel)
        return channel

    def supervisor(self) -> TargetsSupervisor:
        return TargetsSupervisor(
            "mod:sym",
            self.path,
            defaults=DEFAULTS,
            api_key="key",
            max_concurrency=4,
            attach_new_tools=False,
            open_channel=self.open_channel,
            console=self.output,
        )

    @property
    def said(self) -> str:
        return self.output.export_text(clear=False)


@pytest.fixture
def harness(tmp_path: Path) -> Any:
    h = _Harness(tmp_path)
    with (
        patch.object(supervisor_module, "build_targets", h.build_targets),
        patch("domyn.agents.server.AgentServer", _Server),
    ):
        yield h


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def _until(condition: Callable[[], object], seconds: float = 10.0) -> None:
    """Wait until *condition* holds, for at most *seconds* of wall-clock time.

    A deadline rather than a count of short sleeps: a sleep lasts longer on a slow or
    Windows runner, where a fixed count ran out before the work was done.
    """
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


class TestTheSupervisor:
    @pytest.mark.asyncio
    async def test_starts_every_space_the_file_lists(self, harness: _Harness) -> None:
        harness.write("a", "b")
        sup = harness.supervisor()

        await sup.start()

        assert [t.channel_id for t in sup.serving] == ["a", "b"]
        assert harness.built == [["a", "b"]]
        await sup.close()
        for channels in harness.channels.values():
            channels[0].close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_space_that_fails_at_startup_fails_the_run(self, harness: _Harness) -> None:
        harness.write("a", "b")
        harness.fail.add("b")

        with pytest.raises(TargetSetupError):
            await harness.supervisor().start()

    @pytest.mark.asyncio
    async def test_an_empty_file_is_refused_at_startup(self, harness: _Harness) -> None:
        harness.path.write_text("targets: []\n")

        with pytest.raises(TargetSetupError, match="lists no targets"):
            await harness.supervisor().start()

    @pytest.mark.asyncio
    async def test_a_space_added_is_started_and_checked_against_those_serving(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        harness.write("a", "b")
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a", "b"]
        assert harness.built == [["a"], ["b"]]
        assert harness.loaded_against == [0, 1]
        assert "space s-b: serving" in harness.said
        await sup.close()

    @pytest.mark.asyncio
    async def test_an_unchanged_file_changes_nothing(self, harness: _Harness) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        await sup.reload()
        await sup.reload()

        assert harness.built == [["a"]]
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_removed_ends_its_turns_before_it_closes(self, harness: _Harness) -> None:
        harness.write("a", "b")
        sup = harness.supervisor()
        await sup.start()
        [inner_b] = harness.inners["b"]
        await inner_b.invoke(_start("c1"), AsyncMock(), AsyncMock())

        harness.write("a")
        await sup.reload()
        await _settle()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert sup.removing == ["b"]
        assert "waiting for 1 running turn(s)" in harness.said
        harness.channels["b"][0].close.assert_not_awaited()

        inner_b.turns["c1"].set()
        await _until(lambda: not sup.removing)
        assert sup.removing == []
        harness.channels["b"][0].close.assert_awaited_once()
        assert "space s-b: stopped" in harness.said
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_added_back_while_it_drains_starts_once_it_has_stopped(
        self, harness: _Harness
    ) -> None:
        harness.write("a", "b")
        sup = harness.supervisor()
        await sup.start()
        [inner_b] = harness.inners["b"]
        await inner_b.invoke(_start("c1"), AsyncMock(), AsyncMock())
        harness.write("a")
        await sup.reload()

        harness.write("a", "b")
        await sup.reload()
        assert harness.built == [["a", "b"]]

        inner_b.turns["c1"].set()
        await _until(lambda: not sup.removing)
        await sup.reload()

        assert harness.built == [["a", "b"], ["b"]]
        assert [t.channel_id for t in sup.serving] == ["a", "b"]
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_changed_is_removed_and_added_again(self, harness: _Harness) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        harness.write("a", space="other")
        await sup.reload()  # removed: no turn runs, so it stops at once
        await _until(lambda: not sup.removing)
        await sup.reload()

        [target] = sup.serving
        assert target.space_id == "other-a"
        assert len(harness.channels["a"]) == 2
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_that_fails_on_reload_leaves_the_others_and_waits_for_a_change(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()
        harness.fail.add("b")

        harness.write("a", "b")
        await sup.reload()
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert harness.built == [["a"], ["b"]]  # not tried again for the same file
        assert "space s-b (b): not started: broken" in harness.said

        harness.fail.clear()
        harness.write("a", "b", "c")
        await sup.reload()
        assert [t.channel_id for t in sup.serving] == ["a", "b", "c"]
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_wrong_file_leaves_the_spaces_as_they_are(self, harness: _Harness) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        harness.path.write_text("targets: []\n")
        await sup.reload()
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert harness.said.count("lists no targets") == 1
        assert "left as they are" in harness.said
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_missing_file_leaves_the_spaces_as_they_are(self, harness: _Harness) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        harness.path.unlink()
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert "cannot read" in harness.said
        await sup.close()

    @pytest.mark.asyncio
    async def test_run_follows_the_file(self, harness: _Harness) -> None:
        harness.write("a")
        sup = harness.supervisor()
        sup._poll_seconds = 0.01
        await sup.start()
        running = asyncio.create_task(sup.run())

        harness.write("a", "b")
        await _until(lambda: len(sup.serving) == 2)

        assert [t.channel_id for t in sup.serving] == ["a", "b"]
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_added_while_another_is_removed_is_loaded_apart_from_it(
        self, harness: _Harness
    ) -> None:
        """Replacing A with B: A still runs turns on its agent, so B is checked against
        it and executed again, never given A's object."""
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()
        [inner_a] = harness.inners["a"]
        await inner_a.invoke(_start("c1"), AsyncMock(), AsyncMock())

        harness.write("b")
        await sup.reload()

        assert sup.removing == ["a"]
        assert harness.built == [["a"], ["b"]]
        assert harness.loaded_against == [0, 1]
        assert harness.fresh == [False, True]
        inner_a.turns["c1"].set()
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_whose_connection_ended_is_retried_until_it_starts(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        sup._poll_seconds = 0.01
        await sup.start()
        harness.channels["a"][0].dies = True
        harness.fail.add("a")  # the platform is down when it is started again
        running = asyncio.create_task(sup.run())
        await _until(lambda: len(harness.built) >= 3)
        assert len(harness.built) >= 3  # tried again at every poll, file unchanged
        assert sup.serving == []

        harness.fail.clear()
        await _until(lambda: sup.serving)

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert harness.said.count("not started again") == 1
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_file_that_becomes_unreadable_text_leaves_the_spaces(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        harness.path.write_bytes("targets:\n  - channel_id: a # caf\xe9\n".encode("latin-1"))
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert "not UTF-8" in harness.said
        await sup.close()


class _WebSocket:
    """A relay connection that receives nothing and records what it is sent."""

    def __init__(self, sent: list[str], latency: float) -> None:
        self.sent = sent
        self.latency = latency

    async def send(self, payload: str) -> None:
        await asyncio.sleep(self.latency)
        self.sent.append(payload)

    def __aiter__(self) -> "_WebSocket":
        return self

    async def __anext__(self) -> str:
        await asyncio.Event().wait()
        raise StopAsyncIteration


class _Asking:
    """An adapter whose one turn asks for an approval."""

    in_flight_count = 0

    async def invoke(self, event: BaseEvent, emit: Any, emit_priority: Any, **_: Any) -> None:
        await emit_priority(
            BaseEvent(
                event_type=ExecutionEventType.TOOL_NEEDS_FEEDBACK,
                author="Agent",
                conversation_id=event.conversation_id,
            )
        )

    def on_tool_response(self, event: BaseEvent) -> None:
        pass

    def on_cancel(self, event: BaseEvent) -> None:
        pass

    async def close(self) -> None:
        pass


class TestTheEndOfAWaitingTurnReachesTheRelay:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("latency", [0.0, 0.01])
    async def test_before_the_connection_closes(self, tmp_path: Path, latency: float) -> None:
        from contextlib import asynccontextmanager

        from domyn.agents.channels.domyn_relay import DomynRelayChannel

        sent: list[str] = []

        @asynccontextmanager
        async def connect(*_: Any, **__: Any) -> Any:
            yield _WebSocket(sent, latency)

        path = tmp_path / "targets.yaml"
        path.write_text("targets:\n  - {channel_id: a, space_id: s}\n")

        async def build(_e: str, targets: list[RelayTarget], **_: Any) -> list[ServedTarget]:
            return [ServedTarget(target=t, adapter=_Asking()) for t in targets]

        channels: list[DomynRelayChannel] = []

        def open_channel(target: RelayTarget) -> DomynRelayChannel:
            channels.append(DomynRelayChannel("wss://relay/relay/v1/ws", {"channel-id": "a"}))
            return channels[-1]

        with (
            patch("websockets.connect", connect),
            patch.object(supervisor_module, "build_targets", build),
        ):
            sup = TargetsSupervisor(
                "mod:sym",
                path,
                defaults=DEFAULTS,
                api_key="key",
                max_concurrency=1,
                attach_new_tools=False,
                open_channel=open_channel,
                console=Console(quiet=True),
            )
            await sup.start()
            await asyncio.sleep(0.05)
            [space] = sup._running.values()
            channel = channels[0]
            await space.adapter.invoke(
                _start("c1"),
                channel.send_event,
                lambda event: channel.send_event_priority("c1", event),
            )
            await _until(lambda: len(sent) == 1)
            path.write_text("targets:\n  - {channel_id: b, space_id: s}\n")
            with patch.object(supervisor_module, "build_targets", AsyncMock(return_value=[])):
                await sup.reload()
                await _until(lambda: not sup.removing)
            await sup.close()

        kinds = [json.loads(payload)["event_type"] for payload in sent]
        assert kinds == ["tool_needs_feedback", "agent_end"]
        assert json.loads(sent[-1])["error_code"] == REMOVED_CODE


class TestARestartedSpace:
    @pytest.mark.asyncio
    async def test_its_refresh_loop_ends_with_its_server(self, harness: _Harness) -> None:
        alive: list[int] = []

        async def refresh() -> None:
            alive.append(1)
            try:
                await asyncio.Event().wait()
            finally:
                alive.pop()

        harness.write("a")
        harness.dying.add("a")  # every server of a stops as soon as it starts
        sup = harness.supervisor()
        sup._background = lambda _served: [refresh()]
        sup._poll_seconds = 0.01
        await sup.start()
        running = asyncio.create_task(sup.run())
        await _until(lambda: len(harness.built) >= 4)

        assert len(harness.built) >= 4
        assert len(alive) <= 1  # the latest server's, never one per restart
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()
        assert alive == []

    @pytest.mark.asyncio
    async def test_is_started_again_no_sooner_than_one_poll_after_it_stopped(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        harness.dying.add("a")
        sup = harness.supervisor()
        sup._poll_seconds = 0.2
        await sup.start()
        running = asyncio.create_task(sup.run())
        await _until(lambda: len(harness.built) >= 3)

        # Rebuilt, but never sooner than one poll after the last attempt: no tight loop.
        # (The margin is for clocks that tick every ~16 ms, as on Windows.)
        assert len(harness.built) >= 3
        gaps = [b - a for a, b in zip(harness.built_at, harness.built_at[1:], strict=False)]
        assert min(gaps) >= 0.2 - 0.05
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()

    @pytest.mark.asyncio
    async def test_an_adapter_whose_relay_cannot_be_opened_is_closed(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()

        def broken(target: RelayTarget) -> Any:
            raise TargetSetupError("relay setup failed")

        sup._open_channel = broken
        harness.write("a", "b")
        await sup.reload()

        [inner_b] = harness.inners["b"]
        assert inner_b.closed
        assert [t.channel_id for t in sup.serving] == ["a"]
        await sup.close()

    @pytest.mark.asyncio
    async def test_every_adapter_is_closed_when_the_run_stops(self, harness: _Harness) -> None:
        harness.write("a", "b")
        sup = harness.supervisor()
        await sup.start()

        await sup.close()  # before any server ran

        assert all(inner.closed for inners in harness.inners.values() for inner in inners)


class _Refusing(_Inner):
    """An adapter at full capacity: it refuses every answer."""

    async def invoke(self, event: BaseEvent, emit: Any, emit_priority: Any, **kw: Any) -> None:
        if event.event_type == ExecutionEventType.TOOL_FEEDBACK:
            await emit_priority(
                BaseEvent(
                    event_type=ExecutionEventType.ERROR_OCCURRED,
                    author="Agent",
                    error_code="WorkerBusy",
                )
            )
            return
        await super().invoke(event, emit, emit_priority, **kw)


class TestAnAnswerRefused:
    @pytest.mark.asyncio
    async def test_leaves_the_turn_waiting_and_ended_on_removal(self) -> None:
        inner = _Refusing()
        adapter = RemovableAdapter(inner)
        await adapter.invoke(_start("c1", asks=True), AsyncMock(), AsyncMock())
        inner.turns["c1"].set()
        await asyncio.gather(*inner.tasks)
        answer = _start("c1").model_copy(update={"event_type": ExecutionEventType.TOOL_FEEDBACK})

        await adapter.invoke(answer, AsyncMock(), AsyncMock())

        assert adapter.waiting_count == 1
        assert await adapter.drain(lambda _: None) == 1


class TestARemoval:
    @pytest.mark.asyncio
    async def test_that_fails_still_stops_the_server_and_closes_everything(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        await sup.start()
        [space] = sup._running.values()
        space.adapter.drain = AsyncMock(side_effect=RuntimeError("console failed"))  # type: ignore[method-assign]

        harness.write("b")
        await sup.reload()
        await _until(lambda: not sup.removing)

        assert space.task.done()
        assert harness.inners["a"][0].closed
        harness.channels["a"][0].close.assert_awaited_once()
        await sup.close()

    @pytest.mark.asyncio
    async def test_is_not_held_by_a_connection_that_cannot_take_the_ending(self) -> None:
        inner = _Inner()
        adapter = RemovableAdapter(inner)

        async def never_queued(_event: BaseEvent) -> None:
            await asyncio.Event().wait()

        async def emit_priority(event: BaseEvent) -> None:
            if event.event_type == ExecutionEventType.AGENT_END:
                await never_queued(event)

        await adapter.invoke(_start("c1", asks=True), AsyncMock(), emit_priority)
        inner.turns["c1"].set()
        await asyncio.gather(*inner.tasks)

        await asyncio.wait_for(adapter.drain(lambda _: None, send_seconds=0.05), 1)


class TestAChannelConnectedAgain:
    def test_resumes_where_its_last_connection_stopped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from domyn.agents.cli.commands.serve.command import _serve_relay

        monkeypatch.setenv("DOMYN_API_KEY", "key")
        opened: list[Any] = []

        with (
            patch("domyn.agents.cli.commands.serve.command.TargetsSupervisor") as supervisor,
            patch(
                "domyn.agents.channels.domyn_relay.DomynRelayChannel.from_env",
                side_effect=lambda **kw: opened.append(kw["cursor_store"]),
            ),
        ):
            supervisor.return_value.start = AsyncMock(return_value=[])
            supervisor.return_value.run = AsyncMock()
            supervisor.return_value.close = AsyncMock()
            _serve_relay(
                "mod:sym",
                channel_id=None,
                space_id="sp",
                configuration_id=None,
                base_url="h",
                target=None,
                targets_file=tmp_path / "targets.yaml",
                max_concurrency=8,
            )
            open_channel = supervisor.call_args.kwargs["open_channel"]
            target = RelayTarget("a", "s", "h")
            open_channel(target)
            open_channel(target)

        first, second = opened
        assert first is not None and first is second


class TestTextFromTheFile:
    """What the file holds is printed as written, never read as console markup."""

    @pytest.mark.asyncio
    async def test_a_yaml_error_quoting_brackets_is_reported_and_serving_goes_on(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        sup._poll_seconds = 0.01
        await sup.start()
        running = asyncio.create_task(sup.run())

        harness.path.write_text("targets:\n  - channel_id: [/abc\n")
        await _until(lambda: "[/abc" in harness.said)

        assert not running.done()
        assert [t.channel_id for t in sup.serving] == ["a"]
        assert "[/abc" in harness.said
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()

    @pytest.mark.asyncio
    async def test_ids_with_brackets_are_printed_as_written(self, harness: _Harness) -> None:
        harness.path.write_text('targets:\n  - {channel_id: "[/c]", space_id: "[red]s[/]"}\n')
        sup = harness.supervisor()
        await sup.start()

        harness.path.write_text("targets: []\n")
        await sup.reload()  # refused: the space stays, and nothing is printed
        harness.path.write_text('targets:\n  - {channel_id: "[/d]", space_id: "[/x"}\n')
        await sup.reload()
        await _until(lambda: not sup.removing)

        assert "space [red]s[/]: stopped" in harness.said
        assert "space [/x: serving" in harness.said
        await sup.close()

    @pytest.mark.asyncio
    async def test_an_unexpected_failure_following_the_file_leaves_the_spaces(
        self, harness: _Harness
    ) -> None:
        harness.write("a")
        sup = harness.supervisor()
        sup._poll_seconds = 0.01
        await sup.start()
        sup.reload = AsyncMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        running = asyncio.create_task(sup.run())

        await _until(lambda: "following" in harness.said)
        await asyncio.sleep(0.05)  # more polls, each failing again

        assert not running.done()
        assert harness.said.count("following") == 1
        assert [t.channel_id for t in sup.serving] == ["a"]
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()


LOCAL_AGENT = """\
version: "1.0"
entrypoint: Assistant
llm_providers:
  - name: edge
    type: local
    model_name: domyn-edge
    quant: q4_k_m
    context_window: 32768
agents:
  - name: Assistant
    description: An agent on a local model
    instruction: Answer briefly.
    llm_provider: edge
"""

LOCAL_URL = "http://127.0.0.1:19000/v1/chat/completions"


class TestALocalModel:
    """A `type: local` provider has no server until it is prepared: every space the
    supervisor serves, at startup or added later, is prepared before it serves."""

    @pytest.fixture
    def files(self, tmp_path: Path) -> Any:
        agent = tmp_path / "agent.yaml"
        agent.write_text(LOCAL_AGENT, encoding="utf-8")
        with patch("domyn.agents.server.AgentServer", _Server):
            yield agent, tmp_path / "targets.yaml"

    @staticmethod
    def _write(path: Path, *channels: str) -> None:
        lines = "".join(f"  - {{channel_id: {c}, space_id: s-{c}}}\n" for c in channels)
        path.write_text("targets:\n" + lines, encoding="utf-8")

    @staticmethod
    def _supervisor(
        agent: Path, targets: Path, prepare: Any, output: Console | None = None
    ) -> TargetsSupervisor:
        def open_channel(_target: RelayTarget) -> Any:
            channel = MagicMock(close=AsyncMock())
            del channel.flush
            return channel

        return TargetsSupervisor(
            str(agent),
            targets,
            defaults=DEFAULTS,
            api_key="",  # nothing asked of the platform
            max_concurrency=1,
            attach_new_tools=False,
            open_channel=open_channel,
            console=output or Console(quiet=True),
            prepare=prepare,
        )

    @staticmethod
    def _providers(sup: TargetsSupervisor) -> dict[str, Any]:
        return {
            channel: space.served.loaded.obj.llm_provider
            for channel, space in sup._running.items()
            if space.served.loaded is not None
        }

    @staticmethod
    async def _prepare(obj: Any) -> None:
        obj.llm_provider.url = LOCAL_URL

    @pytest.mark.asyncio
    async def test_unprepared_it_cannot_answer(self, files: tuple[Path, Path]) -> None:
        """What happens without `prepare`: the space serves, and every turn fails."""
        from domyn.agents.llm.engines.errors import LocalEngineError

        agent, targets = files
        self._write(targets, "a")
        sup = self._supervisor(agent, targets, prepare=None)
        await sup.start()

        [provider] = self._providers(sup).values()
        assert not provider.url
        with pytest.raises(LocalEngineError, match="has to call prepare"):
            await provider.generate([])
        await sup.close()

    @pytest.mark.asyncio
    async def test_every_space_listed_at_startup_is_prepared(
        self, files: tuple[Path, Path]
    ) -> None:
        agent, targets = files
        self._write(targets, "a", "b")
        prepare = AsyncMock(side_effect=self._prepare)
        sup = self._supervisor(agent, targets, prepare)

        await sup.start()

        providers = self._providers(sup)
        assert prepare.await_count == 2
        assert {p.url for p in providers.values()} == {LOCAL_URL}
        assert providers["a"] is not providers["b"]
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_added_while_serving_is_prepared(self, files: tuple[Path, Path]) -> None:
        agent, targets = files
        self._write(targets, "a")
        prepare = AsyncMock(side_effect=self._prepare)
        sup = self._supervisor(agent, targets, prepare)
        await sup.start()

        self._write(targets, "a", "b")
        await sup.reload()

        assert prepare.await_count == 2
        assert self._providers(sup)["b"].url == LOCAL_URL
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_failing_at_startup_fails_the_run(self, files: tuple[Path, Path]) -> None:
        from domyn.agents.llm.engines.errors import LocalEngineError

        agent, targets = files
        self._write(targets, "a")
        sup = self._supervisor(agent, targets, AsyncMock(side_effect=LocalEngineError("no")))

        with pytest.raises(LocalEngineError):
            await sup.start()

    @pytest.mark.asyncio
    async def test_a_space_added_that_cannot_be_prepared_is_not_started(
        self, files: tuple[Path, Path]
    ) -> None:
        """The spaces serving go on; the one added waits for the file to change."""
        from domyn.agents.llm.engines.errors import LocalEngineError

        agent, targets = files
        self._write(targets, "a")
        output = Console(record=True, width=300)

        async def prepare(obj: Any) -> None:
            if prepare_calls:
                raise LocalEngineError("Domyn Edge needs a download")
            prepare_calls.append(obj)
            await self._prepare(obj)

        prepare_calls: list[Any] = []
        sup = self._supervisor(agent, targets, prepare, output)
        await sup.start()

        self._write(targets, "a", "b")
        await sup.reload()

        assert [t.channel_id for t in sup.serving] == ["a"]
        assert "space s-b (b): not started" in output.export_text()
        await sup.close()

    # What the serve command passes as `prepare` (`_prepare_local_async`), with the engine
    # replaced: a space it cannot prepare while serving is reported in the supervisor's own
    # line, with the engine's message, and only once however often it is tried again. It
    # used to print the message apart and leave the reason as `Exit`.

    MESSAGE = "Domyn Edge is already running with bf16, and this configuration asks for q4_k_m."

    @pytest.fixture
    def engine(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        """The agents the engine was asked to prepare: the first is, later ones fail."""
        from domyn.agents.cli.commands.serve import command as serve_command
        from domyn.agents.llm.engines.errors import LocalEngineError

        asked: list[Any] = []

        async def prepare_local_providers(obj: Any, *_args: Any) -> list[Any]:
            asked.append(obj)
            if len(asked) > 1:
                raise LocalEngineError(self.MESSAGE)
            obj.llm_provider.url = LOCAL_URL
            return []

        monkeypatch.setattr(serve_command, "prepare_local_providers", prepare_local_providers)
        return asked

    @staticmethod
    def _output(monkeypatch: pytest.MonkeyPatch) -> Console:
        """What both the supervisor and the serve command print, recorded."""
        from domyn.agents.cli.commands.serve import command as serve_command

        output = Console(record=True, width=300)
        monkeypatch.setattr(serve_command, "console", output)
        return output

    @staticmethod
    def _served_by_the_command(agent: Path, targets: Path, output: Console) -> TargetsSupervisor:
        from domyn.agents.cli.commands.serve.command import _prepare_local_async

        return TestALocalModel._supervisor(agent, targets, _prepare_local_async, output)

    @pytest.mark.asyncio
    async def test_a_space_added_says_why_it_is_not_started(
        self,
        files: tuple[Path, Path],
        engine: list[Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent, targets = files
        self._write(targets, "a")
        output = self._output(monkeypatch)
        sup = self._served_by_the_command(agent, targets, output)
        await sup.start()

        self._write(targets, "a", "b")
        await sup.reload()

        shown = " ".join(output.export_text().split())
        assert [t.channel_id for t in sup.serving] == ["a"]
        assert f"space s-b (b): not started: {self.MESSAGE}" in shown
        assert shown.count(self.MESSAGE) == 1
        await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_that_needs_a_download_is_refused_without_asking(
        self, files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On a terminal, with the real `prepare_local_providers`: it used to ask "Download
        now?" on the event loop, which held every space until somebody answered."""
        from domyn.agents.cli.commands.serve.command import _local_engine_scope
        from domyn.agents.interfaces.cli import local_engine as ui
        from domyn.agents.llm import LocalProvider
        from domyn.agents.llm.engines import Download, DownloadNotAllowedError

        needed: list[Download] = []
        asked: list[str] = []

        async def prepare(provider: Any, *, allow_download: bool, **_: Any) -> Any:
            if needed and not allow_download:
                raise DownloadNotAllowedError(self.MESSAGE)
            provider.url = LOCAL_URL
            return MagicMock(started_here=False)

        def read_line(_console: Console, message: str, **_: Any) -> str:
            asked.append(message)
            return "n"

        engine = MagicMock(pending=lambda _quant: list(needed), current=lambda: None)
        monkeypatch.setattr(ui, "LocalEngine", lambda: engine)
        monkeypatch.setattr(ui, "interactive_terminal", lambda: True)
        monkeypatch.setattr("domyn.agents.interfaces.cli.prompt.read_line", read_line)
        monkeypatch.setattr(LocalProvider, "prepare", prepare)
        agent, targets = files
        self._write(targets, "a")
        output = self._output(monkeypatch)

        with _local_engine_scope(allow_download=False, stop_on_exit=False):
            sup = self._served_by_the_command(agent, targets, output)
            await sup.start()
            needed.append(Download("Domyn Edge (q4_k_m)", 1))
            self._write(targets, "a", "b")
            await sup.reload()

            assert asked == []
            assert [t.channel_id for t in sup.serving] == ["a"]
            shown = " ".join(output.export_text().split())
            assert f"space s-b (b): not started: {self.MESSAGE}" in shown
            await sup.close()

    @pytest.mark.asyncio
    async def test_a_space_started_again_at_every_poll_says_why_once(
        self,
        files: tuple[Path, Path],
        engine: list[Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent, targets = files
        self._write(targets, "a")
        output = self._output(monkeypatch)
        sup = self._served_by_the_command(agent, targets, output)
        sup._poll_seconds = 0.01
        await sup.start()
        running = asyncio.create_task(sup.run())

        sup._running["a"].task.cancel()  # its connection ended: started again every poll
        await _until(lambda: len(engine) >= 4)

        shown = " ".join(output.export_text().split())
        assert len(engine) >= 4 and sup.serving == []
        assert f"space s-a (a): not started again: {self.MESSAGE}" in shown
        assert shown.count(self.MESSAGE) == 1
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await sup.close()
