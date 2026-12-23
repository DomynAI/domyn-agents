"""The relay resume cursor outlives the transport.

The relay keeps one log per channel, deterministic per (conversation, agent), and on a
connection without a cursor it replays the whole retained window. Each delegation to
an external agent used to open its first connection with no cursor, so a second
delegation to the same agent in one turn read the first one's events back as its own:
its tool call ran again (behind a second approval card when gated) and its answer was
returned for the new question. The turn filter could not tell them apart (same turn),
nor the dedup set (a new one per delegation).

The cursor now lives in ``context.state`` and every connection sends it. These tests
run the real ``Runner`` -> ``DelegateAgent`` -> transport against a relay stand-in
that keeps its log as the relay does: our own requests are logged but never replayed,
a connection replays what the log holds after its cursor (all of it without one), then
goes on live.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from domyn.agents import Runner
from domyn.agents.agents import Agent, DelegateAgent
from domyn.agents.conversation_manager import SqliteConversationManager
from domyn.agents.core import (
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    FeedbackAction,
    FeedbackParameters,
    InteractionContext,
    Part,
    RelayMessage,
    ToolAction,
)
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.runner.relay_cursor import (
    RELAY_CURSORS_KEY,
    RELAY_REQUESTS_KEY,
    EarlierRequest,
    RelayCursor,
    earlier_request,
)
from domyn.agents.runner.sse_transport import SSETransport
from domyn.agents.runner.transport import RunnerTransport
from domyn.agents.runner.websocket_transport import WebSocketTransport
from domyn.agents.tools import FunctionTool

DELEGATE = "Specialist"
QUESTIONS = ("question one", "question two")


@dataclass(frozen=True)
class _Producer:
    """How the external agent stamps its events and closes a run."""

    copies_interaction: bool  # our interaction_id on its events, else one of its own
    sets_parent: bool  # parent_event_id pointing at our request (producers from 0.5.5)
    closes_with_agent_end: bool  # a final RESPONSE, then an AGENT_END with the result


# Copies our ids, no lineage, closes with the RESPONSE alone: an agent before 0.5.5 that streams.
STREAMING = _Producer(copies_interaction=True, sets_parent=False, closes_with_agent_end=False)
# What the cursor leaves behind: an AGENT_END after the RESPONSE it stopped at.
CLOSING = {
    "langgraph-pre-0.5.5": _Producer(True, False, True),
    "langgraph-0.5.5": _Producer(True, True, True),
    "native-0.5.5": _Producer(False, True, True),
}
# Nothing on its AGENT_END names our request: the case no transport check can tell.
NATIVE_04 = _Producer(copies_interaction=False, sets_parent=False, closes_with_agent_end=True)


class _Relay:
    """One channel of the relay, with the external agent behind it.

    The external agent copies ``turn_id`` from the request, and the rest as its
    ``_Producer`` says. It ignores a result for a call it is not waiting for.
    """

    def __init__(self, *, calls_a_tool: bool, producer: _Producer = STREAMING) -> None:
        self.calls_a_tool = calls_a_tool
        self.producer = producer
        self.log: list[tuple[str, str, bool]] = []  # (event id, frame, ours)
        self.cursors: list[str | None] = []  # the cursor of each connection opening a delegation
        self.last_published: list[str | None] = []  # the last event published before each
        self.delegations = 0
        self.waiting: dict[str, tuple[BaseEvent, str, str]] = {}
        self.ignored_results: list[str] = []

    # -- the log --------------------------------------------------------------
    def _publish(self, event: BaseEvent, ours: bool = False) -> None:
        self.log.append((event.event_id, RelayMessage(payload=event).model_dump_json(), ours))

    def _after(self, cursor: str | None) -> int:
        """Where a replay starts: after the cursor, or from the start when it is unknown."""
        for i, (event_id, _, _) in enumerate(self.log):
            if event_id == cursor:
                return i + 1
        return 0

    def _frames(self, start: int, end: int | None = None) -> list[str]:
        return [frame for _, frame, ours in self.log[start:end] if not ours]

    # -- the external agent ---------------------------------------------------
    def _reply(self, request: BaseEvent, parent: str | None, **fields: Any) -> BaseEvent:
        return BaseEvent(
            author="remote-root",
            conversation_id=request.conversation_id,
            turn_id=request.turn_id,
            interaction_id=(
                request.interaction_id if self.producer.copies_interaction else "remote-own"
            ),
            parent_event_id=parent if self.producer.sets_parent else None,
            **fields,
        )

    def _answer(self, request: BaseEvent, task: str, llm_end: str) -> None:
        answer = [Part(text=f"answer to: {task}")]
        self._publish(
            self._reply(
                request,
                llm_end,
                event_type=ExecutionEventType.RESPONSE,
                content=answer,
                is_partial=False,
            )
        )
        if self.producer.closes_with_agent_end:
            self._publish(
                self._reply(
                    request,
                    request.event_id,
                    event_type=ExecutionEventType.AGENT_END,
                    content=answer,
                )
            )

    def _receive(self, raw: str, cursor: str | None) -> None:
        try:
            request = RelayMessage.model_validate_json(raw).payload
        except ValueError:
            request = BaseEvent.model_validate_json(raw)
        if request.event_type == ExecutionEventType.AGENT_START:
            self.delegations += 1
            self.cursors.append(cursor)
            published = [event_id for event_id, _, ours in self.log if not ours]
            self.last_published.append(published[-1] if published else None)
        self._publish(request, ours=True)
        if request.event_type == ExecutionEventType.AGENT_START:
            task = str((request.action.parameters or {}).get("task")) if request.action else ""
            llm_start = self._reply(
                request, request.event_id, event_type=ExecutionEventType.LLM_START
            )
            self._publish(llm_start)
            llm_end = self._reply(
                request, llm_start.event_id, event_type=ExecutionEventType.LLM_END
            )
            self._publish(llm_end)
            if not self.calls_a_tool:
                self._answer(request, task, llm_end.event_id)
                return
            call_id = f"remote-call-{self.delegations}"
            self.waiting[call_id] = (request, task, llm_end.event_id)
            self._publish(
                self._reply(
                    request,
                    llm_end.event_id,
                    event_type=ExecutionEventType.TOOL_START,
                    action=ToolAction(
                        name="web_search", parameters={"query": task}, call_id=call_id
                    ),
                )
            )
        elif request.event_type == ExecutionEventType.TOOL_END:
            call_id = str(request.action.call_id) if request.action else ""
            if call_id in self.waiting:
                self._answer(*self.waiting.pop(call_id))
            else:
                self.ignored_results.append(call_id)

    # -- SSE: a POST, replay then live on its response stream ------------------
    def sse_connect(self, *_: Any, **kwargs: Any) -> "_SSEStream":
        cursor = (kwargs.get("headers") or {}).get("Last-Event-ID")
        start = self._after(cursor)
        replay_end = len(self.log)
        if content := kwargs.get("content"):
            self._receive(content, cursor)
        return _SSEStream(self._frames(start, replay_end) + self._frames(replay_end))

    # -- WebSocket: replay on connect, then what the requests sent bring ------
    def ws_connect(self, _url: str, **kwargs: Any) -> Any:
        cursor = (kwargs.get("additional_headers") or {}).get("last-event-id")
        frames: asyncio.Queue[str] = asyncio.Queue()
        for frame in self._frames(self._after(cursor)):
            frames.put_nowait(frame)

        async def send(raw: str) -> None:
            live_from = len(self.log)
            self._receive(raw, cursor)
            for frame in self._frames(live_from):
                frames.put_nowait(frame)

        ws = AsyncMock()
        ws.send = send
        ws.recv = frames.get
        ws.__aenter__ = AsyncMock(return_value=ws)
        ws.__aexit__ = AsyncMock(return_value=False)
        return ws


class _SSEStream:
    def __init__(self, frames: list[str], error: Exception | None = None) -> None:
        self._frames = frames
        self._error = error

    async def __aenter__(self) -> "_SSEStream":
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def aiter_sse(self) -> AsyncGenerator[MagicMock, None]:
        for frame in self._frames:
            message = MagicMock()
            message.data = frame
            yield message
        if self._error is not None:
            raise self._error


class _Coordinator(BaseLLMProvider):
    """Asks the external agent two questions, one after the other, then answers."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None
    calls: int = 0

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        if self.calls > len(QUESTIONS):
            return LLMResponse(
                content="done", tool_calls=[], generated_tokens=1, execution_time=0.0
            )
        arguments = json.dumps({"task": QUESTIONS[self.calls - 1]})
        return LLMResponse(
            content="",
            tool_calls=[
                {
                    "id": f"main-{self.calls}",
                    "type": "function",
                    "function": {"name": DELEGATE, "arguments": arguments},
                }
            ],
            generated_tokens=1,
            execution_time=0.0,
        )

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)


def _sse() -> RunnerTransport:
    return SSETransport(url="https://relay.test/v1/messages", channel_id="ch", space_id="sp")


def _ws() -> RunnerTransport:
    return WebSocketTransport(ws_url="ws://relay.test")


def _coordinator(
    transport: RunnerTransport, searches: list[str], gated: bool, llm: _Coordinator
) -> Agent:
    def web_search(query: str) -> str:
        """Search the web."""
        searches.append(query)
        return f"results for {query}"

    approval = ApprovalType.USER_CONFIRM if gated else None
    delegate = DelegateAgent(
        name=DELEGATE,
        description="external agent",
        transport=transport,
        tools=[FunctionTool(func=web_search, approval_type=approval)],
    )
    return Agent(
        name="Main", description="main", instruction="main", llm_provider=llm, sub_agents=[delegate]
    )


def _approval() -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_FEEDBACK,
        author="user",
        action=FeedbackAction(
            name="web_search",
            parameters=[FeedbackParameters(name="query", value="x", type="str")],
            approval_type=ApprovalType.USER_CONFIRM,
            approve=True,
        ),
    )


def _relay_patch(transport: RunnerTransport, relay: _Relay) -> Any:
    if isinstance(transport, SSETransport):
        return patch(
            "domyn.agents.runner.sse_transport.aconnect_sse", side_effect=relay.sse_connect
        )
    return patch("websockets.asyncio.client.connect", side_effect=relay.ws_connect)


async def _turn(relay: _Relay, start: Any, *, gated: bool) -> tuple[list[BaseEvent], list[str]]:
    """Run one user turn, confirming every approval card, and return its events.

    ``start()`` builds what one request is served with: runner, agent and transport.
    """
    events: list[BaseEvent] = []
    searches: list[str] = []
    user_input = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="go")]
    )
    for _ in range(len(QUESTIONS) + 2):
        runner, root, transport = start(searches)
        with _relay_patch(transport, relay):
            request = [
                event
                async for event in runner.run(
                    application_name="app",
                    user_id="u",
                    root=root,
                    user_input=user_input,
                    conversation_id="conv",
                )
            ]
        events += request
        if request[-1].event_type != ExecutionEventType.TOOL_NEEDS_FEEDBACK:
            break
        user_input = _approval()
    return events, searches


def _answers(events: list[BaseEvent]) -> list[str]:
    return [
        "".join(part.text or "" for part in event.content)
        for event in events
        if event.event_type == ExecutionEventType.AGENT_END and event.author == DELEGATE
    ]


def _cards(events: list[BaseEvent]) -> list[str]:
    return [
        str(event.action.call_id)
        for event in events
        if event.event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK and event.action
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_transport", [_sse, _ws], ids=["sse", "websocket"])
@pytest.mark.parametrize(
    ("calls_a_tool", "gated"),
    [(True, True), (True, False), (False, False)],
    ids=["gated-tool", "tool", "no-tool"],
)
async def test_each_delegation_in_a_turn_gets_its_own_answer(
    make_transport: Any, calls_a_tool: bool, gated: bool
) -> None:
    relay = _Relay(calls_a_tool=calls_a_tool)
    runner, llm, transport = Runner(), _Coordinator(), make_transport()

    def start(searches: list[str]) -> tuple[Runner, Agent, RunnerTransport]:
        return runner, _coordinator(transport, searches, gated, llm), transport

    events, searches = await _turn(relay, start, gated=gated)

    assert _answers(events) == [f"answer to: {question}" for question in QUESTIONS]
    assert relay.delegations == len(QUESTIONS)
    assert relay.ignored_results == []
    if calls_a_tool:
        assert searches == list(QUESTIONS)
    if gated:
        assert _cards(events) == ["remote-call-1", "remote-call-2"]
    # The second delegation opened where the first one's reading ended.
    assert relay.cursors == relay.last_published
    assert relay.cursors[0] is None


@pytest.mark.asyncio
async def test_the_cursor_survives_a_request_that_rebuilds_everything(tmp_path: Path) -> None:
    """A service builds runner, agent and transport for every request: only the store
    is left from one to the next, so the cursor has to be there, not in the transport."""
    relay = _Relay(calls_a_tool=True)
    llm = _Coordinator()
    database = str(tmp_path / "conversations.db")

    def start(searches: list[str]) -> tuple[Runner, Agent, RunnerTransport]:
        transport = _sse()
        runner = Runner(conversation_manager=SqliteConversationManager(database))
        return runner, _coordinator(transport, searches, True, llm), transport

    events, searches = await _turn(relay, start, gated=True)

    assert _answers(events) == [f"answer to: {question}" for question in QUESTIONS]
    assert _cards(events) == ["remote-call-1", "remote-call-2"]
    assert searches == list(QUESTIONS)
    assert relay.cursors == relay.last_published


async def _two_delegations(make_transport: Any, producer: _Producer, gated: bool) -> list[str]:
    relay = _Relay(calls_a_tool=gated, producer=producer)
    runner, llm, transport = Runner(), _Coordinator(), make_transport()

    def start(searches: list[str]) -> tuple[Runner, Agent, RunnerTransport]:
        return runner, _coordinator(transport, searches, gated, llm), transport

    events, _ = await _turn(relay, start, gated=gated)
    return _answers(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("make_transport", [_sse, _ws], ids=["sse", "websocket"])
@pytest.mark.parametrize("producer", list(CLOSING.values()), ids=list(CLOSING))
@pytest.mark.parametrize("gated", [False, True], ids=["no-tool", "gated-tool"])
async def test_the_closing_agent_end_of_the_earlier_delegation_is_not_this_ones_answer(
    make_transport: Any, producer: _Producer, gated: bool
) -> None:
    """The transport stops at the final RESPONSE, so the cursor stops there and the
    AGENT_END after it is replayed to the next delegation. It names the earlier
    request (by parent_event_id, or interaction_id for LangGraph), and is dropped."""
    answers = await _two_delegations(make_transport, producer, gated)

    assert answers == [f"answer to: {question}" for question in QUESTIONS]


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason="a native agent before 0.5.5 that does not stream closes with an AGENT_END that "
    "names neither our request nor its interaction: only upgrading it fixes this",
)
async def test_a_native_04_agent_that_does_not_stream_is_still_answered_with_its_last_answer() -> (
    None
):
    answers = await _two_delegations(_sse, NATIVE_04, gated=False)

    assert answers == [f"answer to: {question}" for question in QUESTIONS]


def test_a_result_resuming_a_delegation_keeps_the_earlier_request() -> None:
    """A resume continues the current delegation: what came before it stays earlier,
    and the delegation's own request never becomes "earlier" to itself."""
    context = _context(None)
    first = BaseEvent(event_type=ExecutionEventType.AGENT_START, author="a", interaction_id="i1")
    second = BaseEvent(event_type=ExecutionEventType.AGENT_START, author="a", interaction_id="i2")
    result = BaseEvent(event_type=ExecutionEventType.TOOL_END, author="a", interaction_id="i2")

    assert earlier_request(context, DELEGATE, first) is None
    assert earlier_request(context, DELEGATE, second) == EarlierRequest(
        event_id=first.event_id, interaction_id="i1"
    )
    assert earlier_request(context, DELEGATE, result) == EarlierRequest(
        event_id=first.event_id, interaction_id="i1"
    )
    # The same request again (a retried execute) does not move anything either.
    assert earlier_request(context, DELEGATE, second) == EarlierRequest(
        event_id=first.event_id, interaction_id="i1"
    )


def test_an_id_the_current_request_shares_does_not_make_its_events_earlier() -> None:
    """A DelegateAgent at the root keeps its interaction while it waits on a question:
    a new message then starts the next request in the same interaction."""
    context = _context(None)
    first = BaseEvent(event_type=ExecutionEventType.AGENT_START, author="a", interaction_id="i1")
    again = BaseEvent(event_type=ExecutionEventType.AGENT_START, author="a", interaction_id="i1")

    earlier_request(context, DELEGATE, first)

    assert earlier_request(context, DELEGATE, again) == EarlierRequest(
        event_id=first.event_id, interaction_id=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("make_transport", [_sse, _ws], ids=["sse", "websocket"])
@pytest.mark.parametrize(
    "producer",
    [STREAMING, CLOSING["langgraph-pre-0.5.5"]],
    ids=["streaming-pre-0.5.5", "langgraph-pre-0.5.5"],
)
async def test_a_new_message_while_a_delegate_at_the_root_waits_is_answered(
    make_transport: Any, producer: _Producer
) -> None:
    """The user writes again instead of answering the approval: the next request has
    the waiting one's interaction_id, and its events must still reach the runner."""

    def web_search(query: str) -> str:
        """Search the web."""
        return f"results for {query}"

    relay = _Relay(calls_a_tool=True, producer=producer)
    transport = make_transport()
    root = DelegateAgent(
        name=DELEGATE,
        description="external agent",
        transport=transport,
        tools=[FunctionTool(func=web_search, approval_type=ApprovalType.USER_CONFIRM)],
    )
    runner = Runner()
    last: list[BaseEvent] = []
    for text in ("first", "second"):
        message = BaseEvent(
            event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text=text)]
        )
        with _relay_patch(transport, relay):
            last = [
                event
                async for event in runner.run(
                    application_name="app",
                    user_id="u",
                    root=root,
                    user_input=message,
                    conversation_id="conv",
                )
            ]

    assert last[-1].event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK
    assert _cards(last) == ["remote-call-2"]


@pytest.mark.parametrize(
    "stored",
    [None, "not a mapping", {DELEGATE: "x"}, {DELEGATE: {"previous": {"event_id": 3}}}],
)
def test_a_missing_or_malformed_record_of_requests_drops_nothing(stored: Any) -> None:
    context = _context(None)
    if stored is not None:
        context.state[RELAY_REQUESTS_KEY] = stored
    result = BaseEvent(event_type=ExecutionEventType.TOOL_END, author="a")

    assert earlier_request(context, DELEGATE, result) is None


def test_only_events_naming_the_earlier_request_are_its() -> None:
    earlier = EarlierRequest(event_id="req-1", interaction_id="int-1")

    def event(**ids: Any) -> BaseEvent:
        return BaseEvent(event_type=ExecutionEventType.AGENT_END, author="a", **ids)

    assert earlier.is_named_by(event(parent_event_id="req-1"))
    assert earlier.is_named_by(event(interaction_id="int-1"))
    assert not earlier.is_named_by(event(parent_event_id="req-2", interaction_id="int-2"))
    assert not earlier.is_named_by(event())


def _context(cursor: str | None) -> InteractionContext:
    agent_start = BaseEvent(
        event_type=ExecutionEventType.AGENT_START, author="user", content=[Part(text="hi")]
    )
    context = InteractionContext(
        conversation_id="conv", user_id="u", agent_input=agent_start, turn_id="t1"
    )
    if cursor:
        context.state[RELAY_CURSORS_KEY] = {DELEGATE: cursor}
    return context


@pytest.mark.asyncio
async def test_an_sse_timeout_does_not_move_the_cursor() -> None:
    """The timeout's AGENT_END is the transport's own: the relay does not know its id,
    and would answer it as a cursor with its whole window."""
    context = _context("evt-known")
    sent: list[str | None] = []

    def timing_out(*_: Any, **kwargs: Any) -> _SSEStream:
        sent.append((kwargs.get("headers") or {}).get("Last-Event-ID"))
        return _SSEStream([], error=httpx.ReadTimeout("slow"))

    with patch("domyn.agents.runner.sse_transport.aconnect_sse", side_effect=timing_out):
        events = [event async for event in _sse().execute(DELEGATE, context)]

    assert events[-1].error_code == "delegate_timeout"
    assert sent == ["evt-known"]
    assert context.state[RELAY_CURSORS_KEY] == {DELEGATE: "evt-known"}


@pytest.mark.asyncio
async def test_an_older_event_delivered_again_does_not_move_the_cursor_back() -> None:
    """The relay is at-least-once: an event read earlier can arrive again after newer
    ones. Moved back to it, the cursor would have the next delegation replayed events
    already behind it."""
    context = _context(None)
    first = BaseEvent(
        event_type=ExecutionEventType.LLM_START, author="remote", conversation_id="conv"
    )
    second = BaseEvent(
        event_type=ExecutionEventType.LLM_END, author="remote", conversation_id="conv"
    )
    frames = [RelayMessage(payload=event).model_dump_json() for event in (first, second, first)]

    def stream(*_: Any, **__: Any) -> _SSEStream:
        return _SSEStream(frames, error=httpx.ReadTimeout("slow"))

    with patch("domyn.agents.runner.sse_transport.aconnect_sse", side_effect=stream):
        _ = [event async for event in _sse().execute(DELEGATE, context)]

    assert context.state[RELAY_CURSORS_KEY] == {DELEGATE: second.event_id}


def test_the_cursor_moves_only_to_events_it_has_not_read() -> None:
    context = _context(None)
    seen_before = BaseEvent(event_type=ExecutionEventType.LLM_START, author="remote")
    new = BaseEvent(event_type=ExecutionEventType.LLM_END, author="remote")
    cursor = RelayCursor(context, DELEGATE, read={seen_before.event_id})

    cursor.advance(seen_before)
    assert cursor.value is None
    cursor.advance(new)
    cursor.advance(seen_before)
    assert cursor.value == new.event_id


@pytest.mark.asyncio
async def test_a_websocket_timeout_does_not_move_the_cursor() -> None:
    context = _context("evt-known")
    sent: list[str | None] = []

    def silent(_url: str, **kwargs: Any) -> Any:
        sent.append((kwargs.get("additional_headers") or {}).get("last-event-id"))
        ws = AsyncMock()
        ws.recv = asyncio.Event().wait  # never a frame
        ws.__aenter__ = AsyncMock(return_value=ws)
        ws.__aexit__ = AsyncMock(return_value=False)
        return ws

    transport = WebSocketTransport(ws_url="ws://relay.test", timeout=0.05)
    with patch("websockets.asyncio.client.connect", side_effect=silent):
        events = [event async for event in transport.execute(DELEGATE, context)]

    assert events[-1].error_code == "delegate_timeout"
    assert sent == ["evt-known"]
    assert context.state[RELAY_CURSORS_KEY] == {DELEGATE: "evt-known"}


@pytest.mark.parametrize(
    "stored",
    [None, "not a mapping", {DELEGATE: ""}, {DELEGATE: 3}, {DELEGATE: "évt-1"}],
)
def test_a_missing_or_malformed_cursor_reads_as_none(stored: Any) -> None:
    context = _context(None)
    if stored is not None:
        context.state[RELAY_CURSORS_KEY] = stored

    assert RelayCursor(context, DELEGATE, read=set()).value is None


def test_each_delegated_agent_keeps_its_own_cursor() -> None:
    context = _context(None)
    first = BaseEvent(event_type=ExecutionEventType.LLM_START, author="a")
    second = BaseEvent(event_type=ExecutionEventType.LLM_START, author="b")

    RelayCursor(context, "A", read=set()).advance(first)
    RelayCursor(context, "B", read=set()).advance(second)

    assert RelayCursor(context, "A", read=set()).value == first.event_id
    assert RelayCursor(context, "B", read=set()).value == second.event_id


@pytest.mark.parametrize("event_id", ["évt-1", "a\r\nX-Injected: 1", "a b", "x" * 257])
def test_an_id_that_cannot_be_a_header_keeps_the_previous_cursor(event_id: str) -> None:
    """The cursor is sent as a header on every later connection to the agent: an id
    from the remote that cannot be one would fail all of them, not just this one."""
    context = _context("evt-known")
    odd = BaseEvent(event_type=ExecutionEventType.LLM_START, author="a", event_id=event_id)

    RelayCursor(context, DELEGATE, read=set()).advance(odd)

    assert RelayCursor(context, DELEGATE, read=set()).value == "evt-known"
