"""WebSocketTransport reads the frames of the platform relay, which come in a RelayMessage.

QT-1006: a ``type: delegate`` member on the platform relay dropped every reply as
unparseable and ended with ``delegate_timeout``, because it read only bare events.
"""

from collections.abc import Callable

import pytest
from websockets.asyncio.server import serve

from domyn.agents import BaseEvent, ExecutionEventType, Part
from domyn.agents.core import InteractionContext, RelayMessage
from domyn.agents.runner.websocket_transport import WebSocketTransport

TURN = "turn-1"


def _context() -> InteractionContext:
    user_input = BaseEvent(
        event_type=ExecutionEventType.USER_INPUT,
        author="user",
        content=[Part(text="multiply 48271 by 3517")],
        turn_id=TURN,
    )
    return InteractionContext(
        conversation_id="conv-1",
        user_id="user",
        agent_input=user_input,
        interaction_id="int-1",
        turn_id=TURN,
    )


def _response(text: str, *, partial: bool = False, turn_id: str = TURN) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.RESPONSE,
        author="remote",
        content=[Part(text=text)],
        is_partial=partial,
        turn_id=turn_id,
    )


def _envelope(event: BaseEvent) -> str:
    """A frame as the platform relay sends it."""
    return RelayMessage(meta={"channel-id": "calc"}, payload=event).model_dump_json()


def _sent_back(sent: str) -> str:
    """What the caller sent, replayed to it by the relay's log."""
    return _envelope(BaseEvent.model_validate_json(sent))


def _bare(event: BaseEvent) -> str:
    """A frame as a dev relay (mock_relay.py) forwards it."""
    return event.model_dump_json()


class _Relay:
    """Answers the first message it receives with the frames `script` makes of it."""

    def __init__(self, script: Callable[[str], list[str]]):
        self.script = script

    async def handler(self, ws):
        async for raw in ws:
            for frame in self.script(raw):
                await ws.send(frame)


async def _events(script: Callable[[str], list[str]]) -> list[BaseEvent]:
    relay = _Relay(script)
    async with serve(relay.handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        transport = WebSocketTransport(ws_url=f"ws://127.0.0.1:{port}", timeout=2)
        return [e async for e in transport.execute("Calculator", _context())]


def _texts(events: list[BaseEvent]) -> list[str]:
    return [e.content[0].text for e in events if e.content]


@pytest.mark.asyncio
async def test_a_reply_in_an_envelope_reaches_the_caller():
    events = await _events(lambda _: [_envelope(_response("169769107"))])

    assert [e.event_type for e in events] == [ExecutionEventType.RESPONSE]
    assert events[0].error_code is None
    assert events[0].author == "Calculator"
    assert _texts(events) == ["169769107"]


@pytest.mark.asyncio
async def test_envelopes_and_bare_events_are_both_read():
    events = await _events(
        lambda _: [
            _envelope(_response("169", partial=True)),
            _bare(_response("769", partial=True)),
            _envelope(_response("169769107")),
        ]
    )

    assert _texts(events) == ["169", "769", "169769107"]
    assert all(e.error_code is None for e in events)


@pytest.mark.asyncio
async def test_its_own_event_sent_back_in_an_envelope_is_dropped():
    events = await _events(lambda sent: [_sent_back(sent), _envelope(_response("169769107"))])

    assert [e.event_type for e in events] == [ExecutionEventType.RESPONSE]


@pytest.mark.asyncio
async def test_an_envelope_from_another_turn_is_dropped():
    events = await _events(
        lambda _: [
            _envelope(_response("from the last turn", turn_id="turn-0")),
            _envelope(_response("169769107")),
        ]
    )

    assert _texts(events) == ["169769107"]


@pytest.mark.asyncio
async def test_a_frame_that_is_no_event_is_skipped():
    events = await _events(
        lambda _: [
            "not json",
            '{"meta": {}, "payload": {"no": "event"}}',
            _envelope(_response("169769107")),
        ]
    )

    assert _texts(events) == ["169769107"]
