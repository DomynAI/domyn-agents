"""parse_relay_frame: the one reader of relay frames, enveloped or bare."""

import pytest

from domyn.agents import BaseEvent, ExecutionEventType, Part
from domyn.agents.core import RelayMessage, parse_relay_frame


def _event() -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.RESPONSE,
        author="remote",
        content=[Part(text="169769107")],
        turn_id="turn-1",
    )


def test_an_envelope_gives_its_payload():
    event = _event()
    frame = RelayMessage(meta={"channel-id": "calc"}, payload=event).model_dump_json()

    assert parse_relay_frame(frame) == event


def test_an_envelope_with_a_run_config_gives_its_payload():
    event = _event()
    frame = RelayMessage(payload=event, run_config={"user_id": "u"}).model_dump_json(
        exclude_none=True
    )

    assert parse_relay_frame(frame) == event


def test_a_bare_event_is_read_as_it_is():
    event = _event()

    assert parse_relay_frame(event.model_dump_json()) == event


def test_bytes_are_read_like_text():
    event = _event()
    frame = RelayMessage(payload=event).model_dump_json().encode()

    assert parse_relay_frame(frame) == event


@pytest.mark.parametrize(
    "frame",
    ["", "not json", "[]", '{"no": "event"}', '{"meta": {}, "payload": {"no": "event"}}'],
)
def test_a_frame_that_carries_no_event_is_none(frame):
    assert parse_relay_frame(frame) is None
