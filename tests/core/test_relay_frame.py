"""parse_relay_message / parse_relay_frame: the one reader of relay frames, enveloped or bare."""

import json

import pytest

from domyn.agents import BaseEvent, ExecutionEventType, Part
from domyn.agents.core import RelayMessage, parse_relay_frame, parse_relay_message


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


def test_a_message_keeps_the_envelope_s_run_config_and_meta():
    event = _event()
    frame = RelayMessage(
        meta={"traceparent": "00-a-b-01"}, payload=event, run_config={"push_token": "t"}
    ).model_dump_json(exclude_none=True)

    message = parse_relay_message(frame)

    assert message is not None
    assert message.payload == event
    assert message.run_config == {"push_token": "t"}
    assert message.meta == {"traceparent": "00-a-b-01"}


def test_a_bare_event_is_a_message_with_no_run_config():
    event = _event()

    message = parse_relay_message(event.model_dump_json())

    assert message is not None
    assert message.payload == event
    assert message.run_config is None


def test_a_run_config_inside_a_bare_event_is_not_read_as_one():
    # The run_config travels beside the event, never inside it: a key of that name
    # in the event's own JSON is not a run_config.
    data = _event().model_dump(mode="json") | {"run_config": {"push_token": "t"}}

    message = parse_relay_message(json.dumps(data))

    assert message is not None
    assert message.run_config is None


@pytest.mark.parametrize("frame", ["", "not json", '{"no": "event"}'])
def test_a_frame_that_carries_no_event_is_no_message(frame):
    assert parse_relay_message(frame) is None
