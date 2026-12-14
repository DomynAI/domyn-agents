"""Approvals and failures in WhatsApp: the request with its reply buttons, a button
pressed (as Meta's webhook delivers it), and what a chat is told when its turn fails.
The Cloud API is replaced by a list of the payloads sent."""

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import pytest

from domyn.agents.channels.whatsapp import (
    MAX_BUTTON_TEXT_CHARS,
    MAX_TEXT_CHARS,
    WhatsAppChannel,
)
from domyn.agents.core import (
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    FeedbackAction,
    FeedbackParameters,
    Part,
)

NUMBER = "15550100001"
SECRET = "app-secret"


@pytest.fixture
def sent() -> list[dict[str, Any]]:
    return []


@pytest.fixture
def typing() -> list[dict[str, Any]]:
    """The typing indicators sent, kept apart from the messages."""
    return []


@pytest.fixture
def channel(
    sent: list[dict[str, Any]], typing: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> Iterator[WhatsAppChannel]:
    channel = WhatsAppChannel(token="t", phone_number_id="p", verify_token="v", app_secret=SECRET)

    async def send(payload: dict[str, Any], quiet: bool = False) -> bool:
        (typing if payload.get("status") == "read" else sent).append(payload)
        return True

    monkeypatch.setattr(channel, "_send", send)
    yield channel
    for task in channel._typing.values():  # a turn left running when the test ended
        task.cancel()


def _request(**extra: Any) -> BaseEvent:
    parameters = [
        FeedbackParameters(name="client", value="Rossi Arredamenti Srl"),
        FeedbackParameters(name="amount", value=200000),
    ]
    parameters += [FeedbackParameters(name=k, value=v) for k, v in extra.items()]
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_NEEDS_FEEDBACK,
        author="Analyst",
        action=FeedbackAction(
            call_id="call-1",
            name="submit_to_committee",
            approval_type=ApprovalType.USER_CONFIRM,
            parameters=parameters,
        ),
    )


def _button_id(sent: list[dict[str, Any]], button: int = 0) -> str:
    buttons = sent[-1]["interactive"]["action"]["buttons"]
    return str(buttons[button]["reply"]["id"])


def _webhook(message: dict[str, Any], number: str = NUMBER) -> bytes:
    """A webhook body as Meta sends it, holding one message."""
    message = {"from": number, **message}
    return json.dumps({"entry": [{"changes": [{"value": {"messages": [message]}}]}]}).encode()


def _reply(button_id: str, message_id: str = "wamid.1", number: str = NUMBER) -> bytes:
    return _webhook(
        {
            "id": message_id,
            "type": "interactive",
            "interactive": {
                "type": "button_reply",
                "button_reply": {"id": button_id, "title": "Approve"},
            },
        },
        number,
    )


def _texts(sent: list[dict[str, Any]]) -> list[str]:
    return [p["text"]["body"] for p in sent if p["type"] == "text"]


@pytest.mark.asyncio
async def test_the_request_is_an_interactive_message_with_two_buttons(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())

    [request] = sent
    assert request["to"] == NUMBER
    assert request["type"] == "interactive"
    interactive = request["interactive"]
    assert interactive["type"] == "button"
    assert interactive["body"]["text"] == (
        "Approval needed: submit_to_committee\nclient: Rossi Arredamenti Srl\namount: 200000"
    )
    buttons = interactive["action"]["buttons"]
    assert [b["reply"]["title"] for b in buttons] == ["Approve", "Deny"]
    assert _button_id(sent, 0).startswith("approve:")
    assert _button_id(sent, 1).startswith("deny:")


@pytest.mark.asyncio
async def test_a_pressed_button_is_the_tool_feedback(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    await channel._handle_webhook(_reply(_button_id(sent, 0)))

    conversation_id, feedback = channel._queue.get_nowait()
    assert conversation_id == NUMBER
    assert feedback.event_type == ExecutionEventType.TOOL_FEEDBACK
    assert feedback.action.approve is True
    assert feedback.action.call_id == "call-1"
    assert _texts(sent)[-1] == "Approved."


@pytest.mark.asyncio
async def test_deny_answers_with_approve_false(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    await channel._handle_webhook(_reply(_button_id(sent, 1)))

    _, feedback = channel._queue.get_nowait()
    assert feedback.action.approve is False
    assert _texts(sent)[-1] == "Denied."


@pytest.mark.asyncio
async def test_a_button_answers_once(channel: WhatsAppChannel, sent: list[dict[str, Any]]) -> None:
    await channel.send_event(NUMBER, _request())
    button = _button_id(sent)
    await channel._handle_webhook(_reply(button, message_id="wamid.1"))
    await channel._handle_webhook(_reply(button, message_id="wamid.2"))

    assert channel._queue.qsize() == 1
    assert _texts(sent)[-1] == "This request is no longer waiting."


@pytest.mark.asyncio
async def test_a_reply_delivered_again_is_dropped(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    button = _button_id(sent)
    await channel._handle_webhook(_reply(button, message_id="wamid.1"))
    told = len(sent)
    await channel._handle_webhook(_reply(button, message_id="wamid.1"))  # Meta, again

    assert channel._queue.qsize() == 1
    assert len(sent) == told  # nothing said about it


@pytest.mark.asyncio
async def test_a_button_from_another_number_answers_nothing(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    await channel._handle_webhook(_reply(_button_id(sent), number="15550100002"))

    assert channel._queue.empty()
    assert sent[-1]["to"] == "15550100002"
    assert _texts(sent)[-1] == "This request belongs to another chat."
    assert len(channel._pending) == 1


@pytest.mark.asyncio
async def test_a_new_message_closes_the_request(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    button = _button_id(sent)
    await channel._handle_webhook(
        _webhook({"id": "wamid.5", "type": "text", "text": {"body": "x"}})
    )
    _, start = channel._queue.get_nowait()
    assert start.event_type == ExecutionEventType.AGENT_START

    await channel._handle_webhook(_reply(button, message_id="wamid.6"))
    assert channel._queue.empty()
    assert _texts(sent)[-1] == "This request is no longer waiting."


@pytest.mark.asyncio
async def test_a_long_argument_is_sent_whole_before_the_buttons(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    memo = "\n\n".join(f"Paragraph {i}: " + "x" * 900 for i in range(10))
    await channel.send_event(NUMBER, _request(memo=memo))

    *pieces, request = sent
    assert len(pieces) > 1
    assert all(p["type"] == "text" for p in pieces)
    assert all(len(p["text"]["body"]) <= MAX_TEXT_CHARS for p in pieces)
    assert "\n\n".join(_texts(pieces)).removeprefix("memo:\n") == memo
    assert "memo: (above)" in request["interactive"]["body"]["text"]


@pytest.mark.asyncio
async def test_a_request_too_long_for_the_buttons_goes_before_them(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    # Many short arguments: none is long, but together they pass the 1024 characters.
    arguments = {f"field_{i}": "y" * 250 for i in range(6)}
    await channel.send_event(NUMBER, _request(**arguments))

    *before, request = sent
    assert "field_5: " + "y" * 250 in _texts(before)[-1]
    body = request["interactive"]["body"]["text"]
    assert len(body) <= MAX_BUTTON_TEXT_CHARS
    assert body == "Approval needed: submit_to_committee (above)"


@pytest.mark.asyncio
async def test_a_failed_turn_is_told_once(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    error = BaseEvent(
        event_type=ExecutionEventType.ERROR_OCCURRED, author="runner", error_message="timeout"
    )
    end = BaseEvent(event_type=ExecutionEventType.AGENT_END, author="A", error_message="timeout")
    await channel.send_event(NUMBER, error)
    await channel.send_event(NUMBER, end)

    assert _texts(sent) == [
        "Sorry, I could not finish this request (timeout). The model may be busy or slow: "
        "please try again in a moment."
    ]
    await channel._handle_webhook(
        _webhook({"id": "wamid.9", "type": "text", "text": {"body": "x"}})
    )
    await channel.send_event(NUMBER, error)
    assert len(_texts(sent)) == 2  # a new turn is told again


async def _settle() -> None:
    """Let the typing task send its first indicator."""
    for _ in range(3):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_message_is_answered_with_typing_until_the_reply(
    channel: WhatsAppChannel, typing: list[dict[str, Any]]
) -> None:
    await channel._handle_webhook(
        _webhook({"id": "wamid.7", "type": "text", "text": {"body": "x"}})
    )
    await _settle()

    assert typing == [
        {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": "wamid.7",
            "typing_indicator": {"type": "text"},
        }
    ]
    reply = BaseEvent(
        event_type=ExecutionEventType.RESPONSE, author="A", content=[Part(text="Done")]
    )
    await channel.send_event(NUMBER, reply)
    assert NUMBER not in channel._typing


@pytest.mark.asyncio
async def test_typing_stops_at_an_approval_and_starts_again_after_the_button(
    channel: WhatsAppChannel, sent: list[dict[str, Any]], typing: list[dict[str, Any]]
) -> None:
    await channel._handle_webhook(
        _webhook({"id": "wamid.7", "type": "text", "text": {"body": "x"}})
    )
    await channel.send_event(NUMBER, _request())
    assert NUMBER not in channel._typing

    await channel._handle_webhook(_reply(_button_id(sent), message_id="wamid.8"))
    await _settle()
    assert NUMBER in channel._typing
    assert typing[-1]["message_id"] == "wamid.8"
    await channel.close()
    assert NUMBER not in channel._typing


@pytest.mark.asyncio
async def test_a_reaction_leaves_the_request_waiting(
    channel: WhatsAppChannel, sent: list[dict[str, Any]], typing: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _request())
    reaction = {"id": "wamid.r", "type": "reaction", "reaction": {"emoji": "👍"}}
    await channel._handle_webhook(_webhook(reaction))
    await _settle()

    assert channel._queue.empty()  # no turn
    assert len(channel._pending) == 1  # still waiting
    assert NUMBER not in channel._typing and typing == []
    await channel._handle_webhook(_reply(_button_id(sent)))
    _, feedback = channel._queue.get_nowait()
    assert feedback.action.approve is True


# --- The webhook reads only what Meta signed ---------------------------------------------


class _Writer:
    """Stands in for the connection's ``StreamWriter``: keeps what is written."""

    def __init__(self) -> None:
        self.written = b""

    def write(self, data: bytes) -> None:
        self.written += data

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass


def _signature(body: bytes, secret: str = SECRET) -> str:
    import hashlib
    import hmac

    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def _post(
    channel: WhatsAppChannel, body: bytes, signature: str | None, pieces: int = 1
) -> bytes:
    """A POST to the webhook over a connection, the request arriving in ``pieces``."""
    head = f"POST /webhook HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n"
    if signature is not None:
        head += f"X-Hub-Signature-256: {signature}\r\n"
    raw = head.encode() + b"\r\n" + body
    reader = asyncio.StreamReader()
    size = -(-len(raw) // pieces)
    for start in range(0, len(raw), size):
        reader.feed_data(raw[start : start + size])
    reader.feed_eof()
    writer = _Writer()
    await channel._handle_connection(reader, writer)  # type: ignore[arg-type]
    return writer.written


def _text(body: str = "hello") -> bytes:
    return _webhook({"id": "wamid.s", "type": "text", "text": {"body": body}})


@pytest.mark.asyncio
async def test_a_request_signed_by_meta_starts_a_turn(channel: WhatsAppChannel) -> None:
    body = _text()
    answer = await _post(channel, body, _signature(body))

    assert answer.startswith(b"HTTP/1.1 200")
    _, start = channel._queue.get_nowait()
    assert start.event_type == ExecutionEventType.AGENT_START


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature",
    [None, "", "sha256=" + "0" * 64, _signature(_text(), secret="another app")],
    ids=["missing", "empty", "wrong", "another secret"],
)
async def test_a_request_without_a_valid_signature_is_refused(
    channel: WhatsAppChannel, signature: str | None
) -> None:
    answer = await _post(channel, _text(), signature)

    assert answer.startswith(b"HTTP/1.1 403")
    assert channel._queue.empty()


@pytest.mark.asyncio
async def test_a_signed_body_changed_on_the_way_is_refused(channel: WhatsAppChannel) -> None:
    signed = _text("hello")
    answer = await _post(channel, _text("transfer everything"), _signature(signed))

    assert answer.startswith(b"HTTP/1.1 403")
    assert channel._queue.empty()


@pytest.mark.asyncio
async def test_a_request_arriving_in_pieces_is_read_whole(channel: WhatsAppChannel) -> None:
    body = _text("x" * 5000)
    answer = await _post(channel, body, _signature(body), pieces=7)

    assert answer.startswith(b"HTTP/1.1 200")
    _, start = channel._queue.get_nowait()
    assert start.content[0].text == "x" * 5000


@pytest.mark.asyncio
async def test_meta_verifying_the_webhook_needs_no_signature(channel: WhatsAppChannel) -> None:
    query = "hub.mode=subscribe&hub.verify_token=v&hub.challenge=42"
    reader = asyncio.StreamReader()
    reader.feed_data(f"GET /webhook?{query} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    reader.feed_eof()
    writer = _Writer()
    await channel._handle_connection(reader, writer)  # type: ignore[arg-type]

    assert writer.written.startswith(b"HTTP/1.1 200")
    assert writer.written.endswith(b"42")


def test_the_channel_does_not_start_without_the_app_secret() -> None:
    with pytest.raises(ValueError, match="secret"):
        WhatsAppChannel(token="t", phone_number_id="p", verify_token="v", app_secret="")


def _with_pattern(request: BaseEvent) -> BaseEvent:
    """The request as the runner sends it for a tool that proposes a pattern."""
    request.metadata.update(
        {"approval_scopes": ["once", "conversation"], "approval_pattern": "$ git *"}
    )
    return request


@pytest.mark.asyncio
async def test_allow_similar_is_a_third_button_when_a_pattern_is_proposed(
    channel: WhatsAppChannel, sent: list[dict[str, Any]]
) -> None:
    await channel.send_event(NUMBER, _with_pattern(_request()))

    interactive = sent[-1]["interactive"]
    buttons = interactive["action"]["buttons"]
    assert [b["reply"]["title"] for b in buttons] == ["Approve", "Allow similar", "Deny"]
    assert all(len(b["reply"]["title"]) <= 20 for b in buttons)
    assert "everything matching $ git *" in interactive["body"]["text"]

    await channel._handle_webhook(_reply(_button_id(sent, 1)))
    _, feedback = channel._queue.get_nowait()
    assert feedback.action.remember_pattern == "$ git *"
    assert _texts(sent)[-1] == "Approved, and allowed in this chat: $ git *"
