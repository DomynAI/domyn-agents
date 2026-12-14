"""Approvals and failures in Slack: the request with its buttons, a button pressed, and
what a thread is told when its turn fails. Slack is replaced by a fake client."""

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("slack_bolt")

from domyn.agents.channels.slack import MAX_MESSAGE_CHARS, SlackChannel
from domyn.agents.core import (
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    FeedbackAction,
    FeedbackParameters,
)

THREAD = "C1:1700000000.000100"


class FakeClient:
    """Stands in for ``AsyncWebClient``: records every call."""

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.ephemeral: list[dict[str, Any]] = []

    async def chat_postMessage(self, **kwargs: Any) -> SimpleNamespace:  # noqa: N802
        self.posted.append(kwargs)
        return SimpleNamespace(data={"ok": True, "ts": f"1700000001.{len(self.posted):06d}"})

    async def chat_update(self, **kwargs: Any) -> None:
        self.updated.append(kwargs)

    async def chat_postEphemeral(self, **kwargs: Any) -> None:  # noqa: N802
        self.ephemeral.append(kwargs)


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def channel(client: FakeClient, monkeypatch: pytest.MonkeyPatch) -> SlackChannel:
    channel = SlackChannel(bot_token="xoxb-test", app_token="xapp-test")
    monkeypatch.setattr(channel, "_client", lambda: client)
    return channel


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


def _value(client: FakeClient, button: int = 0) -> str:
    """The data of a button of the last request posted."""
    blocks = client.posted[-1]["blocks"]
    return str(blocks[1]["elements"][button]["value"])


def _press(client: FakeClient, value: str, thread: str = THREAD) -> dict[str, Any]:
    """The body Slack sends when a button of the last request is pressed."""
    channel_id, _, thread_ts = thread.partition(":")
    posted = client.posted[-1]
    return {
        "user": {"id": "U1"},
        "channel": {"id": channel_id},
        "actions": [{"action_id": "domyn_approve", "value": value}],
        "message": {"ts": "1700000001.000009", "thread_ts": thread_ts, "blocks": posted["blocks"]},
    }


@pytest.mark.asyncio
async def test_the_request_is_posted_in_the_thread_with_two_buttons(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _request())

    [posted] = client.posted
    assert posted["channel"] == "C1"
    assert posted["thread_ts"] == "1700000000.000100"
    section, actions = posted["blocks"]
    assert section["text"]["text"] == (
        "Approval needed: submit_to_committee\nclient: Rossi Arredamenti Srl\namount: 200000"
    )
    assert [b["text"]["text"] for b in actions["elements"]] == ["Approve", "Deny"]
    assert _value(client, 0).startswith("approve:")
    assert _value(client, 1).startswith("deny:")


@pytest.mark.asyncio
async def test_approve_answers_the_request_and_drops_the_buttons(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _request())
    answered = await channel._answer(_press(client, _value(client, 0)), client)

    assert answered is not None
    conversation_id, feedback = answered
    assert conversation_id == THREAD
    assert feedback.event_type == ExecutionEventType.TOOL_FEEDBACK
    assert feedback.action.approve is True
    assert feedback.action.call_id == "call-1"
    [update] = client.updated
    assert update["text"].endswith("Approved.")
    assert [b["type"] for b in update["blocks"]] == ["section"]  # no buttons left


@pytest.mark.asyncio
async def test_deny_answers_with_approve_false(channel: SlackChannel, client: FakeClient) -> None:
    await channel.send_event(THREAD, _request())
    answered = await channel._answer(_press(client, _value(client, 1)), client)

    assert answered is not None
    assert answered[1].action.approve is False
    assert client.updated[-1]["text"].endswith("Denied.")


@pytest.mark.asyncio
async def test_a_button_answers_once(channel: SlackChannel, client: FakeClient) -> None:
    await channel.send_event(THREAD, _request())
    value = _value(client)
    assert await channel._answer(_press(client, value), client) is not None
    assert await channel._answer(_press(client, value), client) is None

    [told] = client.ephemeral
    assert told["user"] == "U1"
    assert told["text"] == "This request is no longer waiting."


@pytest.mark.asyncio
async def test_a_button_from_another_thread_answers_nothing(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _request())
    value = _value(client)
    assert await channel._answer(_press(client, value, thread="C1:999.000"), client) is None

    assert client.ephemeral[-1]["text"] == "This request belongs to another chat."
    assert len(channel._pending) == 1  # still waiting for its own thread


@pytest.mark.asyncio
async def test_a_new_message_in_the_thread_closes_the_request(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _request())
    value = _value(client)
    await channel._on_message(
        {"channel": "C1", "thread_ts": "1700000000.000100", "ts": "2.0", "text": "wait"}
    )

    assert len(channel._pending) == 0
    assert await channel._answer(_press(client, value), client) is None
    assert client.ephemeral[-1]["text"] == "This request is no longer waiting."


@pytest.mark.asyncio
async def test_a_long_argument_is_posted_whole_before_the_buttons(
    channel: SlackChannel, client: FakeClient
) -> None:
    memo = "\n\n".join(f"Paragraph {i}: " + "x" * 900 for i in range(8))
    await channel.send_event(THREAD, _request(memo=memo))

    *pieces, request = client.posted
    assert len(pieces) > 1
    assert all(len(p["text"]) <= MAX_MESSAGE_CHARS for p in pieces)
    assert all("blocks" not in p for p in pieces)
    assert "\n\n".join(p["text"] for p in pieces).removeprefix("memo:\n") == memo
    assert "memo: (above)" in request["blocks"][0]["text"]["text"]


@pytest.mark.asyncio
async def test_an_argument_cannot_mention_the_channel(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _request(note="<!channel> look"))

    [posted] = client.posted
    assert "<!channel>" not in posted["text"]
    assert "&lt;!channel&gt; look" in posted["text"]
    assert posted["mrkdwn"] is False
    # Plain text in a block is shown as written, never parsed.
    assert posted["blocks"][0]["text"]["type"] == "plain_text"


@pytest.mark.asyncio
async def test_a_failed_turn_is_told_once(channel: SlackChannel, client: FakeClient) -> None:
    error = BaseEvent(
        event_type=ExecutionEventType.ERROR_OCCURRED, author="runner", error_message="timeout"
    )
    end = BaseEvent(event_type=ExecutionEventType.AGENT_END, author="A", error_message="timeout")
    await channel.send_event(THREAD, error)
    await channel.send_event(THREAD, end)

    [told] = client.posted
    assert told["text"].startswith("Sorry, I could not finish this request (timeout).")

    await channel._on_message({"channel": "C1", "thread_ts": "1700000000.000100", "text": "again"})
    await channel.send_event(THREAD, error)
    assert len(client.posted) == 2  # a new turn is told again


def _tool(name: str) -> BaseEvent:
    from domyn.agents.core import ToolAction

    return BaseEvent(
        event_type=ExecutionEventType.TOOL_START,
        author="Analyst",
        action=ToolAction(name=name, parameters={}, call_id=name),
    )


@pytest.mark.asyncio
async def test_progress_is_one_message_updated_step_by_step(
    client: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = SlackChannel(
        bot_token="xoxb-test",
        app_token="xapp-test",
        progress={"get_client": "Client record", "read": "Statements"},
    )
    monkeypatch.setattr(channel, "_client", lambda: client)

    await channel.send_event(THREAD, _tool("get_client"))
    await channel.send_event(THREAD, _tool("not_labelled"))
    await channel.send_event(THREAD, _tool("read"))
    await channel.send_event(THREAD, _request())

    status, request = client.posted
    assert status["text"] == "Working on it…\n⏳ Client record"
    assert status["thread_ts"] == "1700000000.000100"
    assert [u["text"] for u in client.updated] == [
        "Working on it…\n✅ Client record\n⏳ Statements",
        "Waiting for your approval.\n✅ Client record\n✅ Statements",
    ]
    assert all(u["ts"] == "1700000001.000001" for u in client.updated)  # the same message
    assert "blocks" in request

    # The approval answered, the turn goes on in the same message, and ends.
    await channel._answer(_press(client, _value(client)), client)
    done = BaseEvent(event_type=ExecutionEventType.RESPONSE, author="A", content=[])
    await channel.send_event(THREAD, done)
    assert client.updated[-1]["text"] == "Done.\n✅ Client record\n✅ Statements"


@pytest.mark.asyncio
async def test_no_progress_without_labels(channel: SlackChannel, client: FakeClient) -> None:
    await channel.send_event(THREAD, _tool("get_client"))
    assert client.posted == []


@pytest.mark.asyncio
async def test_the_end_of_a_turn_without_an_answer_closes_the_status(
    client: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = SlackChannel(bot_token="xoxb-test", app_token="xapp-test", progress={"read": "R"})
    monkeypatch.setattr(channel, "_client", lambda: client)
    await channel.send_event(THREAD, _tool("read"))
    end = BaseEvent(
        event_type=ExecutionEventType.AGENT_END, author="A", metadata={"request_id": "r1"}
    )
    await channel.send_event(THREAD, end)

    assert client.updated[-1]["text"] == "Done.\n✅ R"


@pytest.mark.asyncio
async def test_an_answer_cannot_mention_the_channel_but_keeps_its_formatting(
    channel: SlackChannel, client: FakeClient
) -> None:
    from domyn.agents.core import Part

    answer = BaseEvent(
        event_type=ExecutionEventType.RESPONSE,
        author="A",
        content=[Part(text="*Approved* <!channel> see <http://x.test|here> & `code`")],
    )
    await channel.send_event(THREAD, answer)

    [posted] = client.posted
    assert posted["text"] == (
        "*Approved* &lt;!channel&gt; see &lt;http://x.test|here&gt; &amp; `code`"
    )
    assert "mrkdwn" not in posted  # formatting stays on for the answer
    assert posted["thread_ts"] == "1700000000.000100"


def _with_pattern(request: BaseEvent) -> BaseEvent:
    """The request as the runner sends it for a tool that proposes a pattern."""
    request.metadata.update(
        {"approval_scopes": ["once", "conversation"], "approval_pattern": "$ git *"}
    )
    return request


@pytest.mark.asyncio
async def test_allow_similar_is_a_third_button_when_a_pattern_is_proposed(
    channel: SlackChannel, client: FakeClient
) -> None:
    await channel.send_event(THREAD, _with_pattern(_request()))

    elements = client.posted[-1]["blocks"][1]["elements"]
    assert [e["text"]["text"] for e in elements] == ["Approve", "Allow similar", "Deny"]
    assert [e["action_id"] for e in elements] == ["domyn_approve", "domyn_similar", "domyn_deny"]
    assert "style" not in elements[1]

    answered = await channel._answer(_press(client, _value(client, 1)), client)
    assert answered is not None
    assert answered[1].action.remember_pattern == "$ git *"
    assert client.updated[-1]["text"].endswith("Approved, and allowed in this chat: $ git *")


def test_the_handler_catches_every_approval_button() -> None:
    from domyn.agents.channels.slack import APPROVAL_ACTIONS

    for action_id in ("domyn_approve", "domyn_similar", "domyn_deny"):
        assert APPROVAL_ACTIONS.match(action_id)
