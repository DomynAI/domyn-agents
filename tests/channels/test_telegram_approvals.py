"""TelegramChannel approvals: a waiting call becomes a message with buttons, a button its answer."""

import asyncio
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

pytest.importorskip("telegram")

from domyn.agents.adapters import DomynAgentAdapter
from domyn.agents.agents import Agent
from domyn.agents.channels.telegram import TelegramChannel, approval_text
from domyn.agents.core import (
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    FeedbackAction,
    FeedbackParameters,
)
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.planner_strategy import ToolUsePlannerStrategy
from domyn.agents.server import AgentServer
from domyn.agents.tools import DelegateTool

CHAT = 4242


class FakeBot:
    """Stands in for ``telegram.Bot``: records what is sent, serves queued updates."""

    sent: ClassVar[list[dict[str, Any]]] = []
    answered: ClassVar[list[dict[str, Any]]] = []
    edited: ClassVar[list[dict[str, Any]]] = []
    actions: ClassVar[list[dict[str, Any]]] = []
    updates: ClassVar[asyncio.Queue[list[Any]]]

    def __init__(self, token: str) -> None:
        pass

    async def send_message(self, **kwargs: Any) -> SimpleNamespace:
        FakeBot.sent.append(kwargs)
        return SimpleNamespace(message_id=len(FakeBot.sent))

    async def answer_callback_query(self, **kwargs: Any) -> None:
        FakeBot.answered.append(kwargs)

    async def edit_message_text(self, **kwargs: Any) -> None:
        FakeBot.edited.append(kwargs)

    async def send_chat_action(self, **kwargs: Any) -> None:
        FakeBot.actions.append(kwargs)

    async def get_updates(self, **kwargs: Any) -> list[Any]:
        return await FakeBot.updates.get()


@pytest.fixture(autouse=True)
def fake_bot(monkeypatch: pytest.MonkeyPatch) -> type[FakeBot]:
    import telegram

    FakeBot.sent, FakeBot.answered, FakeBot.edited, FakeBot.actions = [], [], [], []
    FakeBot.updates = asyncio.Queue()
    monkeypatch.setattr(telegram, "Bot", FakeBot)
    return FakeBot


def _request(approval: ApprovalType = ApprovalType.USER_CONFIRM) -> BaseEvent:
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_NEEDS_FEEDBACK,
        author="Analyst",
        action=FeedbackAction(
            call_id="call-1",
            name="submit_to_committee",
            approval_type=approval,
            parameters=[
                FeedbackParameters(name="client", value="Rossi Arredamenti Srl"),
                FeedbackParameters(name="amount", value=200000),
            ],
        ),
    )


def _press(data: str, chat: int = CHAT, update_id: int = 1) -> SimpleNamespace:
    message = SimpleNamespace(chat_id=chat, message_id=7, text="Approval needed: x")
    query = SimpleNamespace(id=f"q{update_id}", data=data, message=message)
    return SimpleNamespace(update_id=update_id, callback_query=query, message=None)


def _token() -> str:
    markup = FakeBot.sent[-1]["reply_markup"]
    return markup.inline_keyboard[0][0].callback_data.partition(":")[2]


async def _next(channel: TelegramChannel, updates: list[Any]) -> Any:
    FakeBot.updates.put_nowait(updates)
    stream = channel.receive()
    try:
        conversation_id, message = await asyncio.wait_for(stream.__anext__(), 1.0)
        return conversation_id, message.payload
    finally:
        await channel.close()
        FakeBot.updates.put_nowait([])
        await stream.aclose()


def test_the_request_names_the_action_and_its_arguments() -> None:
    text = approval_text(_request())
    assert text.splitlines() == [
        "Approval needed: submit_to_committee",
        "client: Rossi Arredamenti Srl",
        "amount: 200000",
    ]


@pytest.mark.asyncio
async def test_a_waiting_call_is_sent_with_two_buttons() -> None:
    channel = TelegramChannel(token="TOKEN")

    await channel.send_event_priority(str(CHAT), _request())

    [sent] = FakeBot.sent
    assert sent["chat_id"] == CHAT
    buttons = sent["reply_markup"].inline_keyboard[0]
    assert [b.text for b in buttons] == ["Approve", "Deny"]
    assert buttons[0].callback_data.startswith("approve:")
    assert len(buttons[0].callback_data.encode()) <= 64


@pytest.mark.asyncio
@pytest.mark.parametrize(("button", "approve"), [("approve", True), ("deny", False)])
async def test_a_button_is_the_answer(button: str, approve: bool) -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event_priority(str(CHAT), _request())

    conversation_id, event = await _next(channel, [_press(f"{button}:{_token()}")])

    assert conversation_id == str(CHAT)
    assert event.event_type == ExecutionEventType.TOOL_FEEDBACK
    assert event.action.call_id == "call-1"
    assert event.action.approve is approve
    assert FakeBot.answered[-1]["text"] == ("Approved" if approve else "Denied")
    assert FakeBot.edited[-1]["text"].endswith("Approved." if approve else "Denied.")


@pytest.mark.asyncio
async def test_a_button_answers_once() -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event_priority(str(CHAT), _request())
    token = _token()

    await _next(channel, [_press(f"approve:{token}")])
    channel._stop.clear()  # the same channel, polled again
    FakeBot.updates.put_nowait([_press(f"approve:{token}", update_id=2)])
    stream = channel.receive()
    pending = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0.05)

    assert not pending.done()
    assert FakeBot.answered[-1]["text"] == "This request is no longer waiting."
    await channel.close()
    FakeBot.updates.put_nowait([])
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, 1.0)


@pytest.mark.asyncio
async def test_another_chat_cannot_answer() -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event_priority(str(CHAT), _request())
    token = _token()
    FakeBot.updates.put_nowait([_press(f"approve:{token}", chat=999)])
    stream = channel.receive()
    pending = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0.05)

    assert not pending.done()
    assert FakeBot.answered[-1]["text"] == "This request belongs to another chat."
    assert token in channel._pending  # still waiting for its own chat
    await channel.close()
    FakeBot.updates.put_nowait([])
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, 1.0)


@pytest.mark.asyncio
async def test_a_new_message_closes_the_waiting_request() -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event_priority(str(CHAT), _request())
    text = SimpleNamespace(
        chat_id=CHAT, caption=None, text="actually, wait", photo=None, voice=None,
        audio=None, document=None,
    )  # fmt: skip

    _, event = await _next(
        channel, [SimpleNamespace(update_id=1, callback_query=None, message=text)]
    )

    assert event.event_type == ExecutionEventType.AGENT_START
    assert len(channel._pending) == 0


# --- With AgentServer and the runner: asked in the chat, approved with a button ----------


class _SubmitThenAnswer(BaseLLMProvider):
    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        if any(getattr(m, "role", None) == "tool" for m in messages):
            return LLMResponse(content="Submitted.", generated_tokens=1, execution_time=0.0)
        return LLMResponse(
            content="",
            generated_tokens=1,
            execution_time=0.0,
            tool_calls=[
                {
                    "id": "tc-1",
                    "type": "function",
                    "function": {"name": "submit", "arguments": '{"client": "Rossi"}'},
                }
            ],
        )

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)


async def _wait(condition: Any) -> None:
    for _ in range(100):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


@pytest.mark.asyncio
async def test_an_approval_round_trip_through_the_chat() -> None:
    submitted: list[str] = []
    tool = DelegateTool(
        tool_name="submit",
        tool_description="Submit to the committee.",
        tool_parameters={"client": {"type": "string"}},
        required_params=["client"],
        approval_type=ApprovalType.USER_CONFIRM,
        wrapped=lambda client: submitted.append(client) or "submitted",
    )
    agent = Agent(
        name="Analyst",
        description="test",
        instruction="Submit.",
        llm_provider=_SubmitThenAnswer(model_name="mock"),
        planner=ToolUsePlannerStrategy(),
        tools=[tool],
    )
    channel = TelegramChannel(token="TOKEN")
    server = AgentServer(channel=channel, adapter=DomynAgentAdapter(root=agent))
    task = asyncio.create_task(server.serve())
    hello = SimpleNamespace(
        chat_id=CHAT, caption=None, text="submit Rossi", photo=None, voice=None,
        audio=None, document=None,
    )  # fmt: skip
    FakeBot.updates.put_nowait([SimpleNamespace(update_id=1, callback_query=None, message=hello)])

    await _wait(lambda: any("reply_markup" in m for m in FakeBot.sent))
    assert submitted == []
    FakeBot.updates.put_nowait([_press(f"approve:{_token()}", update_id=2)])
    await _wait(lambda: any(m.get("text") == "Submitted." for m in FakeBot.sent))

    assert submitted == ["Rossi"]
    await channel.close()
    FakeBot.updates.put_nowait([])
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


# --- Typing, failures and the token in the logs ---------------------------------------


def _hello(text: str = "hello", update_id: int = 1) -> SimpleNamespace:
    message = SimpleNamespace(
        chat_id=CHAT, caption=None, text=text, photo=None, voice=None, audio=None,
        document=None,
    )  # fmt: skip
    return SimpleNamespace(update_id=update_id, callback_query=None, message=message)


@pytest.mark.asyncio
async def test_the_chat_shows_typing_until_the_answer() -> None:
    channel = TelegramChannel(token="TOKEN")
    FakeBot.updates.put_nowait([_hello()])
    stream = channel.receive()
    await asyncio.wait_for(stream.__anext__(), 1.0)
    await asyncio.sleep(0.05)

    assert FakeBot.actions == [{"chat_id": CHAT, "action": "typing"}]
    task = channel._typing[str(CHAT)]
    answer = BaseEvent(event_type=ExecutionEventType.RESPONSE, author="A", content=[])
    await channel.send_event(str(CHAT), answer)
    await asyncio.sleep(0)
    assert task.cancelled() or task.done()
    assert str(CHAT) not in channel._typing

    await channel.close()
    FakeBot.updates.put_nowait([])
    await stream.aclose()


@pytest.mark.asyncio
async def test_a_failed_turn_is_told_once() -> None:
    channel = TelegramChannel(token="TOKEN")
    error = BaseEvent(event_type=ExecutionEventType.ERROR_OCCURRED, author="A", error_message="")
    end = BaseEvent(
        event_type=ExecutionEventType.AGENT_END,
        author="A",
        error_code="ReadTimeout",
        error_message="timed out",
        metadata={"request_id": "r"},
    )

    await channel.send_event(str(CHAT), error)
    await channel.send_event_priority(str(CHAT), end)

    [told] = FakeBot.sent
    assert told["text"].startswith("Sorry, I could not finish this request.")
    # The next turn is told again if it fails too.
    channel._turn_starts(str(CHAT))
    await channel.send_event_priority(str(CHAT), end)
    assert "(timed out)" in FakeBot.sent[-1]["text"]
    await channel.close()


def test_the_token_stays_out_of_the_http_logs(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    TelegramChannel(token="123:SECRET")
    url = "https://api.telegram.org/bot123:SECRET/getUpdates"
    with caplog.at_level(logging.INFO, logger="httpx"):
        logging.getLogger("httpx").info('HTTP Request: %s %s "%s"', "POST", url, "HTTP/1.1 200 OK")

    assert "SECRET" not in caplog.text
    assert "bot<token>/getUpdates" in caplog.text


# --- Progress: one status message, edited as the steps go ---------------------------------

LABELS = {"get_client": "Client record", "read_statements": "Statements", "Reviewer": "Review"}


def _tool(name: str) -> BaseEvent:
    from domyn.agents.core import ToolAction

    return BaseEvent(
        event_type=ExecutionEventType.TOOL_START,
        author="Analyst",
        action=ToolAction(name=name, parameters={}),
    )


def _agent(name: str) -> BaseEvent:
    return BaseEvent(event_type=ExecutionEventType.AGENT_START, author=name)


@pytest.mark.asyncio
async def test_progress_is_one_message_edited_step_by_step() -> None:
    channel = TelegramChannel(token="TOKEN", progress=LABELS)
    chat = str(CHAT)

    await channel.send_event(chat, _tool("get_client"))
    await channel.send_event(chat, _tool("compute_ratios"))  # no label: not shown
    await channel.send_event(chat, _tool("read_statements"))
    await channel.send_event(chat, _agent("Reviewer"))
    await channel.send_event(chat, BaseEvent(event_type=ExecutionEventType.RESPONSE, author="A"))

    [status] = FakeBot.sent  # one message, the RESPONSE had no text to send
    assert status["text"] == "Working on it…\n⏳ Client record"
    assert [e["text"] for e in FakeBot.edited] == [
        "Working on it…\n✅ Client record\n⏳ Statements",
        "Working on it…\n✅ Client record\n✅ Statements\n⏳ Review",
        "Done.\n✅ Client record\n✅ Statements\n✅ Review",
    ]
    assert {e["message_id"] for e in FakeBot.edited} == {1}


@pytest.mark.asyncio
async def test_progress_waits_for_the_approval_then_goes_on() -> None:
    channel = TelegramChannel(token="TOKEN", progress=LABELS)
    chat = str(CHAT)
    await channel.send_event(chat, _tool("get_client"))

    await channel.send_event_priority(chat, _request())
    assert FakeBot.edited[-1]["text"] == "Waiting for your approval.\n✅ Client record"

    channel._turn_starts(chat, resumes=True)  # the button was pressed
    await channel.send_event(chat, BaseEvent(event_type=ExecutionEventType.RESPONSE, author="A"))
    assert FakeBot.edited[-1]["text"] == "Done.\n✅ Client record"
    assert FakeBot.edited[-1]["message_id"] == 1
    await channel.close()


@pytest.mark.asyncio
async def test_progress_says_where_it_stopped() -> None:
    channel = TelegramChannel(token="TOKEN", progress=LABELS)
    chat = str(CHAT)
    await channel.send_event(chat, _tool("get_client"))
    await channel.send_event(chat, _tool("read_statements"))

    error = BaseEvent(event_type=ExecutionEventType.ERROR_OCCURRED, author="A", error_message="")
    await channel.send_event(chat, error)

    assert FakeBot.edited[-1]["text"] == "Stopped.\n✅ Client record\n❌ Statements"


@pytest.mark.asyncio
async def test_the_end_of_a_turn_without_an_answer_closes_the_status() -> None:
    channel = TelegramChannel(token="TOKEN", progress=LABELS)
    chat = str(CHAT)
    await channel.send_event(chat, _tool("get_client"))

    end = BaseEvent(
        event_type=ExecutionEventType.AGENT_END, author="A", metadata={"request_id": "r1"}
    )
    await channel.send_event(chat, end)
    assert FakeBot.edited[-1]["text"] == "Done.\n✅ Client record"


@pytest.mark.asyncio
async def test_no_progress_without_labels() -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event(str(CHAT), _tool("get_client"))
    assert FakeBot.sent == []


def test_a_long_argument_is_sent_whole_before_the_buttons() -> None:
    from domyn.agents.channels.telegram import MAX_MESSAGE_CHARS, long_arguments

    paragraphs = [f"Paragraph {i}: " + "x" * 900 for i in range(10)]
    memo = "\n\n".join(paragraphs)
    request = _request()
    request.action.parameters.append(FeedbackParameters(name="memo", value=memo))

    pieces = long_arguments(request)
    assert len(pieces) > 1
    assert all(len(p) <= MAX_MESSAGE_CHARS for p in pieces)
    assert pieces[0].startswith("memo:\n")
    assert "\n\n".join(pieces).removeprefix("memo:\n") == memo  # nothing lost
    assert "memo: (above)" in approval_text(request)
    assert "client: Rossi Arredamenti Srl" in approval_text(request)


@pytest.mark.asyncio
async def test_the_buttons_come_after_the_long_argument() -> None:
    channel = TelegramChannel(token="TOKEN")
    request = _request()
    request.action.parameters.append(FeedbackParameters(name="memo", value="Line 1\nLine 2"))

    await channel.send_event_priority(str(CHAT), request)

    assert [("reply_markup" in m) for m in FakeBot.sent] == [False, True]
    assert FakeBot.sent[0]["text"] == "memo:\nLine 1\nLine 2"


def _with_pattern(request: BaseEvent) -> BaseEvent:
    """The request as the runner sends it for a tool that proposes a pattern."""
    request.metadata.update(
        {"approval_scopes": ["once", "conversation"], "approval_pattern": "$ git *"}
    )
    return request


@pytest.mark.asyncio
async def test_allow_similar_is_a_third_button_when_a_pattern_is_proposed() -> None:
    channel = TelegramChannel(token="TOKEN")
    await channel.send_event_priority(str(CHAT), _with_pattern(_request()))

    row = FakeBot.sent[-1]["reply_markup"].inline_keyboard[0]
    assert [b.text for b in row] == ["Approve", "Allow similar", "Deny"]
    token = row[1].callback_data.partition(":")[2]

    _, feedback = await _next(channel, [_press(f"similar:{token}")])
    assert feedback.action.remember_scope == "conversation"
    assert feedback.action.remember_pattern == "$ git *"
    assert FakeBot.edited[-1]["text"].endswith("Approved, and allowed in this chat: $ git *")
    await channel.close()
