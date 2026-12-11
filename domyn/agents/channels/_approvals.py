"""Approvals and failures in a chat: what every chat channel (Telegram, Slack, WhatsApp)
sends and remembers, apart from how its buttons are drawn.

* An approval request (``TOOL_NEEDS_FEEDBACK``) is sent as the action and its arguments,
  then Approve and Deny buttons. A long argument (over ``INLINE_ARGUMENT_CHARS``, or on
  several lines: a memo) is sent whole before, in messages of its own split to fit the
  chat's limit, and the request names it "(above)": what is approved is read in full.
* ``PendingApprovals`` remembers each request by the token its buttons carry. A button
  answers once, and only from the conversation the request was sent to; a new message
  from that conversation forgets its requests, as the runner closes the waiting call.
* A turn that fails is told once (``FailureNotices``), or the user would wait for an
  answer that never comes.
"""

import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from domyn.agents.core import BaseEvent, ExecutionEventType

INLINE_ARGUMENT_CHARS = 300  # longer, or on several lines, and it gets messages of its own


class Verdict(StrEnum):
    """What a button says, and the start of the data it carries (``approve:<token>``)."""

    APPROVE = "approve"
    DENY = "deny"


def is_long(value: str) -> bool:
    return len(value) > INLINE_ARGUMENT_CHARS or "\n" in value.strip()


def _parameters(request: BaseEvent) -> list[Any]:
    action: Any = request.action
    return list(getattr(action, "parameters", None) or [])


def action_name(request: BaseEvent) -> str:
    return str(getattr(request.action, "name", None) or "this action")


def approval_text(request: BaseEvent, limit: int) -> str:
    """The message asking for an approval: the action, then each argument on its line. A
    long argument is sent whole before it (``long_arguments``), and named here only."""
    lines = [f"Approval needed: {action_name(request)}"]
    for parameter in _parameters(request):
        value = str(parameter.value)
        lines.append(
            f"{parameter.name}: (above)" if is_long(value) else f"{parameter.name}: {value}"
        )
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def long_arguments(request: BaseEvent, limit: int) -> list[str]:
    """Each long argument of an approval request, whole, as the messages that carry it:
    split between paragraphs, or lines, to fit ``limit``, never shortened."""
    messages: list[str] = []
    for parameter in _parameters(request):
        value = str(parameter.value).strip()
        if is_long(value):
            messages += split(f"{parameter.name}:\n{value}", limit)
    return messages


def split(text: str, limit: int) -> list[str]:
    """Pieces of at most ``limit`` characters, cut at a blank line, else at a line break,
    else (one line longer than a message) where the limit falls."""
    pieces: list[str] = []
    while len(text) > limit:
        window = text[:limit]
        cut = window.rfind("\n\n")
        if cut <= 0:
            cut = window.rfind("\n")
        if cut <= 0:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip("\n")
    if text:
        pieces.append(text)
    return pieces


def is_failure(event: BaseEvent) -> bool:
    """The turn failed: an error, or an ``AGENT_END`` carrying one."""
    return event.event_type == ExecutionEventType.ERROR_OCCURRED or (
        event.event_type == ExecutionEventType.AGENT_END and bool(event.error_message)
    )


def failure_text(event: BaseEvent) -> str:
    """What the chat is told when its turn fails. The error's own words, when it has any,
    are a short line: providers' messages name endpoints by their origin only."""
    reason = " ".join((event.error_message or "").split())[:200]
    detail = f" ({reason})" if reason else ""
    return (
        f"Sorry, I could not finish this request{detail}. The model may be busy or slow: "
        "please try again in a moment."
    )


class FailureNotices:
    """The conversations already told that their turn failed: an error comes as several
    events, and the chat is told once per turn."""

    def __init__(self) -> None:
        self._told: set[str] = set()

    def turn_starts(self, conversation_id: str) -> None:
        self._told.discard(conversation_id)

    def first(self, conversation_id: str) -> bool:
        """True the first time a turn of this conversation fails."""
        if conversation_id in self._told:
            return False
        self._told.add(conversation_id)
        return True


@dataclass(frozen=True)
class Answered:
    """A button that answered its request: the conversation, and the ``TOOL_FEEDBACK``."""

    conversation_id: str
    feedback: BaseEvent
    approve: bool


class Refused(StrEnum):
    """Why a button answered nothing; the value is what its user is told."""

    NOT_WAITING = "This request is no longer waiting."
    OTHER_CONVERSATION = "This request belongs to another chat."


class PendingApprovals:
    """The approval requests waiting for a button, by the token their buttons carry."""

    def __init__(self) -> None:
        self._waiting: dict[str, tuple[str, BaseEvent]] = {}

    @staticmethod
    def new_token() -> str:
        return uuid.uuid4().hex[:16]  # a Telegram button's data holds at most 64 bytes

    def wait(self, token: str, conversation_id: str, request: BaseEvent) -> None:
        """Remember a request once its buttons have been sent."""
        self._waiting[token] = (conversation_id, request)

    def answer(self, data: str, conversation_id: str) -> Answered | Refused:
        """What a pressed button (its data, ``approve:<token>``) does, from a conversation."""
        verdict, _, token = data.partition(":")
        waiting = self._waiting.get(token)
        if verdict not in (Verdict.APPROVE, Verdict.DENY) or waiting is None:
            return Refused.NOT_WAITING
        sent_to, request = waiting
        if conversation_id != sent_to:
            return Refused.OTHER_CONVERSATION
        del self._waiting[token]
        approve = verdict == Verdict.APPROVE
        action: Any = request.action  # a FeedbackAction: BaseEvent types it loosely
        feedback = BaseEvent(
            event_type=ExecutionEventType.TOOL_FEEDBACK,
            author="user",
            conversation_id=sent_to,
            action=action.model_copy(update={"approve": approve}),
        )
        return Answered(sent_to, feedback, approve)

    def forget(self, conversation_id: str) -> None:
        """Drop the requests waiting in a conversation."""
        for token in [t for t, (c, _) in self._waiting.items() if c == conversation_id]:
            del self._waiting[token]

    def __len__(self) -> int:
        return len(self._waiting)

    def __contains__(self, token: object) -> bool:
        return token in self._waiting


def outcome(approve: bool) -> str:
    return "Approved." if approve else "Denied."
