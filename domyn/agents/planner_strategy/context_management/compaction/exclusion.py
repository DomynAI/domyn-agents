"""Messages no request can carry: left out, with a note in their place."""

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.messages import _is_request


def _with_exclusion_notes(messages: list[LLMMessage], excluded: dict[str, int]) -> list[LLMMessage]:
    """``messages`` with each one in ``excluded`` replaced by a line saying it was not sent."""
    out: list[LLMMessage] = []
    for message in messages:
        tokens = excluded.get(message.source_event_id or "")
        if tokens is None:
            out.append(message)
            continue
        text = (
            f"[A message was here, about {tokens:,} tokens long. It did not fit "
            "the model's context window, so it was not sent: only this note is left of it.]"
        )
        out.append(message.model_copy(update={"content": text}))
    return out


REQUEST_TOO_LONG = "RequestTooLong"
"""``error_code`` of a turn ended because its request does not fit the window: it was
excluded from the conversation (``Compactor.exclude``)."""

CONVERSATION_TOO_LONG = "ConversationTooLong"
"""``error_code`` of a turn ended because the conversation no longer fits the window
and cannot be shortened further."""


def current_request_id(
    messages: list[LLMMessage], own_requests: set[str] | None = None
) -> str | None:
    """The event id of the last request in ``messages``, the one the turn answers. With
    ``own_requests``, only a request from one of those events: a sub-agent's report
    reaches a caller without STOP as a user message too."""
    requests = [
        m
        for m in messages
        if _is_request(m) and (own_requests is None or m.source_event_id in own_requests)
    ]
    return requests[-1].source_event_id if requests else None
