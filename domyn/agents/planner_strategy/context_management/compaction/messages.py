"""What a message is to compaction: a summary, a tool result, a request, and
where a span of them may start and end."""

from domyn.agents.llm.base import LLMMessage

SUMMARY_SOURCE_PREFIX = "summary:"
"""Starts the ``source_event_id`` of a summary message, followed by the summary's id.

A summary has no event of its own, but a later compaction has to be able to name it:
a span that includes it absorbs it, and the summary's id is how the record finds the
events it stands for (``Ledger.add_summary``)."""


SUMMARY_MARKER = (
    "[The earlier conversation has been summarized to save context. "
    "This summary replaces it; it was written automatically, not by the user.]"
)
"""Prefix identifying an injected summary.

So the model, and anyone reading a request, can tell a reconstruction from
something that was actually said: it says what happened, why, and, since the
message has the `user` role, that the user did not write it. It carries no logic — a later summarization
folds an earlier summary into the new one on purpose, since the new one is meant
to subsume it, and the record keeps a single summary rather than a chain.
"""


def is_summary_source(source: str | None) -> bool:
    """Whether ``source``, a message's ``source_event_id``, names a summary."""
    return bool(source) and str(source).startswith(SUMMARY_SOURCE_PREFIX)


def is_summary_message(message: LLMMessage) -> bool:
    """Whether ``message`` is a summary standing in for earlier messages. One without an
    id has no source event: a real message starting with the marker is not one."""
    if is_summary_source(message.source_event_id):
        return True
    content = message.content
    return (
        message.role == "user"
        and message.source_event_id is None
        and isinstance(content, str)
        and content.startswith(SUMMARY_MARKER)
    )


def is_tool_result(message: LLMMessage) -> bool:
    return message.role == "tool" or message.tool_call_id is not None


def carries_tool_calls(message: LLMMessage) -> bool:
    return bool(message.tool_calls)


def clean_boundary(sequence: list[LLMMessage], index: int) -> bool:
    """Whether a cut at `index` separates nothing that must stay together.

    One rule, and it is the only hard one the wire protocol imposes: an assistant
    message carrying `tool_calls` must be followed by the `tool` results for every
    one of them. Providers do not degrade on a violation, they reject the request.

    So a boundary is clean when it does not fall immediately after a message that
    made calls, and does not fall immediately before a result.
    """
    if index > 0 and carries_tool_calls(sequence[index - 1]):
        return False
    return not (index < len(sequence) and is_tool_result(sequence[index]))


def last_requests(messages: list[LLMMessage], count: int) -> list[LLMMessage]:
    """The last `count` user messages that are requests: not a tool result, not
    a summary standing in for older history."""
    if count <= 0:
        return []
    return [message for message in messages if is_request(message)][-count:]


def is_request(message: LLMMessage) -> bool:
    """A user message that asks something: not a tool result, not a summary."""
    return (
        message.role == "user" and not is_tool_result(message) and not is_summary_message(message)
    )


def exclusive_event_ids(middle: list[LLMMessage], *, keep: list[LLMMessage]) -> list[str]:
    """Event ids present in the middle and nowhere else.

    One event can render into several messages, and a cut can land between them.
    Dropping such an event by id would take a message out of the protected head
    or tail with it — and if that message is half of a tool-call pair, the request
    becomes malformed. Excluding shared events costs a little compression and
    removes the failure entirely.
    """
    kept = {message.source_event_id for message in keep if message.source_event_id}
    seen: list[str] = []
    for message in middle:
        source = message.source_event_id
        if source and source not in kept and source not in seen:
            seen.append(source)
    return seen
