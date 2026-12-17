"""Putting summaries back into a request, with the reasoning they carry."""

import re

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    SUMMARY_MARKER,
    SUMMARY_SOURCE_PREFIX,
    _is_summary_source,
    is_summary_message,
)
from domyn.agents.planner_strategy.context_management.compaction.state import (
    CompactionRecord,
    SummarySpan,
)

REASONING_SUMMARY_MARKER = "[My earlier reasoning has been summarized to save context. Summary:]"
"""Opens the summarized reasoning put before an assistant message's own reasoning.
In the first person, as the summary itself is: it is read as the model's own notes."""

REASONING_SUMMARY_END = "[End of the summary of my earlier reasoning. My reasoning continues here.]"
"""Closes it, so the model can tell where the summary stops and its own reasoning
starts, and a later compaction can replace it rather than stack a second one."""

_REASONING_SUMMARY_BLOCK = re.compile(
    re.escape(REASONING_SUMMARY_MARKER) + r".*?" + re.escape(REASONING_SUMMARY_END) + r"\s*",
    re.DOTALL,
)


def absorb_adjacent_summaries(messages: list[LLMMessage], begin: int, end: int) -> tuple[int, int]:
    """``(begin, end)`` widened to take in a summary right before or right after.

    Two summaries are never left next to each other: one written beside another
    takes it in. Once that holds, one step on each side is enough, since the summary
    taken in had no summary beside it either. The boundaries stay clean: a summary
    is a user message whose own span ended and started on clean boundaries. The
    system prompt is never taken.
    """
    first = 1 if messages and messages[0].role == "system" else 0
    if begin - 1 >= first and is_summary_message(messages[begin - 1]):
        begin -= 1
    if end < len(messages) and is_summary_message(messages[end]):
        end += 1
    return begin, end


def with_detached_reasoning(
    messages: list[LLMMessage], begin: int, end: int, record: CompactionRecord
) -> list[LLMMessage]:
    """``messages[begin:end]``, for the summarizer to read, with the reasoning summary
    of each summary among them whose carrier lies outside the span.

    A summary's reasoning summary is put on the first assistant message after it
    (``restore_summaries``). When that message is inside the span the summarizer
    reads it there; when it is not, the summary is absorbed and the new reasoning
    summary takes the carrier's place, so the old one would be lost unless it is
    read here. Given to the summary message, in a copy: what the summarizer reads
    is never sent to the model as it is.
    """
    out: list[LLMMessage] = []
    for index in range(begin, end):
        message = messages[index]
        source = message.source_event_id
        if _is_summary_source(source):
            span = record.summary_by_id(str(source).removeprefix(SUMMARY_SOURCE_PREFIX))
            carrier = next(
                (i for i in range(index + 1, len(messages)) if messages[i].role == "assistant"),
                None,
            )
            if span is not None and span.reasoning and (carrier is None or carrier >= end):
                message = message.model_copy(update={"reasoning_content": span.reasoning})
        out.append(message)
    return out


def _restore_summary(
    messages: list[LLMMessage],
    summary: str,
    event_ids: set[str],
    reasoning: str | None = None,
) -> list[LLMMessage]:
    """``restore_summaries`` for one summary standing for ``event_ids``."""
    span = SummarySpan(text=summary, reasoning=reasoning, event_ids=list(event_ids))
    return restore_summaries(messages, [span])


def restore_summaries(messages: list[LLMMessage], summaries: list[SummarySpan]) -> list[LLMMessage]:
    """Put each summary back where the events it replaced used to be, and the
    summary of their reasoning before the reasoning of the first assistant message
    after it.

    In their place rather than at the front: order is what tells the model what
    came before what, and a summary of the middle parked above the system prompt
    would read as instructions.

    A summary's ``event_ids`` may name an earlier summary message by its source
    (``SUMMARY_SOURCE_PREFIX``): that message goes too, which is how a summary made
    over an earlier one replaces it in the request it is made for. The record
    stores the events instead (``record_summary``).

    The reasoning goes on the first assistant message after the summary, the first
    whose reasoning is still sent: the line of thought it continues. When there is
    none yet (the summary is followed by the request alone), nothing is attached
    now; the record keeps it, and the next rendering puts it on the reply that
    follows. Two summaries with no assistant message between them both give theirs
    to the one that follows, in order: replacing one with the other would lose it.

    Messages carrying no `source_event_id` are always kept. The system prompt is
    the one that matters — it has no originating event, and dropping it would be
    a different failure entirely.
    """
    owner = {event_id: span for span in summaries for event_id in span.event_ids if event_id}
    out: list[LLMMessage] = []
    inserted: set[str] = set()
    pending: list[str] = []
    for message in messages:
        source = message.source_event_id
        span = owner.get(source) if source else None
        if span is not None:
            if span.id not in inserted:
                out.append(_summary_message(span.text, span.id))
                inserted.add(span.id)
                if span.reasoning:
                    pending.append(span.reasoning.strip())
            continue
        if pending and message.role == "assistant":
            message = _with_reasoning_summary(message, "\n\n".join(pending))
            pending = []
        out.append(message)
    return out


def _with_reasoning_summary(message: LLMMessage, reasoning: str) -> LLMMessage:
    """A copy of ``message`` whose reasoning starts with ``reasoning``, marked as a
    summary. One already there is replaced, never stacked: a message that followed
    an earlier summary can follow the next one too."""
    own = _REASONING_SUMMARY_BLOCK.sub("", message.reasoning_content or "", count=1).strip()
    block = f"{REASONING_SUMMARY_MARKER}\n{reasoning.strip()}\n{REASONING_SUMMARY_END}"
    return message.model_copy(update={"reasoning_content": f"{block}\n\n{own}" if own else block})


def _summary_message(summary: str, summary_id: str | None = None) -> LLMMessage:
    """The summary as a message.

    Sent with the `user` role because that is the only role every chat template
    accepts mid-conversation: a `system` message in the middle is dropped or
    rejected by some servers, and putting words in the assistant's mouth invites
    it to treat a reconstruction as something it actually said. The marker makes
    the difference explicit instead of relying on the role to carry it.

    Its source names the summary (``SUMMARY_SOURCE_PREFIX``), so a later compaction
    whose span includes it can absorb it.
    """
    return LLMMessage(
        role="user",
        content=f"{SUMMARY_MARKER}\n{summary}",
        source_event_id=f"{SUMMARY_SOURCE_PREFIX}{summary_id}" if summary_id else None,
    )
