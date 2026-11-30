"""The model chooses what to summarize: ``compact_context``.

Offered by ``AgenticCompaction`` (``compaction.py``), which the configuration selects
as its compaction strategy. The model names a stretch of the conversation by text
copied from its first and its last message; the stretch is found in the conversation
as the model was shown it, widened to whole tool calls and to the summaries beside it,
and summarized by the strategy's ``ConversationSummarizer``, the reasoning included.

Positions are only how the model and the tool talk: what is recorded is the events the
stretch stands for (``record_summary``), so the record holds whatever the conversation
becomes later, and text repeated in a later message is never taken for the stretch.

No agent lists the tool. The tool-use context manager offers it when the agent's
planner has the strategy (``offered_compaction_tools``), ``Agent.get_tool_by_name``
resolves its name, and the runner hands it a ``ContextCompaction`` for the call
through the reserved ``context_compaction`` argument.
"""

# No `from __future__ import annotations`: FunctionTool reads the annotations.
import json
from typing import Any, Self

from pydantic import BaseModel, Field

from domyn.agents.core import BaseAgent, InteractionContext
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction import (
    AgenticCompaction,
    Compactor,
    SummaryOrigin,
    SummarySpan,
    _clean_boundary,
    _exclusive_event_ids,
    _last_requests,
    absorb_adjacent_summaries,
    compaction_key,
    is_summary_message,
    read_record,
    record_summary,
    restore_summaries,
    with_detached_reasoning,
)
from domyn.agents.tools.function_tool import FunctionTool

# How much of a message an error shows around a match, on either side.
_AROUND = 60
# How many candidates an error lists at most.
_MAX_CANDIDATES = 5


class CompactionRefusedError(ValueError):
    """The stretch could not be compacted; the message says why, for the model."""


class SpanSelection(BaseModel):
    """The stretch a ``compact_context`` call names, in the conversation it was made in."""

    begin: int
    """Position of the first message replaced."""
    end: int
    """Position after the last message replaced."""
    event_ids: list[str] = Field(default_factory=list)
    """The sources of the messages replaced: event ids, and an earlier summary's own
    (``SUMMARY_SOURCE_PREFIX``) for one absorbed."""
    notes: list[str] = Field(default_factory=list)
    """How the stretch differs from the one asked for, for the tool's answer."""


def _flat(text: str) -> str:
    """Runs of whitespace as one space: a model quotes whitespace loosely."""
    return " ".join(text.split())


def searchable_text(message: LLMMessage) -> str:
    """The text of ``message`` a pattern is matched against: what the model is shown of
    it, its calls written out as the tool's name and each argument's value (a value
    with quotes or line breaks is shown escaped inside the call's JSON, and a model
    quotes it as it reads). Never the reasoning, which the model is not shown as text."""
    parts: list[str] = []
    content = message.content
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        parts.extend(str(part.get("text") or "") for part in content if isinstance(part, dict))
    for call in message.tool_calls or []:
        parts.append(call.function.name or "")
        arguments: Any = call.function.arguments
        try:
            decoded = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            parts.extend(
                value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                for value in decoded.values()
            )
        parts.append(arguments if isinstance(arguments, str) else json.dumps(arguments))
    return _flat(" ".join(parts))


def _snippet(text: str, pattern: str) -> str:
    at = text.find(pattern)
    start = max(0, at - _AROUND)
    end = min(len(text), at + len(pattern) + _AROUND)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


def _describe(view: list[LLMMessage], indices: list[int], pattern: str) -> str:
    shown = [
        f"- a {view[i].role} message: {_snippet(searchable_text(view[i]), pattern)!r}"
        for i in indices[:_MAX_CANDIDATES]
    ]
    more = len(indices) - len(shown)
    if more:
        shown.append(f"- and {more} more")
    return "\n".join(shown)


def _matches(view: list[LLMMessage], pattern: str, start: int, stop: int) -> list[int]:
    return [i for i in range(start, stop) if pattern in searchable_text(view[i])]


def select_span(
    view: list[LLMMessage],
    start: str,
    end: str,
    *,
    limit: int,
    keep_last_user_messages: int = 1,
) -> SpanSelection:
    """The stretch from the message holding ``start`` to the one holding ``end``.

    ``view`` is the conversation as the model was shown it; ``limit`` the position of
    the message carrying the call, before which the stretch must end (the call cannot
    summarize itself, nor what came after it). Raises ``CompactionRefusedError`` with a
    message for the model.

    ``start`` must be in one message only, ``end`` in one message only from there on:
    a short end that also occurs earlier is still one. Both ends are then widened to
    clean boundaries — a call with its results, the results with their call — and
    over a summary right before or after, which is absorbed.
    """
    first = 1 if view and view[0].role == "system" else 0
    start_text, end_text = _flat(start), _flat(end)
    if not start_text or not end_text:
        raise CompactionRefusedError("Both start and end must be text copied from a message.")

    starts = _matches(view, start_text, first, limit)
    if not starts:
        raise CompactionRefusedError(
            f"No message before this call contains start={start!r}. Copy a few words "
            "exactly as they appear in the first message of the stretch."
        )
    if len(starts) > 1:
        raise CompactionRefusedError(
            f"start={start!r} is in {len(starts)} messages; give more of the text, so it "
            f"is in one only:\n{_describe(view, starts, start_text)}"
        )
    begin = starts[0]
    ends = _matches(view, end_text, begin, limit)
    if not ends:
        raise CompactionRefusedError(
            f"No message from the start of the stretch up to this call contains end={end!r}."
            " Copy a few words exactly as they appear in the last message of the stretch."
        )
    if len(ends) > 1:
        raise CompactionRefusedError(
            f"end={end!r} is in {len(ends)} messages from the start on; give more of the "
            f"text, so it is in one only:\n{_describe(view, ends, end_text)}"
        )
    stop = ends[0] + 1

    notes: list[str] = []
    asked = (begin, stop)
    while begin > first and not _clean_boundary(view, begin):
        begin -= 1
    while stop < limit and not _clean_boundary(view, stop):
        stop += 1
    if not _clean_boundary(view, stop):
        raise CompactionRefusedError(
            "The stretch would end inside the tool calls this call was made with. "
            "End it at an earlier message."
        )
    if (begin, stop) != asked:
        notes.append("widened to whole tool calls, each with its results")

    if any(is_summary_message(message) for message in view[begin:stop]):
        notes.append("the earlier summary inside it is folded into the new one")
    before = (begin, stop)
    begin, stop = absorb_adjacent_summaries(view, begin, min(stop, limit))
    # Never past the call: what is there was not in the conversation the model saw.
    stop = min(stop, limit)
    if (begin, stop) != before:
        notes.append("widened to take in the summary next to it, folded into the new one")

    if stop - begin == 1 and is_summary_message(view[begin]):
        raise CompactionRefusedError("That message is already a summary.")

    kept = {id(message) for message in _last_requests(view, keep_last_user_messages)}
    if any(id(message) in kept for message in view[begin:stop]):
        raise CompactionRefusedError(
            "The stretch includes the user's latest request, which is kept as it is. "
            "End the stretch before it."
        )

    event_ids = _exclusive_event_ids(view[begin:stop], keep=[*view[:begin], *view[stop:]])
    if not event_ids:
        raise CompactionRefusedError("Nothing in that stretch can be summarized.")
    return SpanSelection(begin=begin, end=stop, event_ids=event_ids, notes=notes)


def _unanswered(messages: list[LLMMessage]) -> set[str]:
    """Call ids that are a call without its result, or a result without its call."""
    calls = {call.id for message in messages for call in (message.tool_calls or []) if call.id}
    results = {
        message.tool_call_id
        for message in messages
        if message.role == "tool" and message.tool_call_id
    }
    return calls ^ results


def _call_position(view: list[LLMMessage], call_id: str | None) -> int:
    """Position of the assistant message carrying ``call_id``; the end without one."""
    if call_id:
        for index, message in enumerate(view):
            if any(call.id == call_id for call in message.tool_calls or []):
                return index
    return len(view)


class ContextCompaction:
    """What ``compact_context`` acts on: the calling agent, the context of its turn and
    the call being run. Made by the runner for each call (``context_compaction_for``).

    Never copied. A function tool deep-copies its arguments on every call, and a copy
    would record the summary in a copy of the conversation's state.
    """

    def __init__(self, agent: BaseAgent, context: InteractionContext, call_id: str | None):
        self._agent = agent
        self._context = context
        self._call_id = call_id

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    async def compact(self, start: str, end: str, focus: str = "") -> str:
        agent, context = self._agent, self._context
        planner = getattr(agent, "planner", None)
        manager = getattr(planner, "context_manager", None)
        compactor = getattr(planner, "compactor", None)
        if (
            manager is None
            or not isinstance(compactor, Compactor)
            or not isinstance(compactor.strategy, AgenticCompaction)
        ):
            raise CompactionRefusedError("This agent cannot compact its context.")
        strategy = compactor.strategy
        state = context.state
        key = compaction_key(agent.name, context)

        # The conversation as the model was shown it: rendered from the events, with
        # what has already been compacted put back.
        view = compactor.replay(await manager.get_context(context=context, agent=agent), state, key)
        selection = select_span(
            view,
            start,
            end,
            limit=_call_position(view, self._call_id),
            keep_last_user_messages=compactor.policy.keep_last_user_messages,
        )
        new = SummarySpan(text="", event_ids=selection.event_ids, origin=SummaryOrigin.MODEL)
        if _unanswered(restore_summaries(view, [new])) - _unanswered(view):
            raise CompactionRefusedError(
                "That stretch cannot be cut without separating a tool call from its "
                "result. Start or end it at another message."
            )

        record = read_record(state, key)
        provider = strategy.llm_provider or getattr(agent, "llm_provider", None)
        carry = isinstance(
            getattr(getattr(agent, "llm_provider", None), "reasoning_key_in_use", None), str
        )
        try:
            summary = await strategy.summarizer.summarize(
                with_detached_reasoning(view, selection.begin, selection.end, record),
                llm_provider=provider,
                carry_reasoning=carry,
                focus=focus,
            )
        except Exception as exc:
            get_logger().warning(f"compact_context: summarization failed: {type(exc).__name__}")
            get_logger().debug(f"compact_context: summarization failure detail: {exc}")
            raise CompactionRefusedError(
                f"Nothing was compacted: the summary could not be written ({type(exc).__name__})."
            ) from exc

        new = new.model_copy(update={"text": summary.text, "reasoning": summary.reasoning})
        before = compactor.tokens_after(view)
        dropped = before - compactor.tokens_after(restore_summaries(view, [new]))
        generation = record.generation
        record_summary(
            state,
            key,
            summary.text,
            selection.event_ids,
            summary.reasoning,
            origin=SummaryOrigin.MODEL,
            summary_id=new.id,
        )
        saved = dropped + compactor.carry_count(state, key, generation, dropped)
        get_logger().info(
            f"compact_context for {agent.name}: {selection.end - selection.begin} messages "
            f"summarized, about {saved} tokens saved"
        )
        notes = "".join(f"; {note}" for note in selection.notes)
        return (
            f"Summarized {selection.end - selection.begin} messages into one{notes}. "
            f"About {max(saved, 0):,} tokens saved. The summary is in place of the "
            "stretch from your next step on."
        )


def context_compaction_for(
    agent: BaseAgent, context: InteractionContext, call_id: str | None
) -> ContextCompaction | None:
    """What the runner hands ``compact_context`` for a call, ``None`` for an agent whose
    planner does not offer it."""
    if not offered_compaction_tools(agent):
        return None
    return ContextCompaction(agent, context, call_id)


def offered_compaction_tools(agent: BaseAgent) -> list[FunctionTool]:
    """The tools the compaction strategy of ``agent``'s planner offers its model."""
    compactor = getattr(getattr(agent, "planner", None), "compactor", None)
    if not isinstance(compactor, Compactor) or not compactor.active:
        return []
    return [tool for tool in compactor.strategy.model_tools() if isinstance(tool, FunctionTool)]


def with_usage_notice(messages: list[LLMMessage], notice: str) -> list[LLMMessage]:
    """``messages`` ending with ``notice``: in the last message when it is the user's
    text, so that two user messages are never sent in a row, else as a message of its
    own. The list is changed in place and returned; a message changed is a copy."""
    last = messages[-1] if messages else None
    if last is not None and last.role == "user" and isinstance(last.content, str):
        messages[-1] = last.model_copy(update={"content": f"{last.content}\n\n{notice}"})
    elif last is not None and last.role == "user" and isinstance(last.content, list):
        messages[-1] = last.model_copy(
            update={"content": [*last.content, {"type": "text", "text": notice}]}
        )
    else:
        messages.append(LLMMessage(role="user", content=notice))
    return messages


async def compact_context(
    start: str,
    end: str,
    focus: str = "",
    context_compaction: ContextCompaction | None = None,
) -> str:
    """Summarize a stretch of this conversation you no longer need word for word, to free context.

    Name the stretch by text copied exactly from its first message (start) and from
    its last (end): a few distinctive words of what a message says, of a tool's
    output, or of a call you made (the tool's name or an argument). Both messages are
    part of the stretch. start must be in one message only; end in one message only
    from start on. The stretch is widened to whole tool calls with their results. A
    separate model writes the summary, which takes the stretch's place from your next
    step on: the original messages are no longer shown. The user's latest request is
    never summarized. Use it on stretches whose details you have already used: long
    tool outputs, finished sub-tasks, abandoned attempts.

    Do not overuse it: every call costs a model request, loses detail you may need
    later, and makes everything after the stretch be processed again. Call it when
    the context is filling up or a long stretch is clearly no longer needed, not as
    routine. Never use it on a short stretch, such as a few short messages: its
    summary is barely shorter than the text and saves almost nothing. Prefer one call
    on a long stretch to several on short ones.

    Args:
        start: Text from the first message of the stretch, copied exactly.
        end: Text from the last message of the stretch, copied exactly.
        focus: What the summary must keep, if anything in particular: names, paths, values or decisions you will still need.
    """
    if context_compaction is None:
        raise CompactionRefusedError("This agent cannot compact its context.")
    return await context_compaction.compact(start, end, focus)


COMPACT_CONTEXT = FunctionTool(  # type: ignore[no-untyped-call]
    func=compact_context, concurrency_key="context"
)
