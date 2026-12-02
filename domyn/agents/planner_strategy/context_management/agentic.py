"""The model chooses what to summarize: ``compact_context``.

Offered by ``AgenticCompaction`` (``compaction.py``), which the configuration selects
as its compaction strategy. The model names a stretch of the conversation by the
numbers of its first and its last message, counted by the model itself in its request:
nothing numbers the messages it is shown. The stretch is taken from the conversation
as the model was shown it, widened to whole tool calls and to the summaries beside it,
and summarized by the strategy's ``ConversationSummarizer``, the reasoning included.
A model may count wrong; the tool's answer says which messages it summarized.

Numbers are only how the model and the tool talk: what is recorded is the events the
stretch stands for (``record_summary``), so the record holds whatever the conversation
becomes later.

No agent lists the tool. The tool-use context manager offers it when the agent's
planner has the strategy (``offered_compaction_tools``), ``Agent.get_tool_by_name``
resolves its name, and the runner hands it a ``ContextCompaction`` for the call
through the reserved ``context_compaction`` argument.
"""

# No `from __future__ import annotations`: FunctionTool reads the annotations.
from typing import Any, Self

from pydantic import BaseModel, Field

from domyn.agents.core import BaseAgent, InteractionContext
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_injection import turn_context_messages
from domyn.agents.planner_strategy.context_management.compaction import (
    SUMMARY_SOURCE_PREFIX,
    AgenticCompaction,
    CompactionRecord,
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

# How many characters of a message a description of it quotes.
_QUOTED = 50
# Under the conversation's state: the summaries as the response being run found them,
# per agent, so every call of the response counts the conversation the model counted.
_NUMBERING_KEY = "compaction_numbering"


class CompactionRefusedError(ValueError):
    """The stretch could not be compacted; the message says why, for the model."""


class SpanSelection(BaseModel):
    """The stretch a ``compact_context`` call names, in the conversation it was made in."""

    begin: int
    """Position of the first message replaced."""
    end: int
    """Position after the last message replaced."""
    first_number: int | None = None
    """The number the model counts for the first message replaced; ``None`` when the
    conversation has changed since the model counted (``ShownConversation``)."""
    last_number: int | None = None
    """The same for the last message replaced."""
    event_ids: list[str] = Field(default_factory=list)
    """The sources of the messages replaced: event ids, and an earlier summary's own
    (``SUMMARY_SOURCE_PREFIX``) for one absorbed."""
    notes: list[str] = Field(default_factory=list)
    """How the stretch differs from the one asked for, for the tool's answer."""


def _quoted(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _QUOTED else flat[: _QUOTED - 1] + "…"


def describe_message(message: LLMMessage) -> str:
    """``message`` in a few words, so the model can check it counted the one it meant."""
    if is_summary_message(message):
        return "an earlier summary"
    content = message.content
    if isinstance(content, list):
        content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    text = _quoted(content) if isinstance(content, str) else ""
    if message.role == "tool":
        return f"the result of {message.name or 'a tool'}" + (f" {text!r}" if text else "")
    if message.role == "assistant":
        calls = [call.function.name or "a tool" for call in message.tool_calls or []]
        if calls:
            return f"your call to {', '.join(calls)}"
        return f"your message {text!r}"
    return f"the {message.role}'s message {text!r}"


class ShownConversation(BaseModel):
    """The conversation as the request that made the call showed it, when a call made
    earlier in the same response has summarized part of it since: the numbers the
    model gives count these messages."""

    messages: list[LLMMessage]
    summaries: list[SummarySpan]
    """The summaries in ``messages``; ``summaries_now`` those in the conversation now."""
    summaries_now: list[SummarySpan]


def _sources(message: LLMMessage, summaries: list[SummarySpan]) -> set[str]:
    """The events ``message`` stands for: its own, or a summary's."""
    source = message.source_event_id
    if not source:
        return set()
    for span in summaries:
        if source == f"{SUMMARY_SOURCE_PREFIX}{span.id}":
            return set(span.event_ids)
    return {source}


def _translated(
    view: list[LLMMessage], shown: ShownConversation, begin: int, stop: int
) -> tuple[int, int]:
    """``begin`` and ``stop``, positions in ``shown``, as positions in ``view``: from
    the first message standing for the first one's events to the last standing for the
    last one's."""
    first = _sources(shown.messages[begin], shown.summaries)
    last = _sources(shown.messages[stop - 1], shown.summaries)
    now = [_sources(message, shown.summaries_now) for message in view]
    starts = [i for i, sources in enumerate(now) if sources & first]
    ends = [i for i, sources in enumerate(now) if sources & last]
    if not starts or not ends or ends[-1] < starts[0]:
        raise CompactionRefusedError(
            "The conversation has changed since your request: count its messages again "
            "in your next step."
        )
    return starts[0], ends[-1] + 1


def select_span(
    view: list[LLMMessage],
    first: int,
    last: int,
    *,
    limit: int,
    keep_last_user_messages: int = 1,
    injected: int = 0,
    shown: ShownConversation | None = None,
) -> SpanSelection:
    """The stretch from message number ``first`` to message number ``last``, both
    included.

    Messages are numbered as the model counts them in its request: from 1, every
    message after the system prompt, ``injected`` of them (the turn's recalled
    memory) before the conversation and never part of a stretch. ``view`` is the
    conversation as the model was shown it, unless a call made earlier in the same
    response has summarized part of it since: then the numbers count the messages of
    ``shown``, and the stretch is the same events in ``view``. ``limit`` is the
    position in ``view`` of the message carrying the call, before which the stretch
    must end (the call cannot summarize itself, nor what came after it). Raises
    ``CompactionRefusedError`` with a message for the model.

    Both ends are then widened to clean boundaries — a call with its results, the
    results with their call — and over a summary right before or after, which is
    absorbed.
    """
    counted = shown.messages if shown is not None else view
    offset = 1 if counted and counted[0].role == "system" else 0
    # Where the call is in what the model counted: the conversation after it is the
    # same in both.
    call = len(counted) - (len(view) - limit)

    def number(position: int) -> int:
        return position - offset + 1 + injected

    lowest, highest = injected + 1, number(call - 1)
    if first > last:
        raise CompactionRefusedError(
            f"first={first} comes after last={last}; give the first message of the "
            "stretch, then the last."
        )
    if highest < lowest:
        raise CompactionRefusedError("There is no message before this call to summarize.")
    if first < lowest:
        raise CompactionRefusedError(
            f"There is no message {first} in the conversation: it "
            + (
                f"starts at message {lowest}, as the message{'s' if injected > 1 else ''} "
                f"before {'are' if injected > 1 else 'is'} the recalled memory, which is "
                "not summarized."
                if injected
                else "starts at message 1, the first message after the system prompt."
            )
        )
    if last > highest:
        raise CompactionRefusedError(
            f"The stretch must end before this call: message {highest} ("
            f"{describe_message(counted[call - 1])}) is the last one it can include."
        )
    begin, stop = first - injected - 1 + offset, last - injected + offset
    if shown is not None:
        begin, stop = _translated(view, shown, begin, stop)
        offset = 1 if view and view[0].role == "system" else 0
        # Numbers in what follows are the conversation's now, which the model has
        # not seen: none is given.
        numbered = False
    else:
        numbered = True

    def named(position: int) -> str:
        what = describe_message(view[position])
        return f"Message {number(position)} ({what})" if numbered else what[0].upper() + what[1:]

    notes: list[str] = []
    asked = (begin, stop)
    while begin > offset and not _clean_boundary(view, begin):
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
        raise CompactionRefusedError(f"{named(begin)} is already a summary.")

    kept = {id(message) for message in _last_requests(view, keep_last_user_messages)}
    for position in range(begin, stop):
        if id(view[position]) in kept:
            raise CompactionRefusedError(
                f"{named(position)} is the user's latest request, which is kept as it "
                "is. End the stretch before it."
            )

    event_ids = _exclusive_event_ids(view[begin:stop], keep=[*view[:begin], *view[stop:]])
    if not event_ids:
        raise CompactionRefusedError("Nothing in that stretch can be summarized.")
    return SpanSelection(
        begin=begin,
        end=stop,
        first_number=number(begin) if numbered else None,
        last_number=number(stop - 1) if numbered else None,
        event_ids=event_ids,
        notes=notes,
    )


def _unanswered(messages: list[LLMMessage]) -> set[str]:
    """Call ids that are a call without its result, or a result without its call."""
    calls = {call.id for message in messages for call in (message.tool_calls or []) if call.id}
    results = {
        message.tool_call_id
        for message in messages
        if message.role == "tool" and message.tool_call_id
    }
    return calls ^ results


def _response_of(view: list[LLMMessage], call_id: str | None) -> list[str]:
    """The ids of the calls made with ``call_id``, in the response that made it."""
    if call_id:
        for message in view:
            ids = [call.id for call in message.tool_calls or [] if call.id]
            if call_id in ids:
                return ids
    return []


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

    def _shown(
        self, rendered: list[LLMMessage], record: CompactionRecord, response: list[str]
    ) -> ShownConversation | None:
        """The conversation the model counted, when a call made earlier in the same
        response has summarized part of it since; ``None`` when it is the one now.

        The first call of a response to run keeps the summaries as they were
        (``_NUMBERING_KEY``); every later one of the response counts on those.
        """
        state = self._context.state
        if not response or state is None:
            return None
        kept = state.setdefault(_NUMBERING_KEY, {})
        key = compaction_key(self._agent.name, self._context)
        saved = kept.get(key)
        if not isinstance(saved, dict) or saved.get("response") != response:
            kept[key] = {
                "response": response,
                "summaries": [span.model_dump(mode="json") for span in record.summaries],
            }
            return None
        try:
            summaries = [SummarySpan.model_validate(span) for span in saved["summaries"]]
        except Exception:
            return None
        if [span.id for span in summaries] == [span.id for span in record.summaries]:
            return None
        return ShownConversation(
            messages=restore_summaries(rendered, summaries),
            summaries=summaries,
            summaries_now=record.summaries,
        )

    async def compact(self, first: int, last: int, focus: str = "") -> str:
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
        rendered = await manager.get_context(context=context, agent=agent)
        view = compactor.replay(rendered, state, key)
        record = read_record(state, key)
        # The memory the request carries between the system prompt and the
        # conversation, which the model counts too: recalled once per turn, so this
        # is the block its request had.
        injected = len(await turn_context_messages(agent, context))
        selection = select_span(
            view,
            first,
            last,
            limit=_call_position(view, self._call_id),
            keep_last_user_messages=compactor.policy.keep_last_user_messages,
            injected=injected,
            shown=self._shown(rendered, record, _response_of(view, self._call_id)),
        )
        new = SummarySpan(text="", event_ids=selection.event_ids, origin=SummaryOrigin.MODEL)
        if _unanswered(restore_summaries(view, [new])) - _unanswered(view):
            raise CompactionRefusedError(
                "That stretch cannot be cut without separating a tool call from its "
                "result. Start or end it at another message."
            )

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
        count = f"{selection.end - selection.begin} messages"
        if selection.first_number is not None:
            count = f"messages {selection.first_number} to {selection.last_number} ({count})"
        return (
            f"Summarized {count}, from {describe_message(view[selection.begin])} to "
            f"{describe_message(view[selection.end - 1])}, into one{notes}. "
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
    first: int,
    last: int,
    focus: str = "",
    context_compaction: ContextCompaction | None = None,
) -> str:
    """Summarize a stretch of this conversation you no longer need word for word, to free context.

    Name the stretch by the numbers of its first and its last message, both part of
    it. Count the messages of this conversation from 1, starting with the first one
    after the system prompt: every user message, every message of yours (one with
    several tool calls counts once) and every tool result (one per call), in order.
    The stretch is widened to whole tool calls with their results. A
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
        first: Number of the first message of the stretch.
        last: Number of the last message of the stretch.
        focus: What the summary must keep, if anything in particular: names, paths, values or decisions you will still need.
    """
    if context_compaction is None:
        raise CompactionRefusedError("This agent cannot compact its context.")
    return await context_compaction.compact(first, last, focus)


COMPACT_CONTEXT = FunctionTool(  # type: ignore[no-untyped-call]
    func=compact_context, concurrency_key="context"
)
