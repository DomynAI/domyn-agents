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
from itertools import pairwise
from typing import Any, Self

from pydantic import BaseModel, Field

from domyn.agents.core import BaseAgent, InteractionContext
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_injection import (
    insert_turn_context,
    turn_context_messages,
)
from domyn.agents.planner_strategy.context_management.budget import (
    CONTEXT_USAGE_METADATA_KEY,
    ContextUsage,
    TokenEstimator,
)
from domyn.agents.planner_strategy.context_management.compaction import (
    SUMMARY_SOURCE_PREFIX,
    AgenticCompaction,
    CompactionRecord,
    Compactor,
    SummaryOrigin,
    SummarySpan,
    ToolResultPruner,
    _clean_boundary,
    _exclusive_event_ids,
    _last_requests,
    absorb_adjacent_summaries,
    add_to_record,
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
    """How the stretch was widened from the one asked for, for the tool's answer."""
    warnings: list[str] = Field(default_factory=list)
    """What was asked for and left out, and why: the stretch named messages it cannot
    include (past the call, before the conversation, the latest request) and was cut
    to the part that can be summarized rather than refused."""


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


class _Numbering(BaseModel):
    """How positions in a conversation map to the numbers the model counts them by:
    from 1, after the system prompt, the ``injected`` messages of the recalled memory
    first."""

    offset: int
    """1 when the conversation starts with the system prompt, which is not counted."""
    injected: int = 0
    numbered: bool = True
    """``False`` for a conversation the model has not seen as it is now: its messages
    are named without a number, which would not be the one the model counted."""

    @classmethod
    def of(cls, messages: list[LLMMessage], injected: int, numbered: bool = True) -> Self:
        offset = 1 if messages and messages[0].role == "system" else 0
        return cls(offset=offset, injected=injected, numbered=numbered)

    @property
    def lowest(self) -> int:
        """The number of the first message a stretch can include."""
        return self.injected + 1

    def number(self, position: int) -> int:
        return position - self.offset + 1 + self.injected

    def position(self, number: int) -> int:
        return number - self.injected - 1 + self.offset

    def named(self, view: list[LLMMessage], position: int) -> str:
        """The message at ``position``, for a sentence of its own."""
        what = describe_message(view[position])
        if self.numbered:
            return f"Message {self.number(position)} ({what})"
        return what[0].upper() + what[1:]

    def starts_at(self) -> str:
        """Where the messages a stretch can include start, and why."""
        if self.injected:
            plural = self.injected > 1
            return (
                f"starts at message {self.lowest}, as the message{'s' if plural else ''} "
                f"before {'are' if plural else 'is'} the recalled memory, which is "
                "not summarized"
            )
        return "starts at message 1, the first message after the system prompt"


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
    must end (the call cannot summarize itself, nor what came after it).

    A stretch reaching past what can be summarized is cut rather than refused, with a
    warning for the model in ``SpanSelection.warnings``: an end after the call ends
    before it, a start before the conversation starts with it, and over the latest
    request (``keep_last_user_messages``) the longest part on one side of it is taken.
    Raises ``CompactionRefusedError``, with a message for the model, only when nothing
    is left to summarize or the numbers cannot be read as a stretch.

    Both ends are then widened to clean boundaries — a call with its results, the
    results with their call — and over a summary right before or after, which is
    absorbed.
    """
    counted = shown.messages if shown is not None else view
    numbering = _Numbering.of(counted, injected)
    # Where the call is in what the model counted: the conversation after it is the
    # same in both.
    call = len(counted) - (len(view) - limit)
    first, last, warnings = _clamped(first, last, counted, call, numbering)
    begin, stop = numbering.position(first), numbering.position(last) + 1
    if shown is not None:
        begin, stop = _translated(view, shown, begin, stop)
        # Positions from here on are the conversation's now, which the model has not
        # seen: no number is given.
        numbering = _Numbering.of(view, injected, numbered=False)

    kept = {id(message) for message in _last_requests(view, keep_last_user_messages)}
    begin, stop = _around_kept(view, begin, stop, kept, numbering, warnings)
    begin, stop, notes = _widened(view, begin, stop, limit=limit, offset=numbering.offset)

    if stop - begin == 1 and is_summary_message(view[begin]):
        raise CompactionRefusedError(f"{numbering.named(view, begin)} is already a summary.")
    # Widening never crosses a request: this only holds what `_around_kept` settled.
    for position in range(begin, stop):
        if id(view[position]) in kept:
            raise CompactionRefusedError(
                f"{numbering.named(view, position)} is the user's latest request, which "
                "is kept as it is. End the stretch before it."
            )

    event_ids = _exclusive_event_ids(view[begin:stop], keep=[*view[:begin], *view[stop:]])
    if not event_ids:
        raise CompactionRefusedError("Nothing in that stretch can be summarized.")
    return SpanSelection(
        begin=begin,
        end=stop,
        first_number=numbering.number(begin) if numbering.numbered else None,
        last_number=numbering.number(stop - 1) if numbering.numbered else None,
        event_ids=event_ids,
        notes=notes,
        warnings=warnings,
    )


def _clamped(
    first: int, last: int, counted: list[LLMMessage], call: int, numbering: _Numbering
) -> tuple[int, int, list[str]]:
    """``first`` and ``last`` within the messages a stretch can include, those before
    the call at position ``call`` of ``counted``, with a warning for each end moved.
    Raises ``CompactionRefusedError`` when no message of the stretch is among them."""
    lowest, highest = numbering.lowest, numbering.number(call - 1)
    if first > last:
        raise CompactionRefusedError(
            f"first={first} comes after last={last}; give the first message of the "
            "stretch, then the last."
        )
    if highest < lowest:
        raise CompactionRefusedError("There is no message before this call to summarize.")
    if last < lowest:
        raise CompactionRefusedError(
            f"There is no message {last} in the conversation: it {numbering.starts_at()}."
        )
    last_one = f"message {highest} ({describe_message(counted[call - 1])})"
    if first > highest:
        raise CompactionRefusedError(
            f"The stretch must end before this call: {last_one} is the last one it can "
            f"include, and message {first} comes after it."
        )
    warnings: list[str] = []
    if first < lowest:
        warnings.append(
            f"there is no message {first}: the conversation {numbering.starts_at()}, so "
            "the stretch starts there"
        )
        first = lowest
    if last > highest:
        warnings.append(
            f"message {last} is not before this call, so the stretch ends at {last_one}"
        )
        last = highest
    return first, last, warnings


def _widened(
    view: list[LLMMessage], begin: int, stop: int, *, limit: int, offset: int
) -> tuple[int, int, list[str]]:
    """``begin`` and ``stop`` widened to clean boundaries and over a summary beside
    them, never to the system prompt (before ``offset``) nor past the call (``limit``),
    with a note for each widening."""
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
    return begin, stop, notes


def _around_kept(
    view: list[LLMMessage],
    begin: int,
    stop: int,
    kept: set[int],
    numbering: _Numbering,
    warnings: list[str],
) -> tuple[int, int]:
    """``begin`` and ``stop`` cut to the longest part of the stretch on one side of the
    requests kept as they are (``kept``, by ``id``), with a warning saying so. Raises
    ``CompactionRefusedError`` when the stretch is nothing but kept requests."""
    inside = [position for position in range(begin, stop) if id(view[position]) in kept]
    if not inside:
        return begin, stop
    edges = [begin - 1, *inside, stop]
    parts = [(a + 1, b) for a, b in pairwise(edges) if b > a + 1]
    if len(inside) == 1:
        what = f"{numbering.named(view, inside[0])} is the user's latest request"
    else:
        what = f"the stretch holds {len(inside)} of the user's latest requests"
    if not parts:
        raise CompactionRefusedError(
            f"{what}, which {'is' if len(inside) == 1 else 'are'} kept as "
            f"{'it is' if len(inside) == 1 else 'they are'}. Name a stretch before or "
            "after it."
        )
    part = max(parts, key=lambda span: span[1] - span[0])
    if part[1] <= inside[0]:
        side = "the part before it"
    elif part[0] > inside[-1]:
        side = "the part after it"
    else:
        side = "the part between two of them"
    others = "; the rest stays as it was" if len(parts) > 1 else ""
    warnings.append(
        f"{what[0].lower() + what[1:]}, which is kept as it is, so only {side} was "
        f"summarized{others}"
    )
    return part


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

    def _prune(
        self,
        compactor: Compactor,
        pruner: ToolResultPruner | None,
        key: str,
        view: list[LLMMessage],
        selection: SpanSelection,
    ) -> tuple[int, int]:
        """The deterministic phase of `two_phase` on the stretch alone: its tool outputs
        become the pruner's placeholders, recorded, and the messages stay. How many
        outputs were pruned and about how many tokens that saved; ``(0, 0)``, with
        nothing recorded, when there was nothing to prune."""
        state = self._context.state
        generation = read_record(state, key).generation
        pruned, _, event_ids = (pruner or ToolResultPruner()).prune_reporting(
            view[selection.begin : selection.end],
            over_chars=compactor.policy.prune_tool_results_over_chars,
        )
        if not event_ids:
            return 0, 0
        after = [*view[: selection.begin], *pruned, *view[selection.end :]]
        dropped = compactor.tokens_after(view) - compactor.tokens_after(after)
        add_to_record(state, key, event_ids)
        saved = dropped + compactor.carry_count(state, key, generation, dropped)
        get_logger().info(
            f"compact_context for {self._agent.name}: {len(event_ids)} tool outputs pruned "
            f"in {selection.end - selection.begin} messages, about {saved} tokens saved"
        )
        return len(event_ids), saved

    async def compact(
        self, first: int, last: int, focus: str = "", llm_summary: bool = True
    ) -> str:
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
        turn_context = await turn_context_messages(agent, context)
        injected = len(turn_context)
        selection = select_span(
            view,
            first,
            last,
            limit=_call_position(view, self._call_id),
            keep_last_user_messages=compactor.policy.keep_last_user_messages,
            injected=injected,
            shown=self._shown(rendered, record, _response_of(view, self._call_id)),
        )
        # The whole request as the usage line counts it, before the record the measured
        # correction belongs to changes.
        usage = compactor.usage_metadata(
            insert_turn_context(list(view), turn_context),
            manager.get_tool_definitions(agent, context),
            agent,
            state,
            turn_context,
            key,
        )
        whole = ContextUsage.model_validate(usage[CONTEXT_USAGE_METADATA_KEY]).total_tokens
        size = selection.end - selection.begin
        stretch = f"{size} messages"
        if selection.first_number is not None:
            stretch = f"messages {selection.first_number} to {selection.last_number} ({stretch})"
        stretch += (
            f", from {describe_message(view[selection.begin])} to "
            f"{describe_message(view[selection.end - 1])}"
        )
        notes = "".join(f"; {note}" for note in selection.notes)
        warning = ""
        if selection.warnings:
            warning = (
                f" Not the stretch you named (messages {first} to {last}): "
                + "; ".join(selection.warnings)
                + "."
            )
        generation = record.generation
        before = compactor.tokens_after(view)

        if not llm_summary:
            outputs, saved = self._prune(compactor, strategy.pruner, key, view, selection)
            if not outputs:
                over = compactor.policy.prune_tool_results_over_chars
                return (
                    f"Nothing was pruned in {stretch}{notes}: it holds no tool output over "
                    f"{over:,} characters that is not pruned already.{warning} Summarize "
                    "it instead (llm_summary true), or name a stretch with long tool outputs."
                )
            return _pruned(outputs, saved, whole, stretch, notes, warning)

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
            failed = f"the summary could not be written ({type(exc).__name__})"
            # What needs no model is still done: the stretch's tool outputs are pruned.
            outputs, saved = self._prune(compactor, strategy.pruner, key, view, selection)
            if not outputs:
                raise CompactionRefusedError(
                    f"Nothing was compacted: {failed}, and the stretch holds no tool "
                    "output long enough to prune instead."
                ) from exc
            pruning = _pruned(outputs, saved, whole, stretch, notes, warning)
            return f"Not summarized: {failed}, so the stretch was pruned instead. {pruning}"

        new = new.model_copy(update={"text": summary.text, "reasoning": summary.reasoning})
        dropped = before - compactor.tokens_after(restore_summaries(view, [new]))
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
            f"compact_context for {agent.name}: {size} messages summarized, "
            f"about {saved} tokens saved"
        )
        return (
            f"Summarized {stretch}, into one{notes}.{warning} About {max(saved, 0):,} "
            f"tokens saved{_share_of(saved, whole)}. From your next step on, the summary "
            "is one message in place of the stretch, and the messages after it are "
            "numbered again: name another stretch by the numbers you see then."
        )


def _pruned(outputs: int, saved: int, whole: int, stretch: str, notes: str, warning: str) -> str:
    """The tool's answer for ``outputs`` tool outputs of ``stretch`` pruned."""
    what = f"{outputs} tool output{'' if outputs == 1 else 's'}"
    return (
        f"Pruned {what} of {stretch}{notes}: each is now a line saying what it was and "
        f"how to read it again.{warning} About {max(saved, 0):,} tokens "
        f"saved{_share_of(saved, whole)}. The messages keep their numbers."
    )


def _share_of(saved: int, whole: int) -> str:
    """``saved`` as a share of the context it was taken from, for the result."""
    if whole <= 0:
        return ""
    return f", {round(100 * max(saved, 0) / whole)}% of the context"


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


MESSAGE_TAG = "[message {number} · ~{tokens:,} tokens]"
"""What starts each user message and tool result the model is shown under `agentic`."""


def with_message_numbers(messages: list[LLMMessage], estimator: TokenEstimator) -> list[LLMMessage]:
    """``messages`` with each user message and tool result starting with its number, as
    ``compact_context`` reads it (``_Numbering``), and its estimated size
    (``MESSAGE_TAG``). The model's own messages are counted but not tagged: text put in
    them would be text the model reads as its own, and imitates. The list is changed in
    place and returned; a message changed is a copy."""
    numbering = _Numbering.of(messages, injected=0)
    for position in range(numbering.offset, len(messages)):
        message = messages[position]
        if message.role not in ("user", "tool"):
            continue
        tag = MESSAGE_TAG.format(
            number=numbering.number(position), tokens=estimator.estimate_messages([message])
        )
        if isinstance(message.content, str):
            content: Any = f"{tag}\n{message.content}"
        elif isinstance(message.content, list):
            content = [{"type": "text", "text": tag}, *message.content]
        else:
            continue
        messages[position] = message.model_copy(update={"content": content})
    return messages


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
    llm_summary: bool = True,
    context_compaction: ContextCompaction | None = None,
) -> str:
    """Replace a long stretch of this conversation with a summary, to keep context compact.

    Messages are numbered from 1 after the system prompt. Each user message and tool
    result starts with a tag, [message N · ~T tokens]: its number and estimated size.
    Your own messages are numbered too, without a tag (several tool calls in one count
    once): each takes the number after the message before it. A summary is one
    message, so the numbers after it change: use the ones you see now, not those in
    earlier results. The calls of one response all use the numbers of that response:
    to keep something in the middle, summarize the stretch on each side of it, one
    call each, in the same response.

    The user's latest request cannot be summarized: the stretch is cut before it, and
    before this call. It is widened to whole tool calls with their results. The result
    says what was compacted.

    By default (llm_summary true) another model summarizes the stretch into one
    message. With llm_summary false no model is called: only the tool outputs in the
    stretch are replaced, each by a line saying what it was and how to read it again,
    and the messages stay and keep their numbers. Use it when the outputs are what
    weighs and the rest is worth keeping as it is; have finished work you need only
    the gist of summarized.

    Summarize what you no longer need word for word: long tool outputs, file reads,
    finished sub-tasks, abandoned attempts. What a stretch saves is the tokens it
    holds, which the tags show, not how many messages it has. A stretch that would
    save little is not worth a call.

    Args:
        first: Number of the first message of the stretch.
        last: Number of the last message of the stretch.
        focus: Optional, for a summary (llm_summary true), short: the specific facts the summary must keep, such as results, values or decisions you will still need. Not a to-do list, a plan or next steps.
        llm_summary: True: another model summarizes the stretch. False: no model is called and only its tool outputs are replaced.
    """
    if context_compaction is None:
        raise CompactionRefusedError("This agent cannot compact its context.")
    return await context_compaction.compact(first, last, focus, llm_summary)


COMPACT_CONTEXT = FunctionTool(  # type: ignore[no-untyped-call]
    func=compact_context, concurrency_key="context"
)
