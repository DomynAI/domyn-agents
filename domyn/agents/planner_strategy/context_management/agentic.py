"""The model chooses what to compact: ``compact_context``.

Offered by ``AgenticCompaction`` (``compaction.py``), which the configuration selects
as its compaction strategy. The model names the calls to compact by number: every
response of the model that called tools has one, from 1, shared by all its calls, and
each tool result the model is shown starts with it (``with_call_numbers``), with the
time into the turn at which the result came and the size of the context up to and
including it. The numbers are counted on the
conversation rendered from its events, before any compaction is put back
(``numbered_responses``), so they never change: a call compacted keeps its number, and
so does every call after it.

By default the outputs of the calls named are pruned, as ``two_phase``'s first phase
prunes; asked for a summary, everything from the first call named to the results of the
last is summarized by the strategy's ``ConversationSummarizer``, the reasoning included.
A response is a whole: its assistant message and all its results, so a stretch from one
response to another never separates a call from its result.

What is recorded is the events the stretch stands for (``record_summary``,
``add_to_record``), so the record holds whatever the conversation becomes later.

No agent lists the tool. The tool-use context manager offers it when the agent's
planner has the strategy (``offered_compaction_tools``), ``Agent.get_tool_by_name``
resolves its name, and the runner hands it a ``ContextCompaction`` for the call
through the reserved ``context_compaction`` argument.
"""

# No `from __future__ import annotations`: FunctionTool reads the annotations.
from collections.abc import Iterable
from datetime import datetime, timedelta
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
    ContextSizes,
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


class CompactionRefusedError(ValueError):
    """The stretch could not be compacted; the message says why, for the model."""


class CallResponse(BaseModel):
    """A response of the model that called tools, by the number the model names it by."""

    number: int
    call_ids: list[str]
    names: list[str]
    """The tools it called, in order, for the model to check it named the one it meant."""
    sources: set[str] = Field(default_factory=set)
    """The events its messages were rendered from: its assistant message and results."""

    def named(self) -> str:
        return f"call {self.number} ({', '.join(self.names)})"


def numbered_responses(messages: list[LLMMessage]) -> list[CallResponse]:
    """The responses of ``messages`` that called tools, numbered from 1 in order.

    ``messages`` is the conversation rendered from its events, before any compaction is
    put back: the history only grows, so the number of a response never changes, even
    once it is pruned or summarized.
    """
    responses: list[CallResponse] = []
    by_call: dict[str, CallResponse] = {}
    for message in messages:
        if message.role != "assistant" or not message.tool_calls:
            continue
        calls = [call for call in message.tool_calls if call.id]
        if not calls:
            continue
        response = CallResponse(
            number=len(responses) + 1,
            call_ids=[call.id for call in calls],
            names=[call.function.name or "a tool" for call in calls],
            sources={message.source_event_id} if message.source_event_id else set(),
        )
        responses.append(response)
        by_call.update(dict.fromkeys(response.call_ids, response))
    for message in messages:
        owner = by_call.get(message.tool_call_id or "") if message.role == "tool" else None
        if owner is not None and message.source_event_id:
            owner.sources.add(message.source_event_id)
    return responses


def call_numbers(messages: list[LLMMessage]) -> dict[str, int]:
    """The number of every call of ``messages``, by its id (``numbered_responses``)."""
    return {
        call_id: response.number
        for response in numbered_responses(messages)
        for call_id in response.call_ids
    }


class SpanSelection(BaseModel):
    """The stretch a ``compact_context`` call asks to summarize, in the conversation."""

    begin: int
    """Position of the first message replaced."""
    end: int
    """Position after the last message replaced."""
    first: int | None = None
    """The number of the first call replaced; ``None`` when no call is left in it."""
    last: int | None = None
    """The number of the last call replaced."""
    event_ids: list[str] = Field(default_factory=list)
    """The sources of the messages replaced: event ids, and an earlier summary's own
    (``SUMMARY_SOURCE_PREFIX``) for one absorbed."""
    notes: list[str] = Field(default_factory=list)
    """How the stretch was widened from the one asked for, for the tool's answer."""
    warnings: list[str] = Field(default_factory=list)
    """What was asked for and left out, and why: calls that do not exist or are not
    before this one, the latest request. The stretch is cut to the part that can be
    compacted rather than refused."""


class ChosenCalls(BaseModel):
    """The calls a ``compact_context`` call names, once cut to those that can be."""

    first: int
    last: int
    responses: list[CallResponse]
    warnings: list[str] = Field(default_factory=list)

    def named(self) -> str:
        """The calls, for the tool's answer."""
        first, last = self.responses[0], self.responses[-1]
        return first.named() if first is last else f"{first.named()} to {last.named()}"


def _quoted(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _QUOTED else flat[: _QUOTED - 1] + "…"


def describe_message(message: LLMMessage) -> str:
    """``message`` in a few words, so the model can tell which one is meant."""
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


def choose_calls(
    responses: list[CallResponse], first: int, last: int, own: int | None
) -> ChosenCalls:
    """The calls from number ``first`` to number ``last``, both included, before the
    response making this call (number ``own``; ``None`` when it is not among them).

    A range reaching past what exists is cut rather than refused, with a warning for the
    model. Raises ``CompactionRefusedError``, with a message for the model, only when no
    call of the range can be compacted or the numbers are not a range.
    """
    highest = own - 1 if own is not None else len(responses)
    if first > last:
        raise CompactionRefusedError(
            f"first={first} comes after last={last}; give the first call to compact, then the last."
        )
    if highest < 1:
        raise CompactionRefusedError("There is no earlier call to compact.")
    if last < 1:
        raise CompactionRefusedError(f"There is no call {last}: calls are numbered from 1.")
    final = responses[highest - 1].named()
    if first > highest:
        if own is None:
            raise CompactionRefusedError(f"There is no call {first}: the last one is {final}.")
        raise CompactionRefusedError(
            f"Only calls before this one can be compacted: {final} is the last, and call "
            f"{first} comes after it."
        )
    warnings: list[str] = []
    if first < 1:
        warnings.append(f"there is no call {first}: calls are numbered from 1, so it starts there")
        first = 1
    if last > highest:
        why = "is not before this one" if own is not None and last >= own else "does not exist"
        warnings.append(f"call {last} {why}, so it ends at {final}")
        last = highest
    return ChosenCalls(
        first=first, last=last, responses=responses[first - 1 : last], warnings=warnings
    )


def _positions(
    view: list[LLMMessage], response: CallResponse, record: CompactionRecord
) -> list[int]:
    """Where ``response`` is in ``view``: its assistant message and results, or the
    summary that stands for it."""
    ids = set(response.call_ids)
    present = [
        index
        for index, message in enumerate(view)
        if (message.role == "assistant" and any(c.id in ids for c in message.tool_calls or []))
        or (message.role == "tool" and message.tool_call_id in ids)
    ]
    if present:
        return present
    for index, message in enumerate(view):
        source = str(message.source_event_id or "")
        if source.startswith(SUMMARY_SOURCE_PREFIX):
            span = record.summary_by_id(source.removeprefix(SUMMARY_SOURCE_PREFIX))
            if span is not None and response.sources & set(span.event_ids):
                return [index]
    return []


def _results_of(view: list[LLMMessage], responses: list[CallResponse]) -> list[int]:
    """Positions in ``view`` of the tool results of ``responses``."""
    ids = {call_id for response in responses for call_id in response.call_ids}
    return [
        index
        for index, message in enumerate(view)
        if message.role == "tool" and message.tool_call_id in ids
    ]


def select_span(
    view: list[LLMMessage],
    chosen: ChosenCalls,
    *,
    record: CompactionRecord,
    limit: int,
    keep_last_user_messages: int = 1,
) -> SpanSelection:
    """The stretch a summary of ``chosen`` replaces: from the assistant message of its
    first response to the last result of its last, everything between included.

    ``view`` is the conversation as the model is shown it, compactions put back; a call
    already in a summary is that summary, which the new one absorbs. ``limit`` is the
    position of the message carrying this call, before which the stretch ends. Over the
    latest request (``keep_last_user_messages``) the longest part on one side of it is
    taken, with a warning. A summary right before or after is absorbed.
    """
    warnings = list(chosen.warnings)
    positions = [p for response in chosen.responses for p in _positions(view, response, record)]
    if not positions:
        raise CompactionRefusedError(f"{chosen.named()} are no longer in the conversation.")
    begin, stop = min(positions), max(positions) + 1
    if stop - begin == 1 and is_summary_message(view[begin]):
        raise CompactionRefusedError(f"{chosen.named()} are already in an earlier summary.")

    kept = {id(message) for message in _last_requests(view, keep_last_user_messages)}
    begin, stop = _around_kept(view, begin, stop, kept, warnings)

    notes: list[str] = []
    if any(is_summary_message(message) for message in view[begin:stop]):
        notes.append("the earlier summary inside it is folded into the new one")
    before = (begin, stop)
    begin, stop = absorb_adjacent_summaries(view, begin, min(stop, limit))
    # Never past the call: what is there was not in the conversation the model saw.
    stop = min(stop, limit)
    if (begin, stop) != before:
        notes.append("widened to take in the summary next to it, folded into the new one")

    if not (_clean_boundary(view, begin) and _clean_boundary(view, stop)):
        raise CompactionRefusedError(
            "That stretch cannot be cut without separating a tool call from its result. "
            "Name other calls."
        )
    event_ids = _exclusive_event_ids(view[begin:stop], keep=[*view[:begin], *view[stop:]])
    if not event_ids:
        raise CompactionRefusedError("Nothing in that stretch can be summarized.")
    covered = [
        response.number
        for response in chosen.responses
        if any(begin <= p < stop for p in _positions(view, response, record))
    ]
    return SpanSelection(
        begin=begin,
        end=stop,
        first=covered[0] if covered else None,
        last=covered[-1] if covered else None,
        event_ids=event_ids,
        notes=notes,
        warnings=warnings,
    )


def _around_kept(
    view: list[LLMMessage],
    begin: int,
    stop: int,
    kept: set[int],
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
        what = f"{describe_message(view[inside[0]])} is the user's latest request"
    else:
        what = f"the stretch holds {len(inside)} of the user's latest requests"
    if not parts:
        raise CompactionRefusedError(
            f"{what[0].upper() + what[1:]}, which {'is' if len(inside) == 1 else 'are'} "
            f"kept as {'it is' if len(inside) == 1 else 'they are'}."
        )
    part = max(parts, key=lambda span: span[1] - span[0])
    if part[1] <= inside[0]:
        side, rest = "the part before it", "the calls after it"
    elif part[0] > inside[-1]:
        side, rest = "the part after it", "the calls before it"
    else:
        side, rest = "the part between two of them", "the other calls"
    others = (
        f"; a range cannot include the user's latest request, but {rest} can still be "
        "summarized with a range of their own"
        if len(parts) > 1
        else ""
    )
    warnings.append(f"{what}, which is kept as it is, so only {side} was summarized{others}")
    return part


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
    would record the compaction in a copy of the conversation's state.
    """

    def __init__(self, agent: BaseAgent, context: InteractionContext, call_id: str | None):
        self._agent = agent
        self._context = context
        self._call_id = call_id

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def _prune(
        self,
        compactor: Compactor,
        pruner: ToolResultPruner | None,
        key: str,
        view: list[LLMMessage],
        positions: list[int],
    ) -> tuple[int, int]:
        """The deterministic phase of `two_phase` on the tool results at ``positions``:
        those over the size limit become the pruner's placeholders, recorded. How many
        were pruned and about how many tokens that saved; ``(0, 0)``, with nothing
        recorded, when there was nothing to prune."""
        state = self._context.state
        generation = read_record(state, key).generation
        pruned, _, event_ids = (pruner or ToolResultPruner()).prune_reporting(
            [view[position] for position in positions],
            over_chars=compactor.policy.prune_tool_results_over_chars,
        )
        if not event_ids:
            return 0, 0
        after = list(view)
        for position, message in zip(positions, pruned, strict=True):
            after[position] = message
        dropped = compactor.tokens_after(view) - compactor.tokens_after(after)
        add_to_record(state, key, event_ids)
        saved = dropped + compactor.carry_count(state, key, generation, dropped)
        get_logger().info(
            f"compact_context for {self._agent.name}: {len(event_ids)} tool outputs pruned, "
            f"about {saved} tokens saved"
        )
        return len(event_ids), saved

    async def compact(self, first: int, last: int, focus: str = "", summarize: bool = False) -> str:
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

        # The numbers are counted on the conversation rendered from the events, before
        # what has been compacted is put back, as the request counted them; the stretch
        # is taken from the conversation as the model was shown it.
        rendered = await manager.get_context(context=context, agent=agent)
        view = compactor.replay(rendered, state, key)
        record = read_record(state, key)
        responses = numbered_responses(rendered)
        own = next((r.number for r in responses if self._call_id in r.call_ids), None)
        chosen = choose_calls(responses, first, last, own)

        # The whole request as the usage line counts it, before the record the measured
        # correction belongs to changes.
        turn_context = await turn_context_messages(agent, context)
        usage = compactor.usage_metadata(
            insert_turn_context(list(view), turn_context),
            manager.get_tool_definitions(agent, context),
            agent,
            state,
            turn_context,
            key,
        )
        whole = ContextUsage.model_validate(usage[CONTEXT_USAGE_METADATA_KEY]).total_tokens

        if not summarize:
            positions = _results_of(view, chosen.responses)
            outputs, saved = self._prune(compactor, strategy.pruner, key, view, positions)
            warning = _warning(first, last, chosen.warnings)
            if not outputs:
                over = compactor.policy.prune_tool_results_over_chars
                return (
                    f"Nothing was pruned in {chosen.named()}: none of their outputs is over "
                    f"{over:,} characters and not pruned already.{warning} Summarize them "
                    "instead (summarize true), or name calls with long outputs."
                )
            return _pruned(outputs, saved, whole, chosen.named(), warning)

        selection = select_span(
            view,
            chosen,
            record=record,
            limit=_call_position(view, self._call_id),
            keep_last_user_messages=compactor.policy.keep_last_user_messages,
        )
        size = selection.end - selection.begin
        stretch = f"{size} messages"
        if selection.first is not None and selection.last is not None:
            covered = ChosenCalls(
                first=selection.first,
                last=selection.last,
                responses=responses[selection.first - 1 : selection.last],
            )
            stretch = f"{covered.named()} ({stretch})"
        notes = "".join(f"; {note}" for note in selection.notes)
        generation = record.generation
        before = compactor.tokens_after(view)

        new = SummarySpan(text="", event_ids=selection.event_ids, origin=SummaryOrigin.MODEL)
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
            # What needs no model is still done: the outputs of the calls are pruned.
            positions = _results_of(view, chosen.responses)
            outputs, saved = self._prune(compactor, strategy.pruner, key, view, positions)
            if not outputs:
                raise CompactionRefusedError(
                    f"Nothing was compacted: {failed}, and none of the outputs of "
                    f"{chosen.named()} is long enough to prune instead."
                ) from exc
            warning = _warning(first, last, chosen.warnings)
            pruning = _pruned(outputs, saved, whole, chosen.named(), warning)
            return f"Not summarized: {failed}, so the outputs were pruned instead. {pruning}"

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
            f"Summarized {stretch}, into one{notes}.{_warning(first, last, selection.warnings)} "
            f"About {max(saved, 0):,} tokens saved{_share_of(saved, whole)}. From your next "
            "step on, the summary is one message in place of them; every call keeps its "
            "number."
        )


def _warning(first: int, last: int, warnings: list[str]) -> str:
    """What was named and not compacted, for the tool's answer."""
    if not warnings:
        return ""
    return f" Not the calls you named ({first} to {last}): " + "; ".join(warnings) + "."


def _pruned(outputs: int, saved: int, whole: int, calls: str, warning: str) -> str:
    """The tool's answer for ``outputs`` tool outputs of ``calls`` pruned."""
    what = f"{outputs} tool output{'' if outputs == 1 else 's'}"
    return (
        f"Pruned {what} of {calls}: each is now a line saying what it was and how to read "
        f"it again.{warning} About {max(saved, 0):,} tokens saved{_share_of(saved, whole)}. "
        "Every call keeps its number."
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


CALL_TAG = "[call {number} · {context}]"
"""What starts each tool result the model is shown under `agentic`: the call's number,
when the result came (``ELAPSED``) and the context up to and including it
(``ContextSizes.describe``)."""

ELAPSED = "{elapsed} into the turn · "
"""How long after its turn started a result came, in its tag."""


def format_elapsed(elapsed: timedelta) -> str:
    """``elapsed`` as ``45s``, ``12m 05s`` or ``1h 03m``."""
    seconds = max(0, int(elapsed.total_seconds()))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def result_times(events: Iterable[Any]) -> dict[str, timedelta]:
    """How long after its turn started each event of ``events`` came, by event id: from
    the earliest event of the same turn among them. A fact about the event, so a tag
    that says it never changes. An event with no turn, or whose timestamp cannot be
    compared with its turn's start (one naive, one aware), is left out."""
    events = list(events)
    starts: dict[str, datetime] = {}
    for event in events:
        turn, at = getattr(event, "turn_id", None), getattr(event, "timestamp", None)
        if not turn or not isinstance(at, datetime):
            continue
        try:
            if turn not in starts or at < starts[turn]:
                starts[turn] = at
        except TypeError:
            continue
    times: dict[str, timedelta] = {}
    for event in events:
        turn, event_id = getattr(event, "turn_id", None), getattr(event, "event_id", None)
        if not turn or not event_id or turn not in starts:
            continue
        try:
            times[event_id] = event.timestamp - starts[turn]
        except TypeError:
            continue
    return times


def with_call_numbers(
    messages: list[LLMMessage],
    numbers: dict[str, int],
    estimator: TokenEstimator,
    sizes: ContextSizes | None = None,
    tags: dict[str, Any] | None = None,
    times: dict[str, timedelta] | None = None,
) -> list[LLMMessage]:
    """``messages`` with each tool result starting with the number of the call it
    answers (``numbers``, from ``call_numbers``), how long into its turn it came
    (``times``, by the result's source, ``result_times``) and the size of the context up
    to and including it (``CALL_TAG``): ``sizes``' tool
    definitions plus every message before it, with its share of the provider's
    correction. Nothing else is tagged: the model's own messages would be text it reads
    as its own, and imitates.

    A tag depends only on what comes before its result, and is kept in ``tags`` (state,
    by the result's source) with the estimate it was written for: while that estimate is
    the same, the same words are written again, whatever the correction or the
    threshold have become since. So a tag changes only where the request has already
    changed before it, and never costs the provider's prompt cache anything; the latest
    result's is the number the threshold is checked against. ``tags`` is left holding
    the results of this request only.

    The list is changed in place and returned; a message changed is a copy."""
    sizes = sizes or ContextSizes()
    kept: dict[str, Any] = {}
    prefix = sizes.tool_definition_tokens
    for position, message in enumerate(messages):
        prefix += int(estimator.estimate_messages([message]))
        call_id = message.tool_call_id or ""
        if message.role != "tool" or call_id not in numbers:
            continue
        source = message.source_event_id or call_id
        stored = (tags or {}).get(source)
        if isinstance(stored, list) and len(stored) == 2 and stored[0] == prefix:
            context = str(stored[1])
        else:
            elapsed = (times or {}).get(source)
            context = sizes.describe(prefix)
            if elapsed is not None:
                context = ELAPSED.format(elapsed=format_elapsed(elapsed)) + context
        kept[source] = [prefix, context]
        tag = CALL_TAG.format(number=numbers[call_id], context=context)
        if isinstance(message.content, str):
            content: Any = f"{tag}\n{message.content}"
        elif isinstance(message.content, list):
            content = [{"type": "text", "text": tag}, *message.content]
        else:
            continue
        messages[position] = message.model_copy(update={"content": content})
    if tags is not None:
        tags.clear()
        tags.update(kept)
    return messages


async def compact_context(
    first: int,
    last: int,
    focus: str = "",
    summarize: bool = False,
    context_compaction: ContextCompaction | None = None,
) -> str:
    """Compact earlier tool calls of this conversation, to keep the context small.

    Every response of yours that called tools has a number, from 1, shared by all its
    calls. Each tool result starts with a tag giving that number, how long into the turn
    it came and the size of the context so far, that result included. Numbers never
    change: a compacted call keeps its number, and so does every other. Name the calls to
    compact by number, from first to last, both included.

    Going over the size the tags ask you to keep the context under is fine if you need
    all previous calls and they cannot be compacted. The best moment to compact is when
    you finish a sub-task. Compact selectively. Decide which outputs you will need again
    later (if any) and leave them as they are, compacting the stretches around them, one
    call per stretch in the same response. Several calls in one response run in order,
    and since numbers never change, every range stays valid.
    Compacting changes earlier messages, so the cached prompt is lost from the earliest
    change on: several stretches in one response cost no more than one, while compacting
    again a step later loses the cache again.

    By default (summarize false) no model is called: each output of those calls is
    replaced by a line saying what it was and how to read it again, and the calls and
    every message stay. With summarize true another model summarizes everything from
    call first to the results of call last into one message, the messages between them
    included. That also removes the calls: use it for finished work you need only the
    gist of. A summary cannot include the user's latest request: summarize the calls
    before it and those after it with a range each. Pruned calls can be summarized
    later. The result says what was compacted.

    Args:
        first: Number of the first call to compact.
        last: Number of the last call to compact.
        focus: Optional, for a summary (summarize true), short: the specific facts the summary must keep, such as results, values or decisions you will still need. Not a to-do list, a plan or next steps.
        summarize: False (default): no model is called and only the outputs are replaced. True: another model summarizes the calls and the messages between them.
    """
    if context_compaction is None:
        raise CompactionRefusedError("This agent cannot compact its context.")
    return await context_compaction.compact(first, last, focus, summarize)


COMPACT_CONTEXT = FunctionTool(  # type: ignore[no-untyped-call]
    func=compact_context, concurrency_key="context"
)
