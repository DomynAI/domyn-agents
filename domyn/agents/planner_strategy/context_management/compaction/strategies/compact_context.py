"""The model chooses what to compact: ``compact_context``.

Offered by ``AgenticCompaction`` (``strategies/agentic.py``), which the configuration
selects as its compaction strategy. The model names the calls to compact by number: every
response of the model that called tools has one, from 1, shared by all its calls, and
each tool result the model is shown starts with it (``with_call_numbers``), with the
estimated size of the call and of the result. The numbers are counted on the
conversation rendered from its events, before any compaction is put back
(``numbered_responses``), so they never change: a call compacted keeps its number, and
so does every call after it.

How is the call's ``mode`` (``CompactionMode``). By default the outputs of the calls
named are pruned, as ``two_phase``'s first phase prunes. With ``summarize``, everything
from the first call named to the results of the last is summarized by the strategy's
``ConversationSummarizer``, the reasoning included. With ``replace``, the same stretch is
replaced by the text the model gives in ``keep``, and no model is called. A response is
a whole: its assistant message and all its results, so a stretch from one response to
another never separates a call from its result.

What is recorded is the events the stretch stands for (``Compactor.persist``), so the
record holds whatever the conversation becomes later.

No agent lists the tool. The tool-use context manager offers it when the agent's
planner has the strategy (``offered_compaction_tools``), ``Agent.get_tool_by_name``
resolves its name, and the runner hands it a ``ContextCompaction`` for the call
through the reserved ``context_compaction`` argument.
"""

# No `from __future__ import annotations`: FunctionTool reads the annotations.
from enum import StrEnum
from itertools import pairwise
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import BaseModel, Field

from domyn.agents.core import BaseAgent, InteractionContext
from domyn.agents.llm.base import LLMMessage, sends_reasoning_back
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_injection import (
    insert_turn_context,
    turn_context_messages,
)
from domyn.agents.planner_strategy.context_management.compaction.compactor import Compactor
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    clean_boundary,
    exclusive_event_ids,
    is_summary_message,
    last_requests,
)
from domyn.agents.planner_strategy.context_management.compaction.state import (
    CompactionRecord,
    SummaryOrigin,
    SummarySpan,
    compaction_key,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.summarizer import (
    ConversationSummarizer,
)
from domyn.agents.planner_strategy.context_management.compaction.summaries import (
    absorb_adjacent_summaries,
    restore_summaries,
    with_detached_reasoning,
)
from domyn.agents.planner_strategy.context_management.compaction.usage import (
    CONTEXT_USAGE_METADATA_KEY,
    ContextUsage,
)
from domyn.agents.tools.function_tool import FunctionTool

# How many characters of a message a description of it quotes.
_QUOTED = 50


@runtime_checkable
class SummarizingStrategy(Protocol):
    """What ``compact_context`` needs of the strategy that offers it: the summarizer
    and the model it runs on (``None``: the agent's)."""

    summarizer: ConversationSummarizer
    llm_provider: Any


class CompactionRefusedError(ValueError):
    """The stretch could not be compacted; the message says why, for the model."""


class CompactionMode(StrEnum):
    """How ``compact_context`` compacts the calls it is given (its ``mode``)."""

    PRUNE = "prune"
    """Their outputs become the pruner's placeholders; no model is called."""
    SUMMARIZE = "summarize"
    """The stretch becomes one summary, written by the strategy's summarizer, which is
    asked to keep what the model gave in ``keep``."""
    REPLACE = "replace"
    """The stretch becomes one summary whose text is the model's ``keep``, as written;
    no model is called."""

    @classmethod
    def from_argument(cls, value: str) -> Self:
        """The mode the model's ``mode`` argument names, case and spaces ignored; any
        other value is a refusal, naming the modes there are, for the model to read."""
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            names = ", ".join(f'"{mode.value}"' for mode in cls)
            raise CompactionRefusedError(f'Unknown mode "{value}": it is one of {names}.') from None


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
        span = record.summary_of(message)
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

    kept = {id(message) for message in last_requests(view, keep_last_user_messages)}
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

    if not (clean_boundary(view, begin) and clean_boundary(view, stop)):
        raise CompactionRefusedError(
            "That stretch cannot be cut without separating a tool call from its result. "
            "Name other calls."
        )
    event_ids = exclusive_event_ids(view[begin:stop], keep=[*view[:begin], *view[stop:]])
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
        self, compactor: Compactor, key: str, view: list[LLMMessage], positions: list[int]
    ) -> tuple[int, int]:
        """The deterministic phase of `two_phase` on the tool results at ``positions``:
        those over the size limit become the pruner's placeholders, recorded. How many
        were pruned and about how many tokens that saved; ``(0, 0)``, with nothing
        recorded, when there was nothing to prune."""
        pruned, _, event_ids = compactor.pruner.prune_reporting(
            [view[position] for position in positions],
            over_chars=compactor.policy.prune_tool_results_over_chars,
        )
        if not event_ids:
            return 0, 0
        after = list(view)
        for position, message in zip(positions, pruned, strict=True):
            after[position] = message
        dropped = compactor.meter.tokens(view) - compactor.meter.tokens(after)
        saved = dropped + compactor.persist(self._context.state, key, dropped, pruned=event_ids)
        get_logger().info(
            f"compact_context for {self._agent.name}: {len(event_ids)} tool outputs pruned, "
            f"about {saved} tokens saved"
        )
        return len(event_ids), saved

    async def compact(
        self, first: int, last: int, mode: str = CompactionMode.PRUNE, keep: str = ""
    ) -> str:
        agent, context = self._agent, self._context
        planner = getattr(agent, "planner", None)
        manager = getattr(planner, "context_manager", None)
        compactor = getattr(planner, "compactor", None)
        if (
            manager is None
            or not isinstance(compactor, Compactor)
            or not isinstance(compactor.strategy, SummarizingStrategy)
            or not any(
                tool.name == COMPACT_CONTEXT.name for tool in compactor.strategy.model_tools()
            )
        ):
            raise CompactionRefusedError("This agent cannot compact its context.")
        strategy = compactor.strategy
        how = CompactionMode.from_argument(mode)
        keep = keep.strip()
        if how is CompactionMode.REPLACE and not keep:
            raise CompactionRefusedError(
                'Nothing was compacted: mode "replace" needs the text that replaces the '
                'calls, in keep. To have it written for you, use mode "summarize".'
            )
        state = context.state
        key = compaction_key(agent.name, context)

        # The numbers are counted on the conversation rendered from the events, before
        # what has been compacted is put back, as the request counted them; the stretch
        # is taken from the conversation as the model was shown it.
        rendered = await manager.get_context(context=context, agent=agent)
        view = compactor.ledger.replay(rendered, state, key, compactor.pruner)
        record = compactor.ledger.record(state, key)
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

        if how is CompactionMode.PRUNE:
            positions = _results_of(view, chosen.responses)
            outputs, saved = self._prune(compactor, key, view, positions)
            warning = _warning(first, last, chosen.warnings)
            if not outputs:
                over = compactor.policy.prune_tool_results_over_chars
                return (
                    f"Nothing was pruned in {chosen.named()}: none of their outputs is over "
                    f"{over:,} characters and not pruned already.{warning} Summarize or "
                    'replace them instead (mode "summarize" or "replace"), or name calls '
                    "with long outputs."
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
        before = compactor.meter.tokens(view)

        new = SummarySpan(text="", event_ids=selection.event_ids, origin=SummaryOrigin.MODEL)
        if how is CompactionMode.REPLACE:
            return self._replace(
                compactor,
                key,
                view,
                new.model_copy(update={"text": keep}),
                stretch=stretch,
                notes=notes,
                whole=whole,
                warning=_warning(first, last, selection.warnings),
            )
        provider = strategy.llm_provider or getattr(agent, "llm_provider", None)
        carry = sends_reasoning_back(getattr(agent, "llm_provider", None))
        try:
            summary = await strategy.summarizer.summarize(
                with_detached_reasoning(view, selection.begin, selection.end, record),
                llm_provider=provider,
                carry_reasoning=carry,
                focus=keep,
            )
        except Exception as exc:
            get_logger().warning(f"compact_context: summarization failed: {type(exc).__name__}")
            get_logger().debug(f"compact_context: summarization failure detail: {exc}")
            failed = f"the summary could not be written ({type(exc).__name__})"
            # What needs no model is still done: the outputs of the calls are pruned.
            positions = _results_of(view, chosen.responses)
            outputs, saved = self._prune(compactor, key, view, positions)
            if not outputs:
                raise CompactionRefusedError(
                    f"Nothing was compacted: {failed}, and none of the outputs of "
                    f"{chosen.named()} is long enough to prune instead."
                ) from exc
            warning = _warning(first, last, chosen.warnings)
            pruning = _pruned(outputs, saved, whole, chosen.named(), warning)
            return f"Not summarized: {failed}, so the outputs were pruned instead. {pruning}"

        new = new.model_copy(update={"text": summary.text, "reasoning": summary.reasoning})
        dropped = before - compactor.meter.tokens(restore_summaries(view, [new]))
        saved = dropped + compactor.persist(state, key, dropped, summary=new)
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

    def _replace(
        self,
        compactor: Compactor,
        key: str,
        view: list[LLMMessage],
        new: SummarySpan,
        *,
        stretch: str,
        notes: str,
        whole: int,
        warning: str,
    ) -> str:
        """Record ``new``, whose text the model wrote itself, in place of its stretch;
        refused when it saves nothing, as a text no shorter than what it replaces would
        only lose the original."""
        dropped = compactor.meter.tokens(view) - compactor.meter.tokens(
            restore_summaries(view, [new])
        )
        if dropped <= 0:
            raise CompactionRefusedError(
                f"Nothing was compacted: your text is no shorter than {stretch}, which it "
                "would replace. Write a shorter one, or prune the outputs instead."
            )
        saved = dropped + compactor.persist(self._context.state, key, dropped, summary=new)
        get_logger().info(
            f"compact_context for {self._agent.name}: {stretch} replaced with the model's "
            f"text, about {saved} tokens saved"
        )
        return (
            f"Replaced {stretch} with your text{notes}.{warning} About {max(saved, 0):,} "
            f"tokens saved{_share_of(saved, whole)}. From your next step on, your text is one "
            "message in place of them; every call keeps its number."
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


CALL_TAG = "[call {number} · call ~{call:,} tokens · output ~{output:,} tokens]"
"""What starts each tool result the model is shown under `agentic`."""


def _call_tokens(messages: list[LLMMessage], estimator: TokenEstimator) -> dict[str, int]:
    """The estimated size of each call of ``messages``, by its id: its own arguments,
    plus, for the first call of a response, the text and reasoning of the assistant
    message carrying it, so that the calls of a response add up to its message."""
    empty = estimator.estimate_messages([LLMMessage(role="assistant", content=None)])
    sizes: dict[str, int] = {}
    for message in messages:
        if message.role != "assistant" or not message.tool_calls:
            continue
        for index, call in enumerate(message.tool_calls):
            if index == 0:
                alone = message.model_copy(update={"tool_calls": [call]})
                size = estimator.estimate_messages([alone])
            else:
                alone = LLMMessage(role="assistant", content=None, tool_calls=[call])
                size = estimator.estimate_messages([alone]) - empty
            if call.id:
                sizes[call.id] = size
    return sizes


def with_call_numbers(
    messages: list[LLMMessage], numbers: dict[str, int], estimator: TokenEstimator
) -> list[LLMMessage]:
    """``messages`` with each tool result starting with the number of the call it
    answers (``numbers``, from ``call_numbers``) and the estimated size of the call and
    of the result (``CALL_TAG``). Nothing else is tagged: the model's own messages would
    be text it reads as its own, and imitates. The list is changed in place and
    returned; a message changed is a copy."""
    sizes = _call_tokens(messages, estimator)
    for position, message in enumerate(messages):
        call_id = message.tool_call_id or ""
        if message.role != "tool" or call_id not in numbers:
            continue
        tag = CALL_TAG.format(
            number=numbers[call_id],
            call=sizes.get(call_id, 0),
            output=estimator.estimate_messages([message]),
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
    mode: str = CompactionMode.PRUNE,
    keep: str = "",
    context_compaction: ContextCompaction | None = None,
) -> str:
    """Compact earlier tool calls of this conversation, to keep context small.

    Every response of yours that called tools has a number, from 1, shared by all its
    calls. Each tool result starts with a tag, [call N · call ~C tokens · output ~O
    tokens]: the number, the estimated size of the call and of the result. Numbers never
    change: a compacted call keeps its number, and so does every other. Name the calls
    to compact by number, from first to last, both included.

    The mode says how. "prune" (the default) calls no model: each output of those calls
    is replaced by a line saying what it was and how to read it again, and the calls and
    every message stay. This saves the output tokens. "summarize" has another model
    summarize everything from call first to the results of call last into one message,
    the messages between them included. "replace" replaces that same stretch with your
    own small text, given in keep, and calls no model: use it when what you still need of the
    calls is short and you know it already. Both summarize and replace also save the
    call tokens: use them for finished work you need only the gist of. Neither can
    include the user's latest request: compact the calls before it and those after it
    with a range each.

    Compact what you no longer need word for word: long tool outputs, file reads,
    finished sub-tasks, abandoned attempts. A compaction changes earlier messages, so the
    cached prompt is lost from there on: a range that would save little is not worth a
    call. Pruned calls can be summarized or replaced later, when more room is needed.
    The result says what was compacted.

    Args:
        first: Number of the first call to compact.
        last: Number of the last call to compact.
        mode: "prune" (default): only the outputs are replaced, no model is called. "summarize": another model summarizes the calls and the messages between them. "replace": your keep text replaces the calls and the messages between them, no model is called.
        keep: What of these calls you still need, short: the specific results, values or decisions. With "summarize", optional: what the summary must keep. With "replace", required: the text that replaces the calls, so write it to be read on its own later. Not a to-do list, a plan or next steps. Ignored with "prune".
    """
    if context_compaction is None:
        raise CompactionRefusedError("This agent cannot compact its context.")
    return await context_compaction.compact(first, last, mode, keep)


COMPACT_CONTEXT = FunctionTool(  # type: ignore[no-untyped-call]
    func=compact_context, concurrency_key="context"
)
