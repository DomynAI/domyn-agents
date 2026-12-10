"""Making the conversation fit the model's window.

Deciding **whether** to act is separate from deciding **what to do**: the first
is ``Compactor``, which a planner asks; the second is a ``CompactionStrategy``,
which is replaceable. The reason is that "which compaction runs" is what changes
between deployments, while "when it is needed" does not.

Two properties hold for every strategy and are not negotiable:

* **Additive.** ``InteractionContext`` is never modified. What gets shortened is
  the message projection of *one request*; the events stay whole and next turn
  the projection is rebuilt from scratch.
* **Ignorable.** If the whole history fits *this* model's window, the whole
  history is used. Compressing when it is not needed is a free loss.
"""

import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from domyn.agents.core import METADATA_TOOL_BATCH, BaseEvent, ExecutionEventType, Part
from domyn.agents.llm.base import (
    LLMMessage,
    LLMToolCall,
    TokenUsage,
    context_limit_from_error,
    reported_prompt_tokens,
)
from domyn.agents.llm.context_window import (
    deployment_key,
    doubt_assumed_window,
    forget_assumed_window,
    has_assumed_window,
    raise_assumed_window,
    remember_stated_window,
    window_is_lower_bound,
)
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.budget import (
    CONTEXT_USAGE_METADATA_KEY,
    HeuristicEstimator,
    TokenEstimator,
    measure,
)

_RECORDS_KEY = "compaction_records"
"""Where the durable decisions live inside ``InteractionContext.state``.

`state` is persisted per conversation by the runner and reloaded into every new
`InteractionContext`, which is what makes a compaction outlive the turn that
performed it. Without that, a manual compaction would evaporate: the next turn
re-renders the whole history, finds itself below the threshold, prunes nothing,
and the text the user asked to drop is back.

Keyed **by agent** rather than by conversation, and that is correctness rather
than tidiness: `context_visibility` means two agents can see different slices of
the same history, so "what has been dropped" is not a property they share.
"""

_DECLINED_KEY = "declined_summary"
"""The event ids of the last span whose summary was no shorter than the text, per
agent (``compaction_key``), in ``InteractionContext.state``: every later request
still over the threshold would pay for the same summary again."""

_ANCHORS_KEY = "context_anchors"
"""Where the provider's count of the last request lives, per agent, in
``InteractionContext.state``: ``{"reported", "estimated", "generation", "deployment"}``.

A count describes one rendering of the history, as one deployment tokenizes it
(``deployment_key``: provider class, URL, model). ``generation`` is the record's at the
time. A compaction since carries it over to the rendering it produced, with the share of
the correction that belongs to the text it kept (``_rescale``); a record changed any
other way retires it, and so does another deployment, whose tokenizer counts the same
text differently."""

_COPY_MARK = "#copy:"
"""Between an agent's name and an interaction id in the key of a copy's record and
anchor (``compaction_key``)."""


def compaction_key(agent_name: str, context: Any) -> str:
    """Where an agent's record and anchor are kept in ``state``: under its name, or,
    for one of several copies of it called by one response, under a key of its own.

    Copies share a name but never see each other's work (the runner hides it), so
    what one decides or measures describes a history the other does not have: a
    summary of its own task, a count of its own request. A copy is told by its
    AGENT_START, whose batch the planner marks ``copy`` (``tool_batches``). It
    starts from what the agent had before (``_lookup``) and writes only its own.
    """
    interaction = getattr(context, "interaction_id", None)
    if not interaction:
        return agent_name
    candidates = [
        getattr(context, "agent_input", None),
        *(getattr(context, "interaction_history", None) or []),
        *(getattr(context, "conversation_history", None) or []),
    ]
    for event in candidates:
        if (
            getattr(event, "event_type", None) == ExecutionEventType.AGENT_START
            and getattr(event, "interaction_id", None) == interaction
        ):
            batch = (event.metadata or {}).get(METADATA_TOOL_BATCH) or {}
            return f"{agent_name}{_COPY_MARK}{interaction}" if batch.get("copy") else agent_name
    return agent_name


def forget_copy(state: dict[str, Any] | None, agent_name: str, interaction_id: str | None) -> bool:
    """Drop the record and anchor a copy of ``agent_name`` kept under its own key,
    once it has ended, and say whether there was any. The key names the copy's
    interaction, so nothing reads them again; kept, they would pile up in the
    conversation state with every batch. Nothing to drop for an agent that was
    not a copy."""
    if state is None or not interaction_id:
        return False
    key = f"{agent_name}{_COPY_MARK}{interaction_id}"
    dropped = False
    for table in (state.get(_RECORDS_KEY), state.get(_ANCHORS_KEY), state.get(_DECLINED_KEY)):
        if table and key in table:
            del table[key]
            dropped = True
    return dropped


def _lookup(table: dict[str, Any] | None, key: str) -> Any:
    """``table[key]``; for a copy that has nothing yet, what its agent has."""
    table = table or {}
    if key in table:
        return table[key]
    if _COPY_MARK in key:
        return table.get(key.split(_COPY_MARK, 1)[0])
    return None


_ANCHOR_RATIO = (0.25, 4.0)
"""Bounds on reported/estimated beyond which a count is ignored. Measured on real
providers: 0.56 for English prose, 2.4 for UUIDs and hex. Outside these a provider is
counting on another basis — a cache-excluded `input_tokens` reads 4 tokens on a
prompt of 8,561 — and trusting it would mean never compacting at all."""


DEFAULT_RESERVE_TOKENS = 16_384
"""The reserve when neither the policy nor the provider sets one."""


THRESHOLD_FLOOR_DIVISOR = 10
"""The threshold is never below a tenth of the model's window (``_threshold_floor``)."""


class CompactionPolicy(BaseModel):
    """When to act, and how much to keep."""

    enabled: bool = True

    reserve_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Space reserved for the reply. The threshold is `window - reserve`. "
            "`None`, the default, reserves what the provider asks the reply to fit "
            "in (`max_reply_tokens`, its `max_tokens`), else `DEFAULT_RESERVE_TOKENS`: "
            "a fixed reserve under a larger `max_tokens` let a request just under the "
            "threshold ask for more than the window holds. Absolute rather than a "
            "percentage: it reserves what *one* reply needs, which does not scale "
            "with the window. However large it is, the threshold stays at a tenth of "
            "the window at least (`_threshold_floor`), with a warning."
        ),
    )
    max_context_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "The most a request may reach before it is compacted, whatever the "
            "window holds: the threshold is `min(window - reserve, max_context_tokens)`. "
            "`None`, the default, leaves it to the window. A model with a window far "
            "larger than the context it works well in, or is cheap to send, compacts "
            "where this says. It applies only when the window is known: without one "
            "nothing is compacted before a rejection, as before. Under a strategy that "
            "lets the model compact (`agentic`), it is the size the model is asked to "
            "keep the context under (`None`: the strategy's own, "
            "`AgenticCompaction.target_tokens`), and the automatic compaction waits for "
            "what the window holds (`CompactionStrategy.caps_threshold`)."
        ),
    )
    keep_recent_tokens: int = Field(
        default=20_000,
        gt=0,
        description=(
            "Budget for the tail kept verbatim, capped at half the room under the "
            "threshold (`Budget.tail_tokens`) so a small window can still compact."
        ),
    )
    protect_first_n: int = Field(
        default=1,
        ge=0,
        description=(
            "Head messages protected beyond the system prompt: without the first "
            "exchange the conversation loses its framing. One larger than the tail "
            "is not protected."
        ),
    )
    keep_last_user_messages: int = Field(
        default=1,
        ge=0,
        description=(
            "Real user messages a summary never replaces: the last N stay "
            "verbatim, wherever the tail is cut. An agent that lost the last "
            "request answers a summary of the request. Pruning never touches them: "
            "it only shortens tool output."
        ),
    )
    keep_recent_tool_results: int = Field(
        default=3,
        ge=0,
        description=(
            "How many of the most recent tool results a manual compaction leaves "
            "alone. The manual path counts in events rather than tokens, because "
            "it works on the history before anything is rendered — so the tail is "
            "protected by count. Three because the last couple of results are "
            "usually what the agent is actively reasoning about, and dropping "
            "those is how a compaction turns into amnesia."
        ),
    )
    prune_tool_results_over_chars: int = Field(
        default=200,
        ge=0,
        description="Below this length a tool result is not worth pruning.",
    )


SUMMARY_SOURCE_PREFIX = "summary:"
"""Starts the ``source_event_id`` of a summary message, followed by the summary's id.

A summary has no event of its own, but a later compaction has to be able to name it:
a span that includes it absorbs it, and the summary's id is how the record finds the
events it stands for (``record_summary``)."""


class SummaryOrigin(StrEnum):
    """Who chose the stretch a summary replaces."""

    AUTO = "auto"
    """The automatic path, at the threshold (`TwoPhaseCompaction`)."""
    MODEL = "model"
    """The model, with `compact_context` (`AgenticCompaction`)."""


class SummarySpan(BaseModel):
    """One summary and the events it stands for."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    text: str
    reasoning: str | None = Field(
        default=None,
        description=(
            "The summary of the agent's own reasoning in the summarized stretch, put "
            "before the reasoning of the first assistant message after the summary "
            "(`SummaryReasoning.CARRY`). `None` when none was asked for or written."
        ),
    )
    event_ids: list[str] = Field(default_factory=list)
    origin: SummaryOrigin = SummaryOrigin.AUTO


class CompactionRecord(BaseModel):
    """What has already been dropped from one agent's view of the conversation.

    Holds event ids, not message positions: positions shift as the conversation
    grows, an event id does not. It is also the only handle that survives the
    re-render, since the message list is rebuilt from events every turn.

    Several summaries, each standing for a stretch of its own: the model can choose
    stretches apart from one another (`compact_context`). Never two next to each
    other, and never one inside another: a summary made over or beside an earlier
    one absorbs it (``record_summary``).
    """

    pruned_event_ids: list[str] = Field(default_factory=list)
    summaries: list[SummarySpan] = Field(default_factory=list)
    excluded: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Messages excluded from every request, by event id, with their estimated tokens: "
            "the model's window could not hold them (`Compactor.exclude`)."
        ),
    )
    generation: int = Field(
        default=0,
        description=(
            "Bumped on every change. Not a lock: two concurrent turns for the "
            "same agent would each read, add, and write, and the loser's ids "
            "would be lost. Pruning is idempotent and additive, so losing an "
            "entry costs one re-prune rather than a corrupted history — a "
            "counter that makes the overwrite detectable is the proportionate "
            "answer, a lock is not."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _one_summary_before(cls, data: Any) -> Any:
        """A record written when a record held one summary: read as a list of one."""
        if not isinstance(data, dict) or "summaries" in data:
            return data
        data = dict(data)
        text = data.pop("summary", None)
        event_ids = data.pop("summarized_event_ids", None) or []
        reasoning = data.pop("reasoning_summary", None)
        if text and event_ids:
            data["summaries"] = [
                {"id": "earlier", "text": text, "reasoning": reasoning, "event_ids": event_ids}
            ]
        return data

    @property
    def summary(self) -> str | None:
        """The text of the latest summary, ``None`` without one."""
        return self.summaries[-1].text if self.summaries else None

    @property
    def reasoning_summary(self) -> str | None:
        """The reasoning summary of the latest summary, ``None`` without one."""
        return self.summaries[-1].reasoning if self.summaries else None

    @property
    def summarized_event_ids(self) -> list[str]:
        """Every event some summary stands for."""
        return [event_id for span in self.summaries for event_id in span.event_ids]

    def summary_by_id(self, summary_id: str) -> SummarySpan | None:
        return next((span for span in self.summaries if span.id == summary_id), None)


def read_record(state: dict[str, Any] | None, agent_name: str) -> CompactionRecord:
    """Never raises and never returns `None`: an absent record is an empty one."""
    if not state:
        return CompactionRecord()
    raw = _lookup(state.get(_RECORDS_KEY), agent_name)
    if not raw:
        return CompactionRecord()
    try:
        return CompactionRecord.model_validate(raw)
    except Exception:
        # A malformed record must not end the session. Losing it costs a
        # re-prune; raising here would make the conversation unusable.
        get_logger().warning(f"discarding an unreadable compaction record for {agent_name}")
        return CompactionRecord()


def record_summary(
    state: dict[str, Any] | None,
    agent_name: str,
    summary: str,
    event_ids: Iterable[str],
    reasoning: str | None = None,
    origin: SummaryOrigin = SummaryOrigin.AUTO,
    summary_id: str | None = None,
) -> CompactionRecord:
    """Store a summary, the summary of the reasoning, and what they stand for.

    ``event_ids`` are the source ids of the messages the summary replaces. An earlier
    summary among them (``SUMMARY_SOURCE_PREFIX``) is absorbed: the new one was written
    from a stretch that contained it, so keeping both would state the same history
    twice, and the new one stands for its events too. So is any summary whose events
    the new one covers. Summaries elsewhere in the conversation are kept.
    """
    record = read_record(state, agent_name)
    if state is None:
        return record
    named = {e.removeprefix(SUMMARY_SOURCE_PREFIX) for e in event_ids if _is_summary_source(e)}
    plain = [e for e in event_ids if e and not _is_summary_source(e)]
    absorbed = [
        span for span in record.summaries if span.id in named or set(span.event_ids) & set(plain)
    ]
    covered = list(dict.fromkeys([*(e for span in absorbed for e in span.event_ids), *plain]))
    if not covered:
        return record
    gone = {span.id for span in absorbed}
    record.summaries = [span for span in record.summaries if span.id not in gone]
    span = SummarySpan(text=summary, reasoning=reasoning, event_ids=covered, origin=origin)
    if summary_id:
        span.id = summary_id
    record.summaries.append(span)
    record.generation += 1
    state.setdefault(_RECORDS_KEY, {})[agent_name] = record.model_dump()
    return record


def _is_summary_source(source: str | None) -> bool:
    return bool(source) and str(source).startswith(SUMMARY_SOURCE_PREFIX)


def is_summary_message(message: LLMMessage) -> bool:
    """Whether ``message`` is a summary standing in for earlier messages. One without an
    id has no source event: a real message starting with the marker is not one."""
    if _is_summary_source(message.source_event_id):
        return True
    content = message.content
    return (
        message.role == "user"
        and message.source_event_id is None
        and isinstance(content, str)
        and content.startswith(SUMMARY_MARKER)
    )


def add_to_record(
    state: dict[str, Any] | None, agent_name: str, event_ids: Iterable[str]
) -> CompactionRecord:
    """Add ids to an agent's record and persist it. Returns the new record."""
    record = read_record(state, agent_name)
    if state is None:
        return record
    known = set(record.pruned_event_ids)
    fresh = [event_id for event_id in event_ids if event_id and event_id not in known]
    if not fresh:
        return record
    record.pruned_event_ids.extend(fresh)
    record.generation += 1
    state.setdefault(_RECORDS_KEY, {})[agent_name] = record.model_dump()
    return record


def record_exclusion(
    state: dict[str, Any] | None, agent_name: str, excluded: dict[str, int]
) -> CompactionRecord:
    """Add messages to those excluded from an agent's requests and persist the record."""
    record = read_record(state, agent_name)
    if state is None:
        return record
    fresh = {
        event_id: tokens
        for event_id, tokens in excluded.items()
        if event_id and event_id not in record.excluded
    }
    if not fresh:
        return record
    record.excluded.update(fresh)
    record.generation += 1
    state.setdefault(_RECORDS_KEY, {})[agent_name] = record.model_dump()
    return record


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


def _rescale(correction: int, base: int, dropped: int) -> tuple[int, int]:
    """``(correction, base)`` once ``dropped`` estimated tokens of the text measured as
    ``base`` are gone.

    The correction is the provider's count of that text minus our estimate of it, so it
    belongs to the text: dropping part of it drops the same share. Not the whole of it,
    which charges the text kept for what was dropped (a summary was bought, and "still
    over the limit" reported, for a request the provider counted 11,893 against a 16,384
    threshold); and not none of it, since what is kept is usually just as dense (a pruned
    request estimated at 9,981 was counted 22,647). Both measured on hex tool output.
    Still an estimate, and it undercounts when the text kept is denser than the text
    dropped: after a summary that took prose and kept fresh hex output verbatim, a
    request was put at 15,160 and counted 22,609, about 5,400 of it a tool output added
    since the last count (estimated only, see ``Compactor.observe``).
    Without a base there is nothing to scale against, and the correction is kept whole.
    """
    if base <= 0:
        return correction, base
    kept = max(0, base - max(0, dropped))
    return round(correction * kept / base), kept


def _deployment(provider: Any) -> list[str] | None:
    """The deployment a count belongs to, as stored: a list, which is what a tuple
    becomes once the conversation state has been saved as JSON and read back."""
    key = deployment_key(provider)
    return list(key) if key is not None else None


def window_from_cut_answer(provider: Any, response: Any) -> int | None:
    """The real window an answer cut by the server shows, while ``provider``'s window is
    only assumed; else `None`.

    From vLLM 0.32 an answer longer than the room the prompt leaves is cut there, with
    ``finish_reason: length``: the prompt and the answer together are then the window.
    An answer cut by ``max_tokens`` is as long as ``max_tokens``, and says nothing."""
    if not getattr(response, "truncated", False) or not has_assumed_window(provider):
        return None
    usage = TokenUsage.from_provider(getattr(response, "usage", None))
    if usage is None or not usage.input_tokens or not usage.output_tokens:
        return None
    ceiling = provider.max_reply_tokens
    if ceiling is not None and usage.output_tokens >= ceiling:
        return None
    return usage.input_tokens + usage.output_tokens


class Budget(BaseModel):
    """Everything needed to decide, computed once by the caller."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    context_window: int
    reserve_tokens: int
    current_tokens: int
    """The whole request: conversation, turn context and tool definitions, with the
    correction measured on them."""
    fixed_tokens: int = 0
    """The part of ``current_tokens`` no compaction can reduce: tool definitions and the
    context injected for this turn, as estimated. Counted, never touched."""
    message_tokens: int = 0
    """The conversation, as estimated: what a compaction can shorten."""
    correction_tokens: int = 0
    """The provider's count of the last request minus our estimate of it
    (``Compactor.observe``), included in ``current_tokens``. It belongs to the text it
    was measured on, so a compaction that drops some of that text drops its share of it
    (``tokens_for``)."""
    correction_base_tokens: int = 0
    """Our estimate of the text the correction was measured on."""
    threshold_floor_tokens: int = 0
    """The least the threshold may be: a tenth of the model's window
    (``_threshold_floor``), none on the stand-in window a rejection is measured against,
    whose threshold is half the request whatever the reserve."""
    max_context_tokens: int | None = None
    """The most the threshold may be (``CompactionPolicy.max_context_tokens``)."""
    target_tokens: int | None = None
    """The size the model is asked to keep the request under, when the strategy lets it
    compact and leaves ``CompactionPolicy.max_context_tokens`` out of the threshold
    (``CompactionStrategy.caps_threshold``). Read by the usage line only."""
    estimator: Any

    @property
    def threshold_tokens(self) -> int:
        return _threshold(
            self.context_window,
            self.reserve_tokens,
            self.threshold_floor_tokens,
            self.max_context_tokens,
        )

    @property
    def over_threshold(self) -> bool:
        return self.current_tokens > self.threshold_tokens

    @property
    def over_cap(self) -> bool:
        """Over ``max_context_tokens``, which compacts whatever the window."""
        return self.max_context_tokens is not None and self.current_tokens > self.max_context_tokens

    def tokens_for(self, messages: list[LLMMessage]) -> int:
        """The whole request built on ``messages`` instead: estimated, plus the share of
        the correction that belongs to the text they kept. ``current_tokens`` on the
        conversation measured, and the number the next request starts from (the count
        is carried over the compaction, see ``Compactor.run``)."""
        conversation = int(self.estimator.estimate_messages(messages))
        correction, _ = _rescale(
            self.correction_tokens,
            self.correction_base_tokens,
            self.message_tokens - conversation,
        )
        return conversation + self.fixed_tokens + correction

    def fits(self, messages: list[LLMMessage]) -> bool:
        """Whether a request built on ``messages`` would be under the threshold."""
        return self.tokens_for(messages) <= self.threshold_tokens

    def tail_tokens(self, keep_recent_tokens: int) -> int:
        """How much recent conversation a compaction keeps verbatim, in estimated tokens.

        At most half the room the conversation has under the threshold: on a
        small window ``keep_recent_tokens`` alone can exceed it, and then the
        tail swallows everything, no compaction gets under the threshold, and
        every request tries again. The room is in the provider's tokens and the tail
        is measured text, so each estimated token of it costs what the provider counted
        per estimated token. Charged as a fixed cost instead, a correction larger than
        the threshold left no tail at all, and the summary took everything up to the
        last request.
        """
        room = max(0, self.threshold_tokens - self.fixed_tokens)
        measured = self.correction_base_tokens + self.correction_tokens
        if self.correction_tokens and self.correction_base_tokens > 0 and measured > 0:
            room = room * self.correction_base_tokens // measured
        return min(keep_recent_tokens, room // 2)


class CompactionOutcome(BaseModel):
    """What a strategy did."""

    messages: list[LLMMessage]
    changed: bool = False
    summary: str | None = Field(
        default=None,
        description="Text standing in for the events named in `summarized_event_ids`.",
    )
    summary_id: str | None = Field(
        default=None,
        description=(
            "The id the summary message of `messages` carries, for the record to keep: "
            "the request made now and every later rendering name it alike."
        ),
    )
    reasoning_summary: str | None = Field(
        default=None,
        description=(
            "The agent's reasoning in those events, summarized, for the reasoning of "
            "the first assistant message after the summary (`SummaryReasoning.CARRY`)."
        ),
    )
    summarized_event_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Events the summary replaces. Recorded so the summary is paid for "
            "once: re-summarizing on every render would cost a request per turn "
            "and give a different context each time for the same history, which "
            "is the surest way to make a session impossible to reproduce."
        ),
    )
    pruned_event_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Events whose text this compaction dropped, when they could be "
            "identified. Recorded so the decision is re-applied on later turns "
            "instead of being recomputed — which is what makes it stick below "
            "the threshold. Messages carrying no `source_event_id` are still "
            "pruned, just not remembered."
        ),
    )
    note: str | None = Field(
        default=None,
        description="Readable line about what was done, for the user and the logs.",
    )


class CompactionPlan(BaseModel):
    """The decision, before acting.

    Separate from the action because deciding is synchronous and cheap (estimate
    only) while acting can take seconds and a model call. It is that separation
    which lets a planner **announce** a compaction before performing it, instead
    of making context vanish in silence.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    needed: bool
    budget: Budget | None = None
    reason: str | None = None
    rejected: bool = Field(
        default=False,
        description=(
            "The provider rejected the request as too long. Said with the "
            "announcement, or a compaction far below the threshold looks arbitrary."
        ),
    )
    llm_provider: Any = Field(
        default=None,
        exclude=True,
        description=(
            "The agent's provider, for a strategy that needs to call a model. "
            "Carried on the plan because `assess()` is the only step that sees "
            "the agent, and threading it through every planner call site instead "
            "would mean editing two duplicated loops for every strategy that "
            "ever needs something new from the agent."
        ),
    )

    @property
    def current_tokens(self) -> int:
        return self.budget.current_tokens if self.budget else 0

    @property
    def estimated_tokens(self) -> int:
        """``current_tokens`` without the provider's measured correction: the request
        estimated as each message is, so the two can be compared."""
        return self.budget.current_tokens - self.budget.correction_tokens if self.budget else 0

    @property
    def threshold_tokens(self) -> int | None:
        return self.budget.threshold_tokens if self.budget else None


@dataclass(frozen=True)
class Split:
    """Protected head, compressible middle, verbatim tail."""

    head: list[LLMMessage]
    middle: list[LLMMessage]
    tail: list[LLMMessage]

    @property
    def has_middle(self) -> bool:
        return bool(self.middle)


def _context_window(agent: Any) -> int | None:
    """The window the agent's provider declares, or `None` if it declares none.

    Only a positive integer counts, because the value comes from an attribute on
    a foreign object: ``bool`` subclasses ``int``, and several objects let
    themselves be converted to one — a test double silently becomes ``1``, and a
    one-token window makes every conversation too long. An unknown window gets no
    invented threshold: better to stay inert than to infer.
    """
    window = getattr(getattr(agent, "llm_provider", None), "context_window", None)
    if isinstance(window, int) and not isinstance(window, bool) and window > 0:
        return window
    return None


def _reserve(policy: "CompactionPolicy", agent: Any) -> int:
    """The room kept for the reply: the policy's when it sets one, else the provider's
    reply ceiling, else ``DEFAULT_RESERVE_TOKENS``.

    Validated as ``_context_window`` validates the window, for the same reason: a test
    double's attribute is a mock, and must not become a reserve.
    """
    if policy.reserve_tokens is not None:
        return policy.reserve_tokens
    return _reply_ceiling(agent) or DEFAULT_RESERVE_TOKENS


def _reply_ceiling(agent: Any) -> int | None:
    """The provider's ``max_reply_tokens``, when it is a positive integer."""
    limit = getattr(getattr(agent, "llm_provider", None), "max_reply_tokens", None)
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        return limit
    return None


_warned_reserves: set[tuple[Any, ...]] = set()
"""The deployments, windows and reserves already warned about by ``_threshold_floor``:
each once per process, as the threshold is worked out before every request."""


def _threshold_floor(policy: "CompactionPolicy", agent: Any, window: int, reserve: int) -> int:
    """The least the threshold may be on the model's window: a tenth of it.

    Without it a reserve as large as the window (a ``max_tokens`` set to the server's
    ``--max-model-len``) put the threshold at zero: every request compacted, no tail
    kept (``Budget.tail_tokens``), a summary bought on every turn, and all of it for
    nothing, since no request leaves the reply that much room. The floor stops that
    compaction, not the problem: a request over ``window - reserve`` still asks for more
    than the window holds, rejected by a server that checks prompt plus output (vLLM
    before 0.32) and answered cut short by one that clamps the output (vLLM from 0.32).
    So when the floor is what the threshold comes to, it says so, once for each
    deployment, window and reserve.
    """
    floor = window // THRESHOLD_FLOOR_DIVISOR
    if window - reserve >= floor:
        return floor
    provider = getattr(agent, "llm_provider", None)
    key = (deployment_key(provider), window, reserve)
    if key in _warned_reserves:
        return floor
    _warned_reserves.add(key)
    if policy.reserve_tokens is not None:
        source, fix = "the compaction's `reserve_tokens`", "lower it"
    elif _reply_ceiling(agent) is not None:
        source, fix = "the provider's `max_tokens`", "lower it"
    else:
        source, fix = "the default reserve", "set `max_tokens` on the provider"
    get_logger().warning(
        f"the reply reserve of {reserve} tokens ({source}) leaves less than a tenth of "
        f"the {window}-token window of {getattr(provider, 'model_name', 'the model')}: "
        f"compacting at {floor} tokens instead. A request over {max(0, window - reserve)} "
        f"tokens leaves the reply less room than it asks for, and is rejected or answered "
        f"cut short; {fix}."
    )
    return floor


def _adopt_window(agent: Any, window: int | None) -> None:
    """Make a window the provider stated in a rejection the agent's own.

    Set on the provider rather than in the conversation: a window belongs to the
    deployment, and every conversation on it benefits — and remembered for that
    deployment (``remember_stated_window``), so a provider built again for the next
    turn starts from it. Only ever lowered — a declared window larger than the real
    one is the mistake the rejection just proved; a smaller one is a choice. An assumed
    one is no choice, and is replaced whatever its size; a rejection that states none
    makes it compact again (``doubt_assumed_window``).
    """
    provider = getattr(agent, "llm_provider", None)
    if provider is None:
        return
    if not window or window <= 0:
        doubt_assumed_window(provider)
        return
    remember_stated_window(provider, window)
    declared = _context_window(agent)
    if has_assumed_window(provider):
        forget_assumed_window(provider)
    elif declared is not None and declared <= window:
        return
    try:
        provider.context_window = window
    except Exception as exc:
        # A provider that refuses the attribute keeps working as it did.
        get_logger().debug(f"context window not adopted: {type(exc).__name__}: {exc}")
        return
    get_logger().info(
        f"context window of {getattr(provider, 'model_name', 'the model')} learned from "
        f"the provider's rejection: {window} tokens (declared: {declared or 'none'})"
    )


def _threshold(
    context_window: int,
    reserve_tokens: int,
    floor_tokens: int = 0,
    max_tokens: int | None = None,
) -> int:
    """Request size beyond which we act: the window less the reserve, never below
    ``floor_tokens`` (``_threshold_floor`` on the model's window) and never negative,
    and never above ``max_tokens`` (``CompactionPolicy.max_context_tokens``) when set:
    the cap is a choice, so it wins over the floor."""
    threshold = max(0, floor_tokens, context_window - reserve_tokens)
    return threshold if max_tokens is None else min(threshold, max_tokens)


def _history_text_size(event: Any) -> int:
    """How much text an event contributes, measured where it actually lives.

    A tool result keeps its payload in ``action.observation``, not in ``content``
    — measuring ``content`` would find almost nothing and the manual compaction
    would decide there was never anything worth dropping.
    """
    action = getattr(event, "action", None)
    observation = getattr(action, "observation", None) if action else None
    if observation:
        return len(str(observation))
    parts = getattr(event, "content", None) or []
    return sum(len(getattr(part, "text", "") or "") for part in parts)


_DROPPED_MARKER = "to save context"
"""Substring that identifies a placeholder this module wrote.

Needed so pruning can recognise its own work. Without it a second pass replaces
the placeholder with a placeholder *about the placeholder* — "1 lines", the file
name gone, the exit code gone — quietly destroying the very summary that made
the drop tolerable.
"""


def _already_dropped(message: LLMMessage) -> bool:
    content = message.content
    return isinstance(content, str) and content.startswith("[") and _DROPPED_MARKER in content


def _is_tool_result(message: LLMMessage) -> bool:
    return message.role == "tool" or message.tool_call_id is not None


def _carries_tool_calls(message: LLMMessage) -> bool:
    return bool(message.tool_calls)


class TokenBudgetSplitter(BaseModel):
    """Splits by walking backwards from the end until the budget runs out.

    One constraint dominates all the others: **never cut between a tool call and
    its result**. A model handed the result of a call it cannot see, or a call
    whose result has vanished, receives a malformed conversation — and providers
    reject it.
    """

    def split(
        self,
        messages: list[LLMMessage],
        *,
        policy: CompactionPolicy,
        estimator: TokenEstimator,
        keep_recent_tokens: int | None = None,
    ) -> Split:
        """``keep_recent_tokens`` replaces the policy's tail budget: what a
        strategy passes once it knows the window (``Budget.tail_tokens``)."""
        if not messages:
            return Split([], [], [])

        if keep_recent_tokens is None:
            keep_recent_tokens = policy.keep_recent_tokens
        head_size = self._head_size(messages, policy, estimator, keep_recent_tokens)
        head = messages[:head_size]
        rest = messages[head_size:]
        if not rest:
            return Split(head, [], [])

        cut = self._cut_point(rest, estimator=estimator, keep_recent_tokens=keep_recent_tokens)
        return Split(head, rest[:cut], rest[cut:])

    # --- internals --------------------------------------------------------

    @staticmethod
    def _head_size(
        messages: list[LLMMessage],
        policy: CompactionPolicy,
        estimator: TokenEstimator,
        keep_recent_tokens: int,
    ) -> int:
        """The system prompt plus the first ``protect_first_n``, up to one larger than the
        tail: a first message that size is no framing, and is left to the summary."""
        size = 1 if messages and messages[0].role == "system" else 0
        for message in messages[size : size + policy.protect_first_n]:
            if estimator.estimate_messages([message]) > keep_recent_tokens:
                break
            size += 1
        return size

    def _cut_point(
        self,
        rest: list[LLMMessage],
        *,
        estimator: TokenEstimator,
        keep_recent_tokens: int,
    ) -> int:
        """Index in ``rest`` where the tail begins: by budget alone.

        The last request is protected where it can be lost — from the summary
        (`TwoPhaseCompaction`); pruning only ever shortens tool output — and not
        by stretching the tail back to it. That stretch put every output of a
        long turn in the tail, and compaction found nothing to do exactly when
        one turn had filled the window.

        Only the last message may be a request larger than the whole tail: an older one
        that size (a pasted document) kept here could never be summarized, and every
        later request carried it whole.
        """
        spent = 0
        cut = len(rest)
        for index in range(len(rest) - 1, -1, -1):
            # Checked before consuming: the message that crosses the budget is kept.
            if spent > keep_recent_tokens:
                break
            size = estimator.estimate_messages([rest[index]])
            if index < len(rest) - 1 and size > keep_recent_tokens and _is_request(rest[index]):
                break
            spent += size
            cut = index
        return self._retreat_off_tool_boundary(rest, cut)

    @staticmethod
    def _retreat_off_tool_boundary(rest: list[LLMMessage], cut: int) -> int:
        """Retreat until the boundary no longer splits a call from its result.

        The cut lands badly in two ways: the tail starts with a result (its call
        would be in the middle), or the middle ends with a call (its result would
        be in the tail). Either way we retreat, pulling more into the tail:
        keeping too much always beats sending a malformed conversation.
        """
        while 0 < cut < len(rest) and (
            _is_tool_result(rest[cut]) or _carries_tool_calls(rest[cut - 1])
        ):
            cut -= 1
        return cut


class CompactionStrategy(ABC, BaseModel):
    """A way of making the conversation fit the window."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: ClassVar[str] = "abstract"

    acts: ClassVar[bool] = True
    """Whether this strategy can change anything.

    It exists because a front-end has to be able to tell the truth about *when*
    the conversation will be shortened, and "never" is a legitimate answer.
    Without it, with the inert strategy mounted by default, a CLI would announce
    a compaction that will not happen — and the reader would plan their work
    around an imaginary threshold."""

    caps_threshold: ClassVar[bool] = True
    """Whether ``CompactionPolicy.max_context_tokens`` lowers the threshold this
    strategy compacts at. ``AgenticCompaction`` says no: the model is asked to keep the
    context under the cap and compacts it itself, so the automatic compaction, which
    chooses nothing, waits until a request would not fit the window."""

    @abstractmethod
    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        """Return the list to send to the model.

        Must never raise: the caller treats a failure as "do not compress", and
        an oversized request is a smaller problem than a turn that dies inside
        context management.
        """

    def model_tools(self) -> list[Any]:
        """Tools this strategy offers the model, to compact on its own (``FunctionTool``s).

        None by default: the context manager offers what a strategy returns here
        (``ToolUseContextManager.get_tool_definitions``) and ``Agent.get_tool_by_name``
        resolves it, so a strategy that offers nothing changes no request."""
        return []

    def request_notice(self, plan: "CompactionPlan") -> str | None:
        """A line on the context's usage for the end of the request, or ``None``.

        Asked by the planner after ``assess`` with the plan it made, so the number is
        the one the threshold is checked against. ``None`` by default."""
        return None


class NoOpCompaction(CompactionStrategy):
    """Does nothing. Useful to switch off without dismantling the
    configuration, and as a baseline in tests."""

    type: ClassVar[str] = "noop"
    acts: ClassVar[bool] = False

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        return CompactionOutcome(messages=messages, changed=False)


class Compactor(BaseModel):
    """Measures, decides, and on request shortens.

    It is **not** a ``ContextManager`` wrapping another one, and the first draft
    was. The flaw in that shape: ``get_context`` is not a generator, so a
    compaction hidden inside it cannot emit events — and the only way to let a
    front-end know was to pass a note through ``context.state``, i.e. a service
    channel instead of the framework's own. For an operation that loses
    information and will take seconds, being invisible is a defect.

    So a planner drives it in five lines: ask whether it is needed, announce,
    apply, announce the result. The six ``ContextManager`` classes stay untouched.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    policy: CompactionPolicy = CompactionPolicy()
    strategy: CompactionStrategy = Field(default_factory=lambda: AgenticCompaction())
    """The model chooses what to compact, with ``compact_context``, and is asked to
    keep its context under ``AgenticCompaction.target_tokens``; at the threshold its
    fallback, ``two_phase``, prunes and summarizes as it would on its own.

    It was inert once, on the reasoning that a behaviour change should be opted
    into. That reasoning was wrong: at the threshold the alternative is not
    "leave things alone" — it is a rejected request and a lost turn.

    `agentic` rather than `two_phase`, the default before it, because evaluated
    against it, it did better: the model knows which stretch of its work it is done
    with, a size does not. `two_phase`, `prune_only` and `noop` remain selectable for
    anyone who wants no extra tool, no model call on this path, or nothing at all.
    """
    estimator: Any = Field(default_factory=lambda: HeuristicEstimator())
    """Replaceable: the heuristic by default, or anything with the same three methods."""

    @property
    def active(self) -> bool:
        """Whether a compaction can actually happen.

        Being enabled is not enough: with an inert strategy the answer to "how
        much is left" is "it will not happen", and it has to be said that way."""
        return self.policy.enabled and self.strategy.acts

    @property
    def strategy_name(self) -> str | None:
        return type(self.strategy).type if self.active else None

    def assess(
        self,
        messages: list[LLMMessage],
        agent: Any,
        *,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        state: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> CompactionPlan:
        """Synchronous and cheap: it calls nobody.

        Decides on the whole request, the total ``usage_metadata`` reports:
        ``messages`` is the conversation a strategy may shorten; ``tool_defs`` and
        ``turn_context`` travel with every request and are only counted. Deciding
        on the conversation alone is how a CLI announced "compaction in ~0
        tokens" over requests that then went out uncompacted.
        """
        if not self.policy.enabled:
            return CompactionPlan(needed=False, reason="disabled")
        if not self.strategy.acts:
            # Named before the window check on purpose: without a strategy,
            # configuring a window would change nothing, so the message must
            # name the first thing to fix rather than the first thing checked.
            return CompactionPlan(needed=False, reason="no compaction strategy")

        window = _context_window(agent)
        if window is None:
            return CompactionPlan(needed=False, reason="model context window unknown")

        budget = self._budget(
            messages, tool_defs, turn_context, state, agent, window=window, key=key
        )
        provider = getattr(agent, "llm_provider", None)
        if not budget.over_threshold:
            return CompactionPlan(
                needed=False, budget=budget, reason="below threshold", llm_provider=provider
            )
        return CompactionPlan(
            needed=True,
            budget=budget,
            llm_provider=provider,
            reason=(
                f"{budget.current_tokens} estimated tokens over the "
                f"{budget.threshold_tokens} threshold"
            ),
        )

    def overflow_plan(
        self,
        messages: list[LLMMessage],
        agent: Any,
        *,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        state: dict[str, Any] | None = None,
        error: BaseException | None = None,
        key: str | None = None,
    ) -> CompactionPlan | None:
        """The compaction to run after the provider rejected a request as too long.

        Needs no declared window: the rejection is the signal, and a stronger one
        than any number in a configuration. The estimate counted less than the
        provider did, so a threshold built on it cannot be trusted either; the
        target is half the estimate, reached only by actually shortening the
        conversation. And a provider nobody declared a window for is the one
        most likely to be rejected. `None` when no compaction can happen at all:
        switched off, or an inert strategy.

        When the rejection states the model's window, the provider adopts it (see
        ``_adopt_window``): the next requests are then compacted before they are
        rejected.
        """
        if not self.active:
            return None
        if error is not None:
            _adopt_window(agent, context_limit_from_error(error))
        budget = self._budget(messages, tool_defs, turn_context, state, agent, window=None, key=key)
        return CompactionPlan(
            needed=True,
            budget=budget,
            reason="the provider rejected the request as too long",
            rejected=True,
            llm_provider=getattr(agent, "llm_provider", None),
        )

    def _budget(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        state: dict[str, Any] | None,
        agent: Any,
        *,
        window: int | None,
        key: str | None = None,
    ) -> Budget:
        """The request measured: estimated, plus the correction the provider's last
        count gives it. ``window`` ``None`` after a rejection: not the model's window
        then, but the one whose threshold is half the request, which is all a strategy
        reads from it."""
        conversation = int(self.estimator.estimate_messages(messages))
        fixed = int(self.estimator.estimate_messages(turn_context or []))
        fixed += int(self.estimator.estimate_tool_definitions(tool_defs or []))
        correction, base = self._anchor(state, agent, key)
        current = conversation + fixed + correction
        reserve = _reserve(self.policy, agent)
        return Budget(
            context_window=window if window is not None else reserve + current // 2,
            reserve_tokens=reserve,
            current_tokens=current,
            fixed_tokens=fixed,
            message_tokens=conversation,
            correction_tokens=correction,
            correction_base_tokens=base,
            threshold_floor_tokens=(
                _threshold_floor(self.policy, agent, window, reserve) if window is not None else 0
            ),
            max_context_tokens=self._threshold_cap,
            target_tokens=None if self.strategy.caps_threshold else self._target_tokens,
            estimator=self.estimator,
        )

    @property
    def _target_tokens(self) -> int | None:
        """The size the model is asked to keep the request under, under a strategy that
        lets it compact: ``CompactionPolicy.max_context_tokens`` when set, else the
        strategy's own (``AgenticCompaction.target_tokens``)."""
        if self.policy.max_context_tokens is not None:
            return self.policy.max_context_tokens
        target = getattr(self.strategy, "target_tokens", None)
        return target if isinstance(target, int) else None

    @property
    def _threshold_cap(self) -> int | None:
        """``CompactionPolicy.max_context_tokens`` when it lowers the threshold."""
        return self.policy.max_context_tokens if self.strategy.caps_threshold else None

    def observe(
        self,
        usage: dict[str, Any] | None,
        measured: dict[str, Any] | None,
        state: dict[str, Any] | None,
        agent_name: str,
        provider: Any = None,
    ) -> bool:
        """Remember what the provider counted for the request just answered, and say
        whether it was kept.

        ``measured`` is the ``usage_metadata`` that went out with that request. From
        then on the size of a request is the provider's count of the last one plus
        an estimate of what was added since: the error of the estimate stays on the
        addition, instead of on the whole conversation. Arithmetically it is the
        estimate plus a fixed correction, reported minus estimated, kept for the
        rendering it was counted on (carried over a compaction, see ``run``) and for
        ``provider``'s deployment alone.

        Not the calibration this replaces: that multiplied every estimate by a
        ratio learned on other text, so prose made dense text look small.

        The model took the request and answered it, so a window assumed for ``provider``
        smaller than the two counts together is raised to them (`raise_assumed_window`).
        """
        reported = reported_prompt_tokens(usage)
        raw = (measured or {}).get(CONTEXT_USAGE_METADATA_KEY) or {}
        estimated = int(raw.get("message_tokens") or 0) + int(
            raw.get("tool_definition_tokens") or 0
        )
        if state is None or reported is None or estimated <= 0:
            return False
        low, high = _ANCHOR_RATIO
        if not low <= reported / estimated <= high:
            get_logger().warning(
                f"provider token count ignored for {agent_name}: {reported} reported "
                f"against {estimated} estimated"
            )
            return False
        answer = TokenUsage.from_provider(usage)
        raise_assumed_window(provider, reported + ((answer and answer.output_tokens) or 0))
        state.setdefault(_ANCHORS_KEY, {})[agent_name] = {
            "reported": reported,
            "estimated": estimated,
            "generation": read_record(state, agent_name).generation,
            "deployment": _deployment(provider),
        }
        return True

    def _anchor(
        self, state: dict[str, Any] | None, agent: Any, key: str | None = None
    ) -> tuple[int, int]:
        """``(correction, the estimate it was measured on)`` for the history as it
        renders now. ``(0, 0)`` without a count, after a change to the record that
        did not carry it, or when another deployment counted it: a ``/model``, a
        conversation resumed on another model, a model the gateway replaced."""
        name = key or getattr(agent, "name", None)
        if not state or not name:
            return 0, 0
        anchor = _lookup(state.get(_ANCHORS_KEY), name)
        if not isinstance(anchor, dict):
            return 0, 0
        if anchor.get("generation") != read_record(state, name).generation:
            return 0, 0
        if anchor.get("deployment") != _deployment(getattr(agent, "llm_provider", None)):
            return 0, 0
        try:
            reported, estimated = int(anchor["reported"]), int(anchor["estimated"])
        except (KeyError, TypeError, ValueError):
            return 0, 0
        return reported - estimated, estimated

    def _carry_anchor(
        self, state: dict[str, Any] | None, agent_name: str, generation: int, dropped: int
    ) -> int:
        """Carry the last count over a compaction that dropped ``dropped`` estimated
        tokens of the conversation; return how much of the correction went with them.

        Without it a compaction retired the count, and the request it produced went
        out measured on the estimate alone, while the compaction had judged it with
        the whole correction: two bases for one request. Carried, the request that
        goes out, a recovery from its rejection and the result reported all read the
        same number until the next response counts again. Only a count that described
        the rendering before the compaction (``generation``) is carried.
        """
        if state is None:
            return 0
        anchor = _lookup(state.get(_ANCHORS_KEY), agent_name)
        now = read_record(state, agent_name).generation
        if not isinstance(anchor, dict) or anchor.get("generation") != generation:
            return 0
        if now == generation:
            return 0
        try:
            reported, estimated = int(anchor["reported"]), int(anchor["estimated"])
        except (KeyError, TypeError, ValueError):
            return 0
        correction, base = _rescale(reported - estimated, estimated, dropped)
        state.setdefault(_ANCHORS_KEY, {})[agent_name] = {
            **anchor,
            "reported": base + correction,
            "estimated": base,
            "generation": now,
        }
        return reported - estimated - correction

    def carry_count(
        self, state: dict[str, Any] | None, key: str, generation: int, dropped: int
    ) -> int:
        """Carry the provider's last count over a change to the record made outside
        ``run`` (``compact_context``): ``_carry_anchor``."""
        return self._carry_anchor(state, key, generation, dropped)

    def request_notice(
        self, plan: CompactionPlan, tool_defs: list[dict[str, Any]] | None
    ) -> str | None:
        """The strategy's line on the context's usage, when it offered the model a tool
        to act on it in this request (``tool_defs``): a line pointing to a tool the
        model does not have would only mislead it."""
        if not self.offers_model_tools(tool_defs):
            return None
        return self.strategy.request_notice(plan)

    def offers_model_tools(self, tool_defs: list[dict[str, Any]] | None) -> bool:
        """Whether a tool of the strategy (``model_tools``) is among ``tool_defs``."""
        if not self.active:
            return False
        offered = {(definition.get("function") or {}).get("name") for definition in tool_defs or []}
        return any(tool.name in offered for tool in self.strategy.model_tools())

    async def apply(
        self,
        messages: list[LLMMessage],
        plan: CompactionPlan,
        state: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> CompactionOutcome:
        """Apply the strategy, for ``key``'s record (``compaction_key``). Never raises.

        A failure means "do not compress": the oversized request goes out anyway
        and the provider will reject it with a readable error, which is a smaller
        problem than a turn dying inside context management.
        """
        if not plan.needed or plan.budget is None:
            return CompactionOutcome(messages=messages, changed=False)
        try:
            outcome = await self.strategy.compact(
                messages,
                budget=plan.budget,
                policy=self.policy,
                state=state if state is not None else {},
                llm_provider=plan.llm_provider,
                record_key=key,
            )
        except Exception as exc:
            get_logger().warning(f"compaction failed, sending uncompacted: {type(exc).__name__}")
            get_logger().debug(f"compaction failure detail: {exc}")
            return CompactionOutcome(messages=messages, changed=False)

        if outcome.changed:
            after = plan.budget.tokens_for(outcome.messages)
            get_logger().info(
                f"context compacted: {plan.budget.current_tokens} -> {after} estimated tokens"
            )
        return outcome

    def replay(
        self, messages: list[LLMMessage], state: dict[str, Any] | None, agent_name: str
    ) -> list[LLMMessage]:
        """Re-apply what has already been dropped for this agent.

        Called on every render, before the threshold is even considered, because
        the message list is rebuilt from events each turn and would otherwise
        arrive with the full text restored. Cheap when the record is empty, which
        is the common case.
        """
        record = read_record(state, agent_name)
        if not record.pruned_event_ids and not record.summaries and not record.excluded:
            return messages

        out = messages
        if record.summaries:
            # The summaries go back first. They remove messages, so pruning what
            # survives afterwards is both cheaper and correct — pruning messages
            # that are about to disappear would be work thrown away.
            out = restore_summaries(out, record.summaries)

        if record.excluded:
            out = _with_exclusion_notes(out, record.excluded)

        if record.pruned_event_ids:
            # The strategy's own pruner when it has one, so the placeholder text
            # stays identical to what the threshold path writes. A fallback when
            # it does not — including `noop`: a decision already taken stands
            # regardless of which strategy is mounted now, and un-pruning on a
            # configuration change would restore text the agent has already been
            # told is gone.
            pruner = getattr(self.strategy, "pruner", None) or ToolResultPruner()
            out, pruned, _ = pruner.prune_recorded(out, set(record.pruned_event_ids))
            if pruned:
                get_logger().debug(
                    f"replayed {pruned} previously dropped tool outputs for {agent_name}"
                )
        return out

    def request_from_history(
        self,
        events: list[Any],
        state: dict[str, Any] | None,
        agent_name: str,
        rendered: list[LLMMessage] | None = None,
        key: str | None = None,
    ) -> BaseEvent:
        """Compact on request, working on the history rather than on messages.

        Deliberately not the threshold path. It runs before anything is rendered,
        so it selects by event: the most recent `keep_recent_tool_results` are
        left alone and the older large ones are recorded as dropped. The effect
        lands on the next request, when the record is replayed — which is also why
        it lasts, whereas a compaction of a transient message list would not.

        ``rendered`` is the conversation as the next request would render it.
        Given, the event carries ``tokens_saved``: the record replayed onto it
        before and after, so the saving is counted on the text the model reads, plus
        the share of the measured correction that went with it (``_carry_anchor``).

        Returns the event to show, always: "nothing to compact" is an answer, and
        a command that stays silent looks broken. The record is ``key``'s
        (``compaction_key``), ``agent_name``'s when not given.
        """
        author, agent_name = agent_name, key or agent_name
        candidates = [
            event
            for event in events
            if getattr(event, "event_type", None)
            in (ExecutionEventType.TOOL_END, ExecutionEventType.AGENT_END)
            and getattr(event, "event_id", None)
        ]
        already = set(read_record(state, agent_name).pruned_event_ids)
        older = candidates[: -self.policy.keep_recent_tool_results or None]
        chosen = [
            event.event_id
            for event in older
            if event.event_id not in already
            and _history_text_size(event) > self.policy.prune_tool_results_over_chars
        ]

        def size() -> int | None:
            if rendered is None:
                return None
            return self.tokens_after(self.replay(rendered, state, agent_name))

        generation = read_record(state, agent_name).generation
        before = size()
        if chosen:
            add_to_record(state, agent_name, chosen)
            note = f"context compacted: {len(chosen)} old tool outputs dropped"
        elif already:
            note = "nothing further to compact: the older tool outputs are already dropped"
        else:
            note = "nothing to compact yet: no old tool output large enough to be worth dropping"

        metadata: dict[str, Any] = {
            "changed": bool(chosen),
            "events_dropped": len(chosen),
            "requested": True,
        }
        after = size()
        if before is not None and after is not None:
            dropped = before - after
            metadata["tokens_saved"] = dropped + self._carry_anchor(
                state, agent_name, generation, dropped
            )

        get_logger().info(f"manual compaction for {agent_name}: {len(chosen)} events recorded")
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[Part(text=note)],
            metadata=metadata,
        )

    def tokens_after(self, messages: list[LLMMessage]) -> int:
        return int(self.estimator.estimate_messages(messages))

    # --- for a planner to use ---------------------------------------------
    #
    # The `yield` has to live in the planner's generator, but everything else
    # lives here. The reason is concrete: `ToolUseWithThoughtPlannerStrategy` was
    # a full copy of its parent's loop, so logic written inside one of them was
    # silently missing from the other — which is exactly how this measurement
    # came to not work on the planner the CLI actually uses. They share one loop
    # now; keeping the logic here still keeps it usable by any other planner.

    def start_event(self, plan: CompactionPlan, author: str) -> BaseEvent:
        """The announcement, to emit **before** acting.

        Before and not after because with a summarizing strategy there is a
        multi-second pause here, and an agent stopped without explanation looks
        stuck.
        """
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTION_START,
            author=author,
            content=[Part(text="Compacting the conversation to fit the context window")],
            metadata={
                "tokens_before": plan.current_tokens,
                "threshold_tokens": plan.threshold_tokens,
                "rejected": plan.rejected,
            },
        )

    async def run(
        self,
        messages: list[LLMMessage],
        plan: CompactionPlan,
        state: dict[str, Any] | None,
        author: str,
        key: str | None = None,
    ) -> tuple[list[LLMMessage], BaseEvent]:
        """Apply and return ``(messages, closing event)``; the record and anchor are
        ``key``'s (``compaction_key``), ``author``'s when not given."""
        key = key or author
        before = plan.current_tokens
        outcome = await self.apply(messages, plan, state, key)
        after = (
            plan.budget.tokens_for(outcome.messages)
            if plan.budget is not None
            else self.tokens_after(outcome.messages)
        )
        generation = read_record(state, key).generation
        if outcome.pruned_event_ids:
            # Recorded so the automatic path is monotonic too: without this the
            # same decision is recomputed every turn and reverses itself the
            # moment the conversation dips back below the threshold.
            add_to_record(state, key, outcome.pruned_event_ids)
        if outcome.summary and outcome.summarized_event_ids:
            # The expensive one. Recorded so it is paid for once: re-summarizing
            # every render would cost a request per turn and hand the model a
            # different context each time for the same history.
            record_summary(
                state,
                key,
                outcome.summary,
                outcome.summarized_event_ids,
                outcome.reasoning_summary,
                summary_id=outcome.summary_id,
            )
        if plan.budget is not None:
            # The next request is measured on the rendering this produced: carried,
            # the count keeps the share of its correction that belongs to the text
            # kept, which is the share `after` was computed with.
            self._carry_anchor(
                state,
                key,
                generation,
                plan.budget.message_tokens - self.tokens_after(outcome.messages),
            )

        # Did it actually get under the limit? "I pruned something" and "the
        # request will now fit" are different claims, and only the second one is
        # what anybody wanted. Reporting the first as success is how a session
        # dies on a rejected request right after being told the context was
        # compacted.
        threshold = plan.threshold_tokens
        sufficient = threshold is None or after <= threshold
        if not sufficient:
            get_logger().warning(
                f"compaction did not get under the limit for {author}: {after} tokens "
                f"against a {threshold} threshold — dropping tool output is no longer "
                "enough, the conversation itself is now the bulk of the context"
            )
        done = BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[Part(text=outcome.note or "context compacted")],
            metadata={
                "tokens_before": before,
                "tokens_after": after,
                # False when the strategy found nothing to do: saying so avoids
                # implying a recovery that did not happen, which is how people
                # stop investigating a session that is still too large.
                "changed": outcome.changed,
                # False when the result is still over the limit. Distinct from
                # `changed` on purpose: a compaction can prune plenty and still
                # not be enough, and past a certain point `prune_only` always
                # finds one fresh tool output to drop while the total keeps
                # climbing. Whoever reads this is the one who can act — by
                # summarizing, or by starting a new conversation.
                "sufficient": sufficient,
                "threshold_tokens": threshold,
                # Against the stand-in threshold of a rejection: how the turn goes on
                # is the planner's to say (a retry, or a refusal).
                "rejected": plan.rejected,
                "request_tokens": self._request_tokens(outcome.messages, plan.budget),
            },
        )
        return outcome.messages, done

    def _request_tokens(self, messages: list[LLMMessage], budget: Budget | None) -> int | None:
        """The current request with what every request carries, counted as the threshold
        is (with its share of the correction): over the threshold, no compaction can get
        under it."""
        requests = _last_requests(messages, 1)
        if budget is None or not requests:
            return None
        system = [m for m in messages if m.role == "system"]
        return budget.tokens_for(system + requests)

    def usage_metadata(
        self,
        messages: list[LLMMessage],
        tool_defs: list[dict[str, Any]] | None,
        agent: Any,
        state: dict[str, Any] | None = None,
        turn_context: list[LLMMessage] | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        """The context measurement, ready for ``LLM_START`` metadata.

        ``turn_context`` is what the turn injected into ``messages``; the recalled
        memories in it are counted apart, so a front-end can say how much of the
        request they are. The total is the same.

        Computed like ``assess`` computes its total, so the usage a front-end
        shows and the number the threshold is checked against are one number.
        Threshold and strategy name only when a compaction will actually happen:
        a threshold announced and never reached is misinformation. Against a window that is
        a lower bound only a rejection compacts (`waits_for_rejection`), or
        ``max_context_tokens``, which is then the threshold: without it, the strategy is
        named without a threshold.
        """
        window = _context_window(agent)
        memory = [m for m in (turn_context or []) if getattr(m, "part", None) == "memory"]
        threshold = None
        lower_bound = window_is_lower_bound(getattr(agent, "llm_provider", None))
        if self.active and window is not None:
            # The same cap `_budget` gives the threshold: under a strategy that lets
            # the model compact (`caps_threshold` false) the policy's cap is the size
            # the model is asked to keep under, not the threshold checked here.
            cap = self._threshold_cap
            reserve = _reserve(self.policy, agent)
            floor = _threshold_floor(self.policy, agent, window, reserve)
            threshold = _threshold(window, reserve, floor, cap)
            # A lower bound is no limit: the cap alone compacts, at its own size even
            # when the window less the reserve is smaller.
            if lower_bound:
                threshold = cap
        usage = measure(
            messages,
            tool_defs,
            memory_tokens=self.estimator.estimate_messages(memory) if memory else 0,
            memory_entries=sum(
                1
                for m in memory
                for line in str(m.content or "").splitlines()
                if line.startswith("- ")
            ),
            estimator=self.estimator,
            context_window=window,
            threshold_tokens=threshold,
            strategy=self.strategy_name,
            correction_tokens=self._anchor(state, agent, key)[0],
        )
        get_logger().debug(
            f"context usage: {usage.total_tokens} tokens "
            f"({usage.message_tokens} messages + {usage.tool_definition_tokens} "
            f"definitions of {len(tool_defs or [])} tools, estimated; "
            f"{usage.correction_tokens:+d} measured), window "
            f"{usage.context_window or 'unknown'}"
        )
        return {CONTEXT_USAGE_METADATA_KEY: usage.model_dump()}

    # --- messages no request can carry ---------------------------------------
    #
    # A message larger than the window is not shortened: it is excluded from every
    # later request, a one-line note in its place, or every request would carry it
    # and be rejected.

    def oversized_requests(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None = None,
        turn_context: list[LLMMessage] | None = None,
        window: int | None = None,
        window_stated: bool = True,
        include_assumed: bool = False,
    ) -> dict[str, int]:
        """The requests over ``window``, by event id, with their estimated tokens (no
        correction); without ``window``, over twice the agent's context window unless
        that window is assumed, which a rejection decides on (counted all the same with
        ``include_assumed``). Each is counted together with what every request carries (system
        prompt, turn context, tool definitions) when ``window_stated``; alone when
        ``window`` is half a rejected request, which already holds all that."""
        context_window = window
        limit = window
        if window is None and (
            include_assumed or not has_assumed_window(getattr(agent, "llm_provider", None))
        ):
            context_window = _context_window(agent)
            if context_window is not None:
                # The estimate counts prose at up to about twice its tokens: only past
                # twice the window is a message surely over it.
                limit = 2 * context_window
        if not self.active or limit is None or context_window is None:
            return {}
        fixed = 0
        if window_stated:
            fixed += int(
                self.estimator.estimate_messages([m for m in messages if m.role == "system"])
            )
            fixed += int(self.estimator.estimate_messages(turn_context or []))
            fixed += int(self.estimator.estimate_tool_definitions(tool_defs or []))
            # Over the window by themselves: no message is to blame.
            if fixed >= context_window:
                return {}
        found: dict[str, int] = {}
        for message in messages:
            if not message.source_event_id or not _is_request(message):
                continue
            tokens = int(self.estimator.estimate_messages([message]))
            if fixed + tokens > limit:
                found[message.source_event_id] = tokens
        return found

    def waits_for_rejection(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        budget: Budget | None = None,
    ) -> bool:
        """Whether compaction waits for a rejection to say where an assumed window is: for
        a request a declared window of its size would refuse, or once the window is a
        lower bound (`window_is_lower_bound`). A request over ``max_context_tokens`` (``budget``'s) is compacted all the same:
        the cap is a choice, not a guess."""
        provider = getattr(agent, "llm_provider", None)
        if not has_assumed_window(provider) or (budget is not None and budget.over_cap):
            return False
        return window_is_lower_bound(provider) or bool(
            self.oversized_requests(messages, agent, tool_defs, turn_context, include_assumed=True)
        )

    def exclude_oversized(
        self,
        messages: list[LLMMessage],
        agent: Any,
        tool_defs: list[dict[str, Any]] | None,
        turn_context: list[LLMMessage] | None,
        state: dict[str, Any] | None,
        key: str,
        window: int | None = None,
        window_stated: bool = True,
        rejected: bool = False,
        own_requests: set[str] | None = None,
    ) -> tuple[list[LLMMessage], BaseEvent | None]:
        """Exclude the ``oversized_requests`` and return the messages without them, with
        the event to yield (``None`` when none is over). The event is a
        ``REQUEST_TOO_LONG`` refusal ending the turn when the agent's current request is
        among them (see ``own_requests``), a ``CONTEXT_COMPACTED`` otherwise. A refusal
        quotes ``window`` only when stated; ``rejected`` says a rejection came first."""
        oversized = self.oversized_requests(
            messages, agent, tool_defs, turn_context, window, window_stated
        )
        # Already a note: excluded again, nothing would change and the retry would loop.
        done = read_record(state, key).excluded
        oversized = {k: v for k, v in oversized.items() if k not in done}
        if not oversized:
            return messages, None
        messages = self.exclude(messages, oversized, state, key)
        current = current_request_id(messages, own_requests)
        if current in oversized:
            window = window or _context_window(agent)
            return messages, self.request_too_long_refusal(
                oversized[current], window if window_stated else None, agent.name, rejected
            )
        return messages, self.exclusion_event(oversized, agent.name)

    def exclude_last_or_refuse(
        self,
        conversation: list[LLMMessage],
        state: dict[str, Any] | None,
        key: str,
        author: str,
        rejected_tokens: int,
        own_requests: set[str] | None = None,
    ) -> BaseEvent:
        """The event for a rejected request nothing could shorten. When the last message
        is a request over half the rejected one (``rejected_tokens``, estimated), it is
        excluded: the turn ends if it is the agent's current request (``own_requests``),
        and goes on without it otherwise. Else the turn ends with
        ``CONVERSATION_TOO_LONG``: a smaller message is not to blame."""
        last = conversation[-1] if conversation else None
        tokens = int(self.estimator.estimate_messages([last])) if last is not None else 0
        if (
            last is not None
            and last.source_event_id
            and _is_request(last)
            and tokens > rejected_tokens // 2
            # Already a note: excluded again, nothing would change and the retry would loop.
            and last.source_event_id not in read_record(state, key).excluded
        ):
            excluded = {last.source_event_id: tokens}
            self.exclude(conversation, excluded, state, key)
            # A sub-agent's report, say: the request goes again without it.
            if last.source_event_id != current_request_id(conversation, own_requests):
                return self.exclusion_event(excluded, author)
            return self.refusal(
                REQUEST_TOO_LONG,
                "The model rejected the request as too long, and the conversation cannot be "
                "shortened further: the request was not sent, and is left out of this "
                "conversation. A shorter one, or a file to read instead, can be sent.",
                author,
                rejected=True,
            )
        return self.refusal(
            CONVERSATION_TOO_LONG,
            "The model rejected the request as too long, and the conversation cannot be "
            "shortened further. Start a new conversation.",
            author,
            rejected=True,
        )

    def exclude(
        self,
        messages: list[LLMMessage],
        excluded: dict[str, int],
        state: dict[str, Any] | None,
        key: str,
    ) -> list[LLMMessage]:
        """Record ``excluded`` for ``key`` and return ``messages`` without their text:
        every later request replays it (``replay``). The measured correction is retired
        with the change, as for any change to the record not made by ``run``."""
        record_exclusion(state, key, excluded)
        get_logger().info(f"{len(excluded)} message(s) too long for the window excluded")
        return _with_exclusion_notes(messages, excluded)

    def refusal(self, code: str, text: str, author: str, rejected: bool = False) -> BaseEvent:
        """The event ending a turn whose request cannot be sent (``REQUEST_TOO_LONG``,
        ``CONVERSATION_TOO_LONG``), with ``rejected`` in its metadata when the provider
        rejected it: the window in use is then no fact about the model."""
        return BaseEvent(
            event_type=ExecutionEventType.ERROR_OCCURRED,
            author=author,
            content=[Part(text=text)],
            error_code=code,
            error_message=text,
            metadata={"rejected": True} if rejected else {},
        )

    def request_too_long_refusal(
        self, tokens: int, window: int | None, author: str, rejected: bool = False
    ) -> BaseEvent:
        """The request alone is over the window, quoted only when known: a stand-in for
        one (half a rejected request) is no fact about the model."""
        size = (
            f"the model's context window holds {window:,}"
            if window
            else "the model rejected the request as too long"
        )
        return self.refusal(
            REQUEST_TOO_LONG,
            f"The request is about {tokens:,} tokens and {size}: it was not sent, and is "
            "left out of this conversation. A shorter one, or a file to read instead, can "
            "be sent.",
            author,
            rejected,
        )

    def exclusion_event(self, excluded: dict[str, int], author: str) -> BaseEvent:
        """Earlier messages were excluded and the turn goes on: said, not silent."""
        sizes = ", ".join(f"~{tokens:,}" for tokens in excluded.values())
        return BaseEvent(
            event_type=ExecutionEventType.CONTEXT_COMPACTED,
            author=author,
            content=[
                Part(text=f"an earlier message ({sizes} tokens) does not fit the window: left out")
            ],
            metadata={"changed": True, "excluded": dict(excluded)},
        )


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


# ---------------------------------------------------------------------------
# The deterministic phase
# ---------------------------------------------------------------------------

_EXIT_CODE = re.compile(r"exit code:\s*(-?\d+)", re.IGNORECASE)


class ToolResultPruner(BaseModel):
    """Replaces old tool results with a line saying what they were.

    This is the phase that recovers most of the space in all three harnesses we
    compared against, and it costs no model call. In an agent it is tool output
    that inflates the context: the conversation text is comparatively small.

    The placeholder is **not** a bare `[removed]`. Without knowing what was there
    and how it went, the model would re-run the command — and the pruning would
    have cost time instead of buying space. For a tool's result it also gives the
    call that reads it back (`LLMMessage.read_back`, set by the context manager),
    for when the model needs what it said.

    Trap found by accident: the placeholder starts with ``[``, which rich reads
    as a style tag. Not a problem today — this text goes to the model, and the
    CLI renders events, not the compacted list — but anyone printing it through
    rich with markup on would watch it disappear.
    """

    def prune(self, messages: list[LLMMessage], *, over_chars: int) -> tuple[list[LLMMessage], int]:
        """Return ``(messages, how many pruned)``. Originals are not modified."""
        out, count, _ = self.prune_reporting(messages, over_chars=over_chars)
        return out, count

    def prune_reporting(
        self, messages: list[LLMMessage], *, over_chars: int
    ) -> tuple[list[LLMMessage], int, list[str]]:
        """As `prune`, and also says *which events* it dropped.

        The count and the id list are not the same number: a message rendered
        from no identifiable event is still pruned, it just cannot be remembered.
        Returning both keeps that difference visible instead of implying the
        record covers everything.
        """
        return self._apply(messages, keep=lambda message: len(str(message.content)) <= over_chars)

    def prune_recorded(
        self, messages: list[LLMMessage], event_ids: set[str]
    ) -> tuple[list[LLMMessage], int, list[str]]:
        """Re-apply a decision already taken, whatever the size of the text.

        Size is irrelevant here: the question is no longer "is this big enough to
        be worth dropping" but "was this already dropped". Asking the first
        question again would quietly restore anything that had shrunk.
        """
        return self._apply(
            messages,
            keep=lambda message: getattr(message, "source_event_id", None) not in event_ids,
        )

    def _apply(
        self, messages: list[LLMMessage], *, keep: Callable[[LLMMessage], bool]
    ) -> tuple[list[LLMMessage], int, list[str]]:
        pruned = 0
        event_ids: list[str] = []
        out: list[LLMMessage] = []
        for message in messages:
            if (
                not _is_tool_result(message)
                or not isinstance(message.content, str)
                or _already_dropped(message)
                or keep(message)
            ):
                out.append(message)
                continue
            replacement = message.model_copy(deep=True)
            replacement.content = self._placeholder(message)
            out.append(replacement)
            pruned += 1
            source = getattr(message, "source_event_id", None)
            if source:
                event_ids.append(source)
        return out, pruned, event_ids

    def _placeholder(self, message: LLMMessage) -> str:
        content = message.content if isinstance(message.content, str) else ""
        lines = content.count("\n") + 1
        name = message.name or "tool"

        outcome = ""
        found = _EXIT_CODE.search(content)
        if found:
            outcome = f", exit {found.group(1)}"

        recovery = f" Read it again with {message.read_back}" if message.read_back else ""

        return f"[{name} output dropped {_DROPPED_MARKER} — {lines} lines{outcome}.{recovery}]"


def _prune_irrelevant_first(
    pruner: ToolResultPruner, messages: list[LLMMessage], state: dict[str, Any]
) -> tuple[list[LLMMessage], int, list[str]]:
    """Drop what a decision model judged no longer needed, before size is considered.

    `decisions/context.py` leaves its verdict on `context.state`; this re-uses
    `prune_recorded`, which already exists to re-apply a decision by event id.
    An empty verdict — no model, nothing confident — returns the input and the
    size rule does all the work, exactly as before.
    """
    from domyn.agents.decisions.context import irrelevant_ids

    ids = irrelevant_ids(state)
    if not ids:
        return messages, 0, []
    return pruner.prune_recorded(messages, ids)


class PruneOnlyCompaction(CompactionStrategy):
    """The deterministic phase only: no model call.

    Not a stepping stone towards something better. It is the right answer for
    anyone who does not want extra spend or non-determinism on the critical path,
    and it will be the fallback of a summarizing strategy when the summary fails.
    """

    type: ClassVar[str] = "prune_only"

    splitter: TokenBudgetSplitter = TokenBudgetSplitter()
    pruner: ToolResultPruner = ToolResultPruner()

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        split = self.splitter.split(
            messages,
            policy=policy,
            estimator=budget.estimator,
            keep_recent_tokens=budget.tail_tokens(policy.keep_recent_tokens),
        )
        if not split.has_middle:
            # Everything is protected or in the tail: nothing to act on, and
            # saying so beats returning a "changed" list identical to the input.
            return CompactionOutcome(messages=messages, changed=False)

        earlier, by_relevance, relevance_ids = _prune_irrelevant_first(
            self.pruner, split.head + split.middle, state
        )
        head_and_middle, by_size, size_ids = self.pruner.prune_reporting(
            earlier, over_chars=policy.prune_tool_results_over_chars
        )
        pruned = by_relevance + by_size
        event_ids = relevance_ids + size_ids
        if not pruned:
            return CompactionOutcome(messages=messages, changed=False)

        return CompactionOutcome(
            messages=head_and_middle + split.tail,
            changed=True,
            note=f"context compacted: {pruned} old tool outputs dropped",
            pruned_event_ids=event_ids,
        )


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

_SUMMARY_TAG = re.compile(r"<summary>(.*?)(?:</summary>|<reasoning>|\Z)", re.DOTALL)
_REASONING_TAG = re.compile(r"<reasoning>(.*?)(?:</reasoning>|\Z)", re.DOTALL)


class SummaryReasoning(StrEnum):
    """What the summarizer does with the model's reasoning (`reasoning_content`).

    Only reasoning the provider sends back is on the messages (`send_reasoning`,
    `reasoning_key_in_use`); without it the three read the same. The short thought
    of each call is not this reasoning: it is the call's own `reasoning` argument,
    read in every mode when a message has no text of its own.
    """

    IGNORE = "ignore"
    """Not read: the summary is written from the messages' text, calls and short
    thoughts."""

    READ = "read"
    """Read in place of the short thoughts, for a fuller account of why; the summary
    is still the one user message."""

    CARRY = "carry"
    """Read, and summarized in a part of its own, which is put before the reasoning of
    the first assistant message after the summary: the line of thought the model
    continues from. Only when the agent's provider sends reasoning back; otherwise
    as `READ`."""


class Summary(BaseModel):
    """What the summarizer wrote."""

    text: str
    """The summary of the conversation: the user message standing in for it."""
    reasoning: str | None = None
    """The summary of the agent's reasoning, when it was asked for and written."""


class ConversationSummarizer(BaseModel):
    """Turns a stretch of conversation into one paragraph, by asking a model.

    Separate from the strategy so it can be replaced on its own: the prompt is
    the part most likely to need tuning per deployment, and it should not require
    reimplementing the phase logic around it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    system_prompt: str = (
        "You are compacting a conversation between a user and an AI agent so it "
        "fits in a smaller context window. The summary replaces only the stretch "
        "below: the start of the conversation and the user's latest request stay "
        "as they are, around it. Write an account of what happened in this "
        "stretch, so the agent can carry on without the original text.\n\n"
        "Keep:\n"
        "- What the user said in this stretch: constraints and preferences they "
        "stated, and any decision they made.\n"
        "- What was done and established: values found, files touched, results "
        "obtained, conclusions reached.\n"
        "- What was tried and failed, and why, so it is not tried again.\n\n"
        "Report only what was done. Do not list open points, pending work or next "
        "steps, and do not restate the task. Be specific: keep names, paths, "
        "identifiers and numbers verbatim. Do not add advice, opinions or a "
        "preamble. Do not invent anything that is not in the text. Write prose, "
        "not a transcript."
    )
    reasoning_prompt: str = (
        "\n\nAnswer in two parts, each inside its tags, with nothing outside them:\n"
        "<summary>\nThe summary described above.\n</summary>\n"
        "<reasoning>\nThe agent's own line of thought in this stretch, as its notes "
        "to itself, in the first person: the plan it was following, what it had "
        "concluded and why, the hypotheses it had not settled, and what it meant to "
        "do next. Only what its reasoning and actions show; do not repeat the facts "
        "the summary already states.\n</reasoning>"
    )
    """Appended to the system prompt when the reasoning is summarized too
    (`SummaryReasoning.CARRY`)."""
    user_preamble: str = "Summarize this conversation:\n\n"
    reasoning: SummaryReasoning = Field(
        default=SummaryReasoning.CARRY,
        description=(
            "What to do with the model's whole reasoning on the messages summarized "
            "(`SummaryReasoning`). Read, it takes the place of each call's short "
            "thought, at many more characters, cut first by `max_chars_per_message`."
        ),
    )
    max_chars_per_message: int = Field(
        default=2_000,
        gt=0,
        description=(
            "Cap on each message fed to the summarizer, but a request and a summary: "
            "what the user wrote, and what an earlier summary kept of it, are the "
            "history the next summary has to keep."
        ),
    )
    max_chars_per_call: int = Field(
        default=500,
        gt=0,
        description=(
            "Cap on the arguments of each tool call fed to the summarizer, so the "
            "paths, commands and values a call names reach the summary while a "
            "long one (a file's whole content) does not fill the message's cap."
        ),
    )
    max_transcript_chars: int = Field(
        default=120_000,
        gt=0,
        description=(
            "Cap on the whole transcript, which the per-message cap does not "
            "give: three hundred messages of two thousand characters is 200k "
            "tokens, so the summarization request would be rejected too — and "
            "then the turn has no way out at all. ~40k tokens at three "
            "characters per token, which fits any window we would be compacting "
            "for."
        ),
    )

    focus_preamble: str = (
        "\n\nThe agent asked that the summary to preserve, in particular, what follows. "
        "It is a request about what to keep, not part of the conversation:\n"
    )
    """Put after the transcript before the agent's own ``focus``, when it gives one."""

    async def summarize(
        self,
        messages: list[LLMMessage],
        *,
        llm_provider: Any,
        carry_reasoning: bool = False,
        focus: str = "",
        budget: Budget | None = None,
    ) -> Summary:
        """Ask for the summary, or raise for the caller to handle.

        ``carry_reasoning`` asks for the reasoning's own summary as well, in the same
        request, when the mode is `CARRY`: the caller says whether the agent's
        provider takes reasoning back, as only then is there a place to put it. One
        request for both, so the two are written from the same reading and cannot
        contradict each other.

        ``focus`` is what the agent asked the summary to keep, when it chose the
        stretch itself (``compact_context``): it knows what its task still needs,
        which the summarizer cannot tell.

        With ``budget``, the transcript is kept under its threshold too: the request
        goes to the same model, and one it rejects leaves the turn with no way out.
        """
        carry = carry_reasoning and self.reasoning is SummaryReasoning.CARRY
        tokens_left = None
        if budget is not None:
            # The summarizer's own instructions, sent with any transcript.
            prompt_tokens = budget.estimator.estimate_messages(self._request("", carry, focus))
            tokens_left = max(0, budget.threshold_tokens - prompt_tokens)
        transcript = self._transcript(messages, tokens_left, budget.estimator if budget else None)
        response = await llm_provider.generate(self._request(transcript, carry, focus))
        text = (getattr(response, "content", "") or "").strip()
        summary = _parse_summary(text) if carry else Summary(text=text)
        if not summary.text:
            raise ValueError("the summarizer returned nothing")
        return summary

    def _request(self, transcript: str, carry: bool = False, focus: str = "") -> list[LLMMessage]:
        system = self.system_prompt + (self.reasoning_prompt if carry else "")
        request = self.user_preamble + transcript
        if focus.strip():
            request += self.focus_preamble + focus.strip()
        return [
            LLMMessage(role="system", content=system),
            LLMMessage(role="user", content=request),
        ]

    def _transcript(
        self, messages: list[LLMMessage], tokens_left: int | None = None, estimator: Any = None
    ) -> str:
        """The stretch as text, kept under the cap (and under ``tokens_left``, as
        ``estimator`` counts them) by dropping the *oldest* part.

        Oldest and not newest: what happened last is what the agent is still
        working on, and a summary missing the recent half is worse than one
        missing the distant half. An earlier summary is the exception, taken first:
        it is all that is left of what came before it. The message that crosses the
        cap keeps its start and its end, so a long paste is not lost whole. What was
        cut is stated rather than silently absent, so the summary does not present
        itself as complete. Raises when no message fits: a summary of that note
        alone would replace what it never read.
        """
        rendered = [(message, self._render(message)) for message in messages]
        summaries = [text for message, text in rendered if text and is_summary_message(message)]
        others = [text for message, text in rendered if text and not is_summary_message(message)]
        chars_left = self.max_transcript_chars
        blank_line = "\n\n"
        if tokens_left is not None and estimator is not None:
            note = f"[{len(others)} earlier messages omitted, too long to include]"
            tokens_left = max(0, tokens_left - estimator.estimate_text(note + blank_line))

        def fit(text: str) -> str | None:
            """``text`` whole, or its start and end in what is left; ``None`` if nothing is."""
            nonlocal chars_left, tokens_left
            chars = chars_left
            if tokens_left is not None and estimator is not None:
                tokens = max(1, estimator.estimate_text(text + blank_line))
                chars = min(chars_left, len(text) * tokens_left // tokens)
                tokens_left -= min(tokens_left, tokens)
            if len(text) > chars:
                chars_left -= min(chars_left, chars)
                return _start_and_end(text, chars)
            chars_left -= len(text)
            return text

        # An earlier summary larger than the room (after a switch to a smaller
        # window) takes at most half of it, so newer messages still get some.
        for_others = tokens_left - tokens_left // 2 if others and tokens_left is not None else 0
        if tokens_left is not None:
            tokens_left -= for_others
        from_summaries = []
        for text in summaries:
            piece = fit(text)
            if piece is not None:
                from_summaries.append(piece)
        if tokens_left is not None:
            tokens_left += for_others
        kept: list[str] = []
        for text in reversed(others):
            piece = fit(text) if chars_left > 0 else None
            if piece is None:
                break
            kept.append(piece)
        kept.reverse()
        if others and not kept:
            raise ValueError("no message of the span fits under the threshold")

        dropped = len(others) - len(kept)
        if dropped:
            get_logger().info(
                f"summarizer input capped: {dropped} of {len(others)} messages left out"
            )
            kept.insert(0, f"[{dropped} earlier messages omitted, too long to include]")
        return blank_line.join(from_summaries + kept)

    def _render(self, message: LLMMessage) -> str:
        """One message as plain text, for the summarizer to read."""
        body = message.content if isinstance(message.content, str) else ""
        reads = self.reasoning is not SummaryReasoning.IGNORE
        reasoning = (message.reasoning_content or "").strip() if reads else ""
        if message.tool_calls:
            names = ", ".join(self._render_call(call) for call in message.tool_calls)
            # The short thoughts are never a message's text: they are only in each
            # call's `reasoning` argument, and without them a call reaches the
            # summary with no reason behind it. They are read when the message
            # has no text of its own and the whole reasoning is not: it is read
            # unless the mode is `IGNORE`, and only reasoning sent back is here.
            if not body.strip() and not reasoning:
                thoughts = []
                for call in message.tool_calls:
                    try:
                        arguments = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        continue
                    thought = arguments.get("reasoning") if isinstance(arguments, dict) else None
                    if isinstance(thought, str) and thought.strip():
                        thoughts.append(thought.strip())
                body = "\n".join(thoughts)
            body = f"{body} (calls: {names})".strip()
        # Last, so the cap below cuts it before the text and the calls.
        if reasoning:
            body = f"{body}\n(reasoning: {reasoning})".strip()
        if not body:
            return ""
        if len(body) > self.max_chars_per_message and not (
            _is_request(message) or is_summary_message(message)
        ):
            body = body[: self.max_chars_per_message] + " …(truncated)"
        who = message.name or message.role
        return f"{who}: {body}"

    def _render_call(self, call: LLMToolCall) -> str:
        """``name(arguments)``, the arguments as the model wrote them but for its
        short thought, which `_render` reads on its own, cut at `max_chars_per_call`."""
        raw = call.function.arguments or ""
        try:
            arguments = json.loads(raw or "{}")
        except json.JSONDecodeError:
            arguments = None
        if isinstance(arguments, dict):
            arguments.pop("reasoning", None)
            raw = json.dumps(arguments, ensure_ascii=False) if arguments else ""
        if len(raw) > self.max_chars_per_call:
            raw = raw[: self.max_chars_per_call] + " …(truncated)"
        return f"{call.function.name}({raw})"


class TwoPhaseCompaction(CompactionStrategy):
    """Prune first, summarize only if pruning was not enough.

    The order is the point. Phase one is deterministic, free and instant, and on
    an agent conversation it recovers most of the space, because tool output is
    what inflates a context. Phase two costs a request and is not reproducible,
    so it runs when the cheap answer has demonstrably failed — not on a schedule
    and not on a guess.

    Measured on a heavy session: pruning alone stays sufficient for roughly two
    hundred turns and then stops being enough for good, because the conversation
    text keeps growing and no amount of pruning touches it. That crossing is
    exactly when phase two earns its cost.

    "Enough" is `prune_target` of the threshold. At 1, the default, a pruning
    that gets just under the threshold is kept, and the next few requests cross
    it again and compact again. Below 1, a pruning that leaves less room than
    that goes on to the summary.
    """

    type: ClassVar[str] = "two_phase"

    splitter: TokenBudgetSplitter = TokenBudgetSplitter()
    pruner: ToolResultPruner = ToolResultPruner()
    summarizer: ConversationSummarizer = ConversationSummarizer()
    llm_provider: Any = Field(
        default=None,
        description=(
            "Model used for summarizing. `None` means the agent's own, which is "
            "the sane default: it already has credentials and a window. Set it "
            "to send summarization to something cheaper."
        ),
    )
    prune_target: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description=(
            "The share of the threshold pruning alone has to bring the request under "
            "for the compaction to stop there; above it the middle is summarized. 1, "
            "the default, stops at the threshold itself; 0 always summarizes."
        ),
    )

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        split = self.splitter.split(
            messages,
            policy=policy,
            estimator=budget.estimator,
            keep_recent_tokens=budget.tail_tokens(policy.keep_recent_tokens),
        )
        if not split.has_middle:
            return CompactionOutcome(messages=messages, changed=False)

        # --- phase one: deterministic, free -------------------------------
        earlier, by_relevance, relevance_ids = _prune_irrelevant_first(
            self.pruner, split.head + split.middle, state
        )
        head_and_middle, by_size, size_ids = self.pruner.prune_reporting(
            earlier, over_chars=policy.prune_tool_results_over_chars
        )
        pruned = by_relevance + by_size
        pruned_ids = relevance_ids + size_ids
        after_pruning = head_and_middle + split.tail
        pruned_note = f"context compacted: {pruned} old tool outputs dropped"
        if budget.tokens_for(after_pruning) <= budget.threshold_tokens * self.prune_target:
            if not pruned:
                return CompactionOutcome(messages=messages, changed=False)
            return CompactionOutcome(
                messages=after_pruning,
                changed=True,
                note=pruned_note,
                pruned_event_ids=pruned_ids,
            )

        # --- phase two: ask a model ---------------------------------------
        provider = self.llm_provider or kwargs.get("llm_provider")
        if provider is None:
            # Nothing to summarize with. Returning phase one rather than nothing
            # keeps the space it did recover; the caller reports whether the
            # result is still over the limit.
            if budget.fits(after_pruning):
                # Under the threshold, short of `prune_target`: a pruning that worked.
                return CompactionOutcome(
                    messages=after_pruning,
                    changed=bool(pruned),
                    note=pruned_note,
                    pruned_event_ids=pruned_ids,
                )
            get_logger().warning("pruning was not enough and no provider is available to summarize")
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted, but pruning alone was not enough",
                pruned_event_ids=pruned_ids,
            )

        # The last requests are never summarized: the span ends before the first
        # of them. What precedes it can be summarized; it, and what followed it,
        # stay — pruned of old tool output, not summarized.
        kept = {id(m) for m in _last_requests(messages, policy.keep_last_user_messages)}
        stop = next((i for i, m in enumerate(split.middle) if id(m) in kept), len(split.middle))
        span = _summarizable_span(
            split.head, split.middle[:stop], [*split.middle[stop:], *split.tail]
        )
        if span is None:
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted: no complete block to summarize",
                pruned_event_ids=pruned_ids,
            )
        # From here on positions are in the whole conversation, so that a summary
        # next to the span can be absorbed even where it sits in the protected head:
        # two summaries are never left side by side.
        begin, end = absorb_adjacent_summaries(
            messages, len(split.head) + span[0], len(split.head) + span[1]
        )

        # Summarized from the pruned middle, not the original: the placeholders
        # already say what the dropped output was, and paying for the full text
        # here would defeat the phase that just removed it.
        key = kwargs.get("record_key") or ""
        record = read_record(state, key)
        pruned_middle = with_detached_reasoning(after_pruning, begin, end, record)
        event_ids = _exclusive_event_ids(
            messages[begin:end], keep=[*messages[:begin], *messages[end:]]
        )
        if not event_ids:
            return CompactionOutcome(
                messages=after_pruning,
                changed=bool(pruned),
                note="context compacted: nothing summarizable in the middle",
                pruned_event_ids=pruned_ids,
            )
        phase_one = CompactionOutcome(
            messages=after_pruning,
            changed=bool(pruned),
            note="context compacted, but the summary failed",
            pruned_event_ids=pruned_ids,
        )
        declined = phase_one.model_copy(
            update={"note": "context compacted: the summary was no shorter than the text"}
        )
        declined_spans = state.setdefault(_DECLINED_KEY, {})
        if declined_spans.get(key) == event_ids:
            return declined
        # The reasoning's summary needs somewhere to go: the agent's provider has to
        # send reasoning back, or it would be written and never reach the model.
        agent_provider = kwargs.get("llm_provider")
        carry_reasoning = isinstance(getattr(agent_provider, "reasoning_key_in_use", None), str)
        try:
            summary = await self.summarizer.summarize(
                pruned_middle,
                llm_provider=provider,
                carry_reasoning=carry_reasoning,
                budget=budget,
            )
        except Exception as exc:
            # Caught here rather than left to `Compactor.apply`, which discards
            # the whole outcome on an exception: that would throw away the space
            # phase one had already recovered for free. A failed summary means
            # "you get the deterministic part", not "you get nothing".
            get_logger().warning(f"summarization failed: {type(exc).__name__}")
            get_logger().debug(f"summarization failure detail: {exc}")
            return phase_one

        new = SummarySpan(text=summary.text, reasoning=summary.reasoning, event_ids=event_ids)
        # Built with the very function `replay` uses, so this request and every
        # later re-render of it agree by construction. Dropping the middle
        # wholesale instead looked equivalent and was not: an event rendering
        # on both sides of the cut is excluded from the record, so replay kept
        # its messages while this path removed them — and if one of those was
        # half of a tool-call pair, only the immediate request was malformed.
        summarized = restore_summaries(after_pruning, [new])
        if budget.estimator.estimate_messages(summarized) >= budget.estimator.estimate_messages(
            after_pruning
        ):
            # A one-line greeting came back as a longer paragraph: kept, it grew the context.
            declined_spans[key] = event_ids
            return declined

        return CompactionOutcome(
            messages=summarized,
            changed=True,
            note=f"context compacted: {len(event_ids)} exchanges summarized",
            pruned_event_ids=pruned_ids,
            summary=summary.text,
            summary_id=new.id,
            reasoning_summary=summary.reasoning,
            summarized_event_ids=event_ids,
        )


USAGE_NOTICE = (
    "[Context usage, written automatically, not by the user: about {current:,} of "
    "{threshold:,} tokens ({share}%) used before the conversation is compacted "
    "automatically. If earlier work is done and you no longer need it word for word, "
    "compact_context lets you choose yourself what to compact. A short stretch that "
    "would save few tokens is not worth compacting.]"
)
"""What `AgenticCompaction` adds at the end of a request near the threshold."""

TARGET_USAGE_NOTICE = (
    "[Context usage, written automatically, not by the user: about {current:,} tokens "
    "used, {share}% of the {target:,} to keep the context under. If earlier work is "
    "done and you no longer need it word for word, compact_context can free room. A "
    "short stretch that would save few tokens is not worth compacting.]"
)
"""The same, when the size the model is asked to keep the context under
(``Budget.target_tokens``) is below the threshold."""

DEFAULT_TARGET_TOKENS = 128_000
"""The size `AgenticCompaction` asks the model to keep its context under when
``CompactionPolicy.max_context_tokens`` sets none, however large the window."""

DEFAULT_FALLBACK_PRUNE_TARGET = 0.8
"""The ``prune_target`` of `AgenticCompaction`'s `two_phase` fallback: below 1, so that a
pruning leaving the request just under the threshold does not have the next requests
compact again, one after the other, over a long task."""


def default_fallback() -> "TwoPhaseCompaction":
    """`AgenticCompaction`'s fallback when none is given, or `two_phase` is named."""
    return TwoPhaseCompaction(prune_target=DEFAULT_FALLBACK_PRUNE_TARGET)


class AgenticCompaction(CompactionStrategy):
    """The model chooses what to summarize, with ``compact_context``; at the threshold,
    ``fallback`` compacts as it would on its own.

    Offers the tool (``model_tools``) and, once a request reaches
    ``usage_notice_share`` of the threshold, a line saying so at its end
    (``request_notice``), since the model has no other way to know how full its
    context is: a suggestion, not an order. ``CompactionPolicy.max_context_tokens`` does not lower the threshold
    here (``caps_threshold``): it is the size the line asks the model to keep the
    context under (``target_tokens`` when it sets none), and ``fallback`` compacts only
    once a request would not fit the window. The summary is written by ``summarizer``, as the automatic path
    writes it, the reasoning included: the model chooses the stretch but does not
    see the reasoning of the messages in it. The summaries it makes are recorded like
    any other and put back by ``Compactor.replay`` whatever the strategy, so changing
    the strategy later keeps them.
    """

    type: ClassVar[str] = "agentic"

    fallback: CompactionStrategy = Field(default_factory=lambda: default_fallback())
    """What happens at the threshold, when the model did not compact in time."""
    target_tokens: int | None = Field(
        default=DEFAULT_TARGET_TOKENS,
        gt=0,
        description=(
            "The size the usage line asks the model to keep the context under when "
            "`CompactionPolicy.max_context_tokens` sets none. `None`: the threshold."
        ),
    )
    usage_notice_share: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description=(
            "Share of the threshold from which a request ends with a line on the "
            "context's usage (`USAGE_NOTICE`)."
        ),
    )
    summarizer: ConversationSummarizer = ConversationSummarizer()
    """Writes the summaries the model asks for."""
    llm_provider: Any = Field(
        default=None,
        description=(
            "Model the summaries the model asks for are written with. `None`: the agent's own."
        ),
    )

    @model_validator(mode="after")
    def _not_its_own_fallback(self) -> "AgenticCompaction":
        if isinstance(self.fallback, AgenticCompaction):
            raise ValueError("the fallback of `agentic` cannot be `agentic`")
        return self

    @property
    def pruner(self) -> ToolResultPruner | None:
        """The fallback's, so ``replay`` writes the placeholders it writes."""
        pruner = getattr(self.fallback, "pruner", None)
        return pruner if isinstance(pruner, ToolResultPruner) else None

    async def compact(
        self,
        messages: list[LLMMessage],
        *,
        budget: Budget,
        policy: CompactionPolicy,
        state: dict[str, Any],
        **kwargs: Any,
    ) -> CompactionOutcome:
        return await self.fallback.compact(
            messages, budget=budget, policy=policy, state=state, **kwargs
        )

    def model_tools(self) -> list[Any]:
        from domyn.agents.planner_strategy.context_management.agentic import COMPACT_CONTEXT

        return [COMPACT_CONTEXT]

    caps_threshold: ClassVar[bool] = False

    def request_notice(self, plan: CompactionPlan) -> str | None:
        """The usage line, from ``usage_notice_share`` of the size to keep the context
        under: ``Budget.target_tokens`` when it is below the threshold, else the
        threshold. None when a compaction is about to run on this very request: it will
        say what it did."""
        if plan.needed or plan.budget is None:
            return None
        threshold = plan.budget.threshold_tokens
        target = plan.budget.target_tokens
        current = plan.budget.current_tokens
        on_target = target is not None and 0 < target < threshold
        size = target if on_target and target is not None else threshold
        if size <= 0 or current < self.usage_notice_share * size:
            return None
        share = round(100 * current / size)
        if on_target:
            return TARGET_USAGE_NOTICE.format(current=current, target=size, share=share)
        return USAGE_NOTICE.format(current=current, threshold=size, share=share)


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


def _parse_summary(text: str) -> Summary:
    """The two parts of a summary written with `reasoning_prompt`.

    Forgiving, since this is a model's output: a missing closing tag ends a part
    at the next one or at the end, and an answer with no `<summary>` tag is the
    summary whole, less any `<reasoning>` part. A reasoning part that is missing or
    empty is ``None``: the conversation's summary is still there to use.
    """
    found = _REASONING_TAG.search(text)
    reasoning = found.group(1).strip() if found else ""
    tagged = _SUMMARY_TAG.search(text)
    if tagged:
        body = tagged.group(1)
    else:
        body = text[: found.start()] + text[found.end() :] if found else text
    return Summary(text=body.strip(), reasoning=reasoning or None)


def _start_and_end(text: str, size: int) -> str | None:
    """``text`` in about ``size`` characters: its start and its end, with the count of
    what was left out between them. ``None`` when not even a start and an end fit."""
    half = (size - 60) // 2
    if half <= 0:
        return None
    left_out = len(text) - 2 * half
    return f"{text[:half]} …({left_out} characters left out)… {text[len(text) - half :]}"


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


def _clean_boundary(sequence: list[LLMMessage], index: int) -> bool:
    """Whether a cut at `index` separates nothing that must stay together.

    One rule, and it is the only hard one the wire protocol imposes: an assistant
    message carrying `tool_calls` must be followed by the `tool` results for every
    one of them. Providers do not degrade on a violation, they reject the request.

    So a boundary is clean when it does not fall immediately after a message that
    made calls, and does not fall immediately before a result.
    """
    if index > 0 and _carries_tool_calls(sequence[index - 1]):
        return False
    return not (index < len(sequence) and _is_tool_result(sequence[index]))


def _last_requests(messages: list[LLMMessage], count: int) -> list[LLMMessage]:
    """The last `count` user messages that are requests: not a tool result, not
    a summary standing in for older history."""
    if count <= 0:
        return []
    return [message for message in messages if _is_request(message)][-count:]


def _is_request(message: LLMMessage) -> bool:
    """A user message that asks something: not a tool result, not a summary."""
    return (
        message.role == "user" and not _is_tool_result(message) and not is_summary_message(message)
    )


def _summarizable_span(
    head: list[LLMMessage], middle: list[LLMMessage], tail: list[LLMMessage]
) -> tuple[int, int] | None:
    """The widest stretch of the middle that can be replaced, or `None`.

    Both ends are placed on clean boundaries, which is what makes correctness
    structural rather than something a test has to catch. It also means the span
    is made of complete blocks: it can begin at a user turn or at an assistant
    message, and it ends after a reply that is finished — so replacing it leaves
    the surrounding sequence reading exactly as it did.

    Deliberately not "whole user turns", which was the first rule tried here: it
    refused to summarize a conversation with a single long exchange in it, which
    is precisely a case worth compacting. Cutting on call boundaries admits that
    case and gives up nothing, because a completed reply is a boundary too.
    """
    whole = [*head, *middle, *tail]
    offset = len(head)

    begin = next(
        (index for index in range(len(middle)) if _clean_boundary(whole, offset + index)),
        None,
    )
    if begin is None:
        return None

    end = next(
        (
            index
            for index in range(len(middle), begin, -1)
            if _clean_boundary(whole, offset + index)
        ),
        None,
    )
    return (begin, end) if end is not None and end > begin else None


def _exclusive_event_ids(middle: list[LLMMessage], *, keep: list[LLMMessage]) -> list[str]:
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


STRATEGIES: dict[str, type[CompactionStrategy]] = {
    NoOpCompaction.type: NoOpCompaction,
    PruneOnlyCompaction.type: PruneOnlyCompaction,
    TwoPhaseCompaction.type: TwoPhaseCompaction,
    AgenticCompaction.type: AgenticCompaction,
}
"""Known strategies by name.

An open registry: whoever writes one adds it here (or via the decorator) and
names it in configuration, without touching the planner or the six context
managers.
"""


def compaction_strategy(name: str) -> Any:
    """Register a strategy under a name usable in configuration."""

    def register(cls: type[CompactionStrategy]) -> type[CompactionStrategy]:
        STRATEGIES[name] = cls
        return cls

    return register


def build_strategy(name: str, **kwargs: Any) -> CompactionStrategy:
    """Instantiate a strategy by name.

    An unknown name **raises**: silently falling back to `noop` would give
    someone who mistyped a line of configuration the illusion of an active
    compaction.
    """
    try:
        cls = STRATEGIES[name]
    except KeyError:
        known = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"unknown compaction strategy {name!r}; known: {known}") from None
    return cls(**kwargs)


class CompactionConfig(BaseModel):
    """How the session shortens itself when it approaches the model's limit."""

    strategy: str = Field(
        default="agentic",
        description=(
            "`agentic` (the model chooses what to compact with `compact_context`, "
            "asked to keep the context under `max_context_tokens`; at the threshold "
            "`fallback` compacts), `two_phase` (prune, then summarize if pruning was "
            "not enough, see `prune_target`), `prune_only` (never calls a model), or "
            "`noop` (do nothing and let the request be rejected). Default is `agentic`: "
            "evaluated against `two_phase`, it did better."
        ),
    )
    fallback: str | None = Field(
        default=None,
        description=(
            "`agentic` only: the strategy that compacts at the threshold, when the "
            "model did not. `None` uses `two_phase`, with a `prune_target` of 0.8 "
            "unless `prune_target` says otherwise."
        ),
    )
    usage_notice_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "`agentic` only: the share of the threshold from which a request ends with "
            "a line on the context's usage. `None` uses the framework default, 0.8."
        ),
    )
    reserve_tokens: int | None = Field(
        default=None,
        description=(
            "Headroom kept below the window. `None` reserves the provider's `max_tokens`, "
            "or the framework default when the provider sets none."
        ),
    )
    keep_recent_tokens: int | None = Field(
        default=None,
        description="Recent conversation left untouched. `None` uses the framework default.",
    )
    max_context_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Compact once a request passes this many tokens, even when the window "
            "holds more. `None` leaves it to the window. Under `agentic` it is the "
            "size the model is asked to keep the context under instead, and `None` "
            "is 128,000."
        ),
    )
    reasoning: SummaryReasoning | None = Field(
        default=None,
        description=(
            "What a summary does with the model's reasoning: `ignore`, `read`, or "
            "`carry` (read it, and put its own summary before the reasoning of the "
            "next assistant message) — `ConversationSummarizer.reasoning`. Only "
            "`two_phase` summarizes. `None` uses the framework default, `carry`."
        ),
    )
    prune_target: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "With `two_phase`, or `agentic` whose fallback is `two_phase`, the share of "
            "the threshold pruning alone has to bring the request under for the "
            "compaction to stop there; above it the middle is summarized "
            "(`TwoPhaseCompaction.prune_target`). `None` uses the framework default: "
            "1, the threshold itself, for `two_phase`; 0.8 for `agentic`'s fallback."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _replaced_keys(cls, data: Any) -> Any:
        """Refuse the key `reasoning` replaced rather than ignore it: read silently
        as nothing, it would change what a configuration does without a word."""
        if isinstance(data, dict) and "read_full_reasoning" in data:
            raise ValueError(
                "`read_full_reasoning` was replaced by `reasoning`: `ignore` for false, "
                "`read` for true, or `carry`"
            )
        return data


def build_compactor(config: CompactionConfig) -> Compactor:
    """Build the compactor described by the config.

    An unknown strategy name falls back to the default with a warning rather than
    killing the session: a typo in one configuration line should not stop someone
    from working, and the warning is what gets it fixed.
    """
    try:
        strategy = build_strategy(config.strategy)
    except ValueError as exc:
        # The error names the configured strategy and the known ones: configuration, no content.
        get_logger().warning(f"{exc}; using the default compaction strategy instead")
        strategy = build_strategy(CompactionConfig().strategy)

    # Built field by field rather than from a dict of overrides: `**kwargs` into a
    # model whose first field is a bool defeats type checking on every other one.
    policy = CompactionPolicy()
    if config.reserve_tokens is not None:
        policy.reserve_tokens = config.reserve_tokens
    if config.keep_recent_tokens is not None:
        policy.keep_recent_tokens = config.keep_recent_tokens
    if config.max_context_tokens is not None:
        policy.max_context_tokens = config.max_context_tokens
    if isinstance(strategy, AgenticCompaction):
        if config.fallback is not None:
            strategy.fallback = _fallback_strategy(config.fallback)
        if config.usage_notice_share is not None:
            strategy.usage_notice_share = config.usage_notice_share
    elif config.fallback is not None or config.usage_notice_share is not None:
        get_logger().warning(
            f"`fallback` and `usage_notice_share` apply to the `agentic` strategy only, "
            f"not to `{config.strategy}`: ignored"
        )
    if config.reasoning is not None:
        for summarizing in (strategy, getattr(strategy, "fallback", None)):
            if isinstance(summarizing, TwoPhaseCompaction | AgenticCompaction):
                summarizing.summarizer = summarizing.summarizer.model_copy(
                    update={"reasoning": config.reasoning}
                )
    if config.prune_target is not None:
        for pruning in (strategy, getattr(strategy, "fallback", None)):
            if isinstance(pruning, TwoPhaseCompaction):
                pruning.prune_target = config.prune_target
    return Compactor(strategy=strategy, policy=policy)


def _fallback_strategy(name: str) -> CompactionStrategy:
    """The strategy named as `agentic`'s fallback: the default one for a name that is
    unknown, or is `agentic` itself, with a warning, as for the strategy itself."""
    if name == AgenticCompaction.type:
        get_logger().warning("the fallback of `agentic` cannot be `agentic`; using `two_phase`")
        return default_fallback()
    # Named or left out, `two_phase` is the same fallback: with the fallback's prune target.
    if name == TwoPhaseCompaction.type:
        return default_fallback()
    try:
        return build_strategy(name)
    except ValueError as exc:
        # The error names the configured strategy and the known ones: configuration, no content.
        get_logger().warning(f"{exc}; using `two_phase` as the fallback instead")
        return default_fallback()
