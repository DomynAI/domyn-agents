"""What compaction keeps in ``InteractionContext.state``: the record of what was
dropped or summarized, per agent, and the keys it is kept under."""

import uuid
from collections.abc import Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from domyn.agents.core import METADATA_TOOL_BATCH, ExecutionEventType
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    SUMMARY_SOURCE_PREFIX,
    is_summary_source,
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

    def summary_of(self, message: LLMMessage) -> SummarySpan | None:
        """The summary ``message`` stands for, ``None`` when it is not a summary message
        (``SUMMARY_SOURCE_PREFIX``) or names none of this record's."""
        source = message.source_event_id
        if not is_summary_source(source):
            return None
        return self.summary_by_id(str(source).removeprefix(SUMMARY_SOURCE_PREFIX))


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
    named = {e.removeprefix(SUMMARY_SOURCE_PREFIX) for e in event_ids if is_summary_source(e)}
    plain = [e for e in event_ids if e and not is_summary_source(e)]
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
    return _save(state, agent_name, record)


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
    return _save(state, agent_name, record)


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
    return _save(state, agent_name, record)


def _save(state: dict[str, Any], agent_name: str, record: CompactionRecord) -> CompactionRecord:
    """Store a changed record, its ``generation`` bumped."""
    record.generation += 1
    state.setdefault(_RECORDS_KEY, {})[agent_name] = record.model_dump()
    return record


def read_anchor(state: dict[str, Any], key: str) -> Any:
    """The provider's last count kept for ``key`` (``_ANCHORS_KEY``), as stored: for a
    copy that has none yet, its agent's (``_lookup``)."""
    return _lookup(state.get(_ANCHORS_KEY), key)


def save_anchor(state: dict[str, Any], key: str, anchor: dict[str, Any]) -> None:
    """Keep ``anchor`` as the provider's last count for ``key``."""
    state.setdefault(_ANCHORS_KEY, {})[key] = anchor


def declined_summaries(state: dict[str, Any]) -> dict[str, Any]:
    """The spans whose summary was no shorter than the text, by key (``_DECLINED_KEY``),
    created empty when missing. A copy reads only its own: no ``_lookup``."""
    table: dict[str, Any] = state.setdefault(_DECLINED_KEY, {})
    return table
