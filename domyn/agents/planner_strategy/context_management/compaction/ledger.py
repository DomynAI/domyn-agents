"""What compaction decided for each agent's view of the conversation, put back on every
render: ``Ledger``."""

from collections.abc import Iterable
from typing import Any

from domyn.agents.core import ExecutionEventType
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.messages import (
    SUMMARY_SOURCE_PREFIX,
    is_summary_source,
)
from domyn.agents.planner_strategy.context_management.compaction.pruning import ToolResultPruner
from domyn.agents.planner_strategy.context_management.compaction.state import (
    CompactionRecord,
    SummarySpan,
    read_stored_record,
    save_record,
)
from domyn.agents.planner_strategy.context_management.compaction.summaries import restore_summaries


def with_exclusion_notes(messages: list[LLMMessage], excluded: dict[str, int]) -> list[LLMMessage]:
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


class Ledger:
    """The record of each agent (``compaction_key``): the tool results pruned, the
    summaries and the messages left out, kept in ``context.state``
    (``CompactionRecord``), and put back on every render (``replay``).

    Replays with a pruner of its own, never the strategy's: a decision already taken
    stands whichever strategy is mounted now, ``noop`` included, and un-pruning on a
    configuration change would restore text the agent has already been told is gone.
    Its placeholders are the ones every strategy writes, as ``ToolResultPruner`` has
    nothing to configure.
    """

    def __init__(self, pruner: ToolResultPruner | None = None) -> None:
        self.pruner = pruner or ToolResultPruner()

    def record(self, state: dict[str, Any] | None, key: str) -> CompactionRecord:
        """``key``'s record. Never raises and never returns ``None``: an absent record is
        an empty one."""
        if not state:
            return CompactionRecord()
        raw = read_stored_record(state, key)
        if not raw:
            return CompactionRecord()
        try:
            return CompactionRecord.model_validate(raw)
        except Exception:
            # A malformed record must not end the session. Losing it costs a
            # re-prune; raising here would make the conversation unusable.
            get_logger().warning(f"discarding an unreadable compaction record for {key}")
            return CompactionRecord()

    def generation(self, state: dict[str, Any] | None, key: str) -> int:
        """The generation of the record the next request renders with."""
        return self.record(state, key).generation

    def add_pruned(
        self, state: dict[str, Any] | None, key: str, event_ids: Iterable[str]
    ) -> CompactionRecord:
        """Add the tool results ``event_ids`` to those pruned for ``key``. Returns the
        record."""
        record = self.record(state, key)
        if state is None:
            return record
        known = set(record.pruned_event_ids)
        fresh = [event_id for event_id in event_ids if event_id and event_id not in known]
        if not fresh:
            return record
        record.pruned_event_ids.extend(fresh)
        return self._save(state, key, record)

    def add_summary(
        self, state: dict[str, Any] | None, key: str, summary: SummarySpan
    ) -> CompactionRecord:
        """Keep ``summary`` for ``key``, with the events it stands for. Returns the record.

        Its ``event_ids`` are the source ids of the messages it replaces. An earlier
        summary among them (``SUMMARY_SOURCE_PREFIX``) is absorbed: the new one was
        written from a stretch that contained it, so keeping both would state the same
        history twice, and the new one stands for its events too. So is any summary
        whose events the new one covers. Summaries elsewhere in the conversation are kept.
        """
        record = self.record(state, key)
        if state is None:
            return record
        event_ids = summary.event_ids
        named = {e.removeprefix(SUMMARY_SOURCE_PREFIX) for e in event_ids if is_summary_source(e)}
        plain = [e for e in event_ids if e and not is_summary_source(e)]
        absorbed = [
            span
            for span in record.summaries
            if span.id in named or set(span.event_ids) & set(plain)
        ]
        covered = list(dict.fromkeys([*(e for span in absorbed for e in span.event_ids), *plain]))
        if not covered:
            return record
        gone = {span.id for span in absorbed}
        record.summaries = [span for span in record.summaries if span.id not in gone]
        record.summaries.append(summary.model_copy(update={"event_ids": covered}))
        return self._save(state, key, record)

    def add_excluded(
        self, state: dict[str, Any] | None, key: str, excluded: dict[str, int]
    ) -> CompactionRecord:
        """Add messages to those left out of ``key``'s requests (``excluded``: event id to
        estimated tokens). Returns the record."""
        record = self.record(state, key)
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
        return self._save(state, key, record)

    @staticmethod
    def _save(state: dict[str, Any], key: str, record: CompactionRecord) -> CompactionRecord:
        """Store a changed record, its ``generation`` bumped."""
        record.generation += 1
        save_record(state, key, record.model_dump())
        return record

    def replay(
        self, messages: list[LLMMessage], state: dict[str, Any] | None, key: str
    ) -> list[LLMMessage]:
        """Re-apply what has already been decided for ``key``.

        Called on every render, before the threshold is even considered, because
        the message list is rebuilt from events each turn and would otherwise
        arrive with the full text restored. Cheap when the record is empty, which
        is the common case.
        """
        record = self.record(state, key)
        if not record.pruned_event_ids and not record.summaries and not record.excluded:
            return messages

        out = messages
        if record.summaries:
            # The summaries go back first. They remove messages, so pruning what
            # survives afterwards is both cheaper and correct — pruning messages
            # that are about to disappear would be work thrown away.
            out = restore_summaries(out, record.summaries)

        if record.excluded:
            out = with_exclusion_notes(out, record.excluded)

        if record.pruned_event_ids:
            out, pruned, _ = self.pruner.prune_recorded(out, set(record.pruned_event_ids))
            if pruned:
                get_logger().debug(f"replayed {pruned} previously dropped tool outputs for {key}")
        return out

    def prunable_from_history(
        self,
        events: list[Any],
        state: dict[str, Any] | None,
        key: str,
        keep_recent: int,
        over_chars: int,
    ) -> list[str]:
        """The tool results of ``events`` a compaction on request drops: the older ones
        over ``over_chars`` characters, the most recent ``keep_recent`` left alone, and
        none already dropped. Chosen by event, as it runs before anything is rendered."""
        candidates = [
            event
            for event in events
            if getattr(event, "event_type", None)
            in (ExecutionEventType.TOOL_END, ExecutionEventType.AGENT_END)
            and getattr(event, "event_id", None)
        ]
        already = set(self.record(state, key).pruned_event_ids)
        older = candidates[: -keep_recent or None]
        return [
            event.event_id
            for event in older
            if event.event_id not in already and _history_text_size(event) > over_chars
        ]
