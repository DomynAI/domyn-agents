"""What compaction decided for each agent's view of the conversation, put back on every
render: ``Ledger``."""

from collections.abc import Iterable
from typing import Any

from domyn.agents.core import ExecutionEventType
from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.pruning import ToolResultPruner
from domyn.agents.planner_strategy.context_management.compaction.state import (
    CompactionRecord,
    SummarySpan,
    add_to_record,
    read_record,
    record_exclusion,
    record_summary,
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
        return read_record(state, key)

    def generation(self, state: dict[str, Any] | None, key: str) -> int:
        """The generation of the record the next request renders with."""
        return read_record(state, key).generation

    def add_pruned(self, state: dict[str, Any] | None, key: str, event_ids: Iterable[str]) -> None:
        add_to_record(state, key, event_ids)

    def add_summary(self, state: dict[str, Any] | None, key: str, summary: SummarySpan) -> None:
        record_summary(
            state,
            key,
            summary.text,
            summary.event_ids,
            summary.reasoning,
            origin=summary.origin,
            summary_id=summary.id,
        )

    def add_excluded(
        self, state: dict[str, Any] | None, key: str, excluded: dict[str, int]
    ) -> None:
        record_exclusion(state, key, excluded)

    def replay(
        self, messages: list[LLMMessage], state: dict[str, Any] | None, key: str
    ) -> list[LLMMessage]:
        """Re-apply what has already been decided for ``key``.

        Called on every render, before the threshold is even considered, because
        the message list is rebuilt from events each turn and would otherwise
        arrive with the full text restored. Cheap when the record is empty, which
        is the common case.
        """
        record = read_record(state, key)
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
        already = set(read_record(state, key).pruned_event_ids)
        older = candidates[: -keep_recent or None]
        return [
            event.event_id
            for event in older
            if event.event_id not in already and _history_text_size(event) > over_chars
        ]
