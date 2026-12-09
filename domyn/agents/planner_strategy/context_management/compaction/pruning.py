"""The deterministic phase: old tool results replaced by a line saying what they
were."""

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.messages import is_tool_result
from domyn.agents.planner_strategy.context_management.compaction.strategies.splitter import Split

_DROPPED_MARKER = "to save context"
"""Substring that identifies a placeholder this module wrote.

Needed so pruning can recognise its own work. Without it a second pass replaces
the placeholder with a placeholder *about the placeholder* — "1 lines", the file
name gone, the exit code gone — quietly destroying the very summary that made
the drop tolerable.
"""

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

    def prune_irrelevant(
        self, messages: list[LLMMessage], state: dict[str, Any]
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
        return self.prune_recorded(messages, ids)

    def prune_split(
        self, split: Split, over_chars: int, state: dict[str, Any]
    ) -> tuple[list[LLMMessage], int, list[str]]:
        """The first phase of a compaction, on the head and middle of ``split``: what a
        decision model judged no longer needed (``prune_irrelevant``), then the results
        over ``over_chars``. Returns the pruned head and middle followed by the tail, how
        many results were pruned, and their event ids."""
        earlier, by_relevance, relevance_ids = self.prune_irrelevant(
            split.head + split.middle, state
        )
        head_and_middle, by_size, size_ids = self.prune_reporting(earlier, over_chars=over_chars)
        return head_and_middle + split.tail, by_relevance + by_size, relevance_ids + size_ids

    def _apply(
        self, messages: list[LLMMessage], *, keep: Callable[[LLMMessage], bool]
    ) -> tuple[list[LLMMessage], int, list[str]]:
        pruned = 0
        event_ids: list[str] = []
        out: list[LLMMessage] = []
        for message in messages:
            if (
                not is_tool_result(message)
                or not isinstance(message.content, str)
                or self._already_dropped(message)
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

    @staticmethod
    def _already_dropped(message: LLMMessage) -> bool:
        content = message.content
        return isinstance(content, str) and content.startswith("[") and _DROPPED_MARKER in content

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
