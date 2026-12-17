"""``prune_only``: old tool outputs replaced by a line saying what they were, no model call."""

from typing import Any, ClassVar

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import (
    ToolResultPruner,
    _prune_irrelevant_first,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.splitter import (
    TokenBudgetSplitter,
)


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
