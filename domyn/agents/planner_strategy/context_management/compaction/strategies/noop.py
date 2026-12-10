"""``noop``: a strategy that compacts nothing."""

from typing import Any, ClassVar

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)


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
