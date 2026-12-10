"""The strategies by the name configuration gives them."""

from typing import Any

from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
    AgenticCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.noop import (
    NoOpCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.prune_only import (
    PruneOnlyCompaction,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
)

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


def strategy_class(name: str) -> type[CompactionStrategy]:
    """The strategy registered under ``name``.

    An unknown name **raises**: silently falling back to `noop` would give
    someone who mistyped a line of configuration the illusion of an active
    compaction.
    """
    try:
        return STRATEGIES[name]
    except KeyError:
        known = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"unknown compaction strategy {name!r}; known: {known}") from None


def build_strategy(name: str, **kwargs: Any) -> CompactionStrategy:
    """Instantiate a strategy by name (``strategy_class``)."""
    return strategy_class(name)(**kwargs)
