"""Planner strategies, context managers and their factories."""

import copy
from enum import StrEnum
from importlib import import_module
from typing import TYPE_CHECKING, Any

from domyn.agents.planner_strategy.base import BasePlannerStrategy
from domyn.agents.planner_strategy.context_management.base import ContextManager


class ContextManagementType(StrEnum):
    TOOL_USE = "tool_use"
    THOUGHT_TOOL_USE = "thought_tool_use"


class ContextManagerFactory:
    """Factory for creating context manager instances."""

    @staticmethod
    def from_config(config: dict) -> ContextManager:
        from domyn.agents.planner_strategy.context_management.tool_use import (
            ToolUseContextManager,
            ToolUseWithThoughtContextManager,
        )

        config = copy.deepcopy(config)
        context_type = config.get("type")
        if not context_type:
            raise ValueError("Missing 'type' field in context manager configuration")

        match context_type:
            case ContextManagementType.TOOL_USE.value:
                return ToolUseContextManager(**config)
            case ContextManagementType.THOUGHT_TOOL_USE.value:
                return ToolUseWithThoughtContextManager(**config)
            case _:
                raise ValueError(f"Unknown context manager type: {context_type}")


class PlannerStrategyType(StrEnum):
    TOOL_USE = "tool_use"
    TOOL_USE_THOUGHT = "tool_use_thought"


def _resolve_compactor_config(compactor_cfg: Any) -> Any:
    """Turn a raw ``compactor`` config value into a ``Compactor`` instance.

    Mirrors how `context_manager` is resolved just above each branch: a dict
    is the `CompactionConfig`-shaped YAML form, an already-built `Compactor`
    passes through unchanged (the in-Python construction path), and nothing
    at all falls back to the framework default (`agentic`).
    """
    from domyn.agents.planner_strategy.context_management.compaction.compactor import Compactor
    from domyn.agents.planner_strategy.context_management.compaction.config import (
        CompactionConfig,
        build_compactor,
    )

    if compactor_cfg is None:
        return Compactor()
    if isinstance(compactor_cfg, Compactor):
        return compactor_cfg
    if isinstance(compactor_cfg, dict):
        return build_compactor(CompactionConfig(**compactor_cfg))
    raise ValueError("Invalid compactor configuration. Must be a dict or Compactor instance.")


class PlannerStrategyFactory:
    """Factory for creating planner strategy instances."""

    @staticmethod
    def from_config(
        config: dict[str, Any], save_in_registry: bool = False
    ) -> "BasePlannerStrategy":
        config = copy.deepcopy(config)
        strategy_type = config.get("type")
        if not strategy_type:
            raise ValueError("Missing 'type' field in planner strategy configuration")

        if strategy_type == PlannerStrategyType.TOOL_USE.value:
            from domyn.agents.planner_strategy.context_management.tool_use import (
                ToolUseContextManager,
            )
            from domyn.agents.planner_strategy.tool_use import ToolUsePlannerStrategy

            context_manager_cfg = config.pop("context_manager", {})
            if isinstance(context_manager_cfg, ToolUseContextManager):
                context_manager = context_manager_cfg
            elif isinstance(context_manager_cfg, dict):
                context_manager = ToolUseContextManager(**context_manager_cfg)
            else:
                context_manager = ToolUseContextManager()

            config["context_manager"] = context_manager
            config["compactor"] = _resolve_compactor_config(config.pop("compactor", None))
            obj = ToolUsePlannerStrategy(**config)

        elif strategy_type == PlannerStrategyType.TOOL_USE_THOUGHT.value:
            from domyn.agents.planner_strategy.context_management.tool_use import (
                ToolUseContextManager,
                ToolUseWithThoughtContextManager,
            )
            from domyn.agents.planner_strategy.tool_use_thought import (
                ToolUseWithThoughtPlannerStrategy,
            )

            context_manager_cfg = config.pop("context_manager", {})
            if isinstance(
                context_manager_cfg, (ToolUseWithThoughtContextManager, ToolUseContextManager)
            ):
                context_manager = context_manager_cfg
            elif isinstance(context_manager_cfg, dict):
                context_manager = ToolUseWithThoughtContextManager(**context_manager_cfg)
            else:
                context_manager = ToolUseWithThoughtContextManager()

            config["context_manager"] = context_manager
            config["compactor"] = _resolve_compactor_config(config.pop("compactor", None))
            obj = ToolUseWithThoughtPlannerStrategy(**config)

        else:
            raise ValueError(f"Unknown planner strategy type: {strategy_type}")

        if save_in_registry:
            from domyn.agents.registry import get_planner_strategy_registry

            get_planner_strategy_registry().register_planner_strategy(obj.name, obj)

        return obj


__all__ = [
    "AgenticCompaction",
    "CompactionPolicy",
    "Compactor",
    "ContextManagerFactory",
    "HeuristicEstimator",
    "PlannerStrategyFactory",
    "PruneOnlyCompaction",
    "ToolUseContextManager",
    "ToolUsePlannerStrategy",
    "ToolUseWithThoughtContextManager",
    "ToolUseWithThoughtPlannerStrategy",
]


# Re-exported on first use: the defining modules import this package, so naming
# them here at import time would be a cycle.
_LAZY_EXPORTS = {
    "ToolUsePlannerStrategy": "domyn.agents.planner_strategy.tool_use",
    "ToolUseWithThoughtPlannerStrategy": "domyn.agents.planner_strategy.tool_use_thought",
    "AgenticCompaction": "domyn.agents.planner_strategy.context_management.compaction.strategies.agentic",
    "Compactor": "domyn.agents.planner_strategy.context_management.compaction.compactor",
    "CompactionPolicy": "domyn.agents.planner_strategy.context_management.compaction.policy",
    "PruneOnlyCompaction": "domyn.agents.planner_strategy.context_management.compaction.strategies.prune_only",
    "HeuristicEstimator": "domyn.agents.planner_strategy.context_management.compaction.estimation",
    "ToolUseContextManager": "domyn.agents.planner_strategy.context_management.tool_use",
    "ToolUseWithThoughtContextManager": "domyn.agents.planner_strategy.context_management.tool_use",
}

if TYPE_CHECKING:
    from domyn.agents.planner_strategy.context_management.compaction.compactor import (
        Compactor as Compactor,
    )
    from domyn.agents.planner_strategy.context_management.compaction.estimation import (
        HeuristicEstimator as HeuristicEstimator,
    )
    from domyn.agents.planner_strategy.context_management.compaction.policy import (
        CompactionPolicy as CompactionPolicy,
    )
    from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
        AgenticCompaction as AgenticCompaction,
    )
    from domyn.agents.planner_strategy.context_management.compaction.strategies.prune_only import (
        PruneOnlyCompaction as PruneOnlyCompaction,
    )
    from domyn.agents.planner_strategy.context_management.tool_use import (
        ToolUseContextManager as ToolUseContextManager,
    )
    from domyn.agents.planner_strategy.context_management.tool_use import (
        ToolUseWithThoughtContextManager as ToolUseWithThoughtContextManager,
    )
    from domyn.agents.planner_strategy.tool_use import (
        ToolUsePlannerStrategy as ToolUsePlannerStrategy,
    )
    from domyn.agents.planner_strategy.tool_use_thought import (
        ToolUseWithThoughtPlannerStrategy as ToolUseWithThoughtPlannerStrategy,
    )


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        value = getattr(import_module(_LAZY_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
