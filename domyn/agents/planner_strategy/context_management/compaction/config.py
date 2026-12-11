"""The ``compaction`` block of the configuration, and the compactor it builds."""

from typing import Any

from pydantic import BaseModel, Field, model_validator

from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.compactor import Compactor
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.strategies.agentic import (
    AgenticCompaction,
    default_fallback,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.registry import (
    build_strategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.summarizer import (
    SummaryReasoning,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
)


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
