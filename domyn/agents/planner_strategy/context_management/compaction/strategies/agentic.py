"""``agentic``: the model chooses what to compact, with ``compact_context``."""

from typing import Any, ClassVar

from pydantic import Field, model_validator

from domyn.agents.llm.base import LLMMessage
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.pruning import (
    ToolResultPruner,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.summarizer import (
    ConversationSummarizer,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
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
        from domyn.agents.planner_strategy.context_management.compaction.strategies.compact_context import (
            COMPACT_CONTEXT,
        )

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
