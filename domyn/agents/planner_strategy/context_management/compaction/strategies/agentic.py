"""``agentic``: the model chooses what to compact, with ``compact_context``."""

from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import Field, model_validator

from domyn.agents.llm.base import LLMMessage
from domyn.agents.logger import get_logger
from domyn.agents.planner_strategy.context_management.compaction.estimation import TokenEstimator
from domyn.agents.planner_strategy.context_management.compaction.plan import (
    Budget,
    CompactionOutcome,
    CompactionPlan,
)
from domyn.agents.planner_strategy.context_management.compaction.policy import CompactionPolicy
from domyn.agents.planner_strategy.context_management.compaction.strategies.base import (
    CompactionStrategy,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.summarizer import (
    ConversationSummarizer,
)
from domyn.agents.planner_strategy.context_management.compaction.strategies.two_phase import (
    TwoPhaseCompaction,
)

if TYPE_CHECKING:
    from domyn.agents.planner_strategy.context_management.compaction.config import (
        CompactionConfig,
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


class AgenticCompaction(CompactionStrategy):
    """The model chooses what to summarize, with ``compact_context``; at the threshold,
    ``fallback`` compacts as it would on its own.

    Offers the tool (``model_tools``), tags each tool result of a request with the
    number of its call (``prepare_request``), and once a request reaches
    ``usage_notice_share`` of the threshold adds a line saying so at its end
    (``request_notice``), since the model has no other way to know how full its
    context is: a suggestion, not an order. ``CompactionPolicy.max_context_tokens`` does not lower the threshold
    here (``caps_threshold``): it is the size the line asks the model to keep the
    context under (``target_tokens`` when it sets none), and ``fallback`` compacts only
    once a request would not fit the window. The summary is written by ``summarizer``, as the automatic path
    writes it, the reasoning included: the model chooses the stretch but does not
    see the reasoning of the messages in it. The summaries it makes are recorded like
    any other and put back by ``Ledger.replay`` whatever the strategy, so changing
    the strategy later keeps them.
    """

    type: ClassVar[str] = "agentic"
    caps_threshold: ClassVar[bool] = False

    fallback: CompactionStrategy = Field(default_factory=lambda: AgenticCompaction._fallback_from())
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

    @classmethod
    def from_config(cls, config: "CompactionConfig") -> Self:
        strategy = cls(fallback=cls._fallback_from(config))
        if config.usage_notice_share is not None:
            strategy.usage_notice_share = config.usage_notice_share
        if config.reasoning is not None:
            strategy.summarizer = strategy.summarizer.model_copy(
                update={"reasoning": config.reasoning}
            )
        return strategy

    @classmethod
    def _fallback_from(cls, config: "CompactionConfig | None" = None) -> CompactionStrategy:
        """The strategy ``config`` names as the fallback, built from the same block, its
        own keys aside: ``two_phase`` when it names none, or an unknown one, or an
        ``agentic`` one (a subclass included), with a warning for those two, as for the
        strategy itself. No ``config``: a block setting nothing, the default fallback."""
        # The configuration and the registry name every strategy, this one included.
        from domyn.agents.planner_strategy.context_management.compaction.config import (
            CompactionConfig,
        )
        from domyn.agents.planner_strategy.context_management.compaction.strategies.registry import (
            strategy_class,
        )

        if config is None:
            config = CompactionConfig()

        fallback: type[CompactionStrategy] = TwoPhaseCompaction
        if config.fallback is not None:
            try:
                fallback = strategy_class(config.fallback)
            except ValueError as exc:
                # The error names the configured strategy and the known ones: no content.
                get_logger().warning(f"{exc}; using `two_phase` as the fallback instead")
        # By class, as the validator checks: a subclass registered under another name too.
        if issubclass(fallback, AgenticCompaction):
            get_logger().warning("the fallback of `agentic` cannot be `agentic`; using `two_phase`")
            fallback = TwoPhaseCompaction
        update: dict[str, Any] = {"fallback": None, "usage_notice_share": None}
        # Named or left out, `two_phase` is the same fallback: with the fallback's prune target.
        if fallback is TwoPhaseCompaction and config.prune_target is None:
            update["prune_target"] = DEFAULT_FALLBACK_PRUNE_TARGET
        return fallback.from_config(config.model_copy(update=update))

    @model_validator(mode="after")
    def _not_its_own_fallback(self) -> "AgenticCompaction":
        if isinstance(self.fallback, AgenticCompaction):
            raise ValueError("the fallback of `agentic` cannot be `agentic`")
        return self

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

    def prepare_request(
        self,
        request: list[LLMMessage],
        rendered: list[LLMMessage],
        plan: CompactionPlan,
        tool_defs: list[dict[str, Any]] | None,
        estimator: TokenEstimator,
    ) -> list[LLMMessage]:
        """With ``compact_context`` among the request's tools: each tool result starts
        with the number of its call, counted on ``rendered`` so a call keeps its number
        once pruned or summarized, and the usage line (``request_notice``) ends the
        request. Nothing else is tagged, as a model imitates what it reads as its own."""
        if not self.offered(tool_defs):
            return request
        from domyn.agents.planner_strategy.context_management.compaction.strategies.compact_context import (
            call_numbers,
            with_call_numbers,
            with_usage_notice,
        )

        request = with_call_numbers(request, call_numbers(rendered), estimator)
        notice = self.request_notice(plan)
        return with_usage_notice(request, notice) if notice else request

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
